"""Regressions for running inside a multi-profile Hermes host.

1. ``model`` is a reserved config root: Hermes rejects it as a plugin setting key and logs a
   WARNING on every ``get_config("model")``. The endpoint model lives under ``jev_model``.
2. The API key resolves through Hermes' per-profile secret scope
   (``agent.secret_scope.get_secret``), and ``<HERMES_HOME>/.env`` is never bulk-copied into
   ``os.environ`` — on a multiplexed gateway that hands one profile's secrets to all of them.
"""

from __future__ import annotations

import os
import sys
import types

import pytest

from helpers import StubContext, plugin_module
from typesafe_router import client as client_mod

RESERVED = {"model", "plugins", "security", "settings"}


class HermesLikeContext(StubContext):
    """``get_config`` with Hermes' validation: reserved roots raise (and would log a WARNING)."""

    def __init__(self, settings=None):
        super().__init__(settings)
        self.asked: list[str] = []

    def get_config(self, key, default=None):
        self.asked.append(key)
        if key.split(".")[0].lower() in RESERVED:
            raise ValueError(f"Rejected config path {key!r}")
        return super().get_config(key, default)


class PermissiveContext(StubContext):
    """A host whose validator still accepts the legacy ``model`` key."""

    RESERVED_ROOTS = frozenset()


def _hermes_validator_module():
    """Stand-in for ``hermes_cli.plugins_state`` with the same reserved-root rule."""
    mod = types.ModuleType("hermes_cli.plugins_state")

    def _plugin_relative_segments(key):
        if key.split(".")[0].lower() in RESERVED:
            raise ValueError("reserved")
        return tuple(key.split("."))

    mod._plugin_relative_segments = _plugin_relative_segments
    pkg = types.ModuleType("hermes_cli")
    pkg.plugins_state = mod
    return {"hermes_cli": pkg, "hermes_cli.plugins_state": mod}


@pytest.fixture
def fresh_legacy_probe(monkeypatch):
    module = plugin_module()
    monkeypatch.setattr(module, "_legacy_model_readable", None, raising=False)
    return module


# ─── 1. reserved `model` key ─────────────────────────────────────────────────
def test_never_asks_hermes_for_the_reserved_model_key(fresh_legacy_probe, monkeypatch):
    module = fresh_legacy_probe
    monkeypatch.setitem(sys.modules, "hermes_cli", _hermes_validator_module()["hermes_cli"])
    monkeypatch.setitem(sys.modules, "hermes_cli.plugins_state",
                        _hermes_validator_module()["hermes_cli.plugins_state"])
    ctx = HermesLikeContext({"jev_model": "jev-1.13.0"})
    settings = module._settings(ctx)
    assert "model" not in ctx.asked
    assert settings["model"] == "jev-1.13.0"


def test_jev_model_defaults_to_jev_latest(fresh_legacy_probe, monkeypatch):
    module = fresh_legacy_probe
    monkeypatch.setitem(sys.modules, "hermes_cli.plugins_state",
                        _hermes_validator_module()["hermes_cli.plugins_state"])
    ctx = HermesLikeContext({})
    assert module._settings(ctx)["model"] == "jev-latest"
    assert "model" not in ctx.asked


def test_legacy_model_key_still_read_where_the_host_allows_it(fresh_legacy_probe, monkeypatch):
    module = fresh_legacy_probe
    monkeypatch.setitem(sys.modules, "hermes_cli.plugins_state", None)  # no Hermes validator
    assert module._settings(PermissiveContext({"model": "jev-old"}))["model"] == "jev-old"
    assert module._settings(PermissiveContext({"model": "jev-old", "jev_model": "jev-new"}))["model"] == "jev-new"


def test_disabled_route_reads_only_the_enabled_setting():
    module = plugin_module()

    class RecordingContext(StubContext):
        def __init__(self):
            super().__init__({"enabled": False})
            self.asked: list[str] = []

        def get_config(self, key, default=None):
            self.asked.append(key)
            return super().get_config(key, default)

    ctx = RecordingContext()
    assert module.route(ctx, "do the thing") is None
    assert ctx.asked == ["enabled"]


# ─── 2. secrets ──────────────────────────────────────────────────────────────
def _scope_modules(values=None, error=None):
    mod = types.ModuleType("agent.secret_scope")

    def get_secret(name, default=None):
        if error:
            raise error
        return (values or {}).get(name, default)

    mod.get_secret = get_secret
    pkg = types.ModuleType("agent")
    pkg.secret_scope = mod
    return {"agent": pkg, "agent.secret_scope": mod}


@pytest.fixture
def home_with_env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text(
        "TYPESAFE_API_KEY=from-default-profile-file\nOTHER_PROFILE_SECRET=must-not-leak\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("OTHER_PROFILE_SECRET", raising=False)
    return home


def test_env_file_is_never_copied_into_os_environ(home_with_env, monkeypatch):
    for name, mod in _scope_modules({"TYPESAFE_API_KEY": "scoped"}).items():
        monkeypatch.setitem(sys.modules, name, mod)
    client_mod.SystemOneClient()
    plugin_module().api_key_present()
    assert "OTHER_PROFILE_SECRET" not in os.environ
    assert "TYPESAFE_API_KEY" not in os.environ


def test_key_comes_from_the_hermes_secret_scope(home_with_env, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ambient-other-profile")
    for name, mod in _scope_modules({"TYPESAFE_API_KEY": "scoped-key"}).items():
        monkeypatch.setitem(sys.modules, name, mod)
    assert client_mod.SystemOneClient().api_key == "scoped-key"
    assert plugin_module().api_key_present() is True


def test_scoped_miss_does_not_borrow_ambient_env_or_file(home_with_env, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ambient-other-profile")
    for name, mod in _scope_modules({}).items():
        monkeypatch.setitem(sys.modules, name, mod)
    assert client_mod.SystemOneClient().api_key == ""
    assert plugin_module().api_key_present() is False


def test_unscoped_error_propagates(home_with_env, monkeypatch):
    error = RuntimeError("no profile secret scope bound")
    for name, mod in _scope_modules(error=error).items():
        monkeypatch.setitem(sys.modules, name, mod)
    with pytest.raises(RuntimeError) as caught:
        client_mod.SystemOneClient()
    assert caught.value is error


def test_standalone_falls_back_to_env_then_file(home_with_env, monkeypatch):
    monkeypatch.setitem(sys.modules, "agent", None)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", None)
    assert client_mod.SystemOneClient().api_key == "from-default-profile-file"
    monkeypatch.setenv("TYPESAFE_API_KEY", " exported ")
    assert client_mod.SystemOneClient().api_key == "exported"
    assert "OTHER_PROFILE_SECRET" not in os.environ
