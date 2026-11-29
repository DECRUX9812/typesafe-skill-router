"""Runtime state must live outside the plugin directory.

Hermes copies each plugin directory into its dependency environment and hashes every file, so a
cache written inside the plugin directory forks a fresh environment on each write.
"""

from __future__ import annotations

from pathlib import Path

from helpers import StubContext, plugin_module

ROOT = Path(__file__).resolve().parent.parent


def test_default_cache_path_is_outside_plugin_directory(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    module = plugin_module()
    path = module.cache_path(StubContext({}))
    assert path == home / "plugin-state" / module.PLUGIN_NAME / "cache.json"
    assert home / "plugins" not in path.parents
    assert ROOT not in path.parents


def test_configured_cache_path_still_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    target = tmp_path / "elsewhere" / "c.json"
    assert plugin_module().cache_path(StubContext({"cache_path": str(target)})) == target
