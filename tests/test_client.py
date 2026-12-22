"""Client accounting and standalone .env parsing."""

from __future__ import annotations

import os

import pytest

from typesafe_router.client import PRICE_PER_MTOK_IN, PRICE_PER_MTOK_OUT, Usage, load_env_file


def test_output_tokens_are_free_and_input_is_0042_per_mtok():
    assert PRICE_PER_MTOK_IN == pytest.approx(0.042)
    assert PRICE_PER_MTOK_OUT == 0.0
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert usage.cost_usd == pytest.approx(0.042)


def test_load_env_file_parses_without_touching_os_environ(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("TYPESAFE_API_KEY=from-file\nOTHER_SECRET=must-not-leak\n", encoding="utf-8")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("OTHER_SECRET", raising=False)
    assert load_env_file(env) == {
        "TYPESAFE_API_KEY": "from-file",
        "OTHER_SECRET": "must-not-leak",
    }
    assert "TYPESAFE_API_KEY" not in os.environ
    assert "OTHER_SECRET" not in os.environ
