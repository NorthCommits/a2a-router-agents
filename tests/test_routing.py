from __future__ import annotations

import asyncio
import os
from typing import Any, Dict

import pytest

from a2a_demo.app import handle_user


def test_rules_math_routing() -> None:
    os.environ["ROUTER_MODE"] = "rules"
    out = asyncio.run(handle_user("calculate 12 * 7 / 3"))
    assert out["routed_to"] == "math"
    assert out["result"]["ok"] is True
    assert "result" in out["result"]


def test_rules_wiki_routing() -> None:
    os.environ["ROUTER_MODE"] = "rules"
    out = asyncio.run(handle_user("what is a2a?"))
    assert out["routed_to"] == "wiki"
    assert out["result"]["ok"] is True
    assert "summary" in out["result"]


def test_rules_summarizer_routing() -> None:
    os.environ["ROUTER_MODE"] = "rules"
    text = (
        "summarize this long paragraph. It has multiple sentences. Only a few should be returned."
    )
    out = asyncio.run(handle_user(text))
    assert out["routed_to"] == "summarizer"
    assert out["result"]["ok"] is True
    assert "summary" in out["result"]


def test_rules_medical_routing() -> None:
    os.environ["ROUTER_MODE"] = "rules"
    out = asyncio.run(handle_user("what are symptoms of dehydration"))
    assert out["routed_to"] == "medical_qa"
    assert out["result"]["ok"] is True
    assert "disclaimer" in out["result"]


def test_e2e_agent_success() -> None:
    os.environ["ROUTER_MODE"] = "rules"

    # Math
    m = asyncio.run(handle_user("calculate 12 * 7 / 3"))
    assert m["result"]["ok"] is True
    assert m["result"]["agent"] == "math"

    # Wiki → Summarizer
    w = asyncio.run(handle_user("what is A2A?"))
    assert w["result"]["ok"] is True
    assert w["result"]["agent"] == "wiki"
    assert "summary" in w["result"]

    # Summarizer
    s = asyncio.run(handle_user("summarize One. Two. Three. Four."))
    assert s["result"]["ok"] is True
    assert s["result"]["agent"] == "summarizer"

    # Medical
    med = asyncio.run(handle_user("symptoms of dehydration"))
    assert med["result"]["ok"] is True
    assert med["result"]["agent"] == "medical_qa"
    assert "disclaimer" in med["result"]


def test_llm_mode_fallback_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROUTER_MODE", "llm")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    out = asyncio.run(handle_user("calculate 2 + 2"))
    assert out["routed_to"] == "math"


