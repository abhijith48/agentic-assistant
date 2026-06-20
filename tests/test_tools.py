"""Tests for the deterministic tools and the knowledge-base chunker.

No API calls here — these exercise the parts of the agent that must be correct
regardless of the model: safe math, the datetime tool, and how the knowledge base
is split for retrieval.
"""

import datetime as _dt

from agent.tools import calculator, current_datetime
from agent.knowledge import _split


def test_calculator_basic():
    assert calculator.invoke({"expression": "2 + 3 * 4"}) == "14"


def test_calculator_volume_discount():
    # 10 units at 38000 EUR with a 12% discount -> 38000*10*0.88
    assert calculator.invoke({"expression": "38000 * 10 * 0.88"}) == "334400"


def test_calculator_division_is_rounded():
    assert calculator.invoke({"expression": "10 / 4"}) == "2.5"


def test_calculator_rejects_unsafe_input():
    out = calculator.invoke({"expression": "__import__('os').system('ls')"})
    assert "Could not evaluate" in out


def test_current_datetime_is_iso():
    out = current_datetime.invoke({})
    # Should round-trip through fromisoformat without raising.
    _dt.datetime.fromisoformat(out)


def test_knowledge_base_splits_on_headings():
    text = "## A\nfirst\n## B\nsecond\n## C\nthird"
    chunks = _split(text)
    assert len(chunks) == 3
    assert chunks[0].startswith("## A")
