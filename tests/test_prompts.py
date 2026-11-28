import pytest

from eval.prompts import MODES, build_messages


def test_math_modes():
    item = {"category": "math", "question": "Q?"}
    for m in MODES:
        msgs = build_messages(item, m)
        assert msgs[0]["role"] == "system"
        assert "Q?" in msgs[1]["content"]


def test_choice_block():
    item = {
        "category": "general",
        "question": "Q?",
        "choices": ["a", "b", "c", "d"],
        "valid": "ABCD",
    }
    msgs = build_messages(item, "direct")
    assert "A. a" in msgs[1]["content"]
    assert "D. d" in msgs[1]["content"]


def test_invalid_mode():
    with pytest.raises(ValueError):
        build_messages({"category": "math", "question": "Q?"}, "bogus")