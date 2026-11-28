import random

from eval.code_tasks import _inject_bug
from eval.datasets import load_category
from eval.score import score_item


def test_load_niah():
    items = load_category("niah", limit=3, seed=0)
    assert len(items) == 3
    assert all(it["category"] == "niah" for it in items)


def test_load_code_comprehension():
    items = load_category("code_comprehension", limit=5, seed=0)
    assert len(items) == 5
    assert all(it["category"] == "code_comprehension" for it in items)


def test_score_niah():
    it = load_category("niah", limit=1, seed=0)[0]
    assert score_item(it, it["gold"])
    assert not score_item(it, "000000")


def test_score_code_comprehension():
    it = load_category("code_comprehension", limit=1, seed=0)[0]
    assert score_item(it, it["gold"])
    assert not score_item(it, "not the output")


def test_inject_bug_changes_code():
    rng = random.Random(0)
    code = "def f(x):\n    return x + 1\n"
    buggy = _inject_bug(code, rng)
    assert buggy is not None and buggy != code