from eval.diverse_tasks import (
    gold_binary_trace,
    make_arithmetic,
    make_diverse_dataset,
    verify_arithmetic_trace,
    verify_binary_trace,
)
from eval.datasets import make_logic


def test_arithmetic_traces_valid():
    items = make_arithmetic(30, seed=1)
    assert len(items) == 30
    for it in items:
        assert verify_arithmetic_trace(it["trace"], it["gold"]), it["id"]


def test_arithmetic_verifier_rejects_wrong():
    it = make_arithmetic(1, seed=1)[0]
    assert not verify_arithmetic_trace(it["trace"], it["gold"] + 1)
    assert not verify_arithmetic_trace("no computation here", it["gold"])


def test_binary_gold_traces_valid():
    items = make_logic(30, seed=2, max_depth=10, distractors=4, branching=4)
    for it in items:
        trace = gold_binary_trace(it)
        assert trace is not None
        assert verify_binary_trace(it, trace), it["id"]


def test_diverse_dataset_has_all_families():
    ex = make_diverse_dataset(n_per_family=15, seed=3)
    ids = [e["id"] for e in ex]
    assert any(i.startswith("logicmc-") for i in ids)
    assert any(i.startswith("logic-") for i in ids)
    assert any(i.startswith("arith-") for i in ids)
    for e in ex:
        assert e["messages"][-1]["role"] == "assistant"