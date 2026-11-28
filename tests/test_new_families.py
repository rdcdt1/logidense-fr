from eval.diverse_tasks import (
    gold_comparative_trace,
    gold_negation_trace,
    make_comparative,
    make_disjunctive,
    make_diverse_dataset,
    make_negation,
    verify_comparative,
    verify_negation,
)


def test_comparative_traces_valid():
    for it in make_comparative(20, seed=1):
        trace = gold_comparative_trace(it)
        assert verify_comparative(it, trace), it["id"]


def test_comparative_rejects_wrong_answer():
    it = make_comparative(1, seed=1)[0]
    trace = gold_comparative_trace(it)
    flipped = trace.replace("Answer: A", "Answer: X").replace("Answer: B", "Answer: A") \
        if it["gold"] == "B" else trace.replace("Answer: A", "Answer: B")
    assert not verify_comparative(it, flipped)


def test_negation_traces_valid():
    for it in make_negation(15, seed=2):
        trace = gold_negation_trace(it)
        assert trace is not None
        assert verify_negation(it, trace), it["id"]


def test_disjunctive_gold_consistent():
    items = make_disjunctive(30, seed=3)
    assert len(items) == 30
    for it in items:
        assert it["gold"] in ("A", "B")
        assert it["meta"]["positive"] == (it["gold"] == "A")


def test_diverse_dataset_five_families():
    ex = make_diverse_dataset(n_per_family=8, seed=4)
    prefixes = {e["id"].split("-")[0] for e in ex}
    assert {"logicmc", "logic", "arith", "comp", "neg"} <= prefixes
    for e in ex:
        assert e["messages"][-1]["role"] == "assistant"