from eval.diverse_tasks import (
    make_arithmetic_advanced,
    make_math_focus_dataset,
    verify_arithmetic_trace,
)


def test_advanced_arithmetic_valid():
    items = make_arithmetic_advanced(40, seed=1)
    assert len(items) == 40
    for it in items:
        assert it["meta"]["steps"] >= 3
        assert verify_arithmetic_trace(it["trace"], it["gold"]), it["id"]


def test_advanced_arithmetic_rejects_wrong():
    it = make_arithmetic_advanced(1, seed=1)[0]
    assert not verify_arithmetic_trace(it["trace"], it["gold"] + 1)


def test_math_focus_dataset_has_advanced():
    ex = make_math_focus_dataset(n_per_family=10, n_adv=20, seed=2)
    prefixes = {e["id"].split("-")[0] for e in ex}
    assert "arithadv" in prefixes
    assert {"logicmc", "logic", "arith", "comp", "neg"} <= prefixes
    for e in ex:
        assert e["messages"][-1]["role"] == "assistant"