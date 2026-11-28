from eval.datasets import make_logic


def test_logic_deterministic():
    assert make_logic(20, seed=1) == make_logic(20, seed=1)


def test_logic_structure():
    items = make_logic(40, seed=2, max_depth=4)
    assert len(items) == 40
    for it in items:
        assert it["category"] == "logic"
        assert it["gold"] in it["valid"]
        assert len(it["choices"]) == len(it["valid"])
        assert 1 <= it["meta"]["depth"] <= 4


def test_logic_different_seeds():
    assert make_logic(10, seed=1) != make_logic(10, seed=2)