from eval.datasets import make_logic_mc
from eval.symbolic import solve_logic_mc


def test_mc_solver_matches_gold():
    items = make_logic_mc(30, seed=5, max_depth=16, distractors=6, branching=8)
    assert len(items) == 30
    for it in items:
        assert len(it["choices"]) == 6
        assert it["gold"] in it["valid"]
        assert solve_logic_mc(it["question"], it["choices"]) == it["gold"], it["id"]


def test_mc_correct_is_endpoint_and_decoys_unreachable():
    items = make_logic_mc(10, seed=2, max_depth=12, distractors=6, branching=8)
    for it in items:
        # exactly one option is entailed (the correct endpoint)
        from eval.symbolic import entails, parse_logic_mc

        facts, start = parse_logic_mc(it["question"])
        entailed = [
            L for L, t in zip(it["valid"], it["choices"]) if entails(facts, (start, t))
        ]
        assert entailed == [it["gold"]]