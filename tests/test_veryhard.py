from eval.datasets import make_logic
from eval.symbolic import solve_logic


def test_veryhard_solver_matches_gold():
    # Branching + disconnected distractors must preserve entailment: the Z3
    # ground-truth solver must still agree with the generator's gold label.
    items = make_logic(40, seed=11, max_depth=16, distractors=6, branching=8)
    assert len(items) == 40
    for it in items:
        assert it["meta"]["branching"] == 8
        assert it["meta"]["depth"] >= 8
        assert solve_logic(it["question"]) == it["gold"], it["id"]


def test_veryhard_has_many_facts():
    items = make_logic(5, seed=1, max_depth=16, distractors=6, branching=8)
    for it in items:
        # depth>=8 chain edges + 6 disconnected + 8 branching >= 22 facts
        assert it["question"].count("Every ") >= 22