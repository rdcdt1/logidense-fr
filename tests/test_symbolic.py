from eval.datasets import make_logic
from eval.symbolic import (
    entails,
    parse_logic,
    solve_logic,
    verify_chain,
    verify_step,
)


def test_parse_logic():
    q = "Facts: Every kaus is a zous. Every zous is a mius.\nQuestion: Is every kaus a mius?"
    facts, query = parse_logic(q)
    assert facts == [("kaus", "zous"), ("zous", "mius")]
    assert query == ("kaus", "mius")


def test_entails_positive_chain():
    facts = [("a", "b"), ("b", "c"), ("c", "d")]
    assert entails(facts, ("a", "d")) is True


def test_entails_negative_unrelated():
    facts = [("a", "b"), ("b", "c")]
    assert entails(facts, ("a", "z")) is False


def test_entails_reversed_not_entailed():
    facts = [("a", "b")]
    assert entails(facts, ("b", "a")) is False


def test_verify_step_transitivity():
    assert verify_step([("a", "b"), ("b", "c")], ("a", "c")) is True
    assert verify_step([("a", "b")], ("a", "c")) is False


def test_verify_chain():
    facts = [("a", "b"), ("b", "c")]
    ok, _ = verify_chain(facts, [("a", "c")], ("a", "c"))
    assert ok is True
    bad, idx = verify_chain(facts, [("a", "z")], ("a", "c"))
    assert bad is False and idx == 0


def test_solver_matches_generated_gold():
    # Z3 ground-truth solver must agree with the generator's gold label.
    items = make_logic(40, seed=7, max_depth=8, distractors=3)
    for it in items:
        assert solve_logic(it["question"]) == it["gold"], it["id"]