from eval.datasets import _stratified_sample, make_logic


def test_stratified_spans_subjects():
    rows = [{"subject": f"s{i % 6}", "q": i} for i in range(120)]
    out = _stratified_sample(rows, 12, seed=0, key="subject")
    assert len(out) == 12
    assert len({r["subject"] for r in out}) == 6


def test_stratified_deterministic():
    rows = [{"subject": f"s{i % 4}", "q": i} for i in range(80)]
    assert _stratified_sample(rows, 10, 1, "subject") == _stratified_sample(
        rows, 10, 1, "subject"
    )


def test_hard_logic_has_distractors_and_depth():
    items = make_logic(12, seed=0, max_depth=8, distractors=3)
    assert len(items) == 12
    for it in items:
        assert it["meta"]["distractors"] == 3
        assert it["meta"]["depth"] >= 4
        assert it["gold"] in it["valid"]


def test_standard_logic_unchanged():
    # standard mode (no distractors) keeps shallow depth range 1..4
    items = make_logic(20, seed=3, max_depth=4, distractors=0)
    for it in items:
        assert 1 <= it["meta"]["depth"] <= 4
        assert it["meta"]["distractors"] == 0