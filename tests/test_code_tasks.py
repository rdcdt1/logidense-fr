from eval.code_tasks import (
    comprehension_correct,
    extract_code,
    make_code_comprehension,
    make_niah,
    niah_correct,
    run_code,
)


def test_run_code_pass_fail():
    ok, out, _ = run_code("print(2 + 2)")
    assert ok and out.strip() == "4"
    ok, _, _ = run_code("raise ValueError('x')")
    assert not ok


def test_run_code_timeout():
    ok, _, err = run_code("while True:\n    pass", timeout=1)
    assert not ok and err == "timeout"


def test_extract_code_block():
    assert extract_code("```python\nprint(1)\n```") == "print(1)"
    assert extract_code("plain code") == "plain code"


def test_niah_structure_and_scoring():
    items = make_niah(5, seed=1, n_sentences=40)
    assert len(items) == 5
    for it in items:
        assert it["gold"] in it["question"]  # needle present
        assert niah_correct(f"The code is {it['gold']}.", it["gold"])
        assert not niah_correct("000000", it["gold"])


def test_comprehension_ground_truth():
    items = make_code_comprehension(10, seed=2)
    assert len(items) == 10
    for it in items:
        # gold is the real output; a correct prediction matches
        assert comprehension_correct(it["gold"], it["gold"])
        assert not comprehension_correct("definitely wrong", it["gold"])