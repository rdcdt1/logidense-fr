from eval.coding_ood_tasks import (
    _z3_conj,
    gold_conjunctive_trace,
    make_code_exec,
    make_conjunctive,
    run_program,
    verify_code_exec,
    verify_conjunctive,
)


def test_run_program():
    assert run_program("x = 3\nprint(x * 2)") == "6"
    assert run_program("s = 0\nfor i in range(4):\n    s = s + i\nprint(s)") == "6"


def test_code_exec_gold_verified():
    for it in make_code_exec(60, seed=7):
        assert verify_code_exec(it, it["trace"]), it["id"]
        assert run_program(it["program"]).strip() == it["gold"]


def test_code_exec_rejects_wrong_answer():
    it = make_code_exec(1, seed=7)[0]
    bad = it["trace"].rsplit("Answer:", 1)[0] + "Answer: 999999"
    assert verify_code_exec(it, bad) is False


def test_conjunctive_gold_matches_z3():
    for it in make_conjunctive(60, seed=7):
        m = it["meta"]
        entailed = _z3_conj(m["a"], m["b"], m["c"], m["d"], m["e"], m["target"])
        assert it["gold"] == ("A" if entailed else "B"), it["id"]


def test_conjunctive_both_polarities_verify():
    items = make_conjunctive(80, seed=7)
    pos = [it for it in items if it["gold"] == "A"]
    neg = [it for it in items if it["gold"] == "B"]
    assert pos and neg
    for it in items:
        assert verify_conjunctive(it, gold_conjunctive_trace(it)), it["id"]


def test_conjunctive_rejects_wrong_answer():
    it = make_conjunctive(1, seed=7)[0]
    trace = gold_conjunctive_trace(it)
    flip = "B" if it["gold"] == "A" else "A"
    bad = trace.replace(f"Answer: {it['gold']}", f"Answer: {flip}")
    assert verify_conjunctive(it, bad) is False
