from eval.symbolic import parse_symbolic_chain, verify_symbolic_chain


def test_parse_symbolic_chain():
    steps, ans = parse_symbolic_chain("a -> b\nb -> c\nAnswer: E")
    assert steps == [("a", "b"), ("b", "c")]
    assert ans == "E"


def test_parse_symbolic_chain_empty():
    assert parse_symbolic_chain("") == ([], None)


def test_verify_chain_valid():
    facts = [("a", "b"), ("b", "c"), ("x", "y")]
    ok, reason = verify_symbolic_chain(facts, [("a", "b"), ("b", "c")], "a", "c")
    assert ok, reason


def test_verify_chain_hallucinated_premise():
    facts = [("a", "b"), ("b", "c")]
    ok, reason = verify_symbolic_chain(facts, [("a", "b"), ("b", "z")], "a", "z")
    assert not ok and "hallucinated" in reason


def test_verify_chain_disconnected():
    facts = [("a", "b"), ("b", "c"), ("c", "d")]
    ok, _ = verify_symbolic_chain(facts, [("a", "b"), ("c", "d")], "a", "d")
    assert not ok


def test_verify_chain_wrong_start():
    facts = [("a", "b"), ("b", "c")]
    ok, _ = verify_symbolic_chain(facts, [("b", "c")], "a", "c")
    assert not ok