from eval.score import choice_correct, gsm8k_correct, numbers_equal, score_item


def test_numbers_equal():
    assert numbers_equal(42.0, 42.0)
    assert numbers_equal(1.0, 1.00001)
    assert not numbers_equal(1.0, 2.0)
    assert not numbers_equal(None, 1.0)


def test_gsm8k():
    assert gsm8k_correct("blah #### 18", 18.0)
    assert not gsm8k_correct("blah #### 19", 18.0)


def test_choice():
    assert choice_correct("answer is A", "A")
    assert not choice_correct("answer is B", "A")


def test_score_item_math():
    item = {"category": "math", "gold": 10.0}
    assert score_item(item, "#### 10")
    assert not score_item(item, "#### 11")


def test_score_item_logic():
    item = {"category": "logic", "gold": "A", "valid": "AB"}
    assert score_item(item, "A")
    assert not score_item(item, "B")