from eval.extract import extract_choice, extract_last_number


def test_number_marker():
    assert extract_last_number("reasoning #### 42") == 42.0


def test_number_last():
    assert extract_last_number("first 3 then 5 finally 7") == 7.0


def test_number_commas():
    assert extract_last_number("total #### 1,234") == 1234.0


def test_number_negative_decimal():
    assert extract_last_number("#### -3.5") == -3.5


def test_number_none():
    assert extract_last_number("no numbers here") is None
    assert extract_last_number("") is None
    assert extract_last_number(None) is None


def test_choice_answer_is():
    assert extract_choice("The answer is B.") == "B"


def test_choice_standalone():
    assert extract_choice("C") == "C"


def test_choice_paren():
    assert extract_choice("I choose (D).") == "D"


def test_choice_valid_subset():
    assert extract_choice("B", valid="AB") == "B"
    assert extract_choice("C", valid="AB") is None


def test_choice_none():
    assert extract_choice("") is None
    assert extract_choice(None) is None