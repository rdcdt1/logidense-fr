from eval.code_tasks import code_passes


def _item():
    return {
        "category": "code_creation",
        "meta": {
            "prompt": "def add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n",
            "test": (
                "def check(candidate):\n"
                "    assert candidate(1, 2) == 3\n"
                "    assert candidate(-1, 1) == 0\n"
            ),
            "entry_point": "add",
        },
    }


def test_code_passes_correct():
    assert code_passes(_item(), "def add(a, b):\n    return a + b\n")


def test_code_passes_rejects_wrong():
    # Regression: the test's check() must actually be invoked, otherwise wrong
    # code would trivially "pass".
    assert not code_passes(_item(), "def add(a, b):\n    return a - b\n")


def test_code_passes_body_only():
    assert code_passes(_item(), "    return a + b\n")