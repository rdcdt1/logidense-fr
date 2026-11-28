import json

from eval.run_eval import load_done_keys


def test_load_done_keys_missing(tmp_path):
    assert load_done_keys(str(tmp_path / "nope.jsonl")) == set()


def test_load_done_keys(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(
        "\n".join(
            [
                json.dumps({"id": "a", "mode": "direct", "correct": True}),
                json.dumps({"id": "a", "mode": "cot", "correct": False}),
                "not json",
                "",
            ]
        ),
        encoding="utf-8",
    )
    assert load_done_keys(str(p)) == {("a", "direct"), ("a", "cot")}