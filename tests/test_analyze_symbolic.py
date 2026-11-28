import json
from collections import deque

from eval.analyze_symbolic import analyze
from eval.datasets import make_logic_mc
from eval.symbolic import parse_logic_mc


def _true_chain_pred(it):
    """Build a valid forward-chain prediction (the real premise path + answer)."""
    facts, start = parse_logic_mc(it["question"])
    correct_term = it["choices"][it["valid"].index(it["gold"])]
    adj = {}
    for a, b in facts:
        adj.setdefault(a, []).append(b)
    prev = {start: None}
    q = deque([start])
    while q:
        u = q.popleft()
        if u == correct_term:
            break
        for v in adj.get(u, []):
            if v not in prev:
                prev[v] = u
                q.append(v)
    path = []
    cur = correct_term
    while prev[cur] is not None:
        path.append((prev[cur], cur))
        cur = prev[cur]
    path.reverse()
    chain = "\n".join(f"{a} -> {b}" for a, b in path)
    return chain + f"\nAnswer: {it['gold']}"


def test_analyze_symbolic_valid_chain(tmp_path):
    items = make_logic_mc(3, seed=0, max_depth=16, distractors=6, branching=8)
    records = [
        {
            "id": it["id"],
            "category": "logic",
            "mode": "symbolic",
            "gold": it["gold"],
            "pred": _true_chain_pred(it),
            "correct": True,
        }
        for it in items
    ]
    p = tmp_path / "sym.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    res = analyze(str(p), limit=3, seed=0)
    assert res["n"] == 3
    assert res["accuracy"] == 1.0
    assert res["validity"] == 1.0


def test_analyze_symbolic_hallucinated_chain(tmp_path):
    it = make_logic_mc(1, seed=0, max_depth=16, distractors=6, branching=8)[0]
    # a fabricated edge that is not a real premise -> invalid
    pred = "fakestart -> fakeend\nAnswer: " + it["gold"]
    p = tmp_path / "sym.jsonl"
    p.write_text(
        json.dumps(
            {
                "id": it["id"],
                "category": "logic",
                "mode": "symbolic",
                "gold": it["gold"],
                "pred": pred,
                "correct": True,
            }
        ),
        encoding="utf-8",
    )
    res = analyze(str(p), limit=1, seed=0)
    assert res["n"] == 1
    assert res["validity"] == 0.0