import requests, time
r = requests.get("https://datasets-server.huggingface.co/rows",
                 params={"dataset": "open-r1/OpenR1-Math-220k",
                         "config": "default", "split": "train",
                         "offset": 0, "length": 6}, timeout=40)
for row in r.json().get("rows", []):
    d = row["row"]
    print("="*70)
    print("source:", d.get("source"), "| qtype:", d.get("question_type"),
          "| ptype:", d.get("problem_type"), "| correct_count:", d.get("correctness_count"))
    print("PROBLEM:", d.get("problem", "")[:500])
    print("ANSWER:", repr(d.get("answer"))[:200])
    sol = d.get("solution", "")
    print(f"SOLUTION ({len(sol)} chars):", sol[:700])
