"""Merge the frontier-teacher mode-1 batches (Gemini + Opus) into one clean,
deduplicated, contamination-free training corpus.

Steps:
  1. Load whichever teacher batches exist (data/teacher_mode1_{gemini,opus}.jsonl).
  2. Validate schema + meta-token membership + answer format on every trace.
  3. Filter benchmark contamination (8-gram shingles vs benchmarks).
  4. Cross-dedup exact-duplicate questions across AND within teachers
     (full normalized question equality).
  5. Write data/teacher_mode1_merged.jsonl + a merge report.

Run in the WSL ldf-venv (has eval.datasets / HF access):
  ~/ldf-venv/bin/python merge_teacher_mode1.py
"""
import argparse
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from build_mode1_traces import norm, fingerprint_set, is_contaminated

META_SET = set()  # populated in main() from the chosen dictionary (v1 or v2)
TOK_RE = re.compile(r"<\|s_[a-z]+\|>")
ANS_RE = re.compile(r"Answer:\s*(\([A-F]\)|\S.*)$", re.IGNORECASE)
SYS = "You are a careful, precise reasoning assistant."


def validate(obj):
    """Return (ok, reason). Lightweight structural + token-membership check."""
    if not isinstance(obj, dict):
        return False, "not an object"
    for k in ("id", "category", "messages", "meta"):
        if k not in obj:
            return False, f"missing key {k}"
    msgs = obj["messages"]
    if not isinstance(msgs, list) or len(msgs) != 3:
        return False, "messages must be 3 turns"
    roles = [m.get("role") for m in msgs]
    if roles != ["system", "user", "assistant"]:
        return False, f"bad roles {roles}"
    if msgs[0].get("content") != SYS:
        return False, "system message mismatch"
    q = msgs[1].get("content", "")
    a = msgs[2].get("content", "")
    if not q.strip():
        return False, "empty question"
    if TOK_RE.search(q):
        return False, "meta-token leaked into question"
    toks = TOK_RE.findall(a)
    if not toks:
        return False, "no meta-tokens in CoT"
    bad = [t for t in toks if t not in META_SET]
    if bad:
        return False, f"unknown meta-tokens {bad[:3]}"
    if not ANS_RE.search(a):
        return False, "missing 'Answer:' line"
    gold = obj.get("meta", {}).get("gold")
    if gold is None or str(gold).strip() == "":
        return False, "missing meta.gold"
    return True, "ok"


def main():
    global META_SET
    p = argparse.ArgumentParser()
    p.add_argument("--dict", default="v1", choices=["v1", "v2"],
                   help="v1=95-token corpus (teacher_mode1_*), v2=142-token (teacher_mode1_v2*)")
    p.add_argument("--out", default=None)
    p.add_argument("--report", default=None)
    args = p.parse_args()

    if args.dict == "v2":
        from metatoken_dict_v2 import META
        stem, pattern = "teacher_mode1_v2", "teacher_mode1_v2*.jsonl"
    else:
        from metatoken_dict import META
        stem, pattern = "teacher_mode1", "teacher_mode1_*.jsonl"
    META_SET = set(META)
    if args.out is None:
        args.out = os.path.join(ROOT, "data", f"{stem}_merged.jsonl")
    if args.report is None:
        args.report = os.path.join(ROOT, "data", f"{stem}_merged_report.md")

    print(f"dictionary {args.dict}: {len(META_SET)} tokens", flush=True)
    print("loading benchmark contamination fingerprints...", flush=True)
    bench_fps = fingerprint_set()
    print(f"  {len(bench_fps)} benchmark fingerprints", flush=True)

    train_seen = set()  # full normalized questions kept (exact cross-dedup)
    kept = []
    stats = {}
    paths = sorted(glob.glob(os.path.join(ROOT, "data", pattern)))
    paths = [p for p in paths if not p.endswith(("_merged.jsonl", "_plain.jsonl"))]
    if args.dict == "v1":
        paths = [p for p in paths if "teacher_mode1_v2" not in os.path.basename(p)]
    if not paths:
        print(f"no {pattern} batches found yet")
        return
    for path in paths:
        slot = os.path.basename(path)[len("teacher_mode1_"):-len(".jsonl")]
        s = {"read": 0, "invalid": 0, "contaminated": 0, "neardup": 0, "kept": 0}
        stats[slot] = s
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            s["read"] += 1
            try:
                obj = json.loads(line)
            except Exception:
                s["invalid"] += 1
                continue
            ok, _reason = validate(obj)
            if not ok:
                s["invalid"] += 1
                continue
            q = obj["messages"][1]["content"]
            if is_contaminated(q, bench_fps):
                s["contaminated"] += 1
                continue
            # Cross-dedup on the FULL normalized question (exact). 8-gram shingle
            # matching is for contamination only — using it here would wrongly drop
            # valid same-family instances that differ in numbers/entities.
            key = norm(q)
            if key in train_seen:
                s["neardup"] += 1
                continue
            train_seen.add(key)
            obj.setdefault("meta", {})["teacher"] = slot
            kept.append(obj)
            s["kept"] += 1
        print(f"  [{slot}] read {s['read']} -> kept {s['kept']} "
              f"(invalid {s['invalid']}, contaminated {s['contaminated']}, "
              f"neardup {s['neardup']})", flush=True)

    # CoT meta-token length stats
    lens = [len(TOK_RE.findall(o["messages"][2]["content"])) for o in kept]
    lens_sorted = sorted(lens)
    mean = sum(lens) / len(lens) if lens else 0
    median = lens_sorted[len(lens) // 2] if lens else 0

    import random
    random.Random(123).shuffle(kept)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for o in kept:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    lines = ["# Merged frontier-teacher mode-1 corpus", ""]
    lines.append(f"Total kept: **{len(kept)}** traces")
    lines.append(f"Symbolic CoT meta-tokens: mean {mean:.1f}, median {median}")
    lines.append("")
    lines.append("| slot | read | invalid | contaminated | near-dup | kept |")
    lines.append("|---|---|---|---|---|---|")
    for slot in stats:
        s = stats[slot]
        lines.append(f"| {slot} | {s['read']} | {s['invalid']} | {s['contaminated']} "
                     f"| {s['neardup']} | {s['kept']} |")
    lines.append("")
    lines.append(f"Output: `{args.out}`")
    with open(args.report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nMERGED {len(kept)} traces -> {args.out}", flush=True)
    print(f"report -> {args.report}", flush=True)
    print(f"CoT meta-tokens: mean {mean:.1f}, median {median}", flush=True)


if __name__ == "__main__":
    main()