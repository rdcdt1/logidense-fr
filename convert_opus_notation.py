"""Convert Opus plain-notation teacher traces ([[tag]]) to canonical meta-tokens
(<|s_tag|>).

Opus emits [[name]] (e.g. [[step]] total [[assign]] 14 [[mul]] 9 [[eq]] 126)
because Antigravity's content-safety filter flags the <|...|> special-token
strings. This script maps [[name]] -> the real dictionary token <|s_name|>, so
the corpus matches the tokenizer exactly. Set literals like {4, 8} are untouched.

Pipeline: Opus writes data/teacher_mode1_opus.jsonl (plain [[..]]) ->
          this script converts it in place (backs up the plain version) ->
          merge_teacher_mode1.py merges the canonical corpus.

Run in WSL ldf-venv (or any python with the repo importable):
  ~/ldf-venv/bin/python convert_opus_notation.py
"""
import argparse
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from metatoken_dict import TOK, META

TAG_RE = re.compile(r"\[\[([a-z]+)\]\]")
CANON_RE = re.compile(r"<\|s_([a-z]+)\|>")
META_SET = set(META)


def convert(text):
    unknown = []

    def repl(m):
        name = m.group(1)
        if name in TOK:
            return TOK[name]
        unknown.append(name)
        return m.group(0)

    return TAG_RE.sub(repl, text), unknown


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", default=os.path.join(ROOT, "data", "teacher_mode1_opus.jsonl"))
    p.add_argument("--backup", default=os.path.join(ROOT, "data", "teacher_mode1_opus_plain.jsonl"))
    args = p.parse_args()

    if not os.path.exists(args.path):
        print(f"no input file: {args.path} (Opus batch not produced yet?)")
        return

    shutil.copyfile(args.path, args.backup)
    print(f"backed up plain version -> {args.backup}", flush=True)

    kept, dropped, n_conv, n_unknown_lines = [], 0, 0, 0
    bad_canon = 0
    for line in open(args.path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            dropped += 1
            continue
        a = obj["messages"][2]["content"]
        conv, unknown = convert(a)
        n_conv += len(TAG_RE.findall(a)) - len(unknown)
        if unknown:
            n_unknown_lines += 1
            dropped += 1
            continue
        # post-conversion validation: every canonical tag must be in the dictionary
        if any(t not in META_SET for t in CANON_RE.findall(conv)):
            bad_canon += 1
            dropped += 1
            continue
        obj["messages"][2]["content"] = conv
        kept.append(obj)

    with open(args.path, "w", encoding="utf-8") as f:
        for o in kept:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    print(f"converted {len(kept)} traces -> {args.path}", flush=True)
    print(f"  tags mapped: {n_conv}", flush=True)
    print(f"  dropped: {dropped} (unknown-tag lines {n_unknown_lines}, bad-canonical {bad_canon})", flush=True)
    if dropped:
        print("  NOTE: dropped lines had unrecognized [[tags]]; check the plain backup.", flush=True)


if __name__ == "__main__":
    main()