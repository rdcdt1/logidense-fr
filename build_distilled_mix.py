"""Build a high-logic-replay mix: ~80% verified symbolic logic + distilled math.

Replays the diverse_5fam training traces (the proven generalizing skill) alongside
the format-aligned distilled math, so continuing training adds math knowledge
without the prose-format conflict that caused catastrophic forgetting.
Output: data/distilled_mix.jsonl + manifest.
"""
import json
import os
import random

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")


def load(name):
    return [json.loads(l) for l in
            open(os.path.join(DATA, name), encoding="utf-8") if l.strip()]


def main():
    logic = load("diverse_5fam.jsonl")
    math = load("distilled_math.jsonl")
    rng = random.Random(42)
    logic_n = min(len(logic), 4 * len(math))  # ~80% logic / 20% math
    sample = rng.sample(logic, logic_n)
    mix = sample + math
    rng.shuffle(mix)
    path = os.path.join(DATA, "distilled_mix.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for o in mix:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    manifest = {"logic_replay": len(sample), "distilled_math": len(math),
                "total": len(mix),
                "logic_pct": round(100 * len(sample) / len(mix), 1)}
    with open(path + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("saved", path, len(mix))
    print("manifest", json.dumps(manifest))


if __name__ == "__main__":
    main()
