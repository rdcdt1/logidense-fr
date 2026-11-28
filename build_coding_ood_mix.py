"""Scale mix: full diverse_5fam logic replay + new coding/OOD families.

Replays all 2000 proven diverse_5fam traces alongside the 800 new verified
code_exec + conjunctive traces, so the scaling adds coding/harder-OOD skill
while preserving the generalizing logic core (high replay = anti-forgetting).
Output: data/coding_ood_mix.jsonl + manifest.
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
    replay = load("diverse_5fam.jsonl")
    new = load("coding_ood.jsonl")
    mix = replay + new
    random.Random(42).shuffle(mix)
    path = os.path.join(DATA, "coding_ood_mix.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for o in mix:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    manifest = {"logic_replay": len(replay), "new_families": len(new),
                "total": len(mix),
                "replay_pct": round(100 * len(replay) / len(mix), 1)}
    with open(path + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("saved", path, len(mix))
    print("manifest", json.dumps(manifest))


if __name__ == "__main__":
    main()
