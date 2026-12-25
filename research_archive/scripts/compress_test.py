"""Measure prose->compact compression (chars AND tokens) and test a second
lossless symbol-substitution pass on the compact traces.

Second pass: map frequent multi-token words to single existing Unicode symbols
(reversible codebook), measure token savings, verify lossless round-trip.
CPU-only (tokenizer); no GPU.
"""
import collections
import json
import os
import re

from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
_nt = {}


def ntok(s):
    if s not in _nt:
        _nt[s] = len(tok(s, add_special_tokens=False)["input_ids"])
    return _nt[s]


def prose(it):
    a = it["messages"][2]["content"]
    m = re.search(r"\\boxed\{(.+)\}\s*$", a, re.S)
    return a[:m.start()].strip() if m else a.strip()


auth = {}
for l in open(os.path.join(DATA, "authentic_math.jsonl"), encoding="utf-8"):
    if l.strip():
        o = json.loads(l)
        auth[o["id"]] = o
dist = [json.loads(l) for l in
        open(os.path.join(DATA, "distilled_math.jsonl"), encoding="utf-8") if l.strip()]

pairs = []
for d in dist:
    base = d["id"].replace("-dist", "")
    if base in auth:
        pairs.append((prose(auth[base]), d["messages"][2]["content"]))
n = len(pairs)
pt = [ntok(p) for p, _ in pairs]
ct = [ntok(c) for _, c in pairs]
print("pairs:", n)
print("avg prose tokens:", round(sum(pt) / n, 1))
print("avg compact tokens:", round(sum(ct) / n, 1))
print("TOKEN compression ratio:", round(sum(pt) / sum(ct), 2), ": 1")
print("TOKEN reduction %:", round(100 * (1 - sum(ct) / sum(pt)), 1))

# second pass: reversible word -> single-symbol codebook
pool = "∴∵⊢⊨≡≈∝∞∑∏∫∂∇∈∉⊂⊃∪∩∧∨¬∀∃⇒⇔←↑↓°′″ℓ∅⊕⊗"
used = set("".join(c for _, c in pairs))
avail = [s for s in pool if ntok(s) == 1 and s not in used]
save = collections.Counter()
for _, c in pairs:
    for w in set(re.findall(r"[A-Za-z]+", c)):
        k = ntok(w)
        if k > 1:
            save[w] += (k - 1) * c.count(w)
codebook = {}
for w, _ in save.most_common():
    sym = next((s for s in avail if s not in codebook.values()), None)
    if sym is None:
        break
    codebook[w] = sym
rev = {v: k for k, v in codebook.items()}
enc_pat = re.compile(r"[A-Za-z]+")
dec_pat = re.compile("|".join(re.escape(s) for s in rev)) if rev else None


def encode(c):
    return enc_pat.sub(lambda m: codebook.get(m.group(0), m.group(0)), c)


def decode(c):
    return dec_pat.sub(lambda m: rev[m.group(0)], c) if dec_pat else c


et, lossless = [], True
for _, c in pairs:
    e = encode(c)
    et.append(ntok(e))
    if decode(e) != c:
        lossless = False
print("--- second pass ---")
print("codebook size:", len(codebook))
print("avg compact tokens after 2nd pass:", round(sum(et) / n, 1))
print("2nd-pass TOKEN reduction %:", round(100 * (1 - sum(et) / sum(ct)), 1))
print("lossless round-trip:", lossless)
print("top savings words:", save.most_common(10))
print("sample codebook:", dict(list(codebook.items())[:8]))
