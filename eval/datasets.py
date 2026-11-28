"""Eval dataset loaders.

Gate 0 runs in English; the loaders are language-pluggable so French variants
can be added later without touching the runner. Categories:
  * math    -> GSM8K (numeric final answer)
  * logic   -> generated ProntoQA-style multi-hop deduction (controlled depth)
  * general -> MMLU slice (multiple-choice regression)

Difficulty modes:
  * standard -> first-N rows / shallow logic (reproduces the Gate 0 baselines)
  * hard     -> random GSM8K sample, deep logic + distractors, subject-balanced
                MMLU (a valid go/no-go benchmark for Gate 1 symbolic CoT)
  * veryhard -> very deep binary logic + disconnected AND branching distractors
  * extreme  -> multiple-choice endpoint logic (deep chain + branching decoys);
                ~1/n_options guessing floor gives a genuinely low baseline with
                headroom for systematic (symbolic) reasoning

Math/general rows are fetched from the HuggingFace datasets-server JSON API
(genuine endpoint) and cached under data/, so no pyarrow/datasets dependency is
required and the harness works offline after the first fetch. Fetches retry
transient server errors with backoff and degrade gracefully to partial data.
"""
from __future__ import annotations

import json
import os
import random
import time

import requests

CATEGORIES = (
    "math",
    "logic",
    "general",
    "niah",
    "code_comprehension",
    "code_creation",
    "code_debug",
    "code_hard",
    "code_live",
    "arith",
    "comparative",
    "negation",
    "disjunctive",
    "mmlu_pro",
    "logiqa",
    "mbpp",
    "bbh",
    "math_bench",
    "arc",
)
DIFFICULTIES = ("standard", "hard", "veryhard", "extreme", "ultra", "ultra2")

_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
)
_ROWS_URL = "https://datasets-server.huggingface.co/rows"
_TRANSIENT = (429, 500, 502, 503, 504)


def _sample(items, limit, seed):
    if limit is None or limit >= len(items):
        return items
    return random.Random(seed).sample(items, limit)


def _stratified_sample(rows, k, seed, key):
    """Round-robin sample across groups so the result spans many groups."""
    rng = random.Random(seed)
    groups: dict = {}
    for r in rows:
        groups.setdefault(r.get(key, "?"), []).append(r)
    for g in groups.values():
        rng.shuffle(g)
    subjects = sorted(groups)
    rng.shuffle(subjects)
    idx = {s: 0 for s in subjects}
    out = []
    while len(out) < k:
        progressed = False
        for s in subjects:
            if idx[s] < len(groups[s]):
                out.append(groups[s][idx[s]])
                idx[s] += 1
                progressed = True
                if len(out) >= k:
                    break
        if not progressed:
            break
    return out


def _get_rows_with_retry(params, attempts=6):
    """GET one /rows page, retrying transient network/5xx/429 with backoff."""
    delay = 1.0
    last_err = None
    for attempt in range(attempts):
        try:
            r = requests.get(_ROWS_URL, params=params, timeout=60)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            last_err = e
            time.sleep(delay)
            delay *= 2
            continue
        if r.status_code in _TRANSIENT:
            last_err = requests.exceptions.HTTPError(
                f"transient {r.status_code}", response=r
            )
            time.sleep(delay)
            delay *= 2
            continue
        r.raise_for_status()  # non-transient errors (e.g. 404) raise immediately
        return [item["row"] for item in r.json().get("rows", [])]
    raise last_err


def _fetch_rows(dataset, config, split, need):
    """Fetch up to `need` rows via the datasets-server /rows API, with caching.

    Retries transient errors; if a later page persistently fails, returns the
    rows already fetched (graceful degradation) rather than failing the run.
    """
    os.makedirs(_DATA_DIR, exist_ok=True)
    cache = os.path.join(
        _DATA_DIR, f"{dataset.replace('/', '__')}__{config}__{split}.json"
    )
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            rows = json.load(f)
        if len(rows) >= need:
            return rows[:need]
    rows = []
    offset = 0
    while len(rows) < need:
        length = min(100, need - len(rows))
        params = {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        }
        try:
            batch = _get_rows_with_retry(params)
        except requests.exceptions.RequestException as e:
            if rows:
                print(
                    f"warning: fetch stopped at offset {offset} ({e}); "
                    f"using {len(rows)} rows",
                    flush=True,
                )
                break
            raise
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < length:
            break
        time.sleep(2.0)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)
    return rows[:need]


def load_gsm8k(limit=None, seed=0, split="test", difficulty="standard"):
    if difficulty in ("hard", "veryhard", "extreme"):
        pool = _fetch_rows("openai/gsm8k", "main", split, 2000)
        rows = _sample(pool, limit or 60, seed)
    else:
        rows = _fetch_rows("openai/gsm8k", "main", split, limit or 100)
    items = []
    for i, row in enumerate(rows):
        try:
            gold_str = row["answer"].split("####")[-1].strip().replace(",", "")
            gold = float(gold_str)
        except (KeyError, ValueError):
            continue
        items.append(
            {
                "id": f"gsm8k-{split}-{i}",
                "category": "math",
                "question": row["question"],
                "gold": gold,
                "meta": {"source": "openai/gsm8k", "split": split},
            }
        )
    return items


def load_mmlu(limit=None, seed=0, split="test", difficulty="standard"):
    need = limit or 100
    if difficulty in ("hard", "veryhard", "extreme"):
        pool = _fetch_rows("cais/mmlu", "all", split, max(need * 20, 1200))
        rows = _stratified_sample(pool, need, seed, key="subject")
    else:
        rows = _fetch_rows("cais/mmlu", "all", split, need)
    items = []
    for i, row in enumerate(rows):
        choices = list(row.get("choices", []))
        ans_idx = int(row.get("answer", -1))
        if len(choices) != 4 or not (0 <= ans_idx < 4):
            continue
        items.append(
            {
                "id": f"mmlu-{split}-{i}",
                "category": "general",
                "question": row["question"],
                "choices": choices,
                "valid": "ABCD",
                "gold": "ABCD"[ans_idx],
                "meta": {"source": "cais/mmlu", "subject": row.get("subject", "")},
            }
        )
    return items


_SYLL = ["ka", "zo", "mi", "tu", "bel", "nor", "sha", "vi", "dro", "len", "qu", "fa"]


def _term(rng, n):
    """Unique nonsense term; the counter n guarantees termination."""
    return rng.choice(_SYLL) + rng.choice(_SYLL) + "us" + str(n)


def _reachable(pairs, start):
    adj: dict = {}
    for (u, v) in pairs:
        adj.setdefault(u, []).append(v)
    seen = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v in adj.get(u, []):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


def make_logic(limit=60, seed=0, max_depth=4, distractors=0, branching=0):
    """Generated ProntoQA-style binary deduction over nonsense terms.

    Positive items chain t0 -> ... -> td; negative items ask about an unrelated
    term (not entailed). ``distractors`` adds disconnected premises; ``branching``
    adds decoy edges on chain terms. Both preserve entailment (Z3 agrees).
    """
    rng = random.Random(seed)
    items = []
    counter = 0
    i = 0
    while len(items) < limit:
        if distractors > 0 or branching > 0:
            depth = rng.randint(max(1, max_depth // 2), max_depth)
        else:
            depth = rng.randint(1, max_depth)
        terms = []
        for _ in range(depth + 1):
            counter += 1
            terms.append(_term(rng, counter))
        facts = [f"Every {terms[j]} is a {terms[j + 1]}." for j in range(depth)]
        for _ in range(distractors):
            counter += 1
            a = _term(rng, counter)
            counter += 1
            b = _term(rng, counter)
            facts.append(f"Every {a} is a {b}.")
        for _ in range(branching):
            t = rng.choice(terms)
            counter += 1
            decoy = _term(rng, counter)
            if rng.random() < 0.5:
                facts.append(f"Every {t} is a {decoy}.")
            else:
                facts.append(f"Every {decoy} is a {t}.")
        rng.shuffle(facts)
        positive = rng.random() < 0.5
        if positive:
            target = terms[-1]
            gold = "A"
        else:
            counter += 1
            target = _term(rng, counter)
            gold = "B"
        question = f"Facts: {' '.join(facts)}\nQuestion: Is every {terms[0]} a {target}?"
        items.append(
            {
                "id": f"logic-{seed}-{i}",
                "category": "logic",
                "question": question,
                "choices": ["Yes", "No"],
                "valid": "AB",
                "gold": gold,
                "meta": {
                    "source": "generated-prontoqa",
                    "depth": depth,
                    "positive": positive,
                    "distractors": distractors,
                    "branching": branching,
                },
            }
        )
        i += 1
    return items


def make_logic_mc(limit=60, seed=0, max_depth=16, distractors=6, branching=8, n_options=6):
    """Multiple-choice endpoint deduction (low guessing floor).

    Same deep chain + distractors as make_logic, but the question asks which term
    the chain from t0 leads to, with n_options choices: the correct endpoint plus
    decoys that are mentioned in the facts but NOT reachable from t0. Binary
    yes/no floors at ~50% chance; this floors at ~1/n_options, giving a genuinely
    low baseline with headroom for systematic (symbolic) reasoning. Z3 verifies
    that exactly one option (the endpoint) is entailed.
    """
    rng = random.Random(seed)
    items = []
    counter = 0
    i = 0
    valid = "ABCDEF"[:n_options]
    while len(items) < limit:
        depth = rng.randint(max(1, max_depth // 2), max_depth)
        terms = []
        for _ in range(depth + 1):
            counter += 1
            terms.append(_term(rng, counter))
        pairs = [(terms[j], terms[j + 1]) for j in range(depth)]
        mentioned = set(terms)
        for _ in range(distractors):
            counter += 1
            a = _term(rng, counter)
            counter += 1
            b = _term(rng, counter)
            pairs.append((a, b))
            mentioned.update((a, b))
        for _ in range(branching):
            t = rng.choice(terms)
            counter += 1
            decoy = _term(rng, counter)
            if rng.random() < 0.5:
                pairs.append((t, decoy))
            else:
                pairs.append((decoy, t))
            mentioned.add(decoy)
        reachable = _reachable(pairs, terms[0])
        correct = terms[-1]
        decoy_pool = sorted(mentioned - reachable)
        if len(decoy_pool) < n_options - 1:
            continue
        decoys = rng.sample(decoy_pool, n_options - 1)
        options = [correct] + decoys
        rng.shuffle(options)
        gold = valid[options.index(correct)]
        rng.shuffle(pairs)
        facts = " ".join(f"Every {u} is a {v}." for (u, v) in pairs)
        question = (
            f"Facts: {facts}\n"
            f"Question: Every {terms[0]} is ultimately a subtype of which term?"
        )
        items.append(
            {
                "id": f"logicmc-{seed}-{i}",
                "category": "logic",
                "question": question,
                "choices": options,
                "valid": valid,
                "gold": gold,
                "meta": {
                    "source": "generated-prontoqa-mc",
                    "depth": depth,
                    "distractors": distractors,
                    "branching": branching,
                    "n_options": n_options,
                },
            }
        )
        i += 1
    return items


def load_mmlu_pro(limit=None, seed=0, split="test"):
    # Download the parquet directly (the datasets-server /rows API is rate-limited
    # for unauthenticated use). fastparquet reads it without needing NumPy>=2.
    from huggingface_hub import hf_hub_download
    import pandas as pd

    path = hf_hub_download(
        "TIGER-Lab/MMLU-Pro", f"data/{split}-00000-of-00001.parquet",
        repo_type="dataset",
    )
    df = pd.read_parquet(path, engine="fastparquet")
    rows = df.to_dict("records")
    picked = _stratified_sample(rows, limit or 120, seed, key="category")
    items = []
    for i, r in enumerate(picked):
        opts = list(r.get("options", []))
        gold = r.get("answer", "")
        items.append({
            "id": f"mmlupro-{i}", "category": "mmlu_pro",
            "question": r["question"], "choices": opts,
            "valid": "ABCDEFGHIJ"[:len(opts)], "gold": gold,
            "meta": {"source": "MMLU-Pro", "domain": r.get("category", "?")},
        })
    return items


def load_logiqa(limit=None, seed=0, split="train"):
    rows = _fetch_rows("lucasmccabe/logiqa", "default", split, 500)
    picked = _sample(rows, limit or 60, seed)
    items = []
    for i, r in enumerate(picked):
        opts = list(r.get("options", []))
        idx = int(r.get("correct_option", 0))
        items.append({
            "id": f"logiqa-{i}", "category": "logiqa",
            "question": r["context"] + "\n" + r["query"], "choices": opts,
            "valid": "ABCD"[:len(opts)], "gold": "ABCD"[idx],
            "meta": {"source": "LogiQA"},
        })
    return items


def load_mbpp(limit=None, seed=0, split="train"):
    rows = _fetch_rows("google-research-datasets/mbpp", "full", split, 500)
    picked = _sample(rows, limit or 40, seed)
    items = []
    for i, r in enumerate(picked):
        items.append({
            "id": f"mbpp-{r.get('task_id', i)}", "category": "mbpp",
            "question": r["text"], "gold": None,
            "meta": {"source": "MBPP", "test_list": r.get("test_list", []),
                     "test_setup_code": r.get("test_setup_code", ""),
                     "reference_code": r.get("code", "")},
        })
    return items


def load_bbh(limit=None, seed=0, split="test"):
    rows = _fetch_rows("lukaemon/bbh", "logical_deduction_five_objects", split, 250)
    picked = _sample(rows, limit or 60, seed)
    items = []
    for i, r in enumerate(picked):
        items.append({
            "id": f"bbh-{i}", "category": "bbh",
            "question": r["input"], "gold": r["target"],
            "meta": {"source": "BBH-logical_deduction"},
        })
    return items


def _extract_boxed(text):
    """Extract the last \\boxed{...} content (handles nested braces)."""
    idx = text.rfind("\\boxed")
    if idx == -1:
        return None
    i = text.find("{", idx)
    if i == -1:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j].strip()
    return None


def load_math(limit=None, seed=0, min_level=4):
    from huggingface_hub import hf_hub_download
    import pandas as pd

    path = hf_hub_download(
        "qwedsacf/competition_math",
        "data/train-00000-of-00001-7320a6f3aba8ebd2.parquet",
        repo_type="dataset",
    )
    df = pd.read_parquet(path, engine="fastparquet")
    rows = df.to_dict("records")
    levels = tuple(str(l) for l in range(min_level, 6))
    hard = [r for r in rows if str(r.get("level", "")).endswith(levels)]
    pool = hard if hard else rows
    picked = _sample(pool, limit or 100, seed)
    items = []
    for i, r in enumerate(picked):
        gold = _extract_boxed(r.get("solution", ""))
        if gold is None:
            continue
        items.append({
            "id": f"math-{i}", "category": "math_bench",
            "question": r["problem"], "gold": gold,
            "meta": {"source": "MATH", "level": r.get("level"), "type": r.get("type")},
        })
    return items


def load_arc(limit=None, seed=0):
    from huggingface_hub import hf_hub_download
    import pandas as pd

    path = hf_hub_download(
        "allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    df = pd.read_parquet(path, engine="fastparquet")
    rows = df.to_dict("records")
    picked = _sample(rows, limit or 100, seed)
    items = []
    for i, r in enumerate(picked):
        labels = list(r.get("choices.label", []))
        texts = list(r.get("choices.text", []))
        items.append({
            "id": f"arc-{i}", "category": "arc",
            "question": r["question"], "choices": texts,
            "valid": "".join(labels), "gold": r.get("answerKey", ""),
            "meta": {"source": "ARC-Challenge"},
        })
    return items


def load_category(cat, limit=None, seed=0, difficulty="standard"):
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"unknown difficulty {difficulty!r}; expected {DIFFICULTIES}")
    if cat == "math":
        return load_gsm8k(limit, seed, difficulty=difficulty)
    if cat == "general":
        return load_mmlu(limit, seed, difficulty=difficulty)
    if cat == "logic":
        if difficulty == "ultra2":
            return make_logic_mc(limit or 60, seed, max_depth=32, distractors=14, branching=16)
        if difficulty == "ultra":
            return make_logic_mc(limit or 60, seed, max_depth=24, distractors=10, branching=12)
        if difficulty == "extreme":
            return make_logic_mc(limit or 60, seed, max_depth=16, distractors=6, branching=8)
        if difficulty == "veryhard":
            return make_logic(limit or 60, seed, max_depth=16, distractors=6, branching=8)
        if difficulty == "hard":
            return make_logic(limit or 60, seed, max_depth=8, distractors=3)
        return make_logic(limit or 60, seed)
    if cat in ("niah", "code_comprehension", "code_creation", "code_debug"):
        from . import code_tasks

        if cat == "niah":
            return code_tasks.make_niah(limit or 20, seed)
        if cat == "code_comprehension":
            return code_tasks.make_code_comprehension(limit or 30, seed)
        if cat == "code_creation":
            return code_tasks.load_code_creation(limit or 30, seed)
        return code_tasks.make_code_debug(limit or 30, seed)
    if cat == "arith":
        from .diverse_tasks import make_arithmetic

        return make_arithmetic(limit or 40, seed)
    if cat in ("comparative", "negation", "disjunctive"):
        from . import diverse_tasks

        if cat == "comparative":
            return diverse_tasks.make_comparative(limit or 40, seed)
        if cat == "negation":
            return diverse_tasks.make_negation(limit or 40, seed)
        return diverse_tasks.make_disjunctive(limit or 40, seed)
    if cat in ("mmlu_pro", "logiqa", "mbpp", "bbh"):
        if cat == "mmlu_pro":
            return load_mmlu_pro(limit, seed)
        if cat == "logiqa":
            return load_logiqa(limit, seed)
        if cat == "mbpp":
            return load_mbpp(limit, seed)
        return load_bbh(limit, seed)
    if cat == "math_bench":
        min_level = 5 if difficulty in ("hard", "veryhard", "extreme") else 4
        return load_math(limit, seed, min_level=min_level)
    if cat == "arc":
        return load_arc(limit, seed)
    if cat == "code_hard":
        from . import code_tasks

        return code_tasks.load_code_hard(limit or 50, seed)
    if cat == "code_live":
        from . import code_tasks

        return code_tasks.load_code_live(limit or 50, seed)
    raise ValueError(f"unknown category {cat!r}; expected one of {CATEGORIES}")