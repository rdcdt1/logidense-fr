"""Real-data verified traces: extract arithmetic reasoning from GSM8K TRAIN
solutions, verifying every calculation by re-evaluation. Kept separate from the
held-out test benchmarks (MATH/MMLU-Pro/BBH/ARC/HumanEval) so this measures
generalization, not train-to-benchmark.
"""
from __future__ import annotations

import random
import re

_CALC = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
_FINAL = re.compile(r"####\s*(.+)")


def _safe_eval(expr):
    expr = expr.strip().replace(",", "").replace("$", "")
    code = compile(expr, "<calc>", "eval")
    return eval(code, {"__builtins__": {}}, {})  # noqa: S307 - arithmetic only


def extract_gsm8k_trace(answer):
    """Return (trace, final_answer) if every calculation verifies, else None."""
    calcs = _CALC.findall(answer)
    if not calcs:
        return None
    steps = []
    for i, (expr, result) in enumerate(calcs):
        expr, result = expr.strip(), result.strip().replace(",", "")
        try:
            val = _safe_eval(expr)
            target = float(result)
        except Exception:
            return None
        if abs(val - target) > 1e-6:
            return None
        steps.append((f"step{i + 1}", expr, result))
    m = _FINAL.search(answer)
    if not m:
        return None
    final = m.group(1).strip().replace(",", "").replace("$", "")
    try:
        final_val = float(final)
    except ValueError:
        return None
    # final answer must equal the last computed value
    if abs(float(steps[-1][2]) - final_val) > 1e-6:
        return None
    trace = "\n".join(f"{name} = {expr} = {res}" for name, expr, res in steps)
    trace += f"\nAnswer: {final}"
    return trace, final


def make_real_gsm8k_traces(n=500, seed=0):
    from huggingface_hub import hf_hub_download
    import pandas as pd

    path = hf_hub_download(
        "openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset"
    )
    df = pd.read_parquet(path, engine="fastparquet")
    rows = df.to_dict("records")
    rng = random.Random(seed)
    rng.shuffle(rows)
    items = []
    for r in rows:
        if len(items) >= n:
            break
        got = extract_gsm8k_trace(r["answer"])
        if got is None:
            continue
        trace, final = got
        items.append({
            "id": f"gsm8ktrain-{len(items)}", "category": "arith",
            "question": r["question"], "gold": final, "trace": trace,
            "meta": {"source": "gsm8k-train-real", "steps": len(_CALC.findall(r['answer']))},
        })
    return items


def make_real_mix_dataset(n_real=500, n_synth_per_family=200, seed=0):
    """Real GSM8K verified traces + the synthetic diverse families."""
    from .diverse_tasks import make_diverse_dataset, verify_arithmetic_trace, ARITH_PROMPT

    examples = make_diverse_dataset(n_synth_per_family, seed)
    for it in make_real_gsm8k_traces(n_real, seed):
        if verify_arithmetic_trace(it["trace"], it["gold"]):
            user = ARITH_PROMPT.format(q=it["question"])
            examples.append({"id": it["id"], "messages": [
                {"role": "system", "content": "You are a careful, precise reasoning assistant."},
                {"role": "user", "content": user},
                {"role": "assistant", "content": it["trace"]},
            ]})
    return examples