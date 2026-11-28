# LogiDense-FR — Gate 0 evaluation harness

Measures reasoning baselines for the LogiDense-FR project (training Qwen3-4B to
reason in a dense symbolic internal CoT). Gate 0 establishes the **measurement
instrument** before any training: a language-pluggable harness plus baselines
for the target model under `direct` vs natural `cot` prompting.

## Categories
- **math** — GSM8K (numeric final answer, `####` marker).
- **logic** — generated ProntoQA-style multi-hop deduction over nonsense terms
  (controlled depth 1–4; isolates deduction from world knowledge).
- **general** — MMLU slice (multiple-choice regression / forgetting check).

Gate 0 runs in **English**; French variants slot in via the loaders later.

## Layout
```
eval/
  extract.py    answer extraction (numbers, choice letters)
  score.py      per-category correctness
  prompts.py    direct / cot / symbolic templates
  datasets.py   GSM8K, MMLU, generated logic loaders
  backends.py   HF local (optional 4-bit) + OpenAI-compatible API
  run_eval.py   CLI runner -> results JSONL
  report.py     JSONL -> summary JSON + markdown
tests/          offline unit tests (no GPU / network needed)
```

## Setup
```
python -m pip install -r requirements.txt
```

## Run tests (offline)
```
python -m pytest tests -q
```

## Run baselines (local 4-bit, fits 8 GB VRAM)
```
python -m eval.run_eval --backend hf --model Qwen/Qwen3-4B-Instruct-2507 ^
  --quant 4bit --categories math,logic,general --limit 60 ^
  --modes direct,cot --out results/baseline.jsonl
python -m eval.report results/baseline.jsonl --md results/baseline.md
```

## Run against a remote OpenAI-compatible endpoint (e.g. rented GPU)
```
python -m eval.run_eval --backend api --model <served-model> ^
  --base-url <endpoint>/v1 --api-key <key> --out results/baseline.jsonl
```

## Interpreting Gate 0
The `direct` vs `cot` gap per category is the baseline. Gate 1 will add a
`symbolic` mode and a Z3 step-verifier; the go/no-go is whether symbolic CoT
beats natural CoT on logic/math **without** regressing the general category.