# TASK — Gemini v2 MEGA batch (model B): same spec, separate output file

Read `TASK_gemini_v2_mega.md` and follow it **EXACTLY** (the ~40 diverse task types,
question-structure variety, verification methods, contamination guard, chunked
resumable generation, coverage rules). The ONLY differences are the seed and the
output filenames below, so this run is preserved alongside the other model's mega
batch instead of overwriting it.

## Overrides (use these, not the ones in the mega spec)
- **Seed:** `7780` (the other model uses 7779).
- **Corpus:** `data/teacher_mode1_v2_mega_b.jsonl`
- **Report:** `data/teacher_mode1_v2_mega_b_report.md`
- **Script:** `build_teacher_mode1_v2_mega_b.py`
- **Do NOT write** `teacher_mode1_v2_mega.jsonl` (that is the other model's file).
  If it exists, **dedup against it** (and against `teacher_mode1_v2.jsonl`,
  `_v2_b2`, and the v1 batches) so this batch adds genuinely new instances.

Everything else — target ~12000–15000 verified traces across ≥30 task types, the
142-token v2 dictionary, real `<|s_name|>` tokens, compact faithful CoT, per-type
verification, benchmark contamination guard, exact schema + system message,
`meta.verified=true`, per-operator ≥300 coverage, and the final report — is
identical to `TASK_gemini_v2_mega.md`.

Generate data + report + script only. Do not train or evaluate models. Print a
concise summary + the three deliverable paths when done.