# Kaggle free-GPU run — Qwen3-4B + frontier corpus (parallel with local SmolLM3)

Trains the proven robust base (Qwen3-4B-Instruct-2507) on the 10,500-trace frontier
corpus with the meta-token recipe, on Kaggle's free T4 (16GB). Runs independently of
the local SmolLM3 experiment. Script: `train_metatoken_kaggle.py` (self-contained,
fp16 for T4, fixed hooks, MLP-only LoRA).

## Steps

1. **Account:** sign in at https://www.kaggle.com (free; phone-verify to enable GPU/internet).

2. **Create notebook:** Code → New Notebook.

3. **Settings (right panel):**
   - Accelerator: **GPU T4 x2** (or P100).
   - Internet: **On** (needed to download Qwen3-4B from HuggingFace).
   - Language: Python.

4. **Upload the corpus as an input dataset:**
   - Add Input → Upload → create a dataset named **`teacher-mode1`**.
   - Upload `C:\Users\Iphone\logidense-fr\data\teacher_mode1_merged.jsonl` (~10 MB).
   - It mounts at `/kaggle/input/teacher-mode1/teacher_mode1_merged.jsonl`.

5. **Upload the script:** File → Upload Notebook / or drag `train_metatoken_kaggle.py`
   into the file pane (lands in `/kaggle/working/`). Alternatively paste its whole
   contents into a code cell.

6. **Install deps** (cell):
   ```python
   !pip install -q -U transformers peft accelerate
   ```

7. **Check the corpus path** in the script: `CORPUS` must equal
   `/kaggle/input/teacher-mode1/teacher_mode1_merged.jsonl` (edit if your dataset slug differs).

8. **Run on a single T4** (avoids slow 2-GPU model parallel; the 4B model fits in 16GB):
   ```python
   !CUDA_VISIBLE_DEVICES=0 python /kaggle/working/train_metatoken_kaggle.py
   ```
   - Downloads Qwen3-4B (~8 GB, a few min), then trains 3939 steps.
   - Expect ~4–6 s/step on T4 fp16 → ~5–6 h (within Kaggle's ~30 h/week GPU quota).
   - Watch the loss logs every 25 steps; it should fall steadily.

9. **Download the adapter:** output is `/kaggle/working/qwen3_frontier_adapter/`
   (adapter_model.safetensors + new_embed_rows.pt + tokenizer + meta.json).
   Zip it from the file pane → download.

10. **Bring back to PC:** extract to `C:\Users\Iphone\logidense-fr\adapters\qwen3_frontier_kaggle\`.
    Then eval with the existing pipeline (eval_metatoken.load_model reads meta.json +
    new_embed_rows.pt). NOTE: that eval loads the base in bf16 by default — for a Qwen3
    adapter trained in fp16, eval still works (weights cast on load).

## Notes
- This is the **safe parallel bet**: Qwen3-4B is robust to symbolic SFT (+17.6pp proven),
  so it yields a useful result regardless of whether local SmolLM3 proves fragile.
- If you'd rather train **SmolLM3 v2** on Kaggle instead, change MODEL to
  `HuggingFaceTB/SmolLM3-3B`, CORPUS to the v2 merged file, and META to the 142-token
  v2 dictionary (from `metatoken_dict_v2.py`). Ask me and I'll generate that variant.
- Kaggle sessions idle-timeout (~20 min no activity) and have a max runtime; a ~6 h run
  is fine but keep the tab open / use "Save & Run All" (commit) for a background run.