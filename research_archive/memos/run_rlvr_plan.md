# Run Plan: Wiring `reward_symbolic.py` + `data/rlvr_tasks.jsonl` into RLVR Training

This runbook connects our verified task suite ([build_rlvr_tasks.py](file:///C:/Users/Iphone/logidense-fr/build_rlvr_tasks.py) → `data/rlvr_tasks.jsonl`), deterministic verifier ([reward_symbolic.py](file:///C:/Users/Iphone/logidense-fr/reward_symbolic.py)), and meta-token hook isolation ([train_metatoken.py](file:///C:/Users/Iphone/logidense-fr/train_metatoken.py)) into an end-to-end trainer for **8GB local (RTX 4070)**, **16GB Kaggle T4**, and **24GB Modal A10G**.

---

## 1. Reusable Meta-Token Hook Module (Fixes 4 Repo Gotchas)

Extract this helper (e.g., `metatoken_hooks.py`) and import it in **both** the trainer and evaluator. It fixes every subtle bug observed across `train_metatoken.py`, `modal_qwen35.py`, and `eval_metatoken.py`:
1. Sizes `new_rows` by `n_new = new_vocab - old_vocab` (**95**, because `<|s_fact|>` appears twice in `metatoken_dict.META`).
2. Uses sync-free `torch.where` in `emb_hook` and autograd-safe `torch.cat` in `head_hook` (no in-place tied-weight error).
3. Syncs `new_rows` into **both** `input_embeddings` and `output_embeddings` on load/eval.
4. Decodes rollouts with `skip_special_tokens=False` so `<|s_*|>` tokens are never stripped before grading.

```python
# metatoken_hooks.py — drop-in hook + save/load utility for SFT, ReST-EM+, and GRPO
import json, os, torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from metatoken_dict import META

MLP_TARGETS = ["gate_proj", "up_proj", "down_proj"]

def load_metatoken_model(
    base_model: str,
    adapter_dir: str | None = None,
    lora_r: int = 8,
    dtype=torch.bfloat16,
    load_in_4bit: bool = False,
    for_training: bool = True,
):
    tok = AutoTokenizer.from_pretrained(adapter_dir or base_model)
    if adapter_dir is None:
        old_vocab = len(tok)
        unique_meta = list(dict.fromkeys(META))  # 95 unique tokens
        tok.add_tokens(unique_meta, special_tokens=True)
        new_vocab = len(tok)
    else:
        meta = json.load(open(os.path.join(adapter_dir, "meta.json")))
        old_vocab, new_vocab = meta["old_vocab"], meta["new_vocab"]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kw = dict(device_map="auto", attn_implementation="sdpa")
    if load_in_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
        )
        kw["torch_dtype"] = dtype
    else:
        kw["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(base_model, **kw)
    model.resize_token_embeddings(new_vocab)

    emb_w = model.get_input_embeddings().weight
    out_w = model.get_output_embeddings().weight
    with torch.no_grad():
        if adapter_dir is not None:
            init_new = torch.load(os.path.join(adapter_dir, "new_embed_rows.pt"), map_location="cpu").to(
                device=emb_w.device, dtype=emb_w.dtype
            )
        else:
            mean = emb_w[:old_vocab].mean(0)
            init_new = mean + 0.02 * torch.randn((new_vocab - old_vocab, emb_w.shape[1]),
                                                 device=emb_w.device, dtype=emb_w.dtype)
        emb_w[old_vocab:] = init_new
        if out_w.data_ptr() != emb_w.data_ptr():
            out_w[old_vocab:] = init_new

    if not for_training:
        if adapter_dir and os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
            model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
        return model, tok, {"old_vocab": old_vocab, "new_vocab": new_vocab}

    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False
    new_rows = torch.nn.Parameter(init_new.detach().clone().to(dtype=torch.float32 if dtype == torch.float16 else dtype))

    if adapter_dir and os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0,
            bias="none", task_type="CAUSAL_LM", target_modules=MLP_TARGETS,
        ))
    model.new_rows = new_rows

    def emb_hook(_mod, args, output):
        ids = args[0]
        idx = (ids - old_vocab).clamp(min=0)
        rows = model.new_rows.to(dtype=output.dtype, device=output.device)
        return torch.where((ids >= old_vocab).unsqueeze(-1), rows[idx], output)

    def head_hook(_mod, args, output):
        hidden = args[0]
        rows = model.new_rows.to(dtype=hidden.dtype, device=hidden.device)
        return torch.cat([output[..., :old_vocab], hidden @ rows.t()], dim=-1)

    model.get_input_embeddings().register_forward_hook(emb_hook)
    model.get_output_embeddings().register_forward_hook(head_hook)
    model.enable_input_require_grads()
    return model, tok, {"old_vocab": old_vocab, "new_vocab": new_vocab}

def save_metatoken_ckpt(model, tok, meta: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    torch.save(model.new_rows.detach().cpu(), os.path.join(out_dir, "new_embed_rows.pt"))
    json.dump({**meta, "meta": list(dict.fromkeys(META))}, open(os.path.join(out_dir, "meta.json"), "w"))
```

> **Rollout Generation Rule:** Before calling `model.generate(...)`, toggle `model.config.use_cache = True; model.eval()` and sync `emb_w[old_vocab:] = model.new_rows` (or keep hooks active—hooks work during `generate` too!). Always decode with `tok.decode(gen_ids, skip_special_tokens=False)` before passing to `reward_symbolic.score_completion()`.

---

## 2. Wiring Option A (Recommended): ReST-EM+ Trainer (8GB / T4 / A10G)

ReST-EM+ decouples fast KV-cached rollout generation from gradient updates, needs **no TRL dependency** (`trl` is not installed locally) and **no second reference model in VRAM**, and still pushes down NL-bypass & hallucinated chains via a SimPO-lite contrastive term on same-prompt `(winner, loser)` pairs.

```python
# Core round loop (train_rlvr_restem.py skeleton)
import json, torch, torch.nn.functional as F
from reward_symbolic import score_completion

def avg_completion_logprob(model, input_ids, prompt_len):
    # input_ids: [1, T]; compute mean log P(y_t | x, y_<t) over completion tokens only
    logits = model(input_ids=input_ids).logits[:, :-1, :]
    targets = input_ids[:, 1:]
    logp = F.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = torch.arange(targets.shape[1], device=targets.device) >= (prompt_len - 1)
    return (logp * mask).sum() / mask.sum().clamp(min=1)

def run_restem_round(model, tok, tasks, K=6, temp=0.8, max_new=384,
                     r_win=0.85, r_lose=0.30, lam_pref=0.5, beta_sim=2.0, gamma=0.5):
    # --- Phase 1: On-policy rollout (fast, KV cache ON, no grad) ---
    model.eval(); model.config.use_cache = True
    tok.padding_side = "left"
    winners, pairs = [], []
    for task in tasks:
        prompt_str = tok.apply_chat_template(task["messages"], tokenize=False, add_generation_prompt=True)
        inp = tok([prompt_str] * K, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=max_new, do_sample=True,
                                 temperature=temp, top_p=0.95, pad_token_id=tok.eos_token_id)
        plen = inp["input_ids"].shape[1]
        scored = []
        for k in range(K):
            comp = tok.decode(out[k][plen:], skip_special_tokens=False)
            res = score_completion(task["prompt"], comp, task)
            scored.append((res["reward"], res, comp))
        scored.sort(key=lambda z: z[0], reverse=True)
        best_r, _, best_c = scored[0]
        if best_r >= r_win:
            winners.append((prompt_str, best_c))
            # Prefer NL-bypass or hallucinated-chain failures as the contrastive hard negative
            hard_negs = [c for r, d, c in scored if r <= r_lose and (d["bypass_penalty"] > 0 or d["hallucination_penalty"] > 0)]
            if not hard_negs:
                hard_negs = [c for r, _, c in scored if r <= r_lose]
            if hard_negs:
                pairs.append((prompt_str, best_c, hard_negs[0]))

    # --- Phase 2: Gradient update (1 epoch, separate LR for new_rows vs MLP LoRA) ---
    model.train(); model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW([
        {"params": [model.new_rows], "lr": 2e-5},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and n != "new_rows"], "lr": 1e-5},
    ])
    pair_map = {p: (w, l) for p, w, l in pairs}
    opt.zero_grad()
    for step, (p_str, y_pos) in enumerate(winners, 1):
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        pos_ids = tok(p_str + y_pos + tok.eos_token, return_tensors="pt", truncation=True, max_length=768).input_ids.to(model.device)
        lp_pos = avg_completion_logprob(model, pos_ids, len(p_ids))
        loss = -lp_pos  # NLL on verified symbolic trace
        if p_str in pair_map:
            _, y_neg = pair_map[p_str]
            neg_ids = tok(p_str + y_neg + tok.eos_token, return_tensors="pt", truncation=True, max_length=768).input_ids.to(model.device)
            lp_neg = avg_completion_logprob(model, neg_ids, len(p_ids))
            loss = loss + lam_pref * (-F.logsigmoid(beta_sim * (lp_pos - lp_neg - gamma)))
        (loss / 8).backward()
        if step % 8 == 0 or step == len(winners):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
            opt.step(); opt.zero_grad()
```

---

## 3. Wiring Option B (24GB Modal A10G): Hook-Safe Dr. GRPO (or TRL `GRPOTrainer`)

### Custom Hook-Safe Dr. GRPO (Preferred over TRL with `new_rows` hooks)
Why custom over TRL? TRL `GRPOTrainer` copies/unwraps `lm_head` and computes reference log-probs via `disable_adapter()`—which does **not** automatically swap `model.new_rows` back to the frozen Stage-1 snapshot! In a ~120-line PyTorch Dr. GRPO loop, reference log-probs take 3 lines and zero extra VRAM:
1. Snapshot `ref_rows = model.new_rows.detach().clone()` after Stage 1.
2. Generate $G=6$ completions per prompt (`max_new=384`, `T=0.85`), score with `batch_rewards(prompts, comps, tasks)`, compute unbiased advantage $A_i = R_i - \frac{1}{G}\sum_j R_j$ (skip group if $\max R - \min R < 0.05$).
3. Compute `old_logp` (`torch.no_grad()`), `ref_logp` (temporarily inside `with model.disable_adapter():` with `model.new_rows.data = ref_rows`, then restore), and 1–2 PPO mini-epochs with `ratio = exp(new_logp - old_logp)` clipped to `[0.8, 1.2]` plus $\beta_{\text{KL}} = 0.04 \cdot (\exp(\ell_{\text{ref}} - \ell) - (\ell_{\text{ref}} - \ell) - 1)$.

### If Using TRL `GRPOTrainer` (Modal A10G after `pip install trl>=0.15`)
If you merge Stage-1 `new_rows` permanently into `embed_tokens`/`lm_head` and train **MLP-only LoRA** during Stage-2 GRPO (freezing `new_rows` once Stage-0/1 has already learned crisp meta-token embeddings!), TRL `GRPOTrainer` works out-of-the-box with this reward wrapper:
```python
from reward_symbolic import score_completion

def trl_symbolic_reward(prompts, completions, **kwargs):
    # Dataset columns (family, subfamily, answer_type, gold, valid_choices, verifier, ...) arrive in kwargs
    rewards = []
    for i, (p, c) in enumerate(zip(prompts, completions)):
        task = {k: v[i] for k, v in kwargs.items() if isinstance(v, list) and len(v) == len(completions)}
        rewards.append(score_completion(p, c, task)["reward"])
    return rewards
```
Pass `decode_kwargs` / ensure `GRPOTrainer` does not strip special tokens from `completions` (set `skip_special_tokens=False` in custom decode or register meta-tokens with `special_tokens=False` in the tokenizer if using TRL—note `special_tokens=False` in `tok.add_tokens(unique_meta, special_tokens=False)` still adds atomic indivisible tokens while letting `skip_special_tokens=True` preserve them!).

---

## 4. Hardware Profiles & Concrete Budgets

Primary base model: **`Qwen/Qwen3-4B-Instruct-2507`** (fast SDPA, robust to SFT/RL, no `<think>` mismatch).

| Hardware | Precision & Quant | Algorithm | Batch / Rollout Config | Est. Wall-Clock |
|---|---|---|---|---|
| **Local 8GB** (RTX 4070 Laptop) | 4-bit NF4 base + bf16 `new_rows` + MLP LoRA `r=8` | **ReST-EM+** | `K=4`, rollout `bs=4`, `max_new=320`, update `bs=1`, `grad_accum=8`, `max_len=640` | Stage 0+1: ~18 min; 1 RLVR round (500 tasks × 4): ~50 min |
| **Kaggle T4** (16GB) | fp16 base + fp32 `new_rows` + MLP LoRA `r=8` (`use_reentrant=False`) | **ReST-EM+** | `K=6`, rollout `bs=6`, `max_new=384`, update `bs=1`, `grad_accum=8`, `max_len=768` | Stage 0+1: ~25 min; 1 RLVR round (750 tasks × 6): ~85 min |
| **Modal A10G** (24GB) | bf16 base + bf16 `new_rows` + MLP LoRA `r=8` | **ReST-EM+** or **Dr. GRPO** | ReST-EM+: `K=8`, rollout `bs=16`, `max_new=384` · Dr. GRPO: `G=6`, `max_new=384`, `grad_accum=8` | Stage 0+1: ~8 min; Full 3-round ReST-EM+ (1,500 tasks): ~75 min; 1-epoch Dr. GRPO: ~90 min |

---

## 5. Step-by-Step Execution Schedule & Telemetry

1. **Generate & verify tasks (verified offline in 24.2s; 1.4 ms/call grading):**
   ```powershell
   python reward_symbolic.py          # verify all 5 family unit tests pass
   python build_rlvr_tasks.py         # writes data/rlvr_tasks.jsonl (2,000 verified tasks; 0 contaminated)
   ```
2. **Stage 0 — Mode-2 Cold-Start (299 `coldstart` tasks, `messages_mode2`, 1 epoch):**
   - `lr_emb=3e-4`, `lr_lora=5e-5`, MLP-only `r=8`. Stop at loss ~0.25–0.35.
   - **Check:** Mode-2 `rlvr_val` symbolic validity $\ge 75\%$.
3. **Stage 1 — Mode-1 Prompt-Annealing Bridge (299 `coldstart` tasks: 30% Mode-2 / 30% `SYS_MODE2` + bare prompt / 40% bare Mode-1, 1 epoch):**
   - `lr_emb=1e-4`, `lr_lora=2e-5`.
   - **Check:** Bare Mode-1 `rlvr_val` (`SYS_MODE1`) pass@6 verified symbolic rate $\ge 35\%$ (proves RLVR will receive non-zero reward signal!).
4. **Stage 2 — On-Policy RLVR (bare Mode-1 `SYS_MODE1` ONLY on `rlvr_train`, 1,501 tasks):**
   - **Round 1:** `medium` tasks (~450), **Round 2:** `medium + hard` (~1,125), **Rounds 3–4:** all 1,501 (`medium + hard + extreme`), mixing 10% concise general-NL anchor.
   - **Log every round on `rlvr_val` (`n=200`, greedy, bare Mode-1):**
     - `mean_reward`, `ans_correct_rate`, `z3_process_valid_rate` (`process_score == 1.0`), `symbolic_adoption_rate` (`opens_symbolic`), `nl_bypass_rate` (`bypass_penalty > 0`), `hallucination_rate` (`hallucination_penalty > 0`), `mean_completion_tokens`.
   - **Reward-hacking alarms (halt & inspect immediately if triggered):**
     - `ans_correct_rate` rising while `z3_process_valid_rate` flat → model found an NL shortcut; raise `P_bypass` or task depth.
     - `format_score` high while `process_score` drops → model emitting decorative symbols; raise `P_hall` and check `r_win >= 0.85`.
     - `BBH` quick bleed probe (`n=30`, `seed=999`, CoT) drops $> 3$ pp → lower `lr_lora` to `5e-6`, increase KL $\beta$ or general-NL anchor to 15%.
5. **Final Confirmation Eval (only after passing all 4 Go/No-Go gates in `design_rlvr_symbolic.md`):**
   - Run full `eval_mode1.py` (using fixed `load_metatoken_model` with both input+output weights restored!) on Big-5 (`bbh, mmlu_pro, math_bench, code_creation, arc`, `n=50` hard, `seed=999`) + `disjunctive` OOD (`n=50`) + `rlvr_val` (`n=200`), comparing **Base vs. Stage-1 SFT vs. Stage-2 RLVR**.
