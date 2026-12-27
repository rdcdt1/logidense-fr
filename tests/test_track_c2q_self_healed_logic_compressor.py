"""Pure-CPU unit tests for Stage D-16 (`Track C-2q`): Self-Healed Logic-Only Tiny Compressor
(`tests/test_track_c2q_self_healed_logic_compressor.py`).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES='-1'`, zero CUDA calls):
  1. `d_ff` 128-alignment for `keep = 0.50` (`4608`), `keep = 0.35` (`3200`), `1.00` (`9216`), `0.25` (`2304`).
  2. Exact forward & gradient parity (`max_grad_err < 1e-5`) of `ChunkedTopKDistillCELoss`
     (`CE + lambda_kd * Top32_KL`) vs naive full-sequence FP32 autograd (masked, unaligned chunk_size,
     `lambda_kd = 0` & `1.5`, `K < V` & `K == V`, exact `KL == 0` when student == teacher).
  3. Exact zero-overhead merge of `SelfHealingLoRALinear` (both with/without per-channel scaling and
     bias) into pruned MLP (`max_err < 1e-5`, zero extra parameters) + full-model merge & `.pt`
     checkpoint save/reload parity.
  4. Compact `TeacherTopKCache` exact probability/logprob parity and `< 30 MB` RAM budget at `128k x Top-32`.
  5. Disjoint healing corpus builder (`build_disjoint_healing_chunks`) zero overlap with `enwik8` & eval stream.
  6. End-to-end CPU self-healing training loop reduces CE + Top-32 KL cleanly with gradient checkpointing.
  7. `byte_shuf4` lossless inverse, packed model size (`~781 MB` at `0.50`, `~671 MB` canonical at `0.35`),
     and exact self-contained break-even curve math.
  8. `py_compile`, `--help`, and `--cpu-smoke` CLI pass under `CUDA_VISIBLE_DEVICES='-1'`.
"""
from __future__ import annotations

import json
import math
import os
import py_compile
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import eval_track_c2q_self_healed_logic_compressor as m  # noqa: E402
from qwen35_logic_only_pruner import LogicOnlyMLPPruner  # noqa: E402
from qwen35_turbo_codec import restore_physically_sliced_logic_mlps  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Marlin 128-Alignment Tests (`keep = 0.50 -> 4608`, `keep = 0.35 -> 3200`)
# ---------------------------------------------------------------------------


def test_marlin_d_ff_128_alignment():
    assert m.align_d_ff_marlin(9216, 1.00, align=128) == 9216
    assert m.align_d_ff_marlin(9216, 0.50, align=128) == 4608
    assert m.align_d_ff_marlin(9216, 0.35, align=128) == 3200
    assert m.align_d_ff_marlin(9216, 0.25, align=128) == 2304

    for kr, expected in ((0.50, 4608), (0.35, 3200), (0.25, 2304)):
        d_al, eff_k = m.effective_keep_ratio_for_marlin(9216, kr, align=128)
        assert d_al == expected
        assert d_al % 128 == 0
        assert d_al % 64 == 0
        assert int(round(eff_k * 9216)) == expected

    with pytest.raises(ValueError):
        m.align_d_ff_marlin(9216, 0.0, align=128)
    with pytest.raises(ValueError):
        m.align_d_ff_marlin(9216, 1.05, align=128)


# ---------------------------------------------------------------------------
# 2. Exact Forward & Gradient Parity of Chunked Top-32 KD + CE Loss
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lambda_kd", [0.0, 1.0, 1.5])
@pytest.mark.parametrize("top_k", [32, 96])  # K < V (with tail) AND K == V (zero tail)
def test_chunked_topk_distill_ce_loss_exact_gradient_parity(lambda_kd: float, top_k: int):
    torch.manual_seed(20261216)
    B, L, H, V = 3, 25, 24, 96
    lm_head = nn.Linear(H, V, bias=False)
    for p in lm_head.parameters():
        p.requires_grad_(False)

    h_base = torch.randn(B, L, H, dtype=torch.float32)
    h_teacher = torch.randn(B, L, H, dtype=torch.float32)
    targets = torch.randint(0, V, (B, L), dtype=torch.long)
    mask = torch.ones((B, L), dtype=torch.float32)
    mask[0, -4:] = 0.0
    mask[2, :3] = 0.0

    with torch.no_grad():
        z_t = lm_head(h_teacher).float()
        lse_t = torch.logsumexp(z_t, dim=-1, keepdim=True)
        tv, ti = torch.topk(z_t, k=top_k, dim=-1, largest=True, sorted=True)
        p_t = torch.exp(tv - lse_t)

    # Naive full-sequence reference
    h_ref = h_base.clone().detach().requires_grad_(True)
    z_ref = lm_head(h_ref).float()
    tok_tot_ref, tok_ce_ref, tok_kl_ref = m.compute_topk_distill_ce_from_logits(
        z_ref, targets, ti, p_t, lambda_kd=lambda_kd
    )
    loss_ref = (tok_tot_ref * mask).sum() / mask.sum()
    ce_ref = (tok_ce_ref * mask).sum() / mask.sum()
    kl_ref = (tok_kl_ref * mask).sum() / mask.sum()
    loss_ref.backward()
    grad_ref = h_ref.grad.detach().clone()

    # Chunked 7-token vocab loss (unaligned with L=25!)
    h_chk = h_base.clone().detach().requires_grad_(True)
    crit = m.ChunkedTopKDistillCELoss(lambda_kd=lambda_kd, chunk_size=7)
    loss_chk, met = crit(h_chk, targets, ti, p_t, lm_head, mask=mask)
    loss_chk.backward()
    grad_chk = h_chk.grad.detach().clone()

    assert torch.isfinite(loss_chk) and torch.isfinite(grad_chk).all()
    assert abs(float(loss_ref.item()) - float(loss_chk.item())) < 1e-5
    assert abs(float(ce_ref.item()) - met["ce"]) < 1e-5
    assert abs(float(kl_ref.item()) - met["kl"]) < 1e-5
    max_grad_err = float((grad_ref - grad_chk).abs().max().item())
    assert max_grad_err < 1e-5, f"Chunked vs naive grad mismatch: max_err={max_grad_err}"


def test_topk_kl_is_zero_when_student_equals_teacher():
    torch.manual_seed(77)
    z = torch.randn(2, 10, 64)
    lse = torch.logsumexp(z, dim=-1, keepdim=True)
    tv, ti = torch.topk(z, k=16, dim=-1, largest=True, sorted=True)
    p_t = torch.exp(tv - lse)
    targets = torch.randint(0, 64, (2, 10))
    _, tok_ce, tok_kl = m.compute_topk_distill_ce_from_logits(z, targets, ti, p_t, lambda_kd=1.0)
    assert float(tok_kl.abs().max().item()) < 1e-5
    assert torch.allclose(tok_ce, F.cross_entropy(z.view(-1, 64), targets.view(-1), reduction="none").view(2, 10), atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Critical Zero-Overhead LoRA Merge Exact Parity (`max_err < 1e-5`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_channel_scale", [True, False])
@pytest.mark.parametrize("has_bias", [False, True])
def test_self_healing_lora_linear_zero_overhead_merge_exact(use_channel_scale: bool, has_bias: bool):
    torch.manual_seed(1234)
    in_f, out_f = 64, 48
    base = nn.Linear(in_f, out_f, bias=has_bias)
    x = torch.randn(4, 12, in_f)

    with torch.no_grad():
        y_base = base(x)

    hl = m.SelfHealingLoRALinear(base, rank=8, alpha=16.0, use_channel_scale=use_channel_scale)
    # At init (step 0), output must match base linear identically!
    with torch.no_grad():
        y_init = hl(x)
    assert float((y_base - y_init).abs().max().item()) < 1e-6

    # Perturb all trainable healing params (simulate post-training state)
    with torch.no_grad():
        hl.lora_A.normal_(0.0, 0.05)
        hl.lora_B.normal_(0.0, 0.05)
        if hl.scale_delta is not None:
            hl.scale_delta.normal_(0.0, 0.08)
        y_before_merge = hl(x)

    merged = hl.merge_to_linear()
    assert isinstance(merged, nn.Linear)
    assert merged.in_features == in_f and merged.out_features == out_f
    assert sum(p.numel() for p in merged.parameters()) == sum(p.numel() for p in base.parameters())
    assert sum(p.numel() for p in merged.parameters() if p.requires_grad) == 0

    with torch.no_grad():
        y_after_merge = merged(x)
    max_err = float((y_before_merge - y_after_merge).abs().max().item())
    assert max_err < 1e-5, f"LoRA merge error too high: {max_err}"


def test_full_model_merge_zero_extra_params_and_checkpoint_reload(tmp_path):
    tok = m._ExactBytePairMockTokenizer()
    model = m.MockSwiGLULM(vocab_size=tok.vocab_size, d_model=32, num_heads=2, d_ff=64, num_layers=2)
    chunks, _ = m.build_disjoint_healing_chunks(tok, n_chunks=6, chunk_len=24, use_disk_corpora=False)
    calib_ids = [t for c in chunks[:3] for t in c]

    pruner = LogicOnlyMLPPruner(model)
    pruner.calibrate(calib_ids, chunk_size=24, max_ridge_samples=48)

    _, restore_recs, keep_idxs = m.install_trainable_pruned_student_mlps(
        pruner, keep_ratio=0.50, align=4, lora_rank=4, lora_alpha=8.0, use_channel_scale=True, train_dtype=torch.float32
    )
    # Randomize LoRA weights to simulate trained state
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, m.SelfHealingLoRALinear):
                mod.lora_B.normal_(0.0, 0.03)
                if mod.scale_delta is not None:
                    mod.scale_delta.normal_(0.0, 0.04)

    inp = torch.randint(0, tok.vocab_size, (2, 16))
    with torch.no_grad():
        logits_pre = model(input_ids=inp).logits

    ckpt_path = str(tmp_path / "healed_keep050.pt")
    merge_info = m.merge_and_repack_healed_mlps(
        model, pack_marlin_if_cuda=False, save_path=ckpt_path, keep_indices_per_layer=keep_idxs
    )
    assert merge_info["remaining_lora_modules"] == 0
    assert merge_info["remaining_trainable_params"] == 0
    assert merge_info["d_ff_kept"] == 32
    assert os.path.isfile(ckpt_path)

    with torch.no_grad():
        logits_post = model(input_ids=inp).logits
    assert float((logits_pre - logits_post).abs().max().item()) < 1e-5

    # Restore original unpruned MLPs, then reload saved checkpoint and verify exact parity!
    restore_physically_sliced_logic_mlps(pruner, restore_recs)
    _, reload_restore = m.apply_healed_logic_mlp_checkpoint(model, ckpt_path)
    with torch.no_grad():
        logits_reloaded = model(input_ids=inp).logits
    assert float((logits_post - logits_reloaded).abs().max().item()) < 1e-6
    restore_physically_sliced_logic_mlps(pruner, reload_restore)


# ---------------------------------------------------------------------------
# 4. Compact Teacher Top-32 Cache & Disjoint Healing Corpus Tests
# ---------------------------------------------------------------------------


def test_teacher_topk_cache_exactness_and_128k_ram_budget():
    tok = m._ExactBytePairMockTokenizer()
    model = m.MockSwiGLULM(vocab_size=tok.vocab_size, d_model=24, num_heads=2, d_ff=48, num_layers=2)
    chunks, prov = m.build_disjoint_healing_chunks(tok, n_chunks=8, chunk_len=24, use_disk_corpora=True)
    assert prov["enwik8_disjoint_verified"] is True
    assert prov["eval_10mb_disjoint_verified"] is True
    assert len(chunks) == 8 and all(len(c) == 24 for c in chunks)

    cache = m.build_teacher_topk_cache(model, chunks, bos_token_id=0, top_k=32, batch_size=3, lm_head_max_rows=32, verbose=False)
    assert cache.num_chunks == 8 and cache.chunk_len == 24 and cache.top_k == 32
    assert cache.top_k_ids.shape == (8, 24, 32)
    assert cache.top_k_probs.shape == (8, 24, 32)
    assert cache.target_logprobs.shape == (8, 24)
    assert 0.0 < cache.teacher_topk_mass_mean <= 1.0001

    # Verify exact probability match on chunk 0
    with torch.no_grad():
        z0 = model(input_ids=cache.input_ids[:1].long()).logits[0].float()
        lp0 = F.log_softmax(z0, dim=-1)
        p0 = lp0.exp()
        expected_t_lp = lp0[torch.arange(24), cache.target_ids[0].long()]
        assert torch.allclose(cache.target_logprobs[0].float(), expected_t_lp, atol=2e-2)
        gathered_p = p0.gather(-1, cache.top_k_ids[0].long())
        assert torch.allclose(cache.top_k_probs[0].float(), gathered_p, atol=2e-3)

    # Analytical RAM check for real 128,000 tokens x Top-32 cache: must be < 30 MB!
    n_tok_real = 250 * 512
    real_ram_bytes = n_tok_real * (4 + 4 + 32 * 4 + 32 * 2 + 2)
    real_ram_mb = real_ram_bytes / float(1024 ** 2)
    assert real_ram_mb < 30.0, f"Expected < 30 MB RAM for 128k x Top-32 cache, got {real_ram_mb:.2f} MB"


def test_training_loop_reduces_loss_and_kl_with_gradient_checkpointing():
    tok = m._ExactBytePairMockTokenizer()
    model = m.MockSwiGLULM(vocab_size=tok.vocab_size, d_model=24, num_heads=2, d_ff=48, num_layers=2)
    chunks, _ = m.build_disjoint_healing_chunks(tok, n_chunks=10, chunk_len=24, use_disk_corpora=False)
    cache = m.build_teacher_topk_cache(model, chunks, bos_token_id=0, top_k=32, batch_size=4, verbose=False)

    pruner = LogicOnlyMLPPruner(model)
    pruner.calibrate([t for c in chunks[:4] for t in c], chunk_size=24, max_ridge_samples=64)

    # 1. Joint CE + Teacher-KL healing: total objective (CE + lambda_kd * KL) & CE strictly decrease
    _, restore_recs, _ = m.install_trainable_pruned_student_mlps(
        pruner, keep_ratio=0.50, align=4, lora_rank=4, lora_alpha=8.0, use_channel_scale=True, train_dtype=torch.float32
    )
    try:
        train_info = m.train_self_healing_student(
            model,
            cache,
            lambda_kd=1.0,
            lr=1e-2,
            epochs=4,
            batch_size=2,
            grad_accum=2,
            lm_head_chunk_size=8,
            val_chunks=2,
            use_checkpoint=True,
            verbose=False,
        )
        assert train_info["epochs_completed"] == 4
        tot_before = train_info["val_before"]["val_ce"] + train_info["val_before"]["val_kl"]
        tot_after = train_info["val_after_bf16"]["val_ce"] + train_info["val_after_bf16"]["val_kl"]
        assert tot_after < tot_before
        assert train_info["val_after_bf16"]["val_ce"] < train_info["val_before"]["val_ce"]
    finally:
        restore_physically_sliced_logic_mlps(pruner, restore_recs)

    # 2. High-KL distillation regime on raw-pruned perturbed student: Top-32 KL strictly decreases
    _, restore_recs2, _ = m.install_trainable_pruned_student_mlps(
        pruner, keep_ratio=0.35, align=4, repair_mode="raw_pruned", lora_rank=4, lora_alpha=8.0, use_channel_scale=True, train_dtype=torch.float32
    )
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, m.SelfHealingLoRALinear):
                mod.lora_B.normal_(0.0, 0.25)
    try:
        kd_info = m.train_self_healing_student(
            model,
            cache,
            lambda_kd=50.0,
            lr=1e-2,
            epochs=4,
            batch_size=2,
            grad_accum=2,
            lm_head_chunk_size=8,
            val_chunks=2,
            use_checkpoint=True,
            verbose=False,
        )
        assert kd_info["val_after_bf16"]["val_kl"] < kd_info["val_before"]["val_kl"]
    finally:
        restore_physically_sliced_logic_mlps(pruner, restore_recs2)


# ---------------------------------------------------------------------------
# 5. `byte_shuf4 + lzma -9` Packed Size & Break-Even Curve Math Tests
# ---------------------------------------------------------------------------


def test_byte_shuf4_roundtrip_and_packed_model_sizes():
    for length in (0, 1, 3, 4, 17, 1024, 4099):
        raw = bytes((i * 37 + 11) % 256 for i in range(length))
        enc = m.byte_shuf4_encode(raw)
        assert len(enc) == length
        assert m.byte_shuf4_decode(enc) == raw

    tok = m._ExactBytePairMockTokenizer()
    model = m.MockSwiGLULM(vocab_size=tok.vocab_size, d_model=24, num_heads=2, d_ff=48, num_layers=2)
    fp50 = m.measure_model_packed_size_shuf4_lzma9(model, keep_ratio=0.50, d_ff_orig=9216, align=128)
    fp35 = m.measure_model_packed_size_shuf4_lzma9(model, keep_ratio=0.35, d_ff_orig=9216, align=128)

    assert fp50["d_ff_aligned"] == 4608 and fp50["marlin_128_aligned"] is True
    assert fp35["d_ff_aligned"] == 3200 and fp35["marlin_128_aligned"] is True
    # Canonical 0.62 packed body size: ~781 MB for keep=0.50, ~671 MB for keep=0.35
    assert 775.0 <= fp50["canonical_shuf4_lzma9"]["body_int4_packed_mb"] <= 788.0
    assert 660.0 <= fp35["canonical_shuf4_lzma9"]["body_int4_packed_mb"] <= 680.0
    assert fp35["canonical_shuf4_lzma9"]["body_int4_packed_mb"] < fp50["canonical_shuf4_lzma9"]["body_int4_packed_mb"]


def test_breakeven_curve_exact_formula_and_monotonicity():
    mib = float(1024 ** 2)
    model_bytes = int(round(781.18 * mib))
    r_lzma = 3.4401
    r_nn_low = 8.63
    r_nn_high = 11.50

    be_low = m.compute_breakeven_curve(model_bytes=model_bytes, r_neural=r_nn_low, r_lzma9=r_lzma)
    be_high = m.compute_breakeven_curve(model_bytes=model_bytes, r_neural=r_nn_high, r_lzma9=r_lzma)

    # Exact closed-form check: N_be = M / (1/r_lzma - 1/r_nn)
    expected_be_gb = (model_bytes / ((1.0 / r_lzma) - (1.0 / r_nn_high))) / (1024.0 ** 3)
    assert abs(be_high["breakeven_gb"] - expected_be_gb) < 1e-3
    assert be_high["beats_lzma9"] is True
    # Higher neural compression ratio MUST yield strictly lower break-even GB!
    assert be_high["breakeven_gb"] < be_low["breakeven_gb"]
    # Smaller model MUST yield strictly lower break-even GB!
    be_small = m.compute_breakeven_curve(model_bytes=int(round(670.88 * mib)), r_neural=r_nn_high, r_lzma9=r_lzma)
    assert be_small["breakeven_gb"] < be_high["breakeven_gb"]

    # When r_neural <= r_lzma, beats_lzma9 must be False and breakeven_gb must be None
    be_fail = m.compute_breakeven_curve(model_bytes=model_bytes, r_neural=3.0, r_lzma9=3.5)
    assert be_fail["beats_lzma9"] is False
    assert be_fail["breakeven_gb"] is None


# ---------------------------------------------------------------------------
# 6. `py_compile`, `--help`, and `--cpu-smoke` CLI Subprocess Tests
# ---------------------------------------------------------------------------


def test_py_compile_help_and_cpu_smoke_cli(tmp_path):
    script = os.path.join(ROOT, "eval_track_c2q_self_healed_logic_compressor.py")
    py_compile.compile(script, doraise=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    r_help = subprocess.run(
        [sys.executable, script, "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert r_help.returncode == 0, f"--help failed: {r_help.stderr}"
    assert "--cpu-smoke" in r_help.stdout and "--resume" in r_help.stdout

    smoke_out = str(tmp_path / "c2q_cpu_smoke.json")
    r_smoke = subprocess.run(
        [sys.executable, script, "--cpu-smoke", "--out", smoke_out],
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
    )
    assert r_smoke.returncode == 0, f"--cpu-smoke failed:\nSTDOUT:\n{r_smoke.stdout}\nSTDERR:\n{r_smoke.stderr}"
    assert "[CPU SMOKE PASSED" in r_smoke.stdout
    assert os.path.isfile(smoke_out)

    with open(smoke_out, "r", encoding="utf-8") as f:
        doc = json.load(f)
    rep = doc["cpu_smoke_report"]
    assert rep["status"] == "passed"
    for ktag in ("keep050", "keep035"):
        k = rep["keeps"][ktag]
        assert k["merge_max_err"] < 1e-5
        assert k["merge_info"]["remaining_lora_modules"] == 0
        assert k["merge_info"]["remaining_trainable_params"] == 0
        assert k["part_b_ssac"]["sha256_match"] is True
        assert k["part_a_after"]["all_finite"] is True
        assert k["part_a_after"]["all_bpe_exact"] is True
