"""0-GPU CPU unit & integration tests for `engram_sidecar.py` and `eval_engram_sidecar_bench.py`."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engram_sidecar import EngramConfig, EngramSidecarManager, HostRAMEngramTable
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3


def _make_mini_qwen3(seed: int = 7) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    m = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(8.0)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _make_mini_pingpong(seed: int = 11) -> PingPongLoopedQwen3:
    torch.manual_seed(seed)
    base = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )).eval()
    with torch.no_grad():
        base.lm_head.weight.mul_(8.0)
    pcfg = PingPongConfig(
        core_start=2, core_end=4, num_passes=3, max_passes=5, t_max=5,
        entry_rank=8, mixer_rank=8, rev_mixer_rank=8, coda_feedback=True, coda_fb_rank=8,
        lora_rank=4, coda_lora_rank=4, coda_lora_layers=1, grad_checkpoint=False,
    )
    m = PingPongLoopedQwen3(base, pcfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_host_ram_table_hashing_and_quantization_snr() -> None:
    """Verify CPU-only Host-RAM table, deterministic hashing, and monotonic precision SNR."""
    cfg = EngramConfig(num_heads=4, table_size=1024, head_dim=64, table_dtype="bf16", quant_group_size=32)
    tbl = HostRAMEngramTable(cfg)

    # 1. Strictly CPU-resident (0 GPU bytes) and zero-initialized
    assert tbl.device.type == "cpu", f"Expected CPU table, got {tbl.device}"
    assert tbl.table.device.type == "cpu"
    assert tbl._master_fp32.device.type == "cpu"
    assert tbl.gpu_bytes() == 0
    assert tbl.active_slot_count() == 0
    assert float(tbl.table.abs().max().item()) == 0.0

    # 2. Deterministic multi-head N-gram hashing & near-duplicate separation
    seq_a = torch.tensor([[10, 20, 30, 40, 1, 50]], dtype=torch.long)
    seq_b = torch.tensor([[10, 20, 30, 40, 2, 50]], dtype=torch.long)
    h1 = tbl.hash_ngrams(seq_a)
    h2 = tbl.hash_ngrams(seq_a)
    hb = tbl.hash_ngrams(seq_b)
    assert h1.device.type == "cpu"
    assert h1.shape == (1, 6, 4)
    assert torch.equal(h1, h2), "hash_ngrams must be bit-exact deterministic!"
    # Prefix tokens 0..3 match identically; divergent positions 4 & 5 must hash to distinct slots!
    assert torch.equal(h1[:, :4, :], hb[:, :4, :])
    assert not torch.equal(h1[:, 4:, :], hb[:, 4:, :])
    for hi, prime in enumerate(tbl.head_primes):
        assert int(h1[..., hi].min().item()) >= 0
        assert int(h1[..., hi].max().item()) < prime

    # 3. Populate 128 random Gaussian rows -> verify quantization SNR & byte monotonicity!
    gen = torch.Generator(device="cpu").manual_seed(1234)
    ah = torch.arange(4, dtype=torch.long).repeat_interleave(32)
    as_ = torch.arange(32, dtype=torch.long).repeat(4)
    vals = torch.randn((128, 64), generator=gen, dtype=torch.float32) * 0.5
    tbl.scatter_active_rows(ah, as_, vals, apply_mode="fp32")
    assert tbl.active_slot_count() == 128

    snrs: dict[str, float] = {}
    byte_sizes: dict[str, int] = {}
    for mode in HostRAMEngramTable.VALID_MODES:
        st = tbl.quantize_table(mode)
        assert st["gpu_table_bytes"] == 0
        assert tbl.table.device.type == "cpu"
        # Untouched slots (slot >= 32) MUST remain bit-exact 0.0 across all precisions!
        assert float(tbl.table[:, 32:, :].abs().max().item()) == 0.0, f"Untouched slots polluted in {mode}"
        snrs[mode] = st["table_snr_db"]
        byte_sizes[mode] = st["table_host_bytes"]

    assert snrs["fp32"] > snrs["bf16"] > snrs["int8"] > snrs["int4"] > snrs["int2"], f"Non-monotonic SNR: {snrs}"
    assert byte_sizes["fp32"] > byte_sizes["bf16"] > byte_sizes["int8"] > byte_sizes["int4"] > byte_sizes["int2"], (
        f"Non-monotonic byte footprint: {byte_sizes}"
    )
    print(f"  [PASS] test_host_ram_table_hashing_and_quantization_snr | SNRs={snrs}")


def test_step0_and_inactive_bit_exact_zero_drift() -> None:
    """Verify step-0 AND `active=False` produce bit-exact `0.00e+00` logit drift on raw & PingPong models."""
    ids = torch.randint(1, 120, (1, 10), dtype=torch.long)

    # A. Raw Qwen3ForCausalLM
    m_raw = _make_mini_qwen3(19)
    with torch.no_grad():
        ref_raw = m_raw(ids, use_cache=False).logits.clone()

    mgr_raw = EngramSidecarManager(
        m_raw, EngramConfig(num_heads=4, table_size=256, head_dim=16, layer_ids=(1, 2))
    )
    with torch.no_grad():
        step0_raw = m_raw(ids, use_cache=False).logits
    assert (step0_raw - ref_raw).abs().max().item() == 0.0, "Step-0 drift on raw Qwen3 must be 0.0!"

    # Perturb both table rows and res_scale -> active=True must change logits, active=False must be 0.0!
    with torch.no_grad():
        mgr_raw.table._master_fp32.normal_(0.0, 0.5)
        mgr_raw.table.quantize_table("bf16")
        for mod in mgr_raw.sidecar_layers.values():
            mod.res_scale.fill_(0.25)
        active_raw = m_raw(ids, use_cache=False).logits
        assert (active_raw - ref_raw).abs().max().item() > 1e-4, "Perturbed active Engram must shift logits!"

        mgr_raw.set_active(False)
        inact_raw = m_raw(ids, use_cache=False).logits
        assert (inact_raw - ref_raw).abs().max().item() == 0.0, "active=False drift must be bit-exact 0.0!"

    # Also verify zero-input invariance: when table is 0 even with res_scale != 0 -> delta == 0.0!
    with torch.no_grad():
        mgr_raw.table.reset()
        mgr_raw.set_active(True)
        zero_tbl_raw = m_raw(ids, use_cache=False).logits
        assert (zero_tbl_raw - ref_raw).abs().max().item() == 0.0, "e == 0 must yield bit-exact 0.0 drift!"

    mgr_raw.detach()
    with torch.no_grad():
        post_det = m_raw(ids, use_cache=False).logits
    assert (post_det - ref_raw).abs().max().item() == 0.0

    # B. PingPongLoopedQwen3 (T=1 and T=3)
    m_pp = _make_mini_pingpong(29)
    with torch.no_grad():
        ref_t1 = m_pp(ids, num_passes=1)["logits"].clone()
        ref_t3 = m_pp(ids, num_passes=3)["logits"].clone()

    mgr_pp = EngramSidecarManager(
        m_pp, EngramConfig(num_heads=4, table_size=256, head_dim=16, layer_ids=(1, 3))
    )
    with torch.no_grad():
        s0_t1 = m_pp(ids, num_passes=1)["logits"]
        s0_t3 = m_pp(ids, num_passes=3)["logits"]
    assert (s0_t1 - ref_t1).abs().max().item() == 0.0, "Step-0 drift on PingPong T=1 must be 0.0!"
    assert (s0_t3 - ref_t3).abs().max().item() == 0.0, "Step-0 drift on PingPong T=3 must be 0.0!"
    mgr_pp.detach()
    print("  [PASS] test_step0_and_inactive_bit_exact_zero_drift")


def test_sparse_active_slot_training_and_kv_parity() -> None:
    """Verify sparse training updates ONLY touched slots, zero NaNs, CE drops, and KV-cache decode parity."""
    m = _make_mini_qwen3(37)
    cfg = EngramConfig(
        num_heads=4, table_size=512, head_dim=16, layer_ids=(1, 2),
        table_dtype="bf16", engram_dropout=0.0, lr_table=3e-2, lr_sidecar=1.5e-2, beta_kl=0.5,
    )
    mgr = EngramSidecarManager(m, cfg=cfg)

    # Register stop-template prefix and anchor probe
    stop_seq = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    anchor_probe = torch.tensor([[1, 2, 3, 4, 90, 91, 92, 93]], dtype=torch.long)
    mgr.register_anchor_probes([anchor_probe], top_k=32, num_passes=1)

    ex1 = (torch.tensor([[1, 2, 3, 4, 15, 25, 35, 61, 62]], dtype=torch.long), 7)
    ex2 = (torch.tensor([[1, 2, 3, 4, 16, 26, 36, 71, 72]], dtype=torch.long), 7)

    # Expected touched slots (excluding stop_seq!)
    mgr.table.register_stop_ngrams([stop_seq])
    exp_h, exp_s = mgr.table.collect_active_slots([ex1[0], ex2[0]])
    expected_mask = torch.zeros((4, 512), dtype=torch.bool)
    expected_mask[exp_h, exp_s] = True

    tr = mgr.train_facts_engram(
        [ex1, ex2],
        pad_id=0,
        steps=35,
        micro_bs=2,
        grad_accum=1,
        beta_kl=0.2,
        seed=99,
        stop_template_ids=[stop_seq],
        early_stop_ce=None,
    )

    assert tr["gpu_table_mb"] == 0.0
    assert mgr.table.gpu_bytes() == 0
    assert mgr.table.device.type == "cpu"
    assert tr["ce_last"] < tr["ce_first"] * 0.5, f"Expected sharp CE drop, got {tr}"

    # Verify finite weights & table, zero NaN/Inf
    assert torch.isfinite(mgr.table._master_fp32).all()
    assert torch.isfinite(mgr.table.table.float()).all()
    for p in mgr.sidecar_parameters():
        assert torch.isfinite(p).all()

    # Verify ONLY expected active slots became non-zero; ALL untouched + stop slots stay EXACT 0.0!
    actual_nz = mgr.table._master_fp32.abs().amax(dim=-1) > 0.0
    assert bool(actual_nz.any().item()), "Expected some active slots to be trained!"
    assert not bool((actual_nz & ~expected_mask).any().item()), "Untouched or stop slots were modified!"
    assert not bool((actual_nz & mgr.table.stop_slot_mask).any().item()), "Stop slots must stay exact 0.0!"

    # Verify streaming KV-cached 1-token decode matches full-sequence teacher-forcing logits!
    mgr.set_active(True)
    mgr.reset_cache()
    seq_eval = ex1[0]  # [1, 9]
    with torch.no_grad():
        full_logits = m(seq_eval, use_cache=False).logits  # [1, 9, V]
        mgr.reset_cache()
        out_prefill = m(seq_eval[:, :7], use_cache=True)
        pkv = out_prefill.past_key_values
        step_logits = [out_prefill.logits]
        for pos in range(7, seq_eval.shape[1]):
            out_step = m(seq_eval[:, pos : pos + 1], past_key_values=pkv, use_cache=True)
            pkv = out_step.past_key_values
            step_logits.append(out_step.logits)
        cat_logits = torch.cat(step_logits, dim=1)
        max_kv_diff = float((full_logits - cat_logits).abs().max().item())
    assert max_kv_diff < 1e-4, f"KV-cached streaming decode drifted from full forward: max_diff={max_kv_diff}"
    mgr.detach()
    print(
        f"  [PASS] test_sparse_active_slot_training_and_kv_parity | "
        f"CE={tr['ce_first']}->{tr['ce_last']} active={tr['active_slots']} kv_diff={max_kv_diff:.2e}"
    )


def test_tiny_smoke_benchmark_cli() -> None:
    """Run `eval_engram_sidecar_bench.py --tiny-smoke` end-to-end on CPU and verify JSON schema."""
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "engram_smoke.json")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [
            sys.executable,
            "-u",
            os.path.join(ROOT, "eval_engram_sidecar_bench.py"),
            "--tiny-smoke",
            "--out",
            out_path,
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        assert res.returncode == 0, f"tiny-smoke failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert os.path.exists(out_path), "Output JSON was not written!"

        data = json.load(open(out_path, encoding="utf-8"))
        assert data["tiny_smoke"] is True
        assert len(data["exp1_near_duplicate_ids"]) == 2
        assert len(data["exp2_distinct_entities"]) == 2
        assert "near_duplicate_n12" in data["exp3_precision_ablation"]
        assert "distinct_n12" in data["exp3_precision_ablation"]

        for key in ("near_duplicate_n12", "distinct_n12"):
            prec_rows = data["exp3_precision_ablation"][key]
            assert [r["precision"] for r in prec_rows] == ["fp32", "bf16", "int8", "int4", "int2"]
            for r in prec_rows:
                assert r["gpu_table_mb"] == 0.0
            snrs = [r["table_snr_db"] for r in prec_rows]
            assert snrs[0] > snrs[1] > snrs[2] > snrs[3] > snrs[4], f"Non-monotonic Exp3 SNR in {key}: {snrs}"
        print(f"  [PASS] test_tiny_smoke_benchmark_cli | elapsed={data['elapsed_s']}s")


if __name__ == "__main__":
    print("Running 0-GPU CPU test suite for Host-RAM Dynamic Engram Sidecar...", flush=True)
    test_host_ram_table_hashing_and_quantization_snr()
    test_step0_and_inactive_bit_exact_zero_drift()
    test_sparse_active_slot_training_and_kv_parity()
    test_tiny_smoke_benchmark_cli()
    print("ALL ENGRAM SIDECAR CPU TESTS PASSED!", flush=True)
