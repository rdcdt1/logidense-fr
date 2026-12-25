"""100% CPU-Only Unit Tests for Track B-3 (Frontier #2 — Living "Grow-While-Thinking" 3-Tier Brain).

Tests:
  1. `DynamicGatedNeuronBank` live growth (`0 -> 1 -> 3` clusters), BF16 footprint math (< 2 MB for 6x4 @ Qwen3.5-4B).
  2. Strict zero-perturbation (`max_err == 0.0`) on orthogonal non-matching inputs (`cos < tau_gate`) even with non-zero weights.
  3. Positive gradient flow & real loss drop on matching inputs (`cos > tau_gate`) + exact zero gradient on orthogonal inputs.
  4. Exact 64-tok chunked `lm_head` backward gradient parity vs full unchunked `F.cross_entropy` (`max_diff < 1e-5`).
  5. `SelfTriggeredGrowthPolicy` autonomous trigger logic (entropy spike / verifier failure).
  6. End-to-end `Qwen35LivingBrain` on tiny CPU `Qwen3_5ForCausalLM` (hybrid GDN + Full-Attn):
     - Law #25 KL-aligned Tier 3 consolidation (`KL <= 0.003`)
     - Automatic KL Rollback Guard when poisoned/overlapping update breaches `KL > 0.005`
     - Tier 2 `DeltaNet-SVD` (`r=4` INT8) episodic snapshot & recall
  7. Save / Load round-trip bit-exact parity for `DynamicGatedNeuronBank`.
  8. Novel Skill Transfer Suite (`n=6` families, `18` train + `24` unseen transfer items) exact mathematical verification.
"""
from __future__ import annotations

import os
import re
import sys
import tempfile

# Enforce 100% CPU-only BEFORE importing torch!
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from eval_track_b3_frontier2_living_brain import build_novel_skill_transfer_suite
from qwen35_living_3tier_brain import (
    DynamicGatedNeuronBank,
    DynamicNeuronConfig,
    GrowthTriggerConfig,
    LivingBrainConfig,
    Qwen35LivingBrain,
    SelfTriggeredGrowthPolicy,
    chunked_lm_head_ce_backward,
)


class _DummyTok:
    eos_token_id = 2

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(x)) for x in ids)


def _make_mini_qwen35(seed: int = 17) -> Qwen3_5ForCausalLM:
    """Tiny CPU hybrid `Qwen3_5ForCausalLM` (3 Gated-DeltaNet + 1 Full-Attention = 4 layers)."""
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    m = Qwen3_5ForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(4.0)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_1_live_growth_0_to_1_to_3_and_footprint() -> None:
    torch.manual_seed(1)
    D = 32
    bank = DynamicGatedNeuronBank(
        DynamicNeuronConfig(hidden_size=D, target_layers=(2, 3), default_k_new=4, tau_gate=0.55)
    )
    assert bank.num_clusters == 0
    assert bank.cluster_ids() == []

    # Orthogonal unit basis keys
    e0 = F.one_hot(torch.tensor(0), D).float()
    e1 = F.one_hot(torch.tensor(1), D).float()
    e2 = F.one_hot(torch.tensor(2), D).float()

    bank.grow_cluster("skill_a", {2: e0, 3: e0})
    assert bank.num_clusters == 1
    assert bank.cluster_ids() == ["skill_a"]

    bank.grow_cluster("skill_b", {2: e1, 3: e1})
    bank.grow_cluster("skill_c", {2: e2, 3: e2})
    assert bank.num_clusters == 3
    assert bank.cluster_ids() == ["skill_a", "skill_b", "skill_c"]

    # Verify Qwen3.5-4B (D=2560, 4 layers, k_new=6, 6 skills) BF16 footprint stays strictly < 2.0 MB!
    q35_bank = DynamicGatedNeuronBank(
        DynamicNeuronConfig(hidden_size=2560, target_layers=(24, 26, 28, 30), default_k_new=6)
    )
    for i in range(6):
        k_vec = F.one_hot(torch.tensor(i), 2560).float()
        q35_bank.grow_cluster(f"s{i}", k_vec)
    assert q35_bank.num_clusters == 6
    assert q35_bank.bf16_mb() < 2.0, f"Expected < 2.0 MB BF16, got {q35_bank.bf16_mb()} MB"
    print(f"[PASS] test_1_live_growth (0 -> 1 -> 3 clusters; Qwen3.5-4B 6x4 k=6 BF16 = {q35_bank.bf16_mb():.3f} MB < 2.0 MB)")


def test_2_strict_zero_perturbation_on_orthogonal_inputs() -> None:
    torch.manual_seed(2)
    D = 64
    bank = DynamicGatedNeuronBank(
        DynamicNeuronConfig(hidden_size=D, target_layers=(0, 1), default_k_new=6, tau_gate=0.50, gate_temp=20.0)
    )
    # Build 3 orthonormal cluster keys spanning dims 0..2
    keys = [F.one_hot(torch.tensor(i), D).float() for i in range(3)]
    for i, kv in enumerate(keys):
        bank.grow_cluster(f"c{i}", kv)

    # Set NON-ZERO large alpha_new and weights so any gate leak would produce huge output!
    with torch.no_grad():
        for lmod in bank.layers.values():
            for c in lmod.clusters:
                c.alpha_new.fill_(5.0)
                c.u_new.normal_(0.0, 1.0)
                c.v_new.normal_(0.0, 1.0)

    # Construct inputs strictly orthogonal to dims 0..2 (nonzero only in dims 10..63 -> cos == 0.0 < tau_gate!)
    h_orth = torch.zeros(2, 12, D)
    h_orth[..., 10:] = torch.randn(2, 12, D - 10)

    bank.eval()
    with torch.no_grad():
        for lid in ("0", "1"):
            delta_orth = bank.layers[lid](h_orth)
            max_err = float(delta_orth.abs().max().item())
            assert max_err == 0.0, f"Expected exact 0.0 perturbation on orthogonal input, got {max_err}"

    # Verify matching input DOES produce non-zero output!
    h_match = keys[1].view(1, 1, D).expand(2, 5, D).clone()
    with torch.no_grad():
        delta_match = bank.layers["0"](h_match)
        assert float(delta_match.abs().max().item()) > 1e-3, "Expected strong non-zero response on matching input"
    print("[PASS] test_2_strict_zero_perturbation (max_err == 0.0 on orthogonal inputs; non-zero on matching inputs)")


def test_3_positive_gradient_flow_and_zero_orth_grad() -> None:
    torch.manual_seed(3)
    D = 48
    bank = DynamicGatedNeuronBank(
        DynamicNeuronConfig(hidden_size=D, target_layers=(0,), default_k_new=6, tau_gate=0.50, gate_temp=20.0)
    )
    key_m = F.normalize(torch.randn(D), dim=-1)
    # Build an orthogonal vector via projection
    raw_o = torch.randn(D)
    key_o = F.normalize(raw_o - torch.dot(raw_o, key_m) * key_m, dim=-1)
    assert abs(float(torch.dot(key_m, key_o).item())) < 1e-5

    bank.grow_cluster("match_skill", key_m)
    cluster = bank.layers["0"].clusters[0]
    assert float(cluster.alpha_new.item()) == 0.0

    # 3a. On orthogonal input: zero forward output AND zero gradient on ALL cluster parameters!
    h_o = key_o.view(1, 1, D).expand(1, 4, D).clone()
    target_o = torch.randn(1, 4, D)
    out_o = h_o + bank.layers["0"](h_o)
    loss_o = F.mse_loss(out_o, target_o)
    loss_o.backward()
    for pname, p in cluster.named_parameters():
        g_norm = 0.0 if p.grad is None else float(p.grad.abs().max().item())
        assert g_norm == 0.0, f"Expected exact 0.0 grad on orthogonal input for {pname}, got {g_norm}"

    # 3b. On matching input: step 0 gives non-zero alpha_new.grad, and step 1+ gives positive grads on u_new, v_new, alpha_new & drops loss!
    opt = torch.optim.AdamW(cluster.parameters(), lr=5e-2)
    h_m = key_m.view(1, 1, D).expand(1, 4, D).clone() + 0.05 * torch.randn(1, 4, D)
    target_m = h_m + 0.8 * torch.randn(1, 4, D)

    opt.zero_grad()
    loss0 = F.mse_loss(h_m + bank.layers["0"](h_m), target_m)
    loss0.backward()
    alpha_grad_s0 = float(cluster.alpha_new.grad.abs().item())
    assert alpha_grad_s0 > 1e-6, f"Expected positive step-0 grad on alpha_new, got {alpha_grad_s0}"
    opt.step()

    # Step 1: all three (u_new, v_new, alpha_new) must have strictly positive gradient norms!
    opt.zero_grad()
    loss1 = F.mse_loss(h_m + bank.layers["0"](h_m), target_m)
    loss1.backward()
    u_g = float(cluster.u_new.grad.norm().item())
    v_g = float(cluster.v_new.grad.norm().item())
    a_g = float(cluster.alpha_new.grad.abs().item())
    assert u_g > 1e-6 and v_g > 1e-6 and a_g > 1e-6, f"Expected positive grads, got u={u_g}, v={v_g}, a={a_g}"
    opt.step()

    for _ in range(25):
        opt.zero_grad()
        loss_k = F.mse_loss(h_m + bank.layers["0"](h_m), target_m)
        loss_k.backward()
        opt.step()
    assert float(loss_k.item()) < float(loss0.item()) * 0.5, f"Expected strong loss drop: {loss0.item():.4f} -> {loss_k.item():.4f}"
    print(f"[PASS] test_3_gradient_flow (orth_grad=0.0, step1 grads u={u_g:.4f}/v={v_g:.4f}/a={a_g:.4f}, loss {loss0.item():.4f}->{loss_k.item():.4f})")


def test_4_chunked_lm_head_backward_exact_parity() -> None:
    torch.manual_seed(4)
    L, D, V = 145, 32, 256  # Spans 3 uneven chunks at chunk_size=64 (64 + 64 + 17)
    lm_head = nn.Linear(D, V, bias=False)
    for p in lm_head.parameters():
        p.requires_grad_(False)
    h_base = torch.randn(L, D)
    targets = torch.randint(0, V, (L,), dtype=torch.long)

    # Full unchunked reference
    h_ref = h_base.clone().requires_grad_(True)
    loss_ref = F.cross_entropy(lm_head(h_ref), targets)
    loss_ref.backward()

    # 64-tok chunked backward
    ce_ch, grad_ch = chunked_lm_head_ce_backward(h_base, targets, lm_head, chunk_size=64, loss_scale=1.0)
    loss_diff = abs(ce_ch - float(loss_ref.item()))
    grad_diff = float((grad_ch - h_ref.grad).abs().max().item())
    assert loss_diff < 1e-6, f"Chunked CE mismatch: {loss_diff}"
    assert grad_diff < 1e-5, f"Chunked grad_h mismatch: {grad_diff}"
    print(f"[PASS] test_4_chunked_lm_head_backward (loss_diff={loss_diff:.2e}, max_grad_diff={grad_diff:.2e})")


def test_5_self_triggered_growth_policy() -> None:
    pol = SelfTriggeredGrowthPolicy(GrowthTriggerConfig(tau_grow_entropy=1.25, trigger_on_verifier_failure=True))
    d1 = pol.evaluate(mean_fork_entropy=0.40, verifier_passed=True, verified_solution_available=True, skill_id="ok")
    assert not d1.should_grow
    d2 = pol.evaluate(mean_fork_entropy=1.80, verifier_passed=True, verified_solution_available=True, skill_id="ent")
    assert d2.should_grow and "entropy_spike" in d2.reason
    d3 = pol.evaluate(mean_fork_entropy=0.35, verifier_passed=False, verified_solution_available=True, skill_id="ver")
    assert d3.should_grow and "verifier_caught_error" in d3.reason
    d4 = pol.evaluate(mean_fork_entropy=2.10, verifier_passed=False, verified_solution_available=False, skill_id="unver")
    assert not d4.should_grow
    print("[PASS] test_5_self_triggered_growth_policy (confident=False, entropy_spike=True, ver_fail=True, unverified=False)")


def test_6_kl_rollback_guard_and_3tier_tiny_qwen35() -> None:
    model = _make_mini_qwen35(seed=29)
    tok = _DummyTok()
    cfg = LivingBrainConfig(
        target_layers=(2, 3),
        full_attn_layers=(3,),
        tier2_svd_rank=4,
        tier2_svd_quant="int8",
        neuron_cfg=DynamicNeuronConfig(
            hidden_size=64,
            target_layers=(2, 3),
            default_k_new=4,
            tau_gate=0.55,
            gate_temp=20.0,
            kl_target=0.003,
            kl_rollback_threshold=0.005,
            beta_kl=1.0,
            lm_head_chunk_size=64,
        ),
    )
    brain = Qwen35LivingBrain(model, tok, cfg=cfg, kv_bank=None)

    # Register distinct anchor prompts & calibrate background mean
    anc_1 = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]], dtype=torch.long)
    anc_2 = torch.tensor([[20, 21, 22, 23, 24, 25, 26, 27]], dtype=torch.long)
    brain.calibrate_background([(anc_1, 0, 8), (anc_2, 0, 8)])
    brain.register_kl_anchors([anc_1, anc_2], top_k=32)

    # 6a. Tier 2 DeltaNet-SVD (r=4 INT8) episodic snapshot + recall on tiny Qwen3.5 hybrid cache!
    with torch.no_grad():
        brain.tier3_neurons.set_active(False)
        ep_out = model(input_ids=anc_1, use_cache=True)
        brain.tier3_neurons.set_active(True)
    ep_rec = brain.tier2_episodic.record_from_cache(
        "ep_test", ep_out.past_key_values, torch.randn(64), keep_kv=False, meta={"tag": "demo"}
    )
    assert ep_rec.slot.rank == 4 and ep_rec.slot.quant == "int8"
    assert brain.tier2_episodic.total_mb() > 0.0
    hits = brain.tier2_episodic.retrieve_top_k(ep_rec.key_vec, top_k=1)
    assert hits and hits[0][0] == "ep_test" and hits[0][1] > 0.99

    # 6b. Clean Tier 3 skill consolidation on a prompt distinct from anchors -> commits with KL <= 0.003!
    p_clean = [80, 81, 82, 83, 84, 85]
    c_clean = [90, 91, 92, 2]
    res_clean = brain.consolidate_skill_tier3(
        "clean_skill",
        [(p_clean, c_clean, 0, len(p_clean))],
        steps=12,
        lr=2e-2,
        tau_gate=0.65,
        enforce_kl_rollback=True,
    )
    assert not res_clean["rolled_back"], f"Clean distinct skill should NOT rollback: {res_clean}"
    assert res_clean["ce_after"] < res_clean["ce_before"], f"Expected CE drop: {res_clean}"
    assert res_clean["kl_final"] <= 0.003, f"Expected Law #25 KL <= 0.003, got {res_clean['kl_final']}"
    assert brain.tier3_neurons.num_clusters == 1

    # 6c. Poisoned update directly overlapping anchor prompt `anc_1` with beta_kl=0 & huge LR -> MUST trigger KL rollback!
    snap_count_before = brain.tier3_neurons.num_clusters
    poison_p = anc_1[0].tolist()
    poison_c = [120, 121, 122, 2]
    res_poison = brain.consolidate_skill_tier3(
        "poison_skill",
        [(poison_p, poison_c, 0, len(poison_p))],
        steps=15,
        lr=0.25,
        tau_gate=-1.0,  # Force gate open on anchor prompt to test KL rollback guard!
        beta_kl=0.0,
        loss_stop=0.0,
        enforce_kl_rollback=True,
    )
    assert res_poison["kl_after_raw"] > 0.005, f"Poison update should breach KL > 0.005: {res_poison}"
    assert res_poison["rolled_back"], f"Expected automatic KL rollback! {res_poison}"
    assert brain.tier3_neurons.num_clusters == snap_count_before, "Rollback must remove the poisoned cluster!"
    assert res_poison["kl_final"] <= 0.003, f"Post-rollback KL must return <= 0.003, got {res_poison['kl_final']}"
    print(
        f"[PASS] test_6_kl_rollback_and_3tier (clean CE {res_clean['ce_before']:.2f}->{res_clean['ce_after']:.2f}, "
        f"clean KL={res_clean['kl_final']:.6f}; poison raw_KL={res_poison['kl_after_raw']:.4f} -> ROLLED BACK -> KL={res_poison['kl_final']:.6f})"
    )


def test_7_save_load_roundtrip() -> None:
    torch.manual_seed(7)
    D = 40
    bank = DynamicGatedNeuronBank(
        DynamicNeuronConfig(hidden_size=D, target_layers=(2, 4), default_k_new=5, tau_gate=0.45, gate_temp=18.0)
    )
    bank.layers["2"].set_bg_mean(torch.randn(D) * 0.2)
    bank.layers["4"].set_bg_mean(torch.randn(D) * 0.2)
    for cid in ("alpha", "beta", "gamma"):
        bank.grow_cluster(cid, {2: torch.randn(D), 4: torch.randn(D)})
    with torch.no_grad():
        for lmod in bank.layers.values():
            for c in lmod.clusters:
                c.alpha_new.uniform_(0.5, 2.0)

    x = torch.randn(2, 7, D)
    bank.eval()
    with torch.no_grad():
        y2_orig = bank.layers["2"](x)
        y4_orig = bank.layers["4"](x)

    with tempfile.TemporaryDirectory() as td:
        ckpt_path = os.path.join(td, "living_neurons.pt")
        meta = bank.save(ckpt_path)
        assert meta["num_clusters"] == 3
        loaded = DynamicGatedNeuronBank.load(ckpt_path, device="cpu")
        assert loaded.num_clusters == 3
        assert loaded.cluster_ids() == ["alpha", "beta", "gamma"]
        with torch.no_grad():
            y2_load = loaded.layers["2"](x)
            y4_load = loaded.layers["4"](x)
        diff2 = float((y2_orig - y2_load).abs().max().item())
        diff4 = float((y4_orig - y4_load).abs().max().item())
        assert diff2 == 0.0 and diff4 == 0.0, f"Save/load drift: L2={diff2}, L4={diff4}"
    print(f"[PASS] test_7_save_load_roundtrip (exact 0.0 diff across 3 clusters x 2 layers, file={meta['file_mb']:.4f} MB)")


def test_8_novel_skill_suite_math_integrity() -> None:
    suite = build_novel_skill_transfer_suite()
    assert len(suite) == 6
    total_train = 0
    total_test = 0
    for fam in suite:
        fn = eval(fam["python_rule"])  # noqa: S307 (trusted static test lambdas)
        assert len(fam["train"]) == 3
        assert len(fam["test_unseen"]) == 4
        train_golds = set()
        for q_tr, a_tr, gold_tr in fam["train"]:
            assert f"\\boxed{{{gold_tr}}}" in a_tr
            train_golds.add(gold_tr)
            total_train += 1
        test_golds = set()
        for q_te, gold_te in fam["test_unseen"]:
            assert gold_te not in train_golds, f"Overlap in {fam['skill_id']}: {gold_te}"
            test_golds.add(gold_te)
            total_test += 1
        assert len(test_golds) == 4, f"Duplicate test answers in {fam['skill_id']}"
        # Spot-check python_rule against numeric arguments in each family's probe_q
        nums = [int(n) for n in re.findall(r"(?<![_\-\w])\d+", fam["probe_q"])]
        if fam["skill_id"] == "kravon_mod":
            # Exclude '19' from 'Kravon-19'
            nums = [int(re.search(r"KravonMod\((\d+)\)", fam["probe_q"]).group(1))]
        elif fam["skill_id"] == "myrka_fold":
            m = re.search(r"(\d+)\s*⊗_7\s*(\d+)", fam["probe_q"])
            nums = [int(m.group(1)), int(m.group(2))]
        elif fam["skill_id"] == "zelphir_op":
            m = re.search(r"(\d+)\s*⊕_3\s*(\d+)", fam["probe_q"])
            nums = [int(m.group(1)), int(m.group(2))]
        elif fam["skill_id"] == "dravin_step":
            m = re.search(r"DravinStep\((\d+)\)", fam["probe_q"])
            nums = [int(m.group(1))]
        elif fam["skill_id"] == "orlith_energy":
            m = re.search(r"E_orlith\((\d+),\s*(\d+)\)", fam["probe_q"])
            nums = [int(m.group(1)), int(m.group(2))]
        elif fam["skill_id"] == "veltar_unit":
            m = re.search(r"(\d+)\s+Veltars", fam["probe_q"])
            nums = [int(m.group(1))]
        assert str(fn(*nums)) == fam["probe_ans"], f"Probe mismatch for {fam['skill_id']}: {fn(*nums)} vs {fam['probe_ans']}"
    assert total_train == 18 and total_test == 24
    print(f"[PASS] test_8_novel_skill_suite_math_integrity (6 families, {total_train} train + {total_test} unseen transfer items verified!)")


if __name__ == "__main__":
    assert not torch.cuda.is_available(), "STRICT RULE VIOLATION: CUDA must be disabled for CPU unit tests!"
    test_1_live_growth_0_to_1_to_3_and_footprint()
    test_2_strict_zero_perturbation_on_orthogonal_inputs()
    test_3_positive_gradient_flow_and_zero_orth_grad()
    test_4_chunked_lm_head_backward_exact_parity()
    test_5_self_triggered_growth_policy()
    test_6_kl_rollback_guard_and_3tier_tiny_qwen35()
    test_7_save_load_roundtrip()
    test_8_novel_skill_suite_math_integrity()
    print("\nALL 8/8 TRACK B-3 (FRONTIER #2 LIVING 3-TIER BRAIN) CPU UNIT TESTS PASSED!")
