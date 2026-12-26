"""100% CPU-Only Unit Tests for Overnight Stages N-3 & N-7 (`qwen35_living_brain_v2.py` + `eval_track_b3b_living_v2.py`).

Tests:
  1. `MultiProtoGatedCluster` adaptive `tau_cluster = max(min_tau, max_anchor_cos + margin)` calibration
     + exact `Qwen3.5-4B` (`D=2560, 4 layers, k_new=8, P=4`) BF16 footprint at 12 & 24 skills.
  2. `max_p` cosine firing on shifted phrasings (proving multi-prototype fires where single centroid misses!).
  3. Strict `0.000` perturbation AND `0.000` gradient on orthogonal & anchor inputs (even with huge non-zero weights).
  4. 2-cluster simultaneous cooperative firing (compositional test: `A` alone, `B` alone, `A+B` -> `delta_AB == delta_A + delta_B`).
  5. End-to-end `Qwen35LivingBrainV2` on tiny CPU `Qwen3_5ForCausalLM`:
     - Anchor subspace calibration + clean Tier-3 growth (`KL <= 0.003`)
     - Interleaved distractor turn (`0` false activations)
     - Strict automatic KL rollback when poisoned update breaches `KL > 0.003`!
  6. Save / Load round-trip bit-exact parity (`0.0` diff, preserving `[P, D]` prototypes & per-cluster `tau_cluster`).
  7. 24-Skill Suite (`24 × 9 = 216` items) + 8 Compositional Items (at both `n=12` and `n=24`) + 32 Lockbox-disjoint
     anchors exact mathematical & disjointness verification!
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

# STRICT RULE: 100% CPU-ONLY BEFORE IMPORTING TORCH! ("-1" masks CUDA on Windows & Linux)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in reversed((
    ROOT,
    os.path.join(ROOT, "research_archive", "scripts"),
    os.path.join(ROOT, "research_archive", "misc"),
    os.path.join(ROOT, "paper_a", "code"),
)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from eval_track_b3b_living_v2 import (
    GENERAL_ANCHOR_PROMPTS_32,
    INTERLEAVED_DISTRACTOR_PROMPTS,
    LOCKBOX_JSONL,
    build_compositional_transfer_suite,
    build_scalable_skill_suite,
)
from qwen35_living_brain_v2 import (
    DynamicMultiProtoNeuronBank,
    LivingBrainV2Config,
    MultiProtoGatedCluster,
    MultiProtoNeuronConfig,
    Qwen35LivingBrainV2,
)


class _DummyTok:
    eos_token_id = 2

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(x)) for x in ids)


def _make_mini_qwen35(seed: int = 41) -> Qwen3_5ForCausalLM:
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


def test_1_adaptive_tau_calibration_and_footprint_12_24() -> None:
    torch.manual_seed(11)
    D = 64
    bank = DynamicMultiProtoNeuronBank(
        MultiProtoNeuronConfig(
            hidden_size=D,
            target_layers=(0,),
            default_k_new=8,
            num_prototypes=4,
            min_tau=0.35,
            tau_margin=0.08,
            orthogonalize_against_anchors=False,
        )
    )
    lmod = bank.layers["0"]

    # Case 1A: 32 anchor probes live strictly in dims 16..63, cluster keys live in dims 0..3 -> max_anchor_cos == 0.0 -> tau == min_tau (0.35)
    anchors_orth = torch.zeros(32, D)
    anchors_orth[:, 16:] = torch.randn(32, D - 16)
    lmod.fit_anchor_calibration([anchors_orth[i : i + 1] for i in range(32)])
    keys_a = torch.stack([F.one_hot(torch.tensor(i), D).float() for i in range(4)], dim=0)
    c_a = lmod.grow_cluster("orth_skill", keys_a)
    assert abs(c_a.tau_value - 0.35) < 1e-5, f"Expected min_tau=0.35, got {c_a.tau_value}"

    # Case 1B: One anchor has controlled overlap ~0.42 with prototype 0 -> tau must adapt upward to ~0.50 (0.42 + 0.08)!
    anchors_overlap = anchors_orth.clone()
    mu = anchors_overlap.mean(dim=0)
    # Build a vector centered at mu with exact cosine ~0.42 along e_0
    e0 = F.one_hot(torch.tensor(0), D).float()
    e20 = F.one_hot(torch.tensor(20), D).float()
    v_leak = mu + 0.42 * e0 + (1.0 - 0.42 ** 2) ** 0.5 * e20
    anchors_overlap[0] = v_leak
    lmod.fit_anchor_calibration([anchors_overlap[i : i + 1] for i in range(32)])
    c_b = lmod.grow_cluster("adaptive_skill", keys_a)
    max_anc_cos = c_b.meta["max_anchor_cos"]
    assert max_anc_cos > 0.35, f"Expected anchor overlap > 0.35, got {max_anc_cos}"
    assert abs(c_b.tau_value - (max_anc_cos + 0.08)) < 1e-3, (
        f"Expected tau_cluster == max_anchor_cos + 0.08 ({max_anc_cos + 0.08:.4f}), got {c_b.tau_value:.4f}"
    )
    # Verify ALL 32 anchors produce exact 0.0 gate on c_b!
    with torch.no_grad():
        gate_anc, _ = c_b.compute_gate(anchors_overlap - lmod.bg_mean.unsqueeze(0))
        assert float(gate_anc.max().item()) == 0.0, f"Anchor leaked through adaptive tau: {gate_anc.max().item()}"

    # Exact Qwen3.5-4B footprint at 12 skills & 24 skills (`D=2560, 4 layers, k_new=8, P=4`)
    q35_12 = DynamicMultiProtoNeuronBank(
        MultiProtoNeuronConfig(hidden_size=2560, target_layers=(24, 26, 28, 30), default_k_new=8, num_prototypes=4)
    )
    for s in range(12):
        ks = torch.stack([F.one_hot(torch.tensor((s * 4 + p) % 2560), 2560).float() for p in range(4)], dim=0)
        q35_12.grow_cluster(f"s{s}", ks, tau_cluster=0.45, orthogonalize=False)
    mb_12 = q35_12.bf16_mb()
    mb_12_clusters = q35_12.clusters_bf16_mb()
    assert q35_12.num_clusters == 12 and mb_12 < 5.2

    q35_24 = DynamicMultiProtoNeuronBank(
        MultiProtoNeuronConfig(hidden_size=2560, target_layers=(24, 26, 28, 30), default_k_new=8, num_prototypes=4)
    )
    for s in range(24):
        ks = torch.stack([F.one_hot(torch.tensor((s * 4 + p) % 2560), 2560).float() for p in range(4)], dim=0)
        q35_24.grow_cluster(f"s{s}", ks, tau_cluster=0.45, orthogonalize=False)
    mb_24 = q35_24.bf16_mb()
    mb_24_clusters = q35_24.clusters_bf16_mb()
    assert q35_24.num_clusters == 24 and mb_24 < 10.0

    print(
        f"[PASS] test_1_adaptive_tau_and_footprint (orth_tau={c_a.tau_value:.3f}, adapted_tau={c_b.tau_value:.3f} > anc={max_anc_cos:.3f}; "
        f"12-skill={mb_12:.4f} MB [{mb_12_clusters:.4f} MB clusters], 24-skill={mb_24:.4f} MB [{mb_24_clusters:.4f} MB clusters])"
    )


def test_2_max_p_cosine_firing_on_shifted_phrasings() -> None:
    torch.manual_seed(22)
    D = 64
    # 4 orthogonal phrasing prototypes e0..e3
    protos = torch.stack([F.one_hot(torch.tensor(i), D).float() for i in range(4)], dim=0)  # [4, D]
    single_centroid = F.normalize(protos.mean(dim=0), dim=-1)  # cos(e_i, centroid) == 0.50!

    # Threshold tau=0.60: single centroid misses ALL 4 shifted phrasings (0.50 < 0.60),
    # while MultiProtoGatedCluster hits 4/4 via max_p cos (cos ~ 0.95 >> 0.60)!
    cluster = MultiProtoGatedCluster("shifted_skill", D, k_new=8, gate_keys=protos, tau_cluster=0.60, gate_temp=20.0)
    with torch.no_grad():
        cluster.alpha_new.fill_(2.0)

    bg = torch.zeros(D)
    for p_idx in range(4):
        # Shifted test phrasing aligned with prototype p_idx + small orthogonal noise
        noise = torch.zeros(D)
        noise[20:] = 0.25 * F.normalize(torch.randn(D - 20), dim=-1)
        h_test = F.normalize(protos[p_idx] + noise, dim=-1).view(1, 1, D)

        centroid_cos = float(torch.dot(h_test.view(-1), single_centroid).item())
        assert centroid_cos < 0.55, f"Single centroid should miss shifted phrasing, got {centroid_cos}"

        delta, gate, cos_max = cluster(h_test, bg)
        assert float(cos_max.item()) > 0.90, f"Expected max_p cos > 0.90, got {cos_max.item()}"
        assert float(gate.item()) > 0.95, f"Expected strong gate activation, got {gate.item()}"
        assert float(delta.abs().max().item()) > 1e-3
    print("[PASS] test_2_max_p_cosine_shifted_phrasings (single centroid cos<0.55 missed; MultiProto max_p cos>0.90 fired 4/4!)")


def test_3_strict_zero_perturbation_on_orthogonal_and_anchor_inputs() -> None:
    torch.manual_seed(33)
    D = 64
    bank = DynamicMultiProtoNeuronBank(
        MultiProtoNeuronConfig(
            hidden_size=D,
            target_layers=(0, 1),
            default_k_new=8,
            num_prototypes=4,
            min_tau=0.35,
            tau_margin=0.08,
            anchor_subspace_rank=8,
        )
    )

    # 32 general anchors spanning dims 16..63
    anchors = [torch.cat([torch.zeros(4, 16), torch.randn(4, D - 16)], dim=-1) for _ in range(32)]
    for lid in ("0", "1"):
        bank.layers[lid].fit_anchor_calibration(anchors)

    # Grow 3 skill clusters in dims 0..11 via calibrated prototype extraction
    for s_idx in range(3):
        cands_by_layer = {}
        for l_i in (0, 1):
            ex_list = []
            for e in range(5):
                toks = torch.zeros(6, D)
                # Shared generic tokens in dims 16..63 + skill-unique tokens in dims (4*s_idx .. 4*s_idx+3)
                toks[:, 16:] = 0.2 * torch.randn(6, D - 16)
                for p in range(4):
                    toks[p, s_idx * 4 + p] = 3.0 + 0.1 * e
                ex_list.append(toks)
            cands_by_layer[l_i] = ex_list
        bank.grow_calibrated_cluster(f"skill_{s_idx}", cands_by_layer)

    # Inflate weights so ANY gate leak would cause huge perturbation!
    with torch.no_grad():
        for lmod in bank.layers.values():
            for c in lmod.clusters:
                c.alpha_new.fill_(6.0)
                c.u_new.normal_(0.0, 1.0)
                c.v_new.normal_(0.0, 1.0)

    # 3a. Exact 0.000 perturbation on ALL 32 anchor inputs (eval mode)
    bank.eval()
    with torch.no_grad():
        for anc_mat in anchors:
            h_a = anc_mat.unsqueeze(0)  # [1, 4, D]
            for lid in ("0", "1"):
                delta_a = bank.layers[lid](h_a)
                assert float(delta_a.abs().max().item()) == 0.0, "Non-zero leak on anchor input!"

    # 3b. Exact 0.000 perturbation AND exact 0.000 gradient on strictly orthogonal inputs!
    h_orth = torch.zeros(2, 8, D)
    h_orth[..., 24:] = torch.randn(2, 8, D - 24)
    bank.train()
    for p in bank.parameters():
        p.requires_grad_(True)
        p.grad = None
    out_o = h_orth + bank.layers["0"](h_orth)
    assert float((out_o - h_orth).abs().max().item()) == 0.0
    loss_o = F.mse_loss(out_o, torch.randn_like(out_o))
    loss_o.backward()
    for pname, p in bank.layers["0"].named_parameters():
        gmax = 0.0 if p.grad is None else float(p.grad.abs().max().item())
        assert gmax == 0.0, f"Expected 0.0 grad on orthogonal input for {pname}, got {gmax}"
    print("[PASS] test_3_strict_zero_perturbation (0.000 perturbation on all 32 anchors & orthogonal inputs; 0.000 grad)")


def test_4_two_cluster_simultaneous_cooperative_firing_compositional() -> None:
    torch.manual_seed(44)
    D = 64
    bank = DynamicMultiProtoNeuronBank(
        MultiProtoNeuronConfig(
            hidden_size=D,
            target_layers=(0,),
            default_k_new=8,
            num_prototypes=4,
            min_tau=0.35,
            tau_margin=0.08,
        )
    )
    lmod = bank.layers["0"]
    anchors = [torch.cat([torch.zeros(5, 16), torch.randn(5, D - 16)], dim=-1) for _ in range(32)]
    lmod.fit_anchor_calibration(anchors)

    # Skill A uses dims 0..3; Skill B uses dims 4..7
    keys_a = torch.stack([F.one_hot(torch.tensor(i), D).float() for i in range(4)], dim=0)
    keys_b = torch.stack([F.one_hot(torch.tensor(4 + i), D).float() for i in range(4)], dim=0)
    c_a = lmod.grow_cluster("zelphir_op", keys_a)
    c_b = lmod.grow_cluster("veltar_unit", keys_b)

    with torch.no_grad():
        c_a.alpha_new.fill_(1.5)
        c_b.alpha_new.fill_(1.8)

    # Prompt A (only zelphir_op tokens), Prompt B (only veltar_unit tokens), Prompt AB (BOTH tokens!)
    tok_generic = torch.cat([torch.zeros(2, 16), 0.3 * torch.randn(2, D - 16)], dim=-1)
    tok_a = (F.one_hot(torch.tensor(1), D).float() * 4.0).unsqueeze(0)
    tok_b = (F.one_hot(torch.tensor(6), D).float() * 4.0).unsqueeze(0)

    prompt_a = torch.cat([tok_generic, tok_a], dim=0)
    prompt_b = torch.cat([tok_generic, tok_b], dim=0)
    prompt_ab = torch.cat([tok_generic, tok_a, tok_b], dim=0)
    h_decode = torch.randn(1, 3, D)

    bank.eval()
    with torch.no_grad():
        s_a = lmod.latch_prompt_states(prompt_a)
        assert s_a["zelphir_op"][0] > 0.9 and s_a["veltar_unit"][0] == 0.0
        delta_a = lmod(h_decode).clone()

        s_b = lmod.latch_prompt_states(prompt_b)
        assert s_b["zelphir_op"][0] == 0.0 and s_b["veltar_unit"][0] > 0.9
        delta_b = lmod(h_decode).clone()

        s_ab = lmod.latch_prompt_states(prompt_ab)
        assert s_ab["zelphir_op"][0] > 0.9 and s_ab["veltar_unit"][0] > 0.9, (
            f"Expected BOTH clusters to fire cooperatively on compositional prompt: {s_ab}"
        )
        delta_ab = lmod(h_decode).clone()
        lmod.clear_prompt_latch()

    coop_err = float((delta_ab - (delta_a + delta_b)).abs().max().item())
    assert coop_err < 1e-5, f"Expected exact additive cooperative firing, got diff={coop_err}"
    print(
        f"[PASS] test_4_compositional_cooperative_firing (A-only, B-only, A+B both fired: "
        f"g_A={s_ab['zelphir_op'][0]:.3f}, g_B={s_ab['veltar_unit'][0]:.3f}, additive_diff={coop_err:.2e})"
    )


def test_5_end2end_tiny_qwen35_v2_growth_distractors_and_kl_rollback() -> None:
    model = _make_mini_qwen35(seed=55)
    tok = _DummyTok()
    cfg = LivingBrainV2Config(
        target_layers=(2, 3),
        full_attn_layers=(3,),
        tier2_svd_rank=4,
        tier2_svd_quant="int8",
        neuron_cfg=MultiProtoNeuronConfig(
            hidden_size=64,
            target_layers=(2, 3),
            default_k_new=8,
            num_prototypes=4,
            min_tau=0.35,
            tau_margin=0.08,
            anchor_subspace_rank=6,
            kl_target=0.003,
            kl_rollback_threshold=0.003,
            beta_kl=1.0,
            lm_head_chunk_size=64,
        ),
    )
    brain = Qwen35LivingBrainV2(model, tok, cfg=cfg, kv_bank=None)

    # 8 distinct general anchor prompts (tokens 5..52)
    anchor_slices = [
        (torch.tensor([[5 + i * 6 + k for k in range(6)]], dtype=torch.long), 0, 6)
        for i in range(8)
    ]
    cal = brain.calibrate_anchors(anchor_slices, kl_anchor_count=4, top_k=32)
    assert cal["n_calibration_anchors"] == 8 and cal["n_kl_anchors"] == 4

    # 5a. Clean Tier-3 consolidation on distinct skill tokens (80..95) -> commits with KL <= 0.003!
    train_examples = [
        ([80, 81, 82, 83 + e, 84, 85], [100, 101, 102, 2], 0, 6)
        for e in range(5)
    ]
    res_clean = brain.consolidate_skill_tier3(
        "clean_v2_skill",
        train_examples,
        steps=14,
        lr=2e-2,
        enforce_kl_rollback=True,
    )
    assert not res_clean["rolled_back"], f"Clean skill should commit: {res_clean}"
    assert res_clean["ce_after"] < res_clean["ce_before"], f"Expected CE drop: {res_clean}"
    assert res_clean["kl_final"] <= 0.003, f"Expected KL <= 0.003, got {res_clean['kl_final']}"
    assert brain.tier3_neurons.num_clusters == 1

    # 5b. Interleaved distractor turn on anchor-like tokens -> 0 false activations!
    dist_res = brain.run_distractor_turn(
        "d01", anchor_slices[0][0], max_new_tokens=6, content_start=0, content_end=6,
    )
    assert dist_res["false_activations"] == 0, f"Unexpected distractor false activation: {dist_res}"

    # 5c. Poisoned overlapping update breaching KL > 0.003 -> strict automatic KL rollback!
    poison_p = anchor_slices[0][0][0].tolist()
    res_poison = brain.consolidate_skill_tier3(
        "poison_v2_skill",
        [(poison_p, [120, 121, 122, 2], 0, len(poison_p))],
        steps=15,
        lr=0.25,
        tau_override=-1.0,  # Force gate open on anchor prompt to test strict KL > 0.003 rollback!
        beta_kl=0.0,
        loss_stop=0.0,
        enforce_kl_rollback=True,
    )
    assert res_poison["kl_after_raw"] > 0.003, f"Expected poison to breach KL > 0.003: {res_poison}"
    assert res_poison["rolled_back"], f"Expected automatic KL rollback on > 0.003: {res_poison}"
    assert brain.tier3_neurons.num_clusters == 1, "Rollback must remove poisoned cluster!"
    assert res_poison["kl_final"] <= 0.003
    print(
        f"[PASS] test_5_end2end_tiny_qwen35_v2 (clean CE {res_clean['ce_before']:.2f}->{res_clean['ce_after']:.2f}, "
        f"tau={res_clean['tau_cluster_mean']:.3f}, KL={res_clean['kl_final']:.6f}; distractor FP=0; "
        f"poison raw_KL={res_poison['kl_after_raw']:.4f} -> ROLLED BACK -> KL={res_poison['kl_final']:.6f})"
    )


def test_6_save_load_roundtrip_bit_exact() -> None:
    torch.manual_seed(66)
    D = 48
    bank = DynamicMultiProtoNeuronBank(
        MultiProtoNeuronConfig(
            hidden_size=D,
            target_layers=(2, 4),
            default_k_new=8,
            num_prototypes=4,
            min_tau=0.35,
            tau_margin=0.08,
            anchor_subspace_rank=6,
        )
    )
    for lid in ("2", "4"):
        bank.layers[lid].fit_anchor_calibration([torch.randn(5, D) * 0.2 for _ in range(10)])

    for idx, cid in enumerate(("alpha", "beta", "gamma")):
        bank.grow_cluster(
            cid,
            {2: torch.randn(4, D), 4: torch.randn(4, D)},
            tau_cluster=0.38 + 0.05 * idx,
            orthogonalize=False,
        )
    with torch.no_grad():
        for lmod in bank.layers.values():
            for c in lmod.clusters:
                c.alpha_new.uniform_(0.5, 2.0)

    x = torch.randn(2, 7, D)
    bank.eval()
    with torch.no_grad():
        y2_orig = bank.layers["2"](x)
        y4_orig = bank.layers["4"](x)
        taus_orig = bank.tau_summary()

    with tempfile.TemporaryDirectory() as td:
        ckpt_path = os.path.join(td, "living_v2_neurons.pt")
        meta = bank.save(ckpt_path)
        assert meta["num_clusters"] == 3
        loaded = DynamicMultiProtoNeuronBank.load(ckpt_path, device="cpu")
        assert loaded.num_clusters == 3
        assert loaded.cluster_ids() == ["alpha", "beta", "gamma"]
        assert loaded.tau_summary() == taus_orig
        with torch.no_grad():
            y2_load = loaded.layers["2"](x)
            y4_load = loaded.layers["4"](x)
        diff2 = float((y2_orig - y2_load).abs().max().item())
        diff4 = float((y4_orig - y4_load).abs().max().item())
        assert diff2 == 0.0 and diff4 == 0.0, f"Save/load drift: L2={diff2}, L4={diff4}"
    print(f"[PASS] test_6_save_load_roundtrip (exact 0.0 diff, P=4 prototypes & adaptive taus preserved, file={meta['file_mb']:.4f} MB)")


def test_7_24skill_suite_and_compositional_math_integrity() -> None:
    suite_24 = build_scalable_skill_suite(24)
    assert len(suite_24) == 24
    seen_ids: set[str] = set()
    total_train = 0
    total_test = 0

    for fam in suite_24:
        sid = fam["skill_id"]
        assert sid not in seen_ids, f"Duplicate skill_id: {sid}"
        seen_ids.add(sid)
        fn = eval(fam["python_rule"])  # noqa: S307 (verified static test lambdas)
        assert len(fam["train"]) == 5 and len(fam["train_args"]) == 5
        assert len(fam["test_unseen"]) == 4 and len(fam["test_args"]) == 4

        train_inputs = set()
        train_golds = set()
        for (q_tr, a_tr, gold_tr), t_args in zip(fam["train"], fam["train_args"]):
            expected = str(fn(*t_args))
            assert gold_tr == expected, f"Train math error in {sid}({t_args}): {gold_tr} != {expected}"
            assert f"\\boxed{{{gold_tr}}}" in a_tr, f"Missing boxed gold in {sid}: {a_tr}"
            train_inputs.add(tuple(t_args))
            train_golds.add(gold_tr)
            total_train += 1
        assert len(train_inputs) == 5, f"Duplicate train inputs in {sid}"

        test_inputs = set()
        test_golds = set()
        for (q_te, gold_te), te_args in zip(fam["test_unseen"], fam["test_args"]):
            expected = str(fn(*te_args))
            assert gold_te == expected, f"Test math error in {sid}({te_args}): {gold_te} != {expected}"
            assert tuple(te_args) not in train_inputs, f"Input leak in {sid}: {te_args}"
            assert gold_te not in train_golds, f"Answer leak in {sid}: {gold_te} in {train_golds}"
            test_inputs.add(tuple(te_args))
            test_golds.add(gold_te)
            total_test += 1
        assert len(test_inputs) == 4, f"Duplicate test inputs in {sid}"
        assert len(test_golds) == 4, f"Duplicate test answers in {sid}"
        assert str(fn(*fam["probe_args"])) == fam["probe_ans"]

    assert total_train == 120 and total_test == 96 and (total_train + total_test) == 216

    # Verify Stage N-3 (12-skill) and Stage N-7 (24-skill) compositional suites (8 items each!)
    fns_24 = {f["skill_id"]: eval(f["python_rule"]) for f in suite_24}  # noqa: S307
    for n_sk in (12, 24):
        active_ids = {f["skill_id"] for f in build_scalable_skill_suite(n_sk)}
        comp = build_compositional_transfer_suite(n_sk)
        assert len(comp) == 8, f"Expected 8 compositional items at n_skills={n_sk}, got {len(comp)}"
        for it in comp:
            sa, sb = it["skill_a"], it["skill_b"]
            assert sa in active_ids and sb in active_ids and sa != sb
            m_exp = int(fns_24[sa](*it["args_a"]))
            g_exp = str(int(fns_24[sb](m_exp)))
            assert it["intermediate_m"] == m_exp, f"Comp {it['comp_id']} m mismatch: {it['intermediate_m']} != {m_exp}"
            assert it["gold"] == g_exp, f"Comp {it['comp_id']} gold mismatch: {it['gold']} != {g_exp}"

    # Verify 32 anchors & 24 distractors + strict Lockbox V2 disjointness
    assert len(GENERAL_ANCHOR_PROMPTS_32) == 32
    assert len(set(GENERAL_ANCHOR_PROMPTS_32)) == 32
    assert len(INTERLEAVED_DISTRACTOR_PROMPTS) == 24
    if os.path.exists(LOCKBOX_JSONL):
        lb_texts = set()
        with open(LOCKBOX_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    for k in ("question", "prompt", "problem"):
                        if rec.get(k):
                            lb_texts.add(str(rec[k]).strip().lower()[:100])
        for p in GENERAL_ANCHOR_PROMPTS_32:
            assert p.strip().lower()[:100] not in lb_texts, f"Anchor overlapped Lockbox V2: {p}"

    print(
        f"[PASS] test_7_24skill_and_compositional_math_integrity "
        f"(24 skills x 9 = 216 items verified, 8+8 compositional items verified, 32 Lockbox-disjoint anchors + 24 distractors!)"
    )


if __name__ == "__main__":
    assert not torch.cuda.is_available(), "STRICT RULE VIOLATION: CUDA must be disabled for CPU unit tests!"
    test_1_adaptive_tau_calibration_and_footprint_12_24()
    test_2_max_p_cosine_firing_on_shifted_phrasings()
    test_3_strict_zero_perturbation_on_orthogonal_and_anchor_inputs()
    test_4_two_cluster_simultaneous_cooperative_firing_compositional()
    test_5_end2end_tiny_qwen35_v2_growth_distractors_and_kl_rollback()
    test_6_save_load_roundtrip_bit_exact()
    test_7_24skill_suite_and_compositional_math_integrity()
    print("\nALL 7/7 TRACK B-3b / B-6 (LIVING BRAIN V2) CPU UNIT TESTS PASSED!")
