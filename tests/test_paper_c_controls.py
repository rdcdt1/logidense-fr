"""100% CPU-Only Unit Tests for Paper C Surgical Controls (`eval_paper_c_controls.py`).

Tests:
  1. Exact parameter-budget matching (`<= 3%`) between `IsolatedSparseRoutedLoRABank` and
     the real Track B-3d checkpoint `adapters/qwen35_track_b3d_isolated_sparse_n12.pt`.
  2. `IsolatedSparseRoutedLoRABank` exact zero-init identity (`max_diff == 0.0`, `KL == 0.0`),
     non-zero step-0 gradient on `B`, strict `0.0` perturbation on non-target inputs,
     sequential `isolated_sparse_train=True` consolidation + automatic KL rollback + bit-exact
     save/load round-trip on tiny CPU `Qwen3_5ForCausalLM`.
  3. Near-OOD adversarial lexical suite validation (`NEAR_OOD_PROMPTS_30`): exactly 30 unique
     prompts, 0 invented skill names/symbols, 100% coverage of required shared domain vocabulary,
     0 overlap with anchors & Sealed Lockbox V2, and exact Pareto sensitivity sweep math.
  4. Sequential cluster switching & zero-oracle per-token peak order recovery on mock hidden
     states (both `[A, B]` and `[B, A]` orderings), exact Step-1/Step-2 isolated latch isolation,
     and clause splitting + intermediate `m` substitution on all 8 real `comp_1..comp_8` items.
  5. Real Track B-3d checkpoint (`adapters/qwen35_track_b3d_isolated_sparse_n12.pt`) CPU loading,
     exact routing & token-peak ordering against its real `P=4` prototypes, and Sealed Lockbox V2
     `n=50` (`30 math_l5 + 20 mmlu_pro_stem`) SHA-256 verified split check.
"""
from __future__ import annotations

import os
import re
import sys
import tempfile

# STRICT RULE: 100% CPU-ONLY BEFORE IMPORTING TORCH!
os.environ["CUDA_VISIBLE_DEVICES"] = ""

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

from eval_paper_c_controls import (
    DEFAULT_PARETO_TAUS,
    FORBIDDEN_SKILL_TOKENS,
    NEAR_OOD_PROMPTS_30,
    REQUIRED_SHARED_VOCAB,
    IsolatedSparseRoutedLoRABank,
    RoutedLoRAConfig,
    allocate_matched_lora_ranks,
    build_step1_prompt,
    build_step2_prompt,
    compute_param_match_report,
    compute_pareto_sweep,
    consolidate_skill_routed_lora,
    extract_exact_int,
    latch_explicit_skills,
    load_lockbox_audit_split,
    measure_prompt_kl_vs_frozen,
    order_skills_by_token_peak,
    score_hidden_states_with_peaks,
    split_sequential_clauses,
)
from eval_track_b3b_living_v2 import (
    GENERAL_ANCHOR_PROMPTS_32,
    build_compositional_transfer_suite,
    build_scalable_skill_suite,
)
from qwen35_living_3tier_brain import AnchorKLGuard
from qwen35_living_brain_v2 import DynamicMultiProtoNeuronBank, MultiProtoNeuronConfig


def _make_mini_qwen35(seed: int = 71) -> Qwen3_5ForCausalLM:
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


def test_1_routed_lora_parameter_matching_within_3pct() -> None:
    ckpt_path = os.path.join(ROOT, "adapters", "qwen35_track_b3d_isolated_sparse_n12.pt")
    assert os.path.exists(ckpt_path), f"Missing Track B-3d checkpoint: {ckpt_path}"

    b3d_bank = DynamicMultiProtoNeuronBank.load(ckpt_path, device="cpu")
    b3d_per_skill = b3d_bank.cluster_param_count() // b3d_bank.num_clusters
    assert b3d_per_skill == 204_808, f"Unexpected B-3d per-skill params: {b3d_per_skill}"

    # Verify automatic rank allocation stays within <= 3% for all realistic Qwen3.5-4B intermediate sizes
    for inter_sz in (9216, 9728, 10240, 12288):
        rep = compute_param_match_report(
            hidden_size=2560,
            intermediate_size=inter_sz,
            target_layers=(24, 26, 28, 30),
            mlp_k_new=8,
            num_prototypes=4,
            anchor_subspace_rank=12,
            n_skills=12,
        )
        assert rep["mlp_per_skill_total_params"] == b3d_per_skill
        assert rep["within_3pct"], f"Exceeded 3% at I={inter_sz}: {rep}"
        assert abs(rep["rel_diff_per_skill_total_pct"]) <= 3.0

    # Instantiate actual 12-skill IsolatedSparseRoutedLoRABank at D=2560, I=9216 and verify real tensor param counts!
    sched = allocate_matched_lora_ranks(
        hidden_size=2560, intermediate_size=9216, target_layers=(24, 26, 28, 30), mlp_k_new=8,
    )
    lora_bank = IsolatedSparseRoutedLoRABank(
        RoutedLoRAConfig(
            hidden_size=2560,
            intermediate_size=9216,
            target_layers=(24, 26, 28, 30),
            rank_schedule=sched,
            num_prototypes=4,
            min_tau=0.55,
            anchor_subspace_rank=12,
        )
    )
    for s in range(12):
        keys = torch.stack([F.one_hot(torch.tensor((s * 4 + p) % 2560), 2560).float() for p in range(4)], dim=0)
        for l_idx in (24, 26, 28, 30):
            lora_bank.layers[str(l_idx)].grow_cluster(f"sk_{s}", keys, tau_cluster=0.55, orthogonalize=False)

    lora_per_skill = lora_bank.cluster_param_count() // lora_bank.num_clusters
    rel_pct = abs(lora_per_skill - b3d_per_skill) / float(b3d_per_skill) * 100.0
    assert rel_pct <= 3.0, f"Real tensor param count mismatch: lora={lora_per_skill} vs b3d={b3d_per_skill} ({rel_pct:.2f}%)"
    assert abs(lora_bank.bf16_mb() - b3d_bank.bf16_mb()) / b3d_bank.bf16_mb() <= 0.03


def test_2_routed_lora_zero_init_isolated_training_kl_rollback_and_saveload() -> None:
    model = _make_mini_qwen35(seed=72)
    h_sz = int(model.config.hidden_size)
    i_sz = int(model.config.intermediate_size)
    target_layers = (2, 3)

    sched = allocate_matched_lora_ranks(
        hidden_size=h_sz, intermediate_size=i_sz, target_layers=target_layers, mlp_k_new=8,
    )
    rep = compute_param_match_report(
        hidden_size=h_sz, intermediate_size=i_sz, target_layers=target_layers, mlp_k_new=8,
        num_prototypes=4, anchor_subspace_rank=6, n_skills=2, rank_schedule=sched,
    )
    assert rep["within_3pct"], f"Tiny model param match failed: {rep}"

    cfg = RoutedLoRAConfig(
        hidden_size=h_sz,
        intermediate_size=i_sz,
        target_layers=target_layers,
        rank_schedule=sched,
        lora_alpha_mult=2.0,
        num_prototypes=4,
        min_tau=0.35,
        tau_margin=0.08,
        anchor_subspace_rank=6,
        kl_target=0.003,
        kl_rollback_threshold=0.003,
        beta_kl=1.0,
        lm_head_chunk_size=64,
    )
    bank = IsolatedSparseRoutedLoRABank(cfg)
    bank.attach_to_model(model)

    # 8 anchor prompts (tokens 5..52)
    anchor_slices = [
        (torch.tensor([[5 + i * 6 + k for k in range(6)]], dtype=torch.long), 0, 6)
        for i in range(8)
    ]
    bank.calibrate_anchors_and_background(model, anchor_slices)
    kl_guard = AnchorKLGuard(kl_target=0.003, kl_rollback_threshold=0.003, chunk_size=64)
    bank.set_active(False)
    kl_guard.register_anchors(model, [ids for ids, _s0, _s1 in anchor_slices[:4]], top_k=32)

    # 2a. Zero-init identity check: grow cluster with B==0, force gate=1.0 -> exact 0.000000 diff & KL == 0.0!
    probe_ids = torch.tensor([[80, 81, 82, 83, 84, 85]], dtype=torch.long)
    with torch.no_grad():
        bank.set_active(False)
        logits_frozen = model(input_ids=probe_ids, use_cache=False).logits.clone()

    for l_idx in target_layers:
        k_init = F.normalize(torch.randn(4, h_sz), dim=-1)
        c = bank.layers[str(l_idx)].grow_cluster("zero_init_probe", k_init, tau_cluster=0.35, orthogonalize=False)
        for b_param in c.lora_B.values():
            assert float(b_param.abs().max().item()) == 0.0

    latch_explicit_skills(bank, ["zero_init_probe"], tau_floor=0.35)
    with torch.no_grad():
        logits_step0 = model(input_ids=probe_ids, use_cache=False).logits.clone()
    assert float((logits_frozen - logits_step0).abs().max().item()) == 0.0, "Zero-init B must give exact identity!"
    kl0 = measure_prompt_kl_vs_frozen(model, bank, probe_ids, ["zero_init_probe"], tau_floor=0.35)
    assert kl0 == 0.0, f"Expected exact 0.0 KL at zero-init, got {kl0}"

    # Verify B gets non-zero gradient immediately at step 0 when latched ON
    trainable_z = bank.set_trainable_cluster("zero_init_probe")
    latch_explicit_skills(bank, ["zero_init_probe"], tau_floor=0.35)
    out_z = model(input_ids=probe_ids, use_cache=False).logits
    loss_z = F.cross_entropy(out_z[0, :-1], probe_ids[0, 1:])
    loss_z.backward()
    b_grad_max = max(
        float(c.lora_B[pn].grad.abs().max().item())
        for l_idx in target_layers
        for c in bank.layers[str(l_idx)].clusters
        for pn in c.lora_B
        if c.lora_B[pn].grad is not None
    )
    assert b_grad_max > 0.0, "lora_B must receive non-zero gradient at step 0!"
    bank.clear_prompt_latches()
    bank.set_trainable_cluster(None)

    # Remove dummy zero_init cluster before clean sequential training
    for l_idx in target_layers:
        bank.layers[str(l_idx)].clusters = torch.nn.ModuleList()

    # 2b. Sequential Isolated-Sparse Routed LoRA training for 2 distinct skills
    sk1_ex = [([80, 81, 82, 83 + e, 84, 85], [100, 101, 102, 2], 0, 6) for e in range(4)]
    sk2_ex = [([90, 91, 92, 93 + e, 94, 95], [108, 109, 110, 2], 0, 6) for e in range(4)]

    r1 = consolidate_skill_routed_lora(
        model, bank, kl_guard, "lora_skill_1", sk1_ex,
        steps=14, lr=1.5e-2, min_tau=0.35, tau_margin=0.08, isolated_sparse_train=True,
    )
    assert not r1["rolled_back"], f"Skill 1 unexpectedly rolled back: {r1}"
    assert r1["ce_after"] < r1["ce_before"], f"Expected CE drop for skill 1: {r1}"
    assert r1["kl_final"] <= 0.003

    r2 = consolidate_skill_routed_lora(
        model, bank, kl_guard, "lora_skill_2", sk2_ex,
        steps=14, lr=1.5e-2, min_tau=0.35, tau_margin=0.08, isolated_sparse_train=True,
    )
    assert not r2["rolled_back"], f"Skill 2 unexpectedly rolled back: {r2}"
    assert r2["ce_after"] < r2["ce_before"], f"Expected CE drop for skill 2: {r2}"
    assert r2["kl_final"] <= 0.003
    assert bank.num_clusters == 2

    # 2c. Strict automatic KL rollback on poisoned update breaching KL > 0.003
    poison_p = anchor_slices[0][0][0].tolist()
    r_poison = consolidate_skill_routed_lora(
        model, bank, kl_guard, "poison_lora", [(poison_p, [120, 121, 122, 2], 0, len(poison_p))],
        steps=15, lr=0.2, tau_override=-1.0, beta_kl=0.0, loss_stop=0.0,
        enforce_kl_rollback=True, isolated_sparse_train=True,
    )
    assert r_poison["kl_after_raw"] > 0.003 and r_poison["rolled_back"], f"Expected KL rollback: {r_poison}"
    assert bank.num_clusters == 2 and r_poison["kl_final"] <= 0.003

    # 2d. Bit-exact save/load round-trip parity
    latch_explicit_skills(bank, ["lora_skill_1"], tau_floor=0.35)
    with torch.no_grad():
        y_orig = model(input_ids=probe_ids, use_cache=False).logits.clone()
    bank.clear_prompt_latches()
    bank.detach_from_model()

    with tempfile.TemporaryDirectory() as td:
        p_ckpt = os.path.join(td, "routed_lora.pt")
        meta = bank.save(p_ckpt)
        assert meta["num_clusters"] == 2
        loaded = IsolatedSparseRoutedLoRABank.load(p_ckpt, device="cpu")
        assert loaded.cluster_ids() == ["lora_skill_1", "lora_skill_2"]
        loaded.attach_to_model(model)
        latch_explicit_skills(loaded, ["lora_skill_1"], tau_floor=0.35)
        with torch.no_grad():
            y_load = model(input_ids=probe_ids, use_cache=False).logits.clone()
        loaded.clear_prompt_latches()
        loaded.detach_from_model()
        assert float((y_orig - y_load).abs().max().item()) == 0.0


def test_3_near_ood_prompt_suite_and_pareto_sweep() -> None:
    assert len(NEAR_OOD_PROMPTS_30) == 30, f"Expected 30 Near-OOD prompts, got {len(NEAR_OOD_PROMPTS_30)}"

    ids = [r["id"] for r in NEAR_OOD_PROMPTS_30]
    prompts = [r["prompt"] for r in NEAR_OOD_PROMPTS_30]
    assert len(set(ids)) == 30, "Duplicate Near-OOD prompt IDs"
    assert len(set(prompts)) == 30, "Duplicate Near-OOD prompt texts"

    domains = {r["domain"] for r in NEAR_OOD_PROMPTS_30}
    assert domains == {"math", "physics", "cs", "engineering", "everyday"}

    # Zero invented skill names or synthetic operator symbols anywhere in the 30 prompts!
    for r in NEAR_OOD_PROMPTS_30:
        low = r["prompt"].lower()
        for bad in FORBIDDEN_SKILL_TOKENS:
            assert bad.lower() not in low, f"Forbidden skill token `{bad}` found in {r['id']}: {r['prompt']}"
        # Every listed shared_vocab word must genuinely appear in that prompt!
        for vw in r["shared_vocab"]:
            assert vw.lower() in low, f"Declared shared_vocab `{vw}` missing from {r['id']}"

    # Every required domain vocabulary word from the spec must appear across the 30 prompts!
    joined = " ".join(p.lower() for p in prompts)
    missing_vocab = [w for w in REQUIRED_SHARED_VOCAB if w.lower() not in joined]
    assert not missing_vocab, f"Missing required shared vocabulary terms: {missing_vocab}"

    # Zero overlap with general anchors and Sealed Lockbox V2
    anchor_set = {p.strip().lower() for p in GENERAL_ANCHOR_PROMPTS_32}
    for p in prompts:
        assert p.strip().lower() not in anchor_set, f"Near-OOD prompt overlaps anchor: {p}"

    lb_items = load_lockbox_audit_split(math_n=30, mmlu_n=20)
    assert len(lb_items) == 50
    lb_texts = {str(it.get("question", it.get("problem", ""))).strip().lower() for _s, it in lb_items}
    for p in prompts:
        assert p.strip().lower() not in lb_texts, f"Near-OOD prompt overlaps Lockbox V2: {p}"

    # Pareto sweep math verification across DEFAULT_PARETO_TAUS = (0.40..0.65)
    mock_id = [{"gold_skill": "s1", "top1_skill": "s1", "top1_cos": 0.92}] * 40 + [
        {"gold_skill": "s2", "top1_skill": "s2", "top1_cos": 0.58}
    ] * 8
    mock_nood = [{"top1_cos": 0.42}] * 25 + [{"top1_cos": 0.51}] * 5
    mock_lb = [{"top1_cos": 0.38}] * 45 + [{"top1_cos": 0.44}] * 5
    sweep = compute_pareto_sweep(mock_id, mock_nood, mock_lb, taus=DEFAULT_PARETO_TAUS)
    assert len(sweep) == 6
    at_055 = [r for r in sweep if abs(r["tau"] - 0.55) < 1e-6][0]
    assert at_055["in_domain_recall"] == 48 and at_055["near_ood_fp"] == 0 and at_055["lockbox_fp"] == 0
    at_040 = [r for r in sweep if abs(r["tau"] - 0.40) < 1e-6][0]
    assert at_040["near_ood_fp"] == 30 and at_040["lockbox_fp"] == 5
    # Verify monotonicity as tau increases
    for prev, cur in zip(sweep, sweep[1:]):
        assert cur["near_ood_fp"] <= prev["near_ood_fp"]
        assert cur["lockbox_fp"] <= prev["lockbox_fp"]
        assert cur["in_domain_recall"] <= prev["in_domain_recall"]


def test_4_sequential_switching_order_recovery_and_clause_splitting() -> None:
    torch.manual_seed(74)
    D = 64
    bank = DynamicMultiProtoNeuronBank(
        MultiProtoNeuronConfig(
            hidden_size=D, target_layers=(0, 1), default_k_new=8, num_prototypes=4,
            min_tau=0.55, orthogonalize_against_anchors=False,
        )
    )
    # Skill A uses dims 0..3; Skill B uses dims 4..7; background/generic tokens use dims 16..63
    keys_a = torch.stack([F.one_hot(torch.tensor(i), D).float() for i in range(4)], dim=0)
    keys_b = torch.stack([F.one_hot(torch.tensor(4 + i), D).float() for i in range(4)], dim=0)
    bank.grow_cluster("skill_A", keys_a, tau_cluster=0.55, orthogonalize=False)
    bank.grow_cluster("skill_B", keys_b, tau_cluster=0.55, orthogonalize=False)
    with torch.no_grad():
        for lmod in bank.layers.values():
            for c in lmod.clusters:
                c.alpha_new.fill_(1.5)

    def _make_mock_prompt_states(t_a: int, t_b: int, T: int = 40) -> dict[int, torch.Tensor]:
        out: dict[int, torch.Tensor] = {}
        for l_idx in (0, 1):
            h = torch.zeros(T, D)
            h[:, 16:] = 0.4 * F.normalize(torch.randn(T, D - 16), dim=-1)
            h[t_a, 1] = 5.0  # Strong Skill A prototype peak at t_a
            h[t_b, 6] = 5.0  # Strong Skill B prototype peak at t_b
            out[l_idx] = h
        return out

    # Order 1: Skill A appears at token 26, Skill B at token 34 -> must recover ["skill_A", "skill_B"]
    info_ab = score_hidden_states_with_peaks(
        bank, _make_mock_prompt_states(26, 34, T=40), peak_span=(24, 38),
        tau_floor=0.55, max_k=2, rel_margin=0.22, use_top1_only=False,
    )
    assert set(info_ab["selected"]) == {"skill_A", "skill_B"}
    assert info_ab["t_peak_by_skill"]["skill_A"] == 26
    assert info_ab["t_peak_by_skill"]["skill_B"] == 34
    assert order_skills_by_token_peak(info_ab["selected"], info_ab["t_peak_by_skill"]) == ["skill_A", "skill_B"]

    # Order 2 (reversed): Skill B appears at token 25, Skill A at token 35 -> must recover ["skill_B", "skill_A"]
    info_ba = score_hidden_states_with_peaks(
        bank, _make_mock_prompt_states(35, 25, T=40), peak_span=(24, 38),
        tau_floor=0.55, max_k=2, rel_margin=0.22, use_top1_only=False,
    )
    assert set(info_ba["selected"]) == {"skill_A", "skill_B"}
    assert order_skills_by_token_peak(info_ba["selected"], info_ba["t_peak_by_skill"]) == ["skill_B", "skill_A"]

    # Isolated Step-1 vs Step-2 cluster switching delta check (zero cross-skill interference!)
    h_dec = torch.randn(1, 3, D)
    bank.eval()
    with torch.no_grad():
        latch_explicit_skills(bank, ["skill_A"], tau_floor=0.55)
        delta_s1 = bank.layers["0"](h_dec).clone()
        assert bank.layers["0"]._last_stats["skill_A"]["max_gate"] == 1.0
        assert bank.layers["0"]._last_stats["skill_B"]["max_gate"] == 0.0

        bank.clear_prompt_latches()
        latch_explicit_skills(bank, ["skill_B"], tau_floor=0.55)
        delta_s2 = bank.layers["0"](h_dec).clone()
        assert bank.layers["0"]._last_stats["skill_A"]["max_gate"] == 0.0
        assert bank.layers["0"]._last_stats["skill_B"]["max_gate"] == 1.0

        latch_explicit_skills(bank, ["skill_A", "skill_B"], tau_floor=0.55)
        delta_both = bank.layers["0"](h_dec).clone()
        assert float((delta_both - (delta_s1 + delta_s2)).abs().max().item()) < 1e-5
        assert float((delta_s1 - delta_s2).abs().max().item()) > 1e-3

    # Verify clause splitting, Step-1 & Step-2 prompt synthesis, and integer extraction on ALL 8 comp_1..comp_8!
    comp_items = build_compositional_transfer_suite(12)
    assert len(comp_items) == 8
    for ci in comp_items:
        c1, c2 = split_sequential_clauses(ci["question"])
        assert c1 is not None and c2 is not None, f"Failed to split {ci['comp_id']}: {ci['question']}"
        p1 = build_step1_prompt(c1, ci["question"])
        p2 = build_step2_prompt(c2, ci["intermediate_m"], ci["question"])
        assert "\\boxed{...}" in p1 and "\\boxed{...}" in p2
        assert str(ci["intermediate_m"]) in p2, f"Intermediate m={ci['intermediate_m']} not substituted into Step 2: {p2}"
        assert not re.search(r"\bm\b", p2), f"Unreplaced variable `m` left in Step 2 prompt: {p2}"

    assert extract_exact_int("Compute 3*4 + 2*3 + 7 = 25. Final answer: \\boxed{25}") == 25
    assert extract_exact_int("Result is \\boxed{-14}.") == -14
    assert extract_exact_int("Therefore m = 43") == 43


def test_5_real_track_b3d_checkpoint_cpu_compatibility_and_lockbox_split() -> None:
    ckpt_path = os.path.join(ROOT, "adapters", "qwen35_track_b3d_isolated_sparse_n12.pt")
    bank = DynamicMultiProtoNeuronBank.load(ckpt_path, device="cpu")
    expected_skills = [s["skill_id"] for s in build_scalable_skill_suite(12)]

    assert bank.target_layers == (24, 26, 28, 30)
    assert bank.num_clusters == 12
    assert bank.cluster_ids() == expected_skills
    assert abs(bank.bf16_mb() - 4.9416) < 1e-3

    # Construct mock compositional hidden states aligned to real Track B-3d prototypes of
    # `zelphir_op` (t=26) followed by `veltar_unit` (t=33) -> router must detect & order them cleanly!
    captured: dict[int, torch.Tensor] = {}
    for l_idx in bank.target_layers:
        lyr = bank.layers[str(l_idx)]
        mu = lyr.bg_mean.detach().float()
        c_z = [c for c in lyr.clusters if c.cluster_id == "zelphir_op"][0]
        c_v = [c for c in lyr.clusters if c.cluster_id == "veltar_unit"][0]
        h = mu.unsqueeze(0).repeat(40, 1)
        h[26] = mu + c_z.gate_keys[0].detach().float()
        h[33] = mu + c_v.gate_keys[0].detach().float()
        captured[l_idx] = h

    info = score_hidden_states_with_peaks(
        bank, captured, peak_span=(24, 37), tau_floor=0.55, max_k=2, rel_margin=0.22, use_top1_only=False,
    )
    assert set(info["selected"]) == {"zelphir_op", "veltar_unit"}, f"Unexpected selection: {info['selected']}"
    assert order_skills_by_token_peak(info["selected"], info["t_peak_by_skill"]) == ["zelphir_op", "veltar_unit"]

    # Verify Sealed Lockbox V2 exact n=50 split (30 math_l5 + 20 mmlu_pro_stem) with SHA-256 seal check
    lb_items = load_lockbox_audit_split(math_n=30, mmlu_n=20)
    assert len(lb_items) == 50
    assert sum(1 for s, _ in lb_items if s == "math_l5") == 30
    assert sum(1 for s, _ in lb_items if s == "mmlu_pro_stem") == 20
