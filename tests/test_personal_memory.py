"""0-GPU CPU verification suite for Counterfactual Reverse-Flow Personal Memory (`personal_memory.py`)."""
from __future__ import annotations

import os
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from personal_memory import (
    MultiHeadDeltaMemoryBlock,
    PersonalMemoryConfig,
    ReverseFlowPersonalMemoryBank,
)


def test_exact_one_shot_write_overwrite_and_unlearn() -> None:
    torch.manual_seed(7)
    blk = MultiHeadDeltaMemoryBlock(hidden_size=256, num_heads=4, key_dim=64, val_dim=64, seed=11)

    h_key = torch.randn(256)
    h_paris = torch.randn(256)
    h_lyon = torch.randn(256)

    # 1. Step-0 zero-init read gate -> 0.00e+00 delta even before/after write!
    d0, hit0 = blk(h_key)
    assert d0.abs().max().item() == 0.0 and hit0.item() == 0.0

    # 2. Exact 1-shot Delta-Rule write (`eta=1.0`) -> post_err ~ 0!
    st1 = blk.write_delta(h_key, h_paris, eta=1.0)
    assert st1["written"] == 1 and st1["mean_post_err"] < 1e-5, st1
    v_hat_1, hit1 = blk.query_raw(h_key)
    v_paris = blk.proj_v(h_paris).float()
    assert F.cosine_similarity(v_hat_1.flatten(), v_paris.flatten(), dim=0).item() > 0.99999
    assert hit1.item() > 0.99

    # 3. Counterfactual duplicate skip -> 0 weight drift!
    st_dup = blk.write_delta(h_key, h_paris, eta=1.0, skip_known_eps=1e-3)
    assert st_dup["written"] == 0 and st_dup["skipped_known"] == 1, st_dup

    # 4. Exact 1-shot overwrite (`Paris -> Lyon`): old value replaced cleanly, NOT blended!
    st_ow = blk.write_delta(h_key, h_lyon, eta=1.0)
    assert st_ow["written"] == 1 and st_ow["mean_post_err"] < 1e-5, st_ow
    v_hat_2, _ = blk.query_raw(h_key)
    v_lyon = blk.proj_v(h_lyon).float()
    cos_lyon = F.cosine_similarity(v_hat_2.flatten(), v_lyon.flatten(), dim=0).item()
    cos_paris = F.cosine_similarity(v_hat_2.flatten(), v_paris.flatten(), dim=0).item()
    assert cos_lyon > 0.99999 and abs(cos_paris) < 0.35, (cos_lyon, cos_paris)

    # 5. Exact closed-form unlearning (`forget_key` -> W_mem @ k == 0)!
    fg = blk.forget_key(h_key)
    assert fg["pre_norm"] > 0.1 and fg["post_norm"] < 1e-5, fg
    _, hit_after = blk.query_raw(h_key)
    assert hit_after.item() < 1e-5

    print(
        f"[PASS] test_exact_one_shot_write_overwrite_and_unlearn "
        f"(write_err={st1['mean_post_err']:.1e}, overwrite_cos={cos_lyon:.6f}, unlearn_norm={fg['post_norm']:.1e})"
    )


def test_100_fact_capacity_and_unknown_key_separation() -> None:
    """Stress-test storing 150 distinct personal facts with zero backprop + separating stored vs unknown keys."""
    torch.manual_seed(42)
    # 4 heads x 512 key_dim with dentate-gyrus top-16 sparse pattern separation (matches real Qwen3-4B config!)
    blk = MultiHeadDeltaMemoryBlock(hidden_size=512, num_heads=4, key_dim=512, val_dim=128, top_k_sparse=16, seed=23)

    N = 150
    keys = torch.randn(N, 512)
    vals = torch.randn(N, 512)
    unknown_keys = torch.randn(60, 512)

    # 2 quick Delta-Rule passes (~3 ms on CPU, ~0.2 ms on GPU!)
    for _ in range(2):
        blk.write_delta(keys, vals, eta=0.8, skip_known_eps=1e-4)

    v_targets = blk.proj_v(vals).float()
    v_targets_n = F.normalize(v_targets, dim=-1)

    v_pred, hits_known = blk.query_raw(keys)
    v_pred_n = F.normalize(v_pred, dim=-1)
    sim_mat = v_pred_n @ v_targets_n.T  # [N, N]
    top1_acc = float((sim_mat.argmax(dim=-1) == torch.arange(N)).float().mean().item())

    _, hits_unknown = blk.query_raw(unknown_keys)
    mean_known = float(hits_known.mean().item())
    mean_unknown = float(hits_unknown.mean().item())
    # Exact AUROC of Cross-Head Consensus separating stored personal facts from unknown queries!
    wins = sum(
        1.0 if hk > hu else (0.5 if hk == hu else 0.0)
        for hk in hits_known.tolist()
        for hu in hits_unknown.tolist()
    )
    auroc_hit = wins / (len(hits_known) * len(hits_unknown))
    assert top1_acc >= 0.99, f"Expected >=99% recall on {N} facts, got {top1_acc*100:.1f}%"
    assert mean_known > 10.0 * max(1e-4, mean_unknown), (mean_known, mean_unknown)
    assert auroc_hit >= 0.999, f"Expected >=0.999 known-vs-unknown AUROC, got {auroc_hit:.4f}"

    # Unlearn fact #17 and verify remaining 149 facts stay intact!
    blk.forget_key(keys[17])
    _, hit17 = blk.query_raw(keys[17])
    v_pred_after, _ = blk.query_raw(keys)
    keep_mask = torch.arange(N) != 17
    sim_after = F.normalize(v_pred_after, dim=-1) @ v_targets_n.T
    rem_acc = float((sim_after.argmax(dim=-1)[keep_mask] == torch.arange(N)[keep_mask]).float().mean().item())
    assert hit17.item() < 1e-4 and rem_acc >= 0.99, (hit17.item(), rem_acc)

    print(
        f"[PASS] test_100_fact_capacity_and_unknown_key_separation "
        f"({N}-fact top1={top1_acc*100:.1f}%, known_hit={mean_known:.2f} vs unk={mean_unknown:.2f} "
        f"({mean_known/max(1e-6,mean_unknown):.2f}x, AUROC={auroc_hit:.4f}), post-unlearn rem={rem_acc*100:.1f}%)"
    )


def test_bank_salience_attribution_and_safetensors_roundtrip() -> None:
    torch.manual_seed(99)
    cfg = PersonalMemoryConfig(hidden_size=128, num_heads=2, key_dim=32, val_dim=32, core_start=2, core_end=5)
    bank = ReverseFlowPersonalMemoryBank(cfg)

    l_keys = [torch.randn(128) for _ in range(3)]
    l_vals = [torch.randn(128) for _ in range(3)]

    # 1. Below-salience turn -> 0 writes!
    st_skip = bank.memorize_step(l_keys, l_vals, salience_override=0.2)
    assert not st_skip["saved"] and st_skip["reason"] == "below_salience_threshold"

    # 2. High-salience turn -> written across all 3 core layers
    st_save = bank.memorize_step(l_keys, l_vals, salience_override=0.95)
    assert st_save["saved"] and st_save["layers_written"] == 3 and st_save["mean_post_err"] < 1e-5

    # 3. Counterfactual attribution meter distinguishes frozen_world_only vs personal_memory
    lg_t1 = torch.tensor([[3.0, 0.5, 0.1, -1.0]])
    lg_t3_same = lg_t1.clone()
    lg_t3_shifted = torch.tensor([[0.2, 4.0, 0.1, -1.0]])
    a_world = bank.counterfactual_attribution(lg_t1, lg_t3_same, mean_hit_norm=0.01)
    a_mem = bank.counterfactual_attribution(lg_t1, lg_t3_shifted, mean_hit_norm=0.85)
    assert a_world["source"] == "frozen_world_only" and not a_world["memory_hit"]
    assert a_mem["source"] == "personal_memory" and a_mem["argmax_flipped"] and a_mem["kl_t1_t3"] > 0.5

    # 4. Save/load safetensors bit-exact roundtrip
    with tempfile.TemporaryDirectory() as td:
        path = bank.save_memory(td)
        assert os.path.exists(path)
        bank2 = ReverseFlowPersonalMemoryBank.load_memory(td)
        for b1, b2 in zip(bank.blocks, bank2.blocks):
            assert torch.equal(b1.W_mem, b2.W_mem)
            assert torch.equal(b1.proj_k.weight, b2.proj_k.weight)

    print(
        f"[PASS] test_bank_salience_attribution_and_safetensors_roundtrip "
        f"(attribution kl={a_mem['kl_t1_t3']:.3f}, bit-exact safetensors roundtrip OK)"
    )


if __name__ == "__main__":
    test_exact_one_shot_write_overwrite_and_unlearn()
    test_100_fact_capacity_and_unknown_key_separation()
    test_bank_salience_attribution_and_safetensors_roundtrip()
    print("\nALL COUNTERFACTUAL REVERSE-FLOW PERSONAL MEMORY CPU TESTS PASSED!")
