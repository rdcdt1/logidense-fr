"""100% CPU-Only Unit Tests for Track B-4 (Frontier #1: On-Policy Tight-KL RLVR + Concise <think> + Hybrid Ping-Pong)."""
from __future__ import annotations

import math
import os
import sys
import tempfile

# Enforce strict CPU-only execution before touching torch (Windows PowerShell treats '' as unset; '-1' hides all GPUs on both Windows & Linux)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1" if os.name == "nt" else ""

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from qwen35_onpolicy_rlvr_pingpong import (
    ChunkedSimPOKLLoss,
    HybridPingPongConfig,
    KLGuard,
    Qwen35HybridPingPong,
    UpperLoRALinear,
    attach_upper_loras,
    build_onpolicy_preference_pairs,
    load_upper_loras,
    lora_param_stats,
    measure_exact_chunked_kl,
    naive_simpo_kl_loss,
    save_upper_loras,
    set_loras_active,
)


class _MockDecoderLayer(nn.Module):
    def __init__(self, hidden: int, ltype: str) -> None:
        super().__init__()
        self.block_type = ltype
        self.norm = nn.LayerNorm(hidden)
        if ltype == "full_attention":
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        else:
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(hidden, hidden, bias=False)
            self.linear_attn.out_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.mlp.down_proj = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        x = self.norm(hidden_states)
        if self.block_type == "full_attention":
            q = self.self_attn.q_proj(x)
            k = self.self_attn.k_proj(x)
            v = self.self_attn.v_proj(x)
            attn_out = self.self_attn.o_proj(torch.tanh(q + k) * v)
        else:
            attn_out = self.linear_attn.out_proj(F.silu(self.linear_attn.in_proj_qkv(x)))
        h = hidden_states + 0.1 * attn_out
        mlp_out = self.mlp.down_proj(F.silu(self.mlp.up_proj(self.norm(h))))
        return h + 0.1 * mlp_out


class _MockQwen35CausalLM(nn.Module):
    """Minimal hybrid GDN + Full-Attention decoder mimicking `Qwen3_5ForCausalLM` structure on CPU."""

    def __init__(self, vocab: int = 128, hidden: int = 64, num_layers: int = 8) -> None:
        super().__init__()
        self.config = type(
            "MockCfg",
            (),
            {
                "hidden_size": hidden,
                "num_hidden_layers": num_layers,
                "layer_types": ["full_attention" if (i % 4 == 3) else "linear_attention" for i in range(num_layers)],
            },
        )()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList(
            [_MockDecoderLayer(hidden, self.config.layer_types[i]) for i in range(num_layers)]
        )
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.model.embed_tokens(input_ids)
        pos_ids = torch.arange(input_ids.shape[1]).unsqueeze(0).expand(input_ids.shape[0], -1)
        for layer in self.model.layers:
            h = layer(h, position_ids=pos_ids, use_cache=False)
        return self.lm_head(self.model.norm(h))


def test_1_chunked_simpo_kl_exact_gradient_parity() -> None:
    """Verify exact gradient parity (`max_grad_err < 1e-5`) of `ChunkedSimPOKLLoss` vs naive full-seq logits."""
    torch.manual_seed(2026)
    B, L_w, L_l, D, V = 1, 128, 128, 256, 512
    lm_head = nn.Linear(D, V, bias=False)
    for p in lm_head.parameters():
        p.requires_grad_(False)

    h_w_base = torch.randn(B, L_w, D)
    h_l_base = torch.randn(B, L_l, D)
    h_ref_w = h_w_base + 0.05 * torch.randn(B, L_w, D)
    h_ref_l = h_l_base + 0.05 * torch.randn(B, L_l, D)
    t_w = torch.randint(0, V, (B, L_w))
    t_l = torch.randint(0, V, (B, L_l))
    mask_w = torch.ones(B, L_w)
    mask_w[:, :19] = 0.0
    mask_l = torch.ones(B, L_l)
    mask_l[:, :27] = 0.0
    pair_w = torch.tensor([1.35])

    for chunk_sz in (64, 37):  # exact divisor & non-divisible edge case
        hw_chunk = h_w_base.clone().requires_grad_(True)
        hl_chunk = h_l_base.clone().requires_grad_(True)
        crit = ChunkedSimPOKLLoss(beta_simpo=2.0, gamma_margin=0.5, beta_kl=2.0, sft_nll_weight=0.05, chunk_size=chunk_sz)
        loss_c, m_c = crit(
            hw_chunk, t_w, h_ref_w, hl_chunk, t_l, h_ref_l, lm_head,
            mask_win=mask_w, mask_lose=mask_l, pair_weights=pair_w,
        )
        loss_c.backward()

        hw_naive = h_w_base.clone().requires_grad_(True)
        hl_naive = h_l_base.clone().requires_grad_(True)
        loss_n, m_n = naive_simpo_kl_loss(
            hw_naive, t_w, h_ref_w, hl_naive, t_l, h_ref_l, lm_head,
            mask_win=mask_w, mask_lose=mask_l, pair_weights=pair_w,
            beta_simpo=2.0, gamma_margin=0.5, beta_kl=2.0, sft_nll_weight=0.05,
        )
        loss_n.backward()

        loss_err = abs(float(loss_c.item()) - float(loss_n.item()))
        kl_err = abs(m_c["mean_kl"] - m_n["mean_kl"])
        gerr_w = float((hw_chunk.grad - hw_naive.grad).abs().max().item())
        gerr_l = float((hl_chunk.grad - hl_naive.grad).abs().max().item())
        max_gerr = max(gerr_w, gerr_l)
        assert loss_err < 1e-5, f"Loss mismatch (chunk={chunk_sz}): {loss_err}"
        assert kl_err < 1e-5, f"KL mismatch (chunk={chunk_sz}): {kl_err}"
        assert max_gerr < 1e-5, f"Grad mismatch (chunk={chunk_sz}): {max_gerr}"
        print(
            f"[PASS] test_1_chunked_simpo_kl_parity (chunk={chunk_sz:2d}, [1,128,256] V=512): "
            f"loss_err={loss_err:.2e} | kl_err={kl_err:.2e} | max_grad_err={max_gerr:.2e}"
        )


def test_2_kl_guard_hard_cap_scaling_and_live_kl_pullback() -> None:
    """Verify `KLGuard` hard-cap scaling when `kl > 0.003` + actual live KL drop below `0.003` + hard-stop."""
    torch.manual_seed(7)
    D, V = 64, 128
    base_proj = nn.Linear(D, D, bias=False)
    lm_head = nn.Linear(D, V, bias=False)
    for p in list(base_proj.parameters()) + list(lm_head.parameters()):
        p.requires_grad_(False)

    lora = UpperLoRALinear(base_proj, rank=8, alpha=16.0, lora_dtype=torch.float32)
    with torch.no_grad():
        lora.lora_b.normal_(mean=0.0, std=0.04)  # deliberately induce KL > 0.003

    x = torch.randn(1, 64, D)
    with torch.no_grad():
        lora.active = False
        h_ref = lora(x)
        lora.active = True
        h_cur = lora(x)
    kl_before = measure_exact_chunked_kl(h_cur, h_ref, lm_head, chunk_size=32)
    assert kl_before > 0.003, f"Expected initial KL > 0.003, got {kl_before}"

    opt = torch.optim.AdamW([lora.lora_a, lora.lora_b], lr=1e-4)
    crit = ChunkedSimPOKLLoss(beta_kl=2.0)
    guard = KLGuard(kl_cap=0.003, beta_kl_init=2.0, max_consecutive_breaches=3)

    # Safe zone check
    d_ok = guard.step(0.001, optimizer=opt, loras=[lora], loss_module=crit)
    assert d_ok["action"] == "ok" and d_ok["scale_factor"] == 1.0 and not d_ok["should_stop"]

    # Breach check -> must scale down lora_b by exact quadratic factor, decay LR, boost beta_kl, and drop live KL < 0.003!
    norm_before = float(lora.lora_b.norm().item())
    expected_scale = math.sqrt(0.85 * 0.003 / kl_before)
    d_br = guard.step(kl_before, optimizer=opt, loras=[lora], loss_module=crit)
    norm_after = float(lora.lora_b.norm().item())
    assert d_br["action"] == "scale_down" and not d_br["should_stop"]
    assert abs(d_br["scale_factor"] - expected_scale) < 1e-5
    assert abs(norm_after / norm_before - expected_scale) < 1e-5
    assert opt.param_groups[0]["lr"] < 1e-4
    assert crit.beta_kl > 2.0

    with torch.no_grad():
        kl_after = measure_exact_chunked_kl(lora(x), h_ref, lm_head, chunk_size=32)
    assert kl_after <= 0.003, f"Expected quadratic scale-down to pull live KL <= 0.003, got {kl_after:.6f}"

    # 2 more consecutive breaches -> 3rd triggers hard_stop!
    d2 = guard.step(0.005, optimizer=opt, loras=[lora], loss_module=crit)
    assert d2["action"] == "scale_down" and not d2["should_stop"]
    d3 = guard.step(0.005, optimizer=opt, loras=[lora], loss_module=crit)
    assert d3["action"] == "hard_stop" and d3["should_stop"]
    print(
        f"[PASS] test_2_kl_guard_hard_cap: live_KL {kl_before:.5f} -> {kl_after:.5f} (<=0.003) | "
        f"scale={d_br['scale_factor']:.4f} | beta_kl={crit.beta_kl:.2f} | hard_stop_at_3=True"
    )


def test_3_hybrid_pingpong_zero_init_identity_and_roundtrip() -> None:
    """Verify `Qwen35HybridPingPong` exact zero-init identity (`max_err == 0.0`), step-1 grad, and save/load round-trip."""
    torch.manual_seed(123)
    base = _MockQwen35CausalLM(vocab=128, hidden=64, num_layers=8)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    cfg = HybridPingPongConfig(hidden_size=64, src_layer=7, dst_layer=3, bridge_rank=16, num_passes=2, init_alpha=0.0)
    pp = Qwen35HybridPingPong(base, cfg=cfg)
    ids = torch.randint(0, 128, (2, 12))

    # 1. Exact bitwise zero-init identity: T=2 == T=1 == unwrapped base (`max_err == 0.0`)!
    with torch.no_grad():
        logits_base = base(ids)
        logits_t1 = pp(ids, num_passes=1)
        logits_t2 = pp(ids, num_passes=2)
    err_t2_vs_t1 = float((logits_t2 - logits_t1).abs().max().item())
    err_t2_vs_base = float((logits_t2 - logits_base).abs().max().item())
    assert err_t2_vs_t1 == 0.0, f"Expected exact 0.0 zero-init error (T2 vs T1), got {err_t2_vs_t1}"
    assert err_t2_vs_base == 0.0, f"Expected exact 0.0 zero-init error (T2 vs Base), got {err_t2_vs_base}"

    # 2. Verify non-zero step-1 gradient flows to `alpha` even at `alpha=0.0`!
    pp.train()
    logits_tr = pp(ids, num_passes=2)
    loss = logits_tr.pow(2).mean()
    loss.backward()
    assert pp.bridge.alpha.grad is not None and float(pp.bridge.alpha.grad.abs().item()) > 0.0

    # 3. Verify non-zero alpha genuinely modifies T=2 output + save/load round-trip is bit-exact!
    with torch.no_grad():
        pp.bridge.alpha.fill_(0.25)
    pp.eval()
    with torch.no_grad():
        logits_active = pp(ids, num_passes=2)
        delta_active = float((logits_active - logits_t1).abs().max().item())
    assert delta_active > 1e-4, f"Expected T=2 with alpha=0.25 to differ from T=1, got {delta_active}"

    with tempfile.TemporaryDirectory() as td:
        ckpt_path = os.path.join(td, "hybrid_pp.pt")
        pp.save(ckpt_path, extra_meta={"test_tag": "b4"})
        pp_reloaded = Qwen35HybridPingPong.from_pretrained(base, ckpt_path)
        pp_reloaded.eval()
        with torch.no_grad():
            logits_reloaded = pp_reloaded(ids, num_passes=2)
        rt_err = float((logits_active - logits_reloaded).abs().max().item())
        assert rt_err == 0.0, f"Expected exact 0.0 save/load round-trip error, got {rt_err}"
        assert pp_reloaded.cfg == pp.cfg

    print(
        f"[PASS] test_3_hybrid_pingpong: zero_init_err={err_t2_vs_t1:.1f} (vs_base={err_t2_vs_base:.1f}) | "
        f"step1_alpha_grad={float(pp.bridge.alpha.grad.abs().item()):.4e} | active_delta={delta_active:.4f} | "
        f"roundtrip_err={rt_err:.1f}"
    )


def test_4_onpolicy_pair_builder_and_upper_lora_roundtrip() -> None:
    """Verify on-policy preference pair formation (verified+concise) and UpperLoRA attach/toggle/save/load."""
    # Case A: verified winner vs failed/truncated loser
    pairs_a = build_onpolicy_preference_pairs(
        [
            {"text": "short ok", "n_tokens": 220, "correct": True, "truncated": False},
            {"text": "long ok", "n_tokens": 580, "correct": True, "truncated": False},
            {"text": "wrong", "n_tokens": 900, "correct": False, "truncated": False},
            {"text": "trunc", "n_tokens": 2048, "correct": False, "truncated": True},
        ],
        max_budget=2048,
    )
    assert len(pairs_a) == 1
    assert pairs_a[0]["pair_type"] == "verified_vs_fail_or_trunc"
    assert pairs_a[0]["win"]["n_tokens"] == 220 and pairs_a[0]["lose"]["truncated"] is True

    # Case B: all correct -> concise <think> compression pair
    pairs_b = build_onpolicy_preference_pairs(
        [
            {"text": "concise", "n_tokens": 310, "correct": True, "truncated": False},
            {"text": "verbose", "n_tokens": 1150, "correct": True, "truncated": False},
        ],
        max_budget=2048,
    )
    assert len(pairs_b) == 1 and pairs_b[0]["pair_type"] == "concise_compression"

    # UpperLoRA attach/toggle/save/load round-trip
    torch.manual_seed(99)
    base = _MockQwen35CausalLM(vocab=64, hidden=32, num_layers=8)
    ids = torch.randint(0, 64, (1, 10))
    with torch.no_grad():
        y_base = base(ids)

    loras = attach_upper_loras(base, start_layer=4, rank=8, alpha=16.0, lora_dtype=torch.float32)
    stats = lora_param_stats(loras)
    assert stats["num_modules"] > 0

    with torch.no_grad():
        # Zero-init LoRA ON == exact base
        assert float((base(ids) - y_base).abs().max().item()) == 0.0
        for w in loras:
            w.lora_b.normal_(0.0, 0.05)
        y_on = base(ids)
        assert float((y_on - y_base).abs().max().item()) > 1e-4
        set_loras_active(loras, False)
        assert float((base(ids) - y_base).abs().max().item()) == 0.0
        set_loras_active(loras, True)

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "upper_lora.pt")
        save_upper_loras(loras, p, {"rank": 8})
        with torch.no_grad():
            for w in loras:
                w.lora_b.zero_()
        meta = load_upper_loras(loras, p)
        assert meta["rank"] == 8
        with torch.no_grad():
            assert float((base(ids) - y_on).abs().max().item()) == 0.0

    print(f"[PASS] test_4_pairs_and_upper_lora: pairs_ok | upper_lora_modules={stats['num_modules']} | roundtrip_err=0.0")


if __name__ == "__main__":
    test_1_chunked_simpo_kl_exact_gradient_parity()
    test_2_kl_guard_hard_cap_scaling_and_live_kl_pullback()
    test_3_hybrid_pingpong_zero_init_identity_and_roundtrip()
    test_4_onpolicy_pair_builder_and_upper_lora_roundtrip()
    print("\nALL 4/4 TRACK B-4 (FRONTIER #1) CPU UNIT TESTS PASSED!")
