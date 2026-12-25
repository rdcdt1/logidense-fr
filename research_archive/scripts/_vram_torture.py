"""Worst-case VRAM torture: one L_pos=L_neg=1280 Mode-C (chunked lm_head+CE +
precomputed ref_lp + hidden fork BCE + decoupled SimPO) microbatch + optimizer step
on the real 4-bit model. Catches hidden OOM & WDDM spillover before overnight."""
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HALTING_GC_REENTRANT", "1")
import torch
import torch.nn.functional as F
from train_native_rlvr import load_native_model, kl_k3, masked_mean, make_opt
from train_halting import _chunked_lm_logps, _train_mode, resolve_halting_tokens

model, tok = load_native_model(
    "Qwen/Qwen3-4B-Instruct-2507",
    adapter_dir="adapters/native_mg_halt_stage_h0/stage_h0",
    lora_r=16, load_in_4bit=True)
torch.cuda.empty_cache()
htoks = resolve_halting_tokens(tok)
_train_mode(model, True)
dev = next(model.parameters()).device
L = 1280
pos = torch.randint(100, 150000, (1, L), device=dev)
neg = torch.randint(100, 150000, (1, L), device=dev)
pm = torch.ones(1, L - 1, device=dev)
nm = torch.ones(1, L - 1, device=dev)
beta_sim, gamma, lam_pref, kl_beta, lam_cal = 2.0, 0.5, 0.5, 0.04, 0.20

opt = make_opt(model, 3e-6)
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
t0 = time.time()

model.eval()
with torch.no_grad():
    nlp, _, _ = _chunked_lm_logps(model, neg)
    lp_neg_val = float(masked_mean(nlp, nm).item())
    del nlp
    with model.disable_adapter():
        ref_lp, _, _ = _chunked_lm_logps(model, pos)
model.train()

logp, h_pos, lm_head = _chunked_lm_logps(model, pos)
lp_pos = masked_mean(logp, pm)
margin = beta_sim * (float(lp_pos.detach().item()) - lp_neg_val - gamma)
g = lam_pref * beta_sim * float(torch.sigmoid(torch.tensor(-margin)).item())
loss = -lp_pos - g * lp_pos + kl_beta * kl_k3(logp, ref_lp, pm)
flg = lm_head(h_pos[:, [500, 900], :])
cal_pos = F.binary_cross_entropy_with_logits(
    flg[0, :, htoks["true_sp"]].float() - flg[0, :, htoks["contra_0"]].float(),
    torch.tensor([1.0, 0.0], device=dev),
)
loss = loss + lam_cal * cal_pos
loss.backward()
del h_pos, logp, flg, loss, ref_lp

nlogp, h_neg, lm_head = _chunked_lm_logps(model, neg)
lp_neg = masked_mean(nlogp, nm)
loss_neg = g * lp_neg
nflg = lm_head(h_neg[:, [600], :])
loss_neg = loss_neg + lam_cal * F.binary_cross_entropy_with_logits(
    nflg[0, :, htoks["true_sp"]].float() - nflg[0, :, htoks["contra_0"]].float(),
    torch.tensor([0.0], device=dev),
)
loss_neg.backward()
del h_neg, nlogp, nflg, loss_neg

torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
opt.step()
opt.zero_grad()
torch.cuda.synchronize()
dt = time.time() - t0

peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
peak_res = torch.cuda.max_memory_reserved() / 1024**3
print(f"TORTURE L={L}: {dt:.2f}s | peak alloc={peak_alloc:.2f} GiB, reserved={peak_res:.2f} GiB (limits 5.0 / 6.2)", flush=True)
assert peak_alloc < 5.0 and peak_res < 6.2 and dt < 30.0, f"VRAM torture FAIL: alloc={peak_alloc:.2f}, res={peak_res:.2f}, dt={dt:.2f}s"
print("VRAM TORTURE PASS", flush=True)
