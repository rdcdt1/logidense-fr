"""Verify Mode C (chunked lm_head+CE + precomputed ref_lp + hidden fork BCE +
decoupled 2-pass SimPO) produces gradients identical to the original joint
formulation, AND verify batched KV rollout matches sequential rollout token-for-token."""
import os
import json

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
import torch.nn.functional as F
from train_halting import (
    load_tiny_smoke_model,
    _chunked_lm_logps,
    compute_fork_bce_loss,
    compute_fork_bce_from_hidden,
    resolve_halting_tokens,
    run_halting_episode,
    run_halting_episodes_batched,
    _halting_messages,
    _train_mode,
)
from train_native_rlvr import token_logps, kl_k3, ref_logps, masked_mean, prompt_string

model, tok = load_tiny_smoke_model("adapters/native_mg_v2_final", lora_r=4)
htoks = resolve_halting_tokens(tok)
_train_mode(model, True)

torch.manual_seed(0)
L = 300
pos = torch.randint(100, 150000, (1, L))
neg = torch.randint(100, 150000, (1, L))
pmask = torch.ones(1, L - 1)
nmask = torch.ones(1, L - 1)
beta_sim, gamma, lam_pref, kl_beta, lam_cal = 2.0, 0.5, 0.5, 0.04, 0.20

tasks = [json.loads(l) for l in open("data/rlvr_tasks_halting.jsonl", encoding="utf-8")]
sample_task = tasks[0]
pos_forks = [{"pos": 100, "round_text": sample_task["gold_trace_1r"]}, {"pos": 250, "round_text": "bad"}]
neg_forks = [{"pos": 150, "round_text": "bad"}]


def joint_grads():
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=pos).logits
    logp, _ = token_logps(logits, pos)
    lp_pos = masked_mean(logp, pmask)
    kl = kl_k3(logp, ref_logps(model, pos), pmask)
    cal_pos = compute_fork_bce_loss(logits, pos_forks, sample_task, htoks)
    nlogits = model(input_ids=neg).logits
    nlogp, _ = token_logps(nlogits, neg)
    lp_neg = masked_mean(nlogp, nmask)
    cal_neg = compute_fork_bce_loss(nlogits, neg_forks, sample_task, htoks)
    simpo = -F.logsigmoid(beta_sim * (lp_pos - lp_neg - gamma))
    loss = -lp_pos + kl_beta * kl + lam_pref * simpo + lam_cal * (cal_pos + cal_neg)
    loss.backward()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def decoupled_grads():
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        nlp, _, _ = _chunked_lm_logps(model, neg)
        lp_neg_val = float(masked_mean(nlp, nmask).item())
        with model.disable_adapter():
            ref_lp, _, _ = _chunked_lm_logps(model, pos)
    model.train()

    logp, h_pos, lm_head = _chunked_lm_logps(model, pos)
    lp_pos = masked_mean(logp, pmask)
    margin = beta_sim * (float(lp_pos.detach().item()) - lp_neg_val - gamma)
    g = lam_pref * beta_sim * float(torch.sigmoid(torch.tensor(-margin)).item())
    loss = -lp_pos - g * lp_pos + kl_beta * kl_k3(logp, ref_lp, pmask)
    loss = loss + lam_cal * compute_fork_bce_from_hidden(h_pos, lm_head, pos_forks, sample_task, htoks)
    loss.backward()
    del h_pos, logp, loss, ref_lp

    nlogp, h_neg, lm_head = _chunked_lm_logps(model, neg)
    lp_neg = masked_mean(nlogp, nmask)
    loss_neg = g * lp_neg + lam_cal * compute_fork_bce_from_hidden(h_neg, lm_head, neg_forks, sample_task, htoks)
    loss_neg.backward()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


gj = joint_grads()
gd = decoupled_grads()
assert set(gj) == set(gd), "param set mismatch"
maxdiff = max((gj[n] - gd[n]).abs().max().item() for n in gj)
print("params:", len(gj), "max grad abs diff:", maxdiff)
assert maxdiff < 1e-5, f"GRADIENT MISMATCH: {maxdiff}"
print("GRADIENT EQUIVALENCE PASS")

# Verify greedy rollout parity: batched (B=3, mixed prompt lengths & verifier flags) vs sequential
_train_mode(model, False)
sub = tasks[:3]
specs = [(prompt_string(tok, _halting_messages(t)), t, i % 2 == 1) for i, t in enumerate(sub)]
seq_res = [
    run_halting_episode(
        model, tok, htoks, p, t, T_max=2, r1_max=20, r1_max_long=20, rev_max=14,
        nl_max=8, max_len=512, use_verifier=v, temp=0.0, tau_halt=0.5,
    )
    for p, t, v in specs
]
bat_res = run_halting_episodes_batched(
    model, tok, htoks, specs, T_max=2, r1_max=20, r1_max_long=20, rev_max=14,
    nl_max=8, max_len=512, temp=0.0, tau_halt=0.5,
)
for i, ((sg, sm, si), (bg, bm, bi)) in enumerate(zip(seq_res, bat_res)):
    assert sg == bg, f"lane {i} gen_ids mismatch: {sg[:10]} vs {bg[:10]}"
    assert sm == bm, f"lane {i} train_mask mismatch"
    assert si["halted"] == bi["halted"] and si["T"] == bi["T"] and si["vetoes"] == bi["vetoes"], f"lane {i} info mismatch"
    assert len(si["forks"]) == len(bi["forks"])
    for sf, bf in zip(si["forks"], bi["forks"]):
        assert sf["pos"] == bf["pos"] and abs(sf["q_t"] - bf["q_t"]) < 1e-4, f"lane {i} fork mismatch: {sf} vs {bf}"
print("BATCHED ROLLOUT PARITY PASS")
