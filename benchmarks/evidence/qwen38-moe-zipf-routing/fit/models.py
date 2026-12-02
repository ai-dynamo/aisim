# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing models for the verify MoE: (a) the collector's power_law generator, (b) request-structured routing."""
import time

import numpy as np
import torch

import collector.helper as helper

helper._assign_experts_from_counts = lambda counts, tokens, topk: None   # only the per-expert counts are used here
E, K = 512, 10


def stats(c, ep=2):
    """Statistics of count vectors c [D, 512] (rank 0 holds experts [0, E/ep))."""
    c = c.long()
    out = {"distinct_all": (c > 0).sum(1).float().mean().item()}
    for e in (2, 4):
        local = c[:, : E // e]
        out[f"distinct_ep{e}"] = (local > 0).sum(1).float().mean().item()
        out[f"share_ep{e}"] = (local.sum(1).float() / c.sum(1).float()).mean().item()
        out[f"max_local_ep{e}"] = local.max(1).values.float().mean().item()
    out["max_all"] = c.max(1).values.float().mean().item()
    out["distinct_ep2_rank1"] = (c[:, E // 2:] > 0).sum(1).float().mean().item()
    out["sd_distinct_ep2"] = (c[:, : E // 2] > 0).sum(1).float().std().item()
    return out


def sim_a(T, alpha, draws, ep=2, seed=0):
    """Collector power_law_<alpha>: counts per expert; ``ep`` sets which quarter/half is moved to rank 0 (max load)."""
    torch.manual_seed(seed)
    rows = torch.stack([helper._generate_power_law_distribution(T, E, K, ep, alpha)[0] for _ in range(draws)])
    return stats(rows, ep)


def zipf_logw(s, layers, seed):
    """Per-layer log popularity: expert weights rank**-s over a random order of the experts (a power-law popularity)."""
    g = torch.Generator().manual_seed(seed)
    ranks = torch.arange(1, E + 1, dtype=torch.float32)
    perm = torch.stack([torch.randperm(E, generator=g) for _ in range(layers)])            # which expert has which rank
    logw = torch.empty(layers, E)
    logw.scatter_(1, perm, (-s * ranks.log())[None, :].expand(layers, E).contiguous())
    return logw


def sim_pl(T, s, rho, draws, layers=48, seed=0, tokens_per_request=4):
    """Plackett-Luce routing over a power-law popularity. Requests are independent; the tokens of one request share experts:
    each token has the request's base top-10 with every expert kept with probability rho (rho = 0: tokens independent), the
    free slots filled again from the popularity without replacement."""
    R = T // tokens_per_request
    LW = zipf_logw(s, layers, seed)
    g = torch.Generator().manual_seed(seed + 1)
    out = []
    per = 40
    gum = lambda *shape: -torch.log(-torch.log(torch.rand(*shape, generator=g).clamp(1e-12, 1 - 1e-7)))
    for start in range(0, draws, per):
        D = min(per, draws - start)
        logw = LW[torch.arange(start, start + D) % layers][:, None, None, :]                       # [D, 1, 1, E]
        base_idx = (logw[:, :, 0, :] + gum(D, R, E)).topk(K, dim=-1).indices                       # [D, R, K]
        base = torch.zeros(D, R, E, dtype=torch.bool).scatter_(2, base_idx, True)
        kept = base[:, :, None, :] & (torch.rand(D, R, tokens_per_request, E, generator=g) < rho)  # [D, R, 4, E]
        k = kept.sum(-1)
        keys = (logw + gum(D, R, tokens_per_request, E)).masked_fill(kept, float("-inf"))
        top = keys.topk(K, dim=-1).indices                                                         # [D, R, 4, K]
        need = torch.arange(K) < (K - k)[..., None]                                                # fill K - k slots
        fresh = torch.zeros(D, R, tokens_per_request, E, dtype=torch.bool).scatter_(3, top, need)
        out.append((kept | fresh).sum((1, 2)))                                                     # token counts [D, E]
    return stats(torch.cat(out))


if __name__ == "__main__":
    t0 = time.time()
    print("a T=32 alpha 1.2", {k: round(v, 2) for k, v in sim_a(32, 1.2, 100).items()}, round(time.time() - t0, 1), "s")
    t0 = time.time()
    for s, rho in ((0.5, 0.0), (0.5, 0.5), (0.8, 0.5)):
        print("pl T=32 s", s, "rho", rho, {k: round(v, 1) for k, v in sim_pl(32, s, rho, 480).items()}, round(time.time() - t0, 1), "s")
    print("pl T=4 distinct_all rho 0/0.5/1:", [round(sim_pl(4, 0.5, r, 960)["distinct_all"], 1) for r in (0, 0.5, 1)])


def sim_req(T, s_g, s_r, rho, draws, layers=48, seed=0, tokens_per_request=4):
    """Request-structured routing. Each layer has a global popularity (rank**-s_g over a fixed random order of the experts);
    each request adds its own preference (rank**-s_r over a fresh random order). The tokens of a request draw their top-10
    from the product (Plackett-Luce, without replacement); with rho > 0 a token also keeps each expert of the request's base
    top-10 with probability rho. Requests are independent."""
    R = T // tokens_per_request
    LW = zipf_logw(s_g, layers, seed)
    g = torch.Generator().manual_seed(seed + 1)
    out = []
    per = 40
    gum = lambda *shape: -torch.log(-torch.log(torch.rand(*shape, generator=g).clamp(1e-12, 1 - 1e-7)))
    for start in range(0, draws, per):
        D = min(per, draws - start)
        ranks = torch.rand(D, R, E, generator=g).argsort(-1).argsort(-1).float() + 1                 # fresh order per request
        logw = LW[torch.arange(start, start + D) % layers][:, None, :] - s_r * ranks.log()           # [D, R, E]
        logw = logw[:, :, None, :]                                                                   # [D, R, 1, E]
        base_idx = (logw[:, :, 0, :] + gum(D, R, E)).topk(K, dim=-1).indices
        base = torch.zeros(D, R, E, dtype=torch.bool).scatter_(2, base_idx, True)
        kept = base[:, :, None, :] & (torch.rand(D, R, tokens_per_request, E, generator=g) < rho)
        k = kept.sum(-1)
        keys = (logw + gum(D, R, tokens_per_request, E)).masked_fill(kept, float("-inf"))
        top = keys.topk(K, dim=-1).indices
        need = torch.arange(K) < (K - k)[..., None]
        fresh = torch.zeros(D, R, tokens_per_request, E, dtype=torch.bool).scatter_(3, top, need)
        out.append((kept | fresh).sum((1, 2)))
    return stats(torch.cat(out))
