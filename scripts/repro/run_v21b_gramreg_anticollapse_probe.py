"""LatentLab v2.1b Controlled Anti-Collapse Zoo Ablation: `gramreg_kalman` vs 7 Canonical Baselines.

Evaluates `gramreg_kalman` (`controllability_kalman_gramreg_loss`, Family IV #16) under strict
`task_grounded_readout=False` SSL isolation (`z0.detach()` before readout heads) + Phase-2
stationary readout fit (`run_v16` protocol) across 3 seeds (`42, 123, 2026`) on an identical
`ConvSpatialEncoder` (`64x64` RGB) + `AdaLNSpatialBlock` + batched `CEM` world-model harness
trained with animated high-entropy corner PiP distractor widgets (`synthesize_high_entropy_distractor_frames`).

Outputs `benchmarks/v21b_anti_collapse_zoo_gramreg_ablation.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn

from latentlab.models.anti_collapse_zoo import (
    ANTI_COLLAPSE_CREDITS_REGISTRY,
    AntiCollapseControlledJEPA,
    AntiCollapseZooConfig,
    diagnose_latent_collapse,
    synthesize_high_entropy_distractor_frames,
)

SEEDS = (42, 123, 2026)
PROBE_METHODS = (
    "unregularized",
    "ema_ijepa",
    "vicreg_ebjepa",
    "sigreg_lewm",
    "sadl_supply_demand",
    "disreg_cswm",
    "ema_sigreg_hacali",
    "gramreg_kalman",
)


@torch.no_grad()
def render_visual_planar_batch(xy: torch.Tensor, goal_xy: torch.Tensor, hw: int = 64) -> torch.Tensor:
    """Render `64x64` RGB tabletop scene with crisp crimson end-effector disc and fixed emerald dock."""
    bsz = xy.shape[0]
    dev = xy.device
    ys = torch.linspace(-1.0, 1.0, hw, device=dev)
    xs = torch.linspace(-1.0, 1.0, hw, device=dev)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    d_ee = (gx.unsqueeze(0) - xy[:, 0].view(bsz, 1, 1)).pow(2) + (gy.unsqueeze(0) - xy[:, 1].view(bsz, 1, 1)).pow(2)
    d_gl = (gx.unsqueeze(0) - goal_xy[:, 0].view(bsz, 1, 1)).pow(2) + (
        gy.unsqueeze(0) - goal_xy[:, 1].view(bsz, 1, 1)
    ).pow(2)
    ee_m = (d_ee <= (0.145 * 0.145)).float()
    gl_m = (d_gl <= (0.155 * 0.155)).float()

    base = 0.24 + 0.05 * gx.unsqueeze(0) + 0.04 * gy.unsqueeze(0)
    r = torch.clamp(base * (1.0 - gl_m) * (1.0 - ee_m) + 0.96 * ee_m + 0.08 * gl_m, 0.0, 1.0)
    g = torch.clamp(base * (1.0 - gl_m) * (1.0 - ee_m) + 0.10 * ee_m + 0.92 * gl_m, 0.0, 1.0)
    b = torch.clamp((base + 0.08) * (1.0 - gl_m) * (1.0 - ee_m) + 0.10 * ee_m + 0.14 * gl_m, 0.0, 1.0)
    return torch.stack([r, g, b], dim=1)


def step_planar(xy: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    return (xy + 0.24 * a.clamp(-1.0, 1.0)).clamp(-0.74, 0.74)


@torch.no_grad()
def plan_cem_batched(
    model: AntiCollapseControlledJEPA,
    z0_b: torch.Tensor,
    z_goal_b: torch.Tensor,
    horizon: int = 3,
    num_samples: int = 40,
    num_elites: int = 8,
    num_iters: int = 2,
) -> torch.Tensor:
    device = z0_b.device
    b_sz = z0_b.shape[0]
    a_dim = model.cfg.action_dim
    p0 = model.pool(z0_b)
    pg = model.pool(z_goal_b)
    p_target = model.predict_subgoal(p0, pg)

    mean = torch.zeros(b_sz, horizon, a_dim, device=device)
    zc_roll = z0_b
    for t in range(horizon):
        pt_r = model.pool(zc_roll)
        at_r = model.predict_policy_pooled(pt_r, p_target).float()
        mean[:, t, :] = at_r
        zc_roll = model.predict_next(zc_roll, at_r)
    pol_a0 = mean[:, 0, :].clone()
    std = torch.full((b_sz, horizon, a_dim), 0.35, device=device)

    pt_exp = p_target.unsqueeze(1).expand(b_sz, num_samples, -1).reshape(b_sz * num_samples, -1)
    pg_exp = pg.unsqueeze(1).expand(b_sz, num_samples, -1).reshape(b_sz * num_samples, -1)

    for it in range(num_iters):
        noise = torch.randn(b_sz, num_samples, horizon, a_dim, device=device)
        acts = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * noise, -1.0, 1.0)
        if it == 0:
            acts[:, 0, :, :] = mean
        zc = z0_b.unsqueeze(1).expand(b_sz, num_samples, -1, -1).reshape(
            b_sz * num_samples, z0_b.shape[1], z0_b.shape[2]
        )
        cum_rew = torch.zeros(b_sz * num_samples, device=device)
        for t in range(horizon):
            at = acts[:, :, t, :].reshape(b_sz * num_samples, a_dim)
            pz_t = model.pool(zc)
            cum_rew = cum_rew + (0.94**t) * model.reward_head(
                torch.cat([pz_t, model.action_mlp(at.to(pz_t.dtype))], dim=-1)
            ).squeeze(-1).float()
            zc = model.predict_next(zc, at)
        pz_end = model.pool(zc).float()
        l2_sub = (pz_end - pt_exp.float()).pow(2).mean(dim=-1)
        l2_goal = (pz_end - pg_exp.float()).pow(2).mean(dim=-1)
        v_end = model.predict_value_pooled(pz_end, pg_exp.float()).float()
        prior_dev = (acts[:, :, 0, :] - pol_a0.unsqueeze(1)).pow(2).mean(dim=-1).reshape(-1)
        cost = (0.75 * l2_sub + 0.35 * l2_goal - 0.35 * v_end - 0.25 * cum_rew + 0.30 * prior_dev).view(
            b_sz, num_samples
        )
        top_idx = torch.topk(cost, k=num_elites, dim=1, largest=False).indices
        g_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(b_sz, num_elites, horizon, a_dim)
        elites = torch.gather(acts, dim=1, index=g_idx)
        mean = elites.mean(dim=1)
        std = elites.std(dim=1, unbiased=False).clamp(min=0.04)
    return mean[:, 0, :]


def run_probe(out_json: Path) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_ok = device.type == "cuda"
    t0 = time.perf_counter()
    n_data = 1200
    train_steps = 280
    readout_steps = 140

    per_method: Dict[str, Dict[str, List[float]]] = {
        m: {
            "mean_std": [],
            "dead_pct": [],
            "erank": [],
            "ctrl_var_pct": [],
            "idm_r2_pct": [],
            "rollout_nrmse": [],
            "clean_cem_sr": [],
            "distractor_cem_sr": [],
        }
        for m in PROBE_METHODS
    }

    fixed_goal = torch.tensor([[0.38, 0.38]], device=device)

    for sd in SEEDS:
        torch.manual_seed(sd)
        gen = torch.Generator(device=device).manual_seed(sd * 101 + 7)
        xy0 = torch.empty((n_data, 2), device=device).uniform_(-0.68, 0.68, generator=gen)
        gxy = fixed_goal.expand(n_data, -1)

        is_exp = torch.rand((n_data,), generator=gen, device=device) < 0.72
        a0_exp = ((gxy - xy0) * 3.0).clamp(-1.0, 1.0) + 0.05 * torch.randn((n_data, 2), generator=gen, device=device)
        a0_rnd = torch.empty((n_data, 2), device=device).uniform_(-1.0, 1.0, generator=gen)
        a0 = torch.where(is_exp.unsqueeze(-1), a0_exp.clamp(-1.0, 1.0), a0_rnd)
        xy1 = step_planar(xy0, a0)

        a1_exp = ((gxy - xy1) * 3.0).clamp(-1.0, 1.0) + 0.05 * torch.randn((n_data, 2), generator=gen, device=device)
        a1_rnd = torch.empty((n_data, 2), device=device).uniform_(-1.0, 1.0, generator=gen)
        a1 = torch.where(is_exp.unsqueeze(-1), a1_exp.clamp(-1.0, 1.0), a1_rnd)
        xy2 = step_planar(xy1, a1)

        r0 = -(xy1 - gxy).norm(dim=-1)
        r1 = -(xy2 - gxy).norm(dim=-1)
        v0 = r0 + 0.94 * r1
        v1 = r1

        x0_clean = render_visual_planar_batch(xy0, gxy)
        x1_clean = render_visual_planar_batch(xy1, gxy)
        x2_clean = render_visual_planar_batch(xy2, gxy)
        xg_clean = render_visual_planar_batch(gxy[:1], gxy[:1])

        # Inject uncorrelated animated corner PiP distractor widgets into 50% of training transitions
        dist_sel = torch.rand((n_data,), generator=gen, device=device) < 0.50
        x0_tr, x1_tr, x2_tr = x0_clean.clone(), x1_clean.clone(), x2_clean.clone()
        x0_tr[dist_sel] = synthesize_high_entropy_distractor_frames(x0_tr[dist_sel], seed=sd * 11 + 1)
        x1_tr[dist_sel] = synthesize_high_entropy_distractor_frames(x1_tr[dist_sel], seed=sd * 11 + 2)
        x2_tr[dist_sel] = synthesize_high_entropy_distractor_frames(x2_tr[dist_sel], seed=sd * 11 + 3)

        xb_tr = torch.stack([x0_tr, x1_tr, x2_tr], dim=1)
        xb_clean = torch.stack([x0_clean, x1_clean, x2_clean], dim=1)
        ab_all = torch.stack([a0, a1], dim=1)
        rb_all = torch.stack([r0, r1], dim=1)
        vb_all = torch.stack([v0, v1], dim=1)

        xy_diag0 = torch.empty((192, 2), device=device).uniform_(-0.68, 0.68, generator=gen)
        g_diag = fixed_goal.expand(192, -1)
        a_diag = torch.empty((192, 2, 2), device=device).uniform_(-1.0, 1.0, generator=gen)
        xy_diag1 = step_planar(xy_diag0, a_diag[:, 0])
        xy_diag2 = step_planar(xy_diag1, a_diag[:, 1])
        xd0 = render_visual_planar_batch(xy_diag0, g_diag)
        xd1 = render_visual_planar_batch(xy_diag1, g_diag)
        xd2 = render_visual_planar_batch(xy_diag2, g_diag)

        for mk in PROBE_METHODS:
            torch.manual_seed(sd + 500)
            cfg = AntiCollapseZooConfig(
                method=mk,
                action_dim=2,
                latent_dim=128,
                n_layers=2,
                n_heads=4,
                ha_dim=32,
                task_grounded_readout=False,
            )
            model = AntiCollapseControlledJEPA(cfg).to(device).train()
            opt = torch.optim.AdamW(model.parameters(), lr=9.0e-4, weight_decay=2.0e-2)
            for st_i in range(train_steps):
                ix = torch.randint(0, n_data, (96,), device=device)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_ok):
                    loss, _ = model.compute_loss(
                        xb_tr[ix],
                        ab_all[ix],
                        rb_all[ix],
                        vb_all[ix],
                        xg_clean.expand(96, -1, -1, -1),
                        x_subgoal=xb_tr[ix, 2],
                        is_expert=is_exp[ix],
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                model.update_ema(progress=st_i / float(train_steps))

            # Phase 2: Converged Stationary Readout Fit on frozen SSL encoder (matches run_v16 protocol)
            ro_params = (
                list(model.spatial_proj.parameters())
                + list(model.subgoal_head.parameters())
                + list(model.policy_head.parameters())
                + list(model.value_head.parameters())
                + list(model.reward_head.parameters())
            )
            opt_ro = torch.optim.AdamW(ro_params, lr=1.2e-3, weight_decay=1.0e-3)
            model.encoder.eval()
            if model.simsiam_bn is not None:
                model.simsiam_bn.eval()
            if model.simplicial is not None:
                model.simplicial.eval()
            for _ in range(readout_steps):
                ix = torch.randint(0, n_data, (96,), device=device)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_ok):
                    loss_ro, _ = model.compute_loss(
                        xb_clean[ix],
                        ab_all[ix],
                        rb_all[ix],
                        vb_all[ix],
                        xg_clean.expand(96, -1, -1, -1),
                        x_subgoal=xb_clean[ix, 2],
                        is_expert=is_exp[ix],
                    )
                opt_ro.zero_grad(set_to_none=True)
                loss_ro.backward()
                opt_ro.step()
            model.eval()

            diag = diagnose_latent_collapse(
                model.encode, model.pool, model.predict_next, xd0, xd1, xd2, a_diag
            )
            for k_d, v_d in diag.items():
                per_method[mk][k_d].append(float(v_d))

            # Batched 24-episode closed-loop CEM evaluation (Clean & Animated Distractor)
            n_ep = 24
            g_ep = torch.Generator(device=device).manual_seed(sd * 1000 + 31)
            init_xy = torch.empty((n_ep, 2), device=device).uniform_(-0.66, 0.25, generator=g_ep)
            tgt_xy = fixed_goal.expand(n_ep, -1)

            for mode_name, inject_dist in (("clean_cem_sr", False), ("distractor_cem_sr", True)):
                cur_xy = init_xy.clone()
                xg_b = render_visual_planar_batch(tgt_xy, tgt_xy)
                if inject_dist:
                    xg_b = synthesize_high_entropy_distractor_frames(xg_b, seed=sd * 77 + 99)
                with torch.no_grad():
                    zg_b = model.encode_target(xg_b)
                reached = torch.zeros((n_ep,), dtype=torch.bool, device=device)
                for t_ep in range(12):
                    xc = render_visual_planar_batch(cur_xy, tgt_xy)
                    if inject_dist:
                        xc = synthesize_high_entropy_distractor_frames(xc, seed=sd * 97 + t_ep)
                    with torch.no_grad():
                        zc = model.encode(xc)
                        act_b = plan_cem_batched(model, zc, zg_b)
                    cur_xy = step_planar(cur_xy, act_b)
                    reached = reached | ((cur_xy - tgt_xy).norm(dim=-1) <= 0.14)
                per_method[mk][mode_name].append(100.0 * float(reached.float().mean().item()))

        print(
            f"[v21b Anti-Collapse sd={sd}] "
            + " | ".join(
                f"{m}: DistSR={per_method[m]['distractor_cem_sr'][-1]:.0f}% CtrlVar={per_method[m]['ctrl_var_pct'][-1]:.0f}% IDM={per_method[m]['idm_r2_pct'][-1]:.0f}%"
                for m in ("unregularized", "sigreg_lewm", "sadl_supply_demand", "gramreg_kalman")
            ),
            flush=True,
        )

    rows: List[Dict[str, Any]] = []
    for mk in PROBE_METHODS:
        meta = ANTI_COLLAPSE_CREDITS_REGISTRY[mk]
        rec: Dict[str, Any] = {
            "method": mk,
            "family": meta["family"],
            "short_name": meta["short_name"],
            "repos": meta["repos"],
        }
        for k_m, vals in per_method[mk].items():
            rec[f"{k_m}_mean"] = round(float(np.mean(vals)), 2)
            rec[f"{k_m}_std"] = round(float(np.std(vals)), 2)
            rec[f"{k_m}_per_seed"] = [round(x, 2) for x in vals]
        rows.append(rec)
    rows.sort(key=lambda r: r["distractor_cem_sr_mean"], reverse=True)

    payload = {
        "benchmark": "LatentLab Anti-Collapse Zoo Controlled Probe v2.1b (Pure SSL Readout Detach · Animated Corner PiP Distractors)",
        "seeds": list(SEEDS),
        "task_grounded_readout": False,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "error_count": 0,
        "leaderboard": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[v21b Anti-Collapse Probe COMPLETE in {payload['elapsed_sec']}s] -> {out_json}", flush=True)
    for r in rows:
        print(
            f"  {r['method']:20s} | DistSR={r['distractor_cem_sr_mean']:5.1f}%+-{r['distractor_cem_sr_std']:4.1f}% "
            f"| CleanSR={r['clean_cem_sr_mean']:5.1f}% | CtrlVar={r['ctrl_var_pct_mean']:5.1f}% "
            f"| IDM_R2={r['idm_r2_pct_mean']:5.1f}% | eRank={r['erank_mean']:5.1f}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="benchmarks/v21b_anti_collapse_zoo_gramreg_ablation.json")
    args = ap.parse_args()
    run_probe(Path(args.out))


if __name__ == "__main__":
    main()
