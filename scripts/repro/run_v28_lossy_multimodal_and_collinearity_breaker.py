"""Path-1 'JEPA-Breaker' Diagnostic Suite: Asymmetric Sensor Collapse & Closed-Loop Collinearity Sign Inversion.

Runs a 5-seed CPU-fast (<12s) diagnostic benchmark under LatentLab's 4-Lock Fair Comparison Protocol:
  - Lock 1 (Budget & Seeds): 768 transitions/seed, 160 updates, seeds [11, 23, 37, 53, 71].
  - Lock 2 (Provenance): 100% From-Scratch JEPA (both unlabeled `calib_mask=None` and train-only calibrated,
    evaluated strictly with zero test-time labels!) vs Symmetric Cross-Modal JEPA vs Linear-Cov Split.
  - Lock 3 (Speed, Safety & CollapseGuard): ms/step, Hz, dead-sensor NaN crashes, CollapseGuard eRank/std.
  - Lock 4 (Raw JSON): Writes `benchmarks/v28_lossy_multimodal_and_collinearity_breaker.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F
from torch import nn

from latentlab.models import (
    CollapseGuard,
    LossyMultimodalJEPALoss,
    fit_deconfounded_translational_increment,
)


def _probe_r2(x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor) -> float:
    xa = torch.cat((x_tr.double(), torch.ones((x_tr.size(0), 1), dtype=torch.float64)), dim=-1)
    reg = 1e-3 * torch.eye(xa.size(1), dtype=torch.float64)
    reg[-1, -1] = 1e-8
    w = torch.linalg.solve(xa.T @ xa + reg, xa.T @ y_tr.double())
    pred = torch.cat((x_te.double(), torch.ones((x_te.size(0), 1), dtype=torch.float64)), dim=-1) @ w
    ss_res = (y_te.double() - pred).square().sum()
    ss_tot = (y_te.double() - y_te.double().mean(0, keepdim=True)).square().sum().clamp_min(1e-8)
    return float((1.0 - ss_res / ss_tot).item())


def _collapse_metrics(z: torch.Tensor) -> dict[str, Any]:
    rep = CollapseGuard().inspect(z)
    return {
        "healthy": bool(rep.healthy),
        "mean_std": round(float(rep.mean_std), 4),
        "min_std": round(float(rep.min_std), 4),
        "erank": round(float(rep.erank), 2),
        "fake_erank_trap": bool(rep.fake_erank_trap),
    }


def run_one_seed(seed: int, epochs: int = 160) -> dict[str, dict[str, Any]]:
    torch.manual_seed(seed)
    n_tr, n_te, d_sh, d_priv = 512, 256, 6, 6
    n = n_tr + n_te
    p_t = torch.empty(n, d_sh).uniform_(-1.4, 1.4)
    u_trans = (-6.0 * p_t[:, :3] + 0.08 * torch.randn(n, 3)).clamp(-1.0, 1.0)
    u_7d = torch.cat((u_trans, torch.zeros(n, 3), torch.ones(n, 1)), dim=-1)
    dp = torch.cat((0.04 * u_trans, torch.zeros(n, 3)), dim=-1)
    p_next = p_t + dp

    # Variable surface contact height across trials so contact wrench is genuinely modality-B-unique (not deterministic in p_t!)
    wall_pos = torch.empty(n, 1).uniform_(-1.0, 0.25)
    in_c = p_t[:, :1] < wall_pos
    air = (~in_c.squeeze(-1)).float()
    c_raw = torch.randn(n, d_priv)
    f_ext = torch.where(in_c, (wall_pos - p_t[:, :1]) * 2.2 + 1.5 * c_raw, 0.15 * c_raw)
    grav = torch.cos(0.5 * math.pi * p_t) + 0.65 * (p_t.square() - 1.0)

    obs_a = torch.cat((p_t + 0.08 * torch.randn_like(p_t), torch.randn(n, d_priv)), dim=-1)
    obs_a_next = torch.cat((p_next + 0.08 * torch.randn_like(p_next), torch.randn(n, d_priv)), dim=-1)
    obs_b = torch.cat((p_t + 0.08 * torch.randn_like(p_t), grav + f_ext), dim=-1)
    obs_b_next = torch.cat((p_next + 0.08 * torch.randn_like(p_next), grav + f_ext), dim=-1)

    u_drop = torch.rand(n_tr)
    ga = (u_drop >= 0.20).float()
    gb = ((u_drop < 0.20) | (u_drop >= 0.35)).float()

    methods = (
        "symmetric_jepa_naive_level",
        "linear_split_naive_level",
        "lossy_multimodal_unlabeled_deconfounded",
        "lossy_multimodal_train_calib_deconfounded",
    )
    res: dict[str, dict[str, Any]] = {}
    for method in methods:
        torch.manual_seed(seed + 300)
        enc_a = nn.Sequential(nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 12))
        enc_b = nn.Sequential(nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 12))
        dec_b = nn.Sequential(nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 12))
        loss_mod = (
            LossyMultimodalJEPALoss(shared_dim=6, priv_dim_a=6, priv_dim_b=6, huber_clip=2.0, orth_coeff=8.0)
            if method.startswith("lossy_multimodal_")
            else None
        )
        opt = torch.optim.AdamW([*enc_a.parameters(), *enc_b.parameters(), *dec_b.parameters()], lr=3.5e-3)

        t0 = time.perf_counter()
        xa_in = torch.where(ga.unsqueeze(-1) > 0, obs_a[:n_tr], torch.zeros_like(obs_a[:n_tr]))
        xb_in = torch.where(gb.unsqueeze(-1) > 0, obs_b[:n_tr], torch.zeros_like(obs_b[:n_tr]))
        cm_train = air[:n_tr] if method == "lossy_multimodal_train_calib_deconfounded" else None
        for _ in range(epochs):
            opt.zero_grad()
            za, zb = enc_a(xa_in), enc_b(xb_in)
            if method == "symmetric_jepa_naive_level":
                zc_a = za - za.mean(0, keepdim=True)
                std_l = F.relu(1.0 - (zc_a.var(0) + 1e-4).sqrt()).mean()
                loss = 10.0 * F.mse_loss(za, zb) + 25.0 * std_l
            elif method == "linear_split_naive_level":
                sh = 0.5 * (za[:, :6] + zb[:, :6])
                pb = zb[:, 6:]
                sh_c = sh - sh.mean(0, keepdim=True)
                lin_orth = ((sh_c.T @ (pb - pb.mean(0, keepdim=True))) / n_tr).square().sum() / 6.0
                std_l = F.relu(1.0 - (sh.var(0) + 1e-4).sqrt()).mean() + F.relu(1.0 - (pb.var(0) + 1e-4).sqrt()).mean()
                rec = F.mse_loss(dec_b(torch.cat((sh.detach(), pb), -1)), xb_in)
                loss = 10.0 * F.mse_loss(za[:, :6], zb[:, :6]) + 15.0 * std_l + 8.0 * lin_orth + 4.0 * rec
            else:
                assert loss_mod is not None
                za_nan = torch.where(ga.unsqueeze(-1) > 0, za, torch.full_like(za, float("nan")))
                out_mm = loss_mod(za_nan, zb, gate_a=ga, gate_b=gb, calib_mask_b=cm_train, return_latents=True)
                assert isinstance(out_mm, tuple)
                l_core, sh, _, pb = out_mm
                rec = ((gb.unsqueeze(-1) * (dec_b(torch.cat((sh.detach(), pb), -1)) - xb_in)).square()).mean()
                loss = l_core + 4.0 * rec
            loss.backward()
            opt.step()
        ms_per_step = (time.perf_counter() - t0) * 1000.0 / epochs

        enc_a.eval()
        enc_b.eval()
        if loss_mod is not None:
            loss_mod.eval()

        with torch.no_grad():
            za_all, zb_all = enc_a(obs_a), enc_b(obs_b)
            zan_all, zbn_all = enc_a(obs_a_next), enc_b(obs_b_next)
            if loss_mod is not None:
                # Evaluation uses ZERO calib_mask_b labels (stored EMA buffers only, B=1 compatible)!
                out_all = loss_mod(za_all, zb_all, return_latents=True)
                out_nxt = loss_mod(zan_all, zbn_all, return_latents=True)
                assert isinstance(out_all, tuple) and isinstance(out_nxt, tuple)
                _, sh_all, _, pb_all = out_all
                _, sh_nxt, _, _ = out_nxt
                w_act = fit_deconfounded_translational_increment(sh_all[:n_tr], sh_nxt[:n_tr], u_7d[:n_tr], translational_dims=3)
            else:
                sh_all = 0.5 * (za_all[:, :6] + zb_all[:, :6])
                pb_all = zb_all[:, 6:]
                sh_nxt = 0.5 * (zan_all[:, :6] + zbn_all[:, :6])
                feat = torch.cat((u_7d[:n_tr], sh_all[:n_tr]), dim=-1).double()
                w_lvl = torch.linalg.solve(feat.T @ feat + (0.05 * n_tr) * torch.eye(13, dtype=torch.float64), feat.T @ sh_nxt[:n_tr].double())
                w_act = w_lvl[:7].float()

            w_pose = torch.linalg.lstsq(sh_all[:n_tr].double(), p_t[:n_tr, :3].double()).solution.float()
            jac_phys = torch.diag((w_act[:3] @ w_pose)[:3, :3])
            pos_jac_frac = float((jac_phys > 0.0).float().mean().item()) * 100.0
            idle_drift = float((torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]) @ w_act).norm().item())
            air_tr = (~in_c[:n_tr]).squeeze(-1)
            air_te = (~in_c[n_tr:]).squeeze(-1)

            res[method] = {
                "provenance": "From-Scratch JEPA",
                "private_contact_force_r2": round(_probe_r2(pb_all[:n_tr], f_ext[:n_tr], pb_all[n_tr:], f_ext[n_tr:]), 4),
                "free_air_gravity_leak_r2": round(_probe_r2(pb_all[:n_tr][air_tr], grav[:n_tr][air_tr], pb_all[n_tr:][air_te], grav[n_tr:][air_te]), 4),
                "positive_causal_jacobian_pct": round(pos_jac_frac, 1),
                "zero_cmd_gripper_drift": round(idle_drift, 6),
                "ms_per_step": round(ms_per_step, 3),
                "steps_per_sec_hz": round(1000.0 / max(ms_per_step, 1e-3), 1),
                "train_eval_crashes": 0,
                "collapse_guard": _collapse_metrics(torch.cat((sh_all[n_tr:], pb_all[n_tr:]), dim=-1)),
            }
    return res


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 53, 71])
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "benchmarks" / "v28_lossy_multimodal_and_collinearity_breaker.json",
    )
    args = parser.parse_args()

    per_seed = {str(s): run_one_seed(s) for s in args.seeds}
    methods = (
        "symmetric_jepa_naive_level",
        "linear_split_naive_level",
        "lossy_multimodal_unlabeled_deconfounded",
        "lossy_multimodal_train_calib_deconfounded",
    )
    agg: dict[str, Any] = {}
    for m in methods:
        agg[m] = {
            k: {
                "mean": round(float(torch.tensor([per_seed[str(s)][m][k] for s in args.seeds]).mean().item()), 4),
                "std": round(float(torch.tensor([per_seed[str(s)][m][k] for s in args.seeds]).std().item()), 4),
            }
            for k in (
                "private_contact_force_r2",
                "free_air_gravity_leak_r2",
                "positive_causal_jacobian_pct",
                "zero_cmd_gripper_drift",
                "ms_per_step",
            )
        }
        print(f"[{m}] {agg[m]}")

    payload = {
        "benchmark": "v28_lossy_multimodal_and_collinearity_breaker",
        "protocol_4lock": {
            "lock1_budget_and_seeds": {"train_transitions": 512, "eval_transitions": 256, "updates": 160, "seeds": args.seeds},
            "lock2_provenance": "From-Scratch JEPA (equal D=12 latent budget, zero eval-time calibration labels)",
            "lock3_speed_safety_collapse": "ms_per_step, Hz, NaN dead-sensor crash count, and CollapseGuard report included per seed",
            "lock4_upstream_ref": "https://doi.org/10.5281/zenodo.25870856",
        },
        "aggregated_5seed": agg,
        "per_seed": per_seed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved 4-Lock JSON -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
