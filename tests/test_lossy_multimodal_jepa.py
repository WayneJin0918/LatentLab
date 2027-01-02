"""CPU unit tests for Lossy Multimodal JEPA (v2), Collinearity Deconfounding, and Residual Spike Forecasting."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from latentlab.models import (
    CollapseGuard,
    LossyMultimodalJEPALoss,
    PrecisionGatedResidualForecaster,
    fit_deconfounded_translational_increment,
    lossy_multimodal_jepa_loss,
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


def test_lossy_multimodal_jepa_v2_invariants_and_unlabeled_force_recovery() -> None:
    torch.manual_seed(11)
    z_a1 = torch.randn(20, 8, requires_grad=True)
    z_b = torch.randn(20, 8, requires_grad=True)
    gate_a = (torch.arange(20) >= 5).float()

    loss1, sh1, pa1, pb1 = lossy_multimodal_jepa_loss(z_a1, z_b, shared_dim=3, gate_a=gate_a)
    loss1.backward()
    assert z_a1.grad is not None and float(z_a1.grad[:5].abs().max().item()) == 0.0
    assert float(pa1[:5].abs().max().item()) == 0.0

    z_a2_raw = z_a1.detach().clone()
    z_a2_raw[:5] = float("nan")
    z_a2 = z_a2_raw.requires_grad_(True)
    loss2, sh2, _, pb2 = lossy_multimodal_jepa_loss(z_a2, z_b.detach(), shared_dim=3, gate_a=gate_a)
    loss2.backward()
    assert torch.allclose(loss1.detach(), loss2.detach(), atol=1e-6)
    assert torch.allclose(sh1.detach(), sh2.detach(), atol=1e-6)
    assert torch.allclose(pb1.detach(), pb2.detach(), atol=1e-6)
    assert z_a2.grad is not None and torch.isfinite(z_a2.grad).all()

    # Alive-gate NaN must propagate loudly instead of silently dropping rows.
    z_alive_nan = torch.full((8, 8), float("nan"), requires_grad=True)
    l_nan, _, _, _ = lossy_multimodal_jepa_loss(z_alive_nan, torch.randn(8, 8), shared_dim=3, gate_a=torch.ones(8))
    assert torch.isnan(l_nan)

    # High shared_dim=64, B=128 preserves >95% independent private variance & B=1 matches row 0 identically.
    loss_64 = LossyMultimodalJEPALoss(shared_dim=64, priv_dim_a=32, priv_dim_b=32)
    for _ in range(150):
        s, pa, pb = torch.randn(128, 64), torch.randn(128, 32), torch.randn(128, 32)
        loss_64(torch.cat((s, pa), -1), torch.cat((s, pb), -1))
    loss_64.eval()
    s_ev, pa_ev, pb_ev = torch.randn(128, 64), torch.randn(128, 32), torch.randn(128, 32)
    za_ev, zb_ev = torch.cat((s_ev, pa_ev), -1), torch.cat((s_ev, pb_ev), -1)
    out_128 = loss_64(za_ev, zb_ev, return_latents=True)
    out_1 = loss_64(za_ev[:1], zb_ev[:1], return_latents=True)
    assert isinstance(out_128, tuple) and isinstance(out_1, tuple)
    assert float((out_128[3].var(0).mean() / pb_ev.var(0).mean()).item()) > 0.95
    assert torch.allclose(out_128[3][:1], out_1[3], atol=1e-6)

    with pytest.raises(ValueError, match="training-only"):
        loss_64(za_ev[:4], zb_ev[:4], calib_mask_b=torch.ones(4))

    # Symmetric Huber outlier attenuation in Modality B and Modality A.
    loss_hub = LossyMultimodalJEPALoss(shared_dim=4, priv_dim_a=4, huber_clip=2.0)
    loss_hub.eval()
    z0, z_spike = torch.zeros(4, 4), torch.zeros(4, 4)
    z_spike[0] = 50.0
    fb = loss_hub.fuse_step(z0, z_spike, torch.ones(4), torch.ones(4))
    fa = loss_hub.fuse_step(z_spike, z0, torch.ones(4), torch.ones(4))
    assert torch.allclose(fa, fb, atol=1e-6) and float(fb[0, 0].item()) < 5.0

    # Unlabeled (calib_mask=None in BOTH train and eval!) private force recovery + CollapseGuard health.
    n = 480
    q = torch.empty(n, 6).uniform_(-1.5, 1.5)
    wall = torch.empty(n, 1).uniform_(-1.0, 0.25)
    in_c = q[:, :1] < wall
    c_raw = torch.randn(n, 6)
    f_ext = torch.where(in_c, (wall - q[:, :1]) * 2.2 + 1.5 * c_raw, 0.2 * c_raw)
    grav = torch.cos(0.5 * math.pi * q) + 0.6 * (q.square() - 1.0)
    enc_a = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 12))
    enc_b = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 12))
    dec_b = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 12))
    loss_unlab = LossyMultimodalJEPALoss(shared_dim=6, priv_dim_a=6, priv_dim_b=6, huber_clip=2.0)
    xa = torch.cat((q, torch.randn(n, 6)), dim=-1)
    xb = torch.cat((q, grav + f_ext), dim=-1)
    opt = torch.optim.AdamW([*enc_a.parameters(), *enc_b.parameters(), *dec_b.parameters()], lr=4e-3)
    for _ in range(160):
        opt.zero_grad()
        out_u = loss_unlab(enc_a(xa[:320]), enc_b(xb[:320]), return_latents=True)
        assert isinstance(out_u, tuple)
        l_mm, sh, _, pb = out_u
        rec = F.mse_loss(dec_b(torch.cat((sh.detach(), pb), dim=-1)), xb[:320])
        (l_mm + 10.0 * rec).backward()
        opt.step()

    loss_unlab.eval()
    with torch.no_grad():
        out_ev = loss_unlab(enc_a(xa), enc_b(xb), return_latents=True)
        assert isinstance(out_ev, tuple)
        _, sh_all, _, pb_all = out_ev
    rep = CollapseGuard().inspect(torch.cat((sh_all, pb_all), dim=-1))
    assert rep.healthy, f"Expected healthy CollapseGuard report, got {rep}"
    assert _probe_r2(pb_all[:320], f_ext[:320], pb_all[320:], f_ext[320:]) > 0.60


def test_closed_loop_collinearity_breaker_and_residual_forecaster() -> None:
    torch.manual_seed(505)
    n = 360
    p_t = torch.randn(n, 3) * 0.12
    u_trans = (-10.0 * p_t + 0.03 * torch.randn(n, 3)).clamp(-1.0, 1.0)
    u_7d = torch.cat((u_trans, torch.zeros(n, 3), torch.ones(n, 1)), dim=-1)
    p_next = p_t + 0.015 * u_trans
    z_t = p_t + 0.045 * torch.randn(n, 3)
    z_next = p_next + 0.045 * torch.randn(n, 3)

    feat = torch.cat((u_7d, z_t), dim=-1).double()
    w_naive = torch.linalg.solve(feat.T @ feat + (0.05 * n) * torch.eye(10, dtype=torch.float64), feat.T @ z_next.double())
    assert bool((torch.diag(w_naive[:3, :3]) < 0.0).all().item())

    w_inc = fit_deconfounded_translational_increment(z_t, z_next, u_7d, translational_dims=3, lam_action=0.02)
    assert bool((torch.diag(w_inc[:3, :3]) > 0.008).all().item())
    u_idle = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    assert float((u_idle @ w_inc).abs().max().item()) == 0.0

    z_all = torch.randn(180, 12)
    act = torch.randn(180, 4)
    f_base = torch.rand(180) * 4.0
    spike = F.relu(1.6 * act[:, 0] + 1.2 * z_all[:, 0])
    f_next = f_base + spike + 0.08 * torch.randn(180)
    fore = PrecisionGatedResidualForecaster(latent_dim=12, action_dim=4)
    cal = fore.fit(z_all[:120], act[:120], f_base[:120], f_next[:120], epochs=120, seed=19)
    assert 0.05 <= cal["alpha_bus"] <= 0.95

    with torch.no_grad():
        p_ok = fore(z_all[120:], act[120:], f_base[120:], torch.ones(60)).squeeze(-1)
        p_pure = fore(z_all[120:], act[120:], None).squeeze(-1)
        f_nan = torch.full((60,), float("nan"))
        p_drop = fore(z_all[120:], act[120:], f_nan, torch.zeros(60)).squeeze(-1)
    assert float((p_drop - p_pure).abs().max().item()) == 0.0
    rmse_ok = float((p_ok - f_next[120:]).square().mean().sqrt().item())
    rmse_react = float((f_base[120:] - f_next[120:]).square().mean().sqrt().item())
    rmse_pure = float((p_pure - f_next[120:]).square().mean().sqrt().item())
    assert rmse_ok < rmse_react and rmse_ok < rmse_pure
