"""Minimal Intersection-Complement Multimodal JEPA & Closed-Loop Collinearity Deconfounding.

Addresses three failure modes in multimodal action-conditioned JEPA world models:
  1. Symmetric cross-modal alignment objectives erase modality-unique physical factors observed by only one sensor
     (Liang et al., NeurIPS 2023; Dufumier et al., ICLR 2025), while partial/lossy sensors violate the noiseless
     observability conditions of separately trained unimodal JEPAs (Balestriero & LeCun, 2026, arXiv:2610.39302)
     and linear orthogonality in Domain Separation Networks (Bousmalis et al., NeurIPS 2016) lacks sensor-dropout
     gating and curved shared-to-private kinematic residualization.
  2. Closed-loop demonstration policies (`u_t = -K_p p_t`) invert naive level world-model action Jacobians
     (`z_{t+1} = A z_t + B u_t` yields `B < 0` under encoder noise + L2 shrinkage), while constant gripper
     channels (`u_6 = 1.0`) induce nonzero drift at zero translational command.
  3. Latent bottleneck compression introduces baseline resting-force bias on healthy high-rate sensors,
     resolved by LOOCV Kalman precision-gated residual anchoring with exact 0.0 dead-bus NaN leakage.

Reference: Boissiere (2027), doi:10.5281/zenodo.25870856 (`TPFLegionaire/jepa-lossy-multimodal` v0.6.0).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _off_diag(mat: torch.Tensor) -> torch.Tensor:
    d = mat.size(0)
    return mat.flatten()[:-1].view(d - 1, d + 1)[:, 1:].flatten()


def _weighted_vcreg(
    z: torch.Tensor,
    gate: torch.Tensor,
    std_coeff: float = 25.0,
    cov_coeff: float = 1.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    n_eff = gate.sum()
    valid = (n_eff >= 2.0).to(torch.float32)
    ns = n_eff.clamp_min(2.0)
    mean = (gate * z).sum(dim=0, keepdim=True) / ns
    zc = gate.sqrt() * (z - mean)
    denom = (ns - 1.0).clamp_min(1.0)
    var = zc.square().sum(dim=0) / denom
    std_loss = F.relu(1.0 - (var + eps).sqrt()).mean() * 0.5
    cov = (zc.T @ zc) / denom
    cov_loss = _off_diag(cov).square().sum() / z.size(1)
    return valid * (std_coeff * std_loss + cov_coeff * cov_loss)


class LossyMultimodalJEPALoss(nn.Module):
    """Dataset-wide EMA intersection-complement multimodal JEPA loss (`v0.6.0`).

    Maintains running Gramian sufficient statistics rather than per-batch ridge solves so:
      - `>95%` of independent private variance survives even at `shared_dim >= 64, batch_size = 128`,
      - private latents evaluate pointwise (`batch_size = 1` supported, zero batch-neighbor coupling),
      - unlabeled default (`calib_mask = None`) recovers private factors without privileged contact labels
        while strictly forbidding `calib_mask` at `eval()`,
      - optional `huber_clip` attenuates alive-frame outliers symmetrically in either modality, and
      - only explicitly gated-off rows (`gate == 0`) mask `NaN`, so diverging `gate == 1` encoders fail loud.
    """

    def __init__(
        self,
        shared_dim: int,
        priv_dim_a: int | None = None,
        priv_dim_b: int | None = None,
        *,
        ema_decay: float = 0.08,
        ridge_lambda: float = 0.10,
        align_coeff: float = 10.0,
        orth_coeff: float = 4.0,
        std_coeff: float = 25.0,
        cov_coeff: float = 1.0,
        huber_clip: float | None = None,
        epsilon: float = 1e-4,
    ) -> None:
        super().__init__()
        if shared_dim < 1:
            raise ValueError("shared_dim must be at least 1.")
        if not math.isfinite(ema_decay) or not (0.0 < ema_decay <= 1.0):
            raise ValueError("ema_decay must be finite and in (0, 1].")
        if not math.isfinite(ridge_lambda) or ridge_lambda <= 0.0:
            raise ValueError("ridge_lambda must be finite and positive.")
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon must be finite and positive.")
        if any(not math.isfinite(c) or c < 0.0 for c in (align_coeff, orth_coeff, std_coeff, cov_coeff)):
            raise ValueError("loss coefficients must be finite and nonnegative.")
        if huber_clip is not None and (not math.isfinite(huber_clip) or huber_clip <= 0.0):
            raise ValueError("huber_clip must be finite and positive when set.")

        self.shared_dim = int(shared_dim)
        m = min(self.shared_dim, 6)
        ii, jj = torch.triu_indices(m, m, offset=1)
        self.register_buffer("_pair_i", ii, persistent=False)
        self.register_buffer("_pair_j", jj, persistent=False)
        self.lin_basis_dim = 1 + self.shared_dim
        self.full_basis_dim = 1 + 3 * self.shared_dim + ii.numel()

        lin_mask = torch.zeros((self.full_basis_dim, 1), dtype=torch.float32)
        lin_mask[: self.lin_basis_dim] = 1.0
        full_mask = torch.ones((self.full_basis_dim, 1), dtype=torch.float32)
        self.register_buffer("_lin_col_mask", lin_mask, persistent=False)
        self.register_buffer("_full_col_mask", full_mask, persistent=False)

        self.ema_decay = float(ema_decay)
        self.ridge_lambda = float(ridge_lambda)
        self.align_coeff = float(align_coeff)
        self.orth_coeff = float(orth_coeff)
        self.std_coeff = float(std_coeff)
        self.cov_coeff = float(cov_coeff)
        self.huber_clip = None if huber_clip is None else float(huber_clip)
        self.epsilon = float(epsilon)

        self.register_buffer("_sh_center", torch.zeros((1, self.shared_dim), dtype=torch.float32))
        self.register_buffer("_sh_radius", torch.ones((), dtype=torch.float32))
        self.register_buffer("_nl_active_a", torch.zeros((), dtype=torch.float32))
        self.register_buffer("_nl_active_b", torch.zeros((), dtype=torch.float32))

        pa0 = 0 if priv_dim_a is None else int(priv_dim_a)
        pb0 = pa0 if priv_dim_b is None else int(priv_dim_b)
        k = self.full_basis_dim
        self.register_buffer("_gram_a", torch.eye(k, dtype=torch.float32))
        self.register_buffer("_gram_b", torch.eye(k, dtype=torch.float32))
        self.register_buffer("_rhs_a", torch.zeros((k, pa0), dtype=torch.float32))
        self.register_buffer("_rhs_b", torch.zeros((k, pb0), dtype=torch.float32))
        self.register_buffer("_w_nuis_a", torch.zeros((k, pa0), dtype=torch.float32))
        self.register_buffer("_w_nuis_b", torch.zeros((k, pb0), dtype=torch.float32))

    def _ensure_buffers(self, pa: int, pb: int, dev: torch.device) -> None:
        k = self.full_basis_dim
        if self._w_nuis_a.size(1) != pa or self._w_nuis_a.device != dev:
            self._gram_a = torch.eye(k, device=dev, dtype=torch.float32)
            self._rhs_a = torch.zeros((k, pa), device=dev, dtype=torch.float32)
            self._w_nuis_a = torch.zeros((k, pa), device=dev, dtype=torch.float32)
        if self._w_nuis_b.size(1) != pb or self._w_nuis_b.device != dev:
            self._gram_b = torch.eye(k, device=dev, dtype=torch.float32)
            self._rhs_b = torch.zeros((k, pb), device=dev, dtype=torch.float32)
            self._w_nuis_b = torch.zeros((k, pb), device=dev, dtype=torch.float32)
        if self._sh_center.device != dev:
            self._sh_center = self._sh_center.to(dev)
            self._sh_radius = self._sh_radius.to(dev)
            self._nl_active_a = self._nl_active_a.to(dev)
            self._nl_active_b = self._nl_active_b.to(dev)
            self._lin_col_mask = self._lin_col_mask.to(dev)
            self._full_col_mask = self._full_col_mask.to(dev)
            self._pair_i = self._pair_i.to(dev)
            self._pair_j = self._pair_j.to(dev)

    def _basis(self, z_shared: torch.Tensor) -> torch.Tensor:
        zb = 2.5 * torch.tanh(z_shared / 2.5)
        hp = 0.5 * math.pi
        ones = torch.ones((zb.size(0), 1), device=zb.device, dtype=zb.dtype)
        pairs = zb[:, self._pair_i] * zb[:, self._pair_j]
        return torch.cat((ones, zb, torch.cos(hp * zb), torch.sin(hp * zb), pairs), dim=-1)

    def fuse_step(self, sh_a: torch.Tensor, sh_b: torch.Tensor, gate_a: torch.Tensor, gate_b: torch.Tensor) -> torch.Tensor:
        ga = gate_a.reshape(-1, 1).float().clamp(0.0, 1.0)
        gb = gate_b.reshape(-1, 1).float().clamp(0.0, 1.0)
        sa, sb = sh_a.float(), sh_b.float()
        if self.huber_clip is not None:
            both = (ga > 0.0) & (gb > 0.0)
            inv_s = 1.0 / math.sqrt(self.shared_dim)
            ra = torch.linalg.vector_norm(sa - self._sh_center, dim=-1, keepdim=True) * inv_s
            rb = torch.linalg.vector_norm(sb - self._sh_center, dim=-1, keepdim=True) * inv_s
            th = self.huber_clip * self._sh_radius.clamp_min(1e-2)
            wa = torch.where(ra > th, th / ra.clamp_min(1e-6), torch.ones_like(ra))
            wb = torch.where(rb > th, th / rb.clamp_min(1e-6), torch.ones_like(rb))
            ga_eff = torch.where(both, ga * wa, ga)
            gb_eff = torch.where(both, gb * wb, gb)
            if self.training:
                with torch.no_grad():
                    g_any = (ga_eff + gb_eff).clamp_min(1e-6)
                    inlier = (ga_eff * sa.detach() + gb_eff * sb.detach()) / g_any
                    alive = ((ga > 0.0) | (gb > 0.0)).to(torch.float32)
                    cnt = alive.sum()
                    upd = ((cnt > 0.0) & torch.isfinite(inlier).all()).to(torch.float32)
                    denom = cnt.clamp_min(1.0)
                    b_ctr = torch.nan_to_num((inlier.clamp(-10.0, 10.0) * alive).sum(0, keepdim=True) / denom)
                    r_mid = torch.nan_to_num(((0.5 * (ra.detach() + rb.detach())).clamp(0.1, 10.0) * alive).sum() / denom)
                    self._sh_center.copy_(torch.where(upd > 0.5, 0.95 * self._sh_center + 0.05 * b_ctr, self._sh_center))
                    self._sh_radius.copy_(torch.where(upd > 0.5, 0.95 * self._sh_radius + 0.05 * r_mid, self._sh_radius))
            ga, gb = ga_eff, gb_eff
        g_sum = ga + gb
        return torch.where(g_sum > 0.0, (ga * sa + gb * sb) / g_sum.clamp_min(1e-6), torch.zeros_like(sa))

    def _residualize_and_orth(
        self,
        phi_full: torch.Tensor,
        raw_priv: torch.Tensor,
        gate: torch.Tensor,
        calib_mask: torch.Tensor | None,
        nl_flag: torch.Tensor,
        gram_buf: torch.Tensor,
        rhs_buf: torch.Tensor,
        w_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        has_cm = calib_mask is not None
        if self.training and has_cm:
            with torch.no_grad():
                nl_flag.fill_(1.0)

        col_mask = torch.where(nl_flag > 0.5, self._full_col_mask, self._lin_col_mask)
        phi = phi_full * col_mask.T
        z_priv = gate * (raw_priv - phi @ (w_buf * col_mask))

        if calib_mask is None:
            w_fit = gate
        else:
            w_cal = gate * calib_mask
            use_c = (w_cal.sum() >= 2.0).to(torch.float32)
            w_fit = use_c * w_cal + (1.0 - use_c) * gate

        nf = w_fit.sum()
        nf_safe = nf.clamp_min(1.0)
        valid_orth = (nf >= 2.0).to(torch.float32)
        phi_no_ic = phi[:, 1:]
        fc = w_fit * (phi_no_ic - (w_fit * phi_no_ic).sum(0, keepdim=True) / nf_safe)
        fn = fc / ((fc.square().sum(0, keepdim=True) / nf_safe) + self.epsilon).sqrt()
        zc = w_fit * (z_priv - (w_fit * z_priv).sum(0, keepdim=True) / nf_safe)
        orth_denom = (col_mask[1:].sum() * z_priv.size(1)).clamp_min(1.0)
        orth_loss = valid_orth * (((fn.T @ zc) / nf_safe).square().sum() / orth_denom)

        if self.training:
            with torch.no_grad():
                upd = ((nf >= 2.0) & torch.isfinite(raw_priv).all() & torch.isfinite(phi_full).all()).to(torch.float32)
                sw = w_fit.sqrt()
                pw = torch.nan_to_num(phi.detach() * sw)
                yw = torch.nan_to_num(raw_priv.detach() * sw)
                gram_b = (pw.T @ pw) / nf_safe
                rhs_b = (pw.T @ yw) / nf_safe
                gram_buf.copy_(upd * ((1.0 - self.ema_decay) * gram_buf + self.ema_decay * gram_b) + (1.0 - upd) * gram_buf)
                rhs_buf.copy_(upd * ((1.0 - self.ema_decay) * rhs_buf + self.ema_decay * rhs_b) + (1.0 - upd) * rhs_buf)

                sdev = torch.device("cpu") if phi_full.device.type == "mps" else phi_full.device
                cm64 = col_mask.to(sdev, torch.float64)
                active_outer = cm64 @ cm64.T
                reg_diag = torch.full((self.full_basis_dim,), self.ridge_lambda, device=sdev, dtype=torch.float64)
                reg_diag[0] = 1e-5
                sys_mat = gram_buf.to(sdev, torch.float64) * active_outer + torch.diag(
                    cm64.squeeze(-1) * reg_diag + (1.0 - cm64.squeeze(-1))
                )
                rhs_mat = rhs_buf.to(sdev, torch.float64) * cm64
                w_new = torch.linalg.solve(sys_mat, rhs_mat).to(phi_full.device, torch.float32) * col_mask
                w_buf.copy_(upd * w_new + (1.0 - upd) * w_buf)
        return z_priv, orth_loss

    def forward(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        gate_a: torch.Tensor | None = None,
        gate_b: torch.Tensor | None = None,
        calib_mask_a: torch.Tensor | None = None,
        calib_mask_b: torch.Tensor | None = None,
        return_latents: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.training and (calib_mask_a is not None or calib_mask_b is not None):
            raise ValueError("calib_mask_a and calib_mask_b are training-only; eval() uses stored EMA buffers.")
        if z_a.ndim != 2 or z_b.ndim != 2 or z_a.size(0) != z_b.size(0) or z_a.size(0) < 1:
            raise ValueError("z_a and z_b must be non-empty paired 2D tensors with equal batch size.")
        da, db, s = z_a.size(1), z_b.size(1), self.shared_dim
        if da <= s or db <= s:
            raise ValueError("shared_dim must be strictly less than both view widths.")

        b, dev = z_a.size(0), z_a.device
        self._ensure_buffers(da - s, db - s, dev)
        ones = torch.ones((b, 1), device=dev, dtype=torch.float32)
        ga = ones if gate_a is None else gate_a.reshape(b, 1).to(dev, torch.float32).clamp(0.0, 1.0)
        gb = ones if gate_b is None else gate_b.reshape(b, 1).to(dev, torch.float32).clamp(0.0, 1.0)
        cma = None if calib_mask_a is None else calib_mask_a.reshape(b, 1).to(dev, torch.float32).clamp(0.0, 1.0)
        cmb = None if calib_mask_b is None else calib_mask_b.reshape(b, 1).to(dev, torch.float32).clamp(0.0, 1.0)

        za = torch.where(ga > 0.0, z_a.float(), torch.zeros((b, da), device=dev, dtype=torch.float32))
        zb = torch.where(gb > 0.0, z_b.to(dev, torch.float32), torch.zeros((b, db), device=dev, dtype=torch.float32))
        sh_a, raw_pa, sh_b, raw_pb = za[:, :s], za[:, s:], zb[:, :s], zb[:, s:]
        z_sh = self.fuse_step(sh_a, sh_b, ga, gb)

        w_pair = ga * gb
        align_loss = (w_pair * (sh_a - sh_b).square()).sum() / (w_pair.sum() * s).clamp_min(1.0)
        phi_full = self._basis(z_sh.detach())
        z_pa, orth_a = self._residualize_and_orth(
            phi_full, raw_pa, ga, cma, self._nl_active_a, self._gram_a, self._rhs_a, self._w_nuis_a
        )
        z_pb, orth_b = self._residualize_and_orth(
            phi_full, raw_pb, gb, cmb, self._nl_active_b, self._gram_b, self._rhs_b, self._w_nuis_b
        )
        reg_loss = (
            _weighted_vcreg(z_sh, torch.maximum(ga, gb), self.std_coeff, self.cov_coeff, self.epsilon)
            + _weighted_vcreg(z_pa, ga, self.std_coeff, self.cov_coeff, self.epsilon)
            + _weighted_vcreg(z_pb, gb, self.std_coeff, self.cov_coeff, self.epsilon)
        )
        loss = self.align_coeff * align_loss + reg_loss + self.orth_coeff * (orth_a + orth_b)
        if return_latents:
            return loss, z_sh, z_pa, z_pb
        return loss


def lossy_multimodal_jepa_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    shared_dim: int,
    *,
    gate_a: torch.Tensor | None = None,
    gate_b: torch.Tensor | None = None,
    calib_mask_a: torch.Tensor | None = None,
    calib_mask_b: torch.Tensor | None = None,
    ridge_lambda: float = 0.10,
    align_coeff: float = 10.0,
    orth_coeff: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One-step functional wrapper over `LossyMultimodalJEPALoss` (for stateful training/eval use the `nn.Module`)."""
    mod = LossyMultimodalJEPALoss(
        shared_dim=shared_dim,
        ema_decay=1.0,
        ridge_lambda=ridge_lambda,
        align_coeff=align_coeff,
        orth_coeff=orth_coeff,
    ).to(z_a.device)
    out = mod(
        z_a,
        z_b,
        gate_a=gate_a,
        gate_b=gate_b,
        calib_mask_a=calib_mask_a,
        calib_mask_b=calib_mask_b,
        return_latents=True,
    )
    assert isinstance(out, tuple)
    return out


@torch.no_grad()
def fit_deconfounded_translational_increment(
    z_sh_t: torch.Tensor,
    z_sh_next: torch.Tensor,
    action_t: torch.Tensor,
    *,
    translational_dims: int = 3,
    lam_action: float = 2e-3,
) -> torch.Tensor:
    """Fit equilibrium-preserving homogeneous causal increment `Delta z_sh = u_{[:k]} B_u` (`Delta z_sh(0) == 0`)."""
    k = min(int(translational_dims), action_t.size(1))
    u_tr = action_t[:, :k].double()
    dz = (z_sh_next - z_sh_t).double()
    reg = torch.eye(k, device=u_tr.device, dtype=torch.float64) * (float(lam_action) * max(1, u_tr.size(0)))
    w_tr = torch.linalg.solve(u_tr.T @ u_tr + reg, u_tr.T @ dz).float()
    w_full = torch.zeros((action_t.size(1), z_sh_t.size(1)), device=action_t.device, dtype=torch.float32)
    w_full[:k] = w_tr
    return w_full


class PrecisionGatedResidualForecaster(nn.Module):
    """LOOCV Kalman precision-gated 1-step peak-force forecaster with exact 0.0 dead-bus NaN leakage."""

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 64, ridge_lambda: float = 2.5) -> None:
        super().__init__()
        self.in_dim = int(latent_dim + action_dim)
        self.ridge_lambda = float(ridge_lambda)
        self.boundary_head = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),
        )
        self.register_buffer("_w_delta", torch.zeros((self.in_dim + 1, 1), dtype=torch.float64))
        self.register_buffer("_alpha_bus", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("_fitted", torch.zeros((), dtype=torch.bool))

    def fit(
        self,
        z_next_pred: torch.Tensor,
        action: torch.Tensor,
        f_obs_t: torch.Tensor,
        f_peak_next: torch.Tensor,
        *,
        epochs: int = 160,
        lr: float = 4e-3,
        seed: int = 42,
    ) -> dict[str, float]:
        n = z_next_pred.size(0)
        if n < 8:
            raise ValueError("Require at least 8 transitions.")
        dev = z_next_pred.device
        xin = torch.cat((z_next_pred.float(), action.float()), dim=-1)
        fc = f_obs_t.reshape(n, 1).float()
        yn = f_peak_next.reshape(n, 1).float()

        torch.manual_seed(seed)
        perm = torch.randperm(n, device=dev)
        nv = max(4, n // 5) if n >= 20 else max(2, min(n // 5, n - 6))
        val_head = nn.Sequential(
            nn.Linear(self.in_dim, self.boundary_head[0].out_features),
            nn.SiLU(),
            nn.Linear(self.boundary_head[0].out_features, 1),
            nn.Softplus(),
        ).to(dev)
        opt_v = torch.optim.AdamW(val_head.parameters(), lr=lr, weight_decay=1e-3)
        for _ in range(epochs):
            opt_v.zero_grad()
            pv = val_head(xin[perm[nv:]])
            (F.smooth_l1_loss(pv, yn[perm[nv:]], beta=0.5) + 0.25 * F.mse_loss(pv, yn[perm[nv:]])).backward()
            opt_v.step()
        with torch.no_grad():
            mse_jepa = float((val_head(xin[perm[:nv]]) - yn[perm[:nv]]).square().mean().item()) + 1e-6

        torch.manual_seed(seed)
        for layer in self.boundary_head:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        opt_f = torch.optim.AdamW(self.boundary_head.parameters(), lr=lr, weight_decay=1e-3)
        for _ in range(epochs):
            opt_f.zero_grad()
            pf = self.boundary_head(xin)
            (F.smooth_l1_loss(pf, yn, beta=0.5) + 0.25 * F.mse_loss(pf, yn)).backward()
            opt_f.step()
        self.eval()

        with torch.no_grad():
            dy = (yn - fc).double()
            xa = torch.cat((xin.double(), torch.ones((n, 1), device=dev, dtype=torch.float64)), dim=-1)
            reg = torch.eye(xa.size(1), device=dev, dtype=torch.float64) * (self.ridge_lambda * n)
            reg[-1, -1] = 1e-8
            amat = xa.T @ xa + reg
            w_d = torch.linalg.solve(amat, xa.T @ dy)
            h_diag = (xa * torch.linalg.solve(amat, xa.T).T).sum(-1, keepdim=True).clamp(0.0, 1.0 - 1e-4)
            d_hat = xa @ w_d
            d_loo = (dy - (dy - d_hat) / (1.0 - h_diag)).float()
            mse_live = float(((fc + d_loo).clamp_min(0.0) - yn).square().mean().item()) + 1e-6
            alpha = max(0.05, min(0.95, (1.0 / mse_live) / ((1.0 / mse_live) + (1.0 / mse_jepa))))
            self._w_delta.copy_(w_d)
            self._alpha_bus.fill_(alpha)
            self._fitted.fill_(True)
        return {"alpha_bus": alpha, "mse_live_loocv": mse_live, "mse_jepa_oof": mse_jepa}

    def forward(
        self,
        z_next_pred: torch.Tensor,
        action: torch.Tensor,
        f_obs_t: torch.Tensor | None = None,
        gate_b: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = z_next_pred.size(0)
        if b == 0:
            return z_next_pred.new_zeros((0, 1))
        xin = torch.cat((z_next_pred.float(), action.float()), dim=-1)
        f_jepa = self.boundary_head(xin)
        if f_obs_t is None or not bool(self._fitted):
            return f_jepa.to(z_next_pred.dtype)
        gb = torch.ones((b, 1), device=xin.device) if gate_b is None else gate_b.reshape(b, 1).float().clamp(0.0, 1.0)
        fr = f_obs_t.reshape(b, 1).to(xin.device)
        ok = (gb > 0.0) & torch.isfinite(fr)
        gbe = torch.where(ok, gb, torch.zeros_like(gb))
        fs = torch.where(ok, fr.float(), torch.zeros_like(gb))
        xa = torch.cat((xin.double(), torch.ones((b, 1), device=xin.device, dtype=torch.float64)), dim=-1)
        f_live = (fs + (xa @ self._w_delta).float()).clamp_min(0.0)
        fh = self._alpha_bus * f_live + (1.0 - self._alpha_bus) * f_jepa
        return torch.where(gbe > 0.0, gbe * fh + (1.0 - gbe) * f_jepa, f_jepa).to(z_next_pred.dtype)
