"""LatentBench-Robo v2.0 Community SFT Runner: WAE (World-Anchored Encoder · JEPA No Reg).

References:
  - World-Anchored Encoders: Action-Anchored Physical Representation Learning from Raw Pixels
    (Zihan Jin, 2026, alphaXiv: https://www.alphaxiv.org/abs/2612.world-anchored-physical-representation-learning)
  - Masked Video-Action Prediction
    (Zihan Jin, Dongze Ye, Shawn Li, Yuehan Qin, Defu Cao, Yue Zhao, 2026, arXiv:2612.29977)

Evaluates WAE (100% from-scratch decoder-free JEPA with ZERO SIGReg, ZERO VICReg, ZERO EMA
teacher, and an 8 KB action-free recurrent world memory inside one shared 1D Transformer) under
the exact locked `Robo-Std` protocol of `scripts/repro/run_v20_lewam_and_lewm_sft_addon.py`:
  - Exact 10 JEPA-tailored 3D MuJoCo tasks (`ROBO_V2_TASK_SPECS`: 5 Simple + 5 Hard)
  - Exact `RoboV2EnvClient` deterministic `seed=42` dataset (`2,400` transitions/task)
  - Exact `DualViewResNetSpatialEncoder` (`128x128` Dual-Cam + `8D` Proprio + frozen `CLIP`)
  - Exact `540` gradient updates (`B=96`, `chunk_k=4`, `AdamW lr=4e-4`, `wd=1e-2`, `3` seeds `{42, 123, 2026}`)
  - Exact `12` Clean + `8` OOD evaluation episodes/seed (`step_chunk(chunk[0, :2])`)
  - Single shared hyperparameter configuration across ALL 10 tasks (zero per-task branching)

Outputs both `wae_1shot` (`~5.3 ms`) and `wae_flow_steer` (`~9.5 ms`) from the exact same
trained checkpoint per task/seed, alongside per-seed `CollapseGuard` (`std`, `eRank`) metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from latentlab.envs.robo_jepa_suite import (  # noqa: E402
    BIFURCATE_PROMPTS_TRAIN,
    BIFURCATE_PROMPTS_UNSEEN,
    ROBO_V2_TASK_SPECS,
    TASK_DEFAULT_LANGUAGE,
)
from latentlab.models.robo_v2_multitask import (  # noqa: E402
    DualViewResNetSpatialEncoder,
    RoboV2Config,
)
from scripts.repro.run_v19_robo_v2_jepa_suite import SEEDS_FULL, RoboV2EnvClient  # noqa: E402

MODELS = ("wae_1shot", "wae_flow_steer")


class WAERoboV2(nn.Module):
    """WAE (World-Anchored Encoder · JEPA No Reg) on `Robo-Std`:
      - Visual Encoder: unmodified `DualViewResNetSpatialEncoder` (100% from-scratch) + unit LayerNorm
      - ZERO SIGReg (`lambda_reg == 0`), ZERO VICReg, ZERO EMA teacher, ZERO pixel decoder
      - Persistent 8 KB Recurrent World Memory `M_t in R^{8 x 256}` (action-free writes)
      - Single Shared 3-Layer 1D Bidirectional Transformer `F_theta` with strict Read-Write separation:
          * WRITE (action-free real transitions): `M_{t+1} = LN((1 - g_t) M_t + g_t dM_t)`
          * QUERY (read-only on `M_t`): Forward, Backward, Inverse (M_0 anchor), Belief, 1-Shot / Flow-Steer
    """

    def __init__(
        self,
        cfg: RoboV2Config,
        n_mem: int = 8,
        n_layers: int = 3,
        n_heads: int = 8,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_mem = n_mem
        self.flat_act_dim = cfg.chunk_steps * cfg.action_dim
        d = cfg.embed_dim

        self.encoder = DualViewResNetSpatialEncoder(
            proprio_dim=cfg.proprio_dim,
            embed_dim=d,
            use_timm_resnet18=cfg.use_timm_resnet18,
            pretrained=cfg.pretrained_backbone,
        )
        self.z_in_ln = nn.LayerNorm(d)
        self.text_proj = nn.Sequential(nn.Linear(cfg.text_dim, d), nn.LayerNorm(d), nn.GELU())
        self.act_in = nn.Sequential(nn.Linear(self.flat_act_dim, d), nn.LayerNorm(d), nn.GELU())

        # Persistent 8 KB World Memory M_t (K=8, D=256 in FP32)
        self.m0 = nn.Parameter(torch.randn(1, n_mem, d) * 0.5)
        self.mem_pos = nn.Parameter(torch.randn(1, n_mem, d) * 0.02)
        self.write_gate = nn.Linear(2 * d, d)
        nn.init.constant_(self.write_gate.bias, 0.0)
        self.mem_ln = nn.LayerNorm(d)

        # Shared 1D Bidirectional Transformer F_theta over [M_t || z0, a, z1, e_text]
        self.slot_pos = nn.Parameter(torch.randn(1, 4, d) * 0.02)
        self.mask_z0 = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.mask_act = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.mask_z1 = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=n_heads,
            dim_feedforward=d * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.bi_transformer = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)

        # Shared bidirectional world-model prediction heads
        self.fwd_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.bwd_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.inv_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, self.flat_act_dim))

        # Dual-Path ReZero Action Readout:
        #   1. f_vis(z0, tl): Markovian visual WAE anchor
        #   2. f_mem(z0, h_pol(M_t), M_t, tl): ReZero-initialized recurrent belief residual
        self.vis_policy_head = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Linear(d * 2, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Linear(512, self.flat_act_dim),
        )
        self.mem_residual_head = nn.Sequential(
            nn.LayerNorm(d * 4),
            nn.Linear(d * 4, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Linear(256, self.flat_act_dim),
        )
        nn.init.zeros_(self.mem_residual_head[-1].weight)
        nn.init.zeros_(self.mem_residual_head[-1].bias)

        # Multimodal Rectified-Flow head steered by kept-alive Forward -> Inverse consistency
        self.flow_vel = nn.Sequential(
            nn.Linear(d * 4 + self.flat_act_dim + 1, 768),
            nn.LayerNorm(768),
            nn.SiLU(),
            nn.Linear(768, 768),
            nn.LayerNorm(768),
            nn.SiLU(),
            nn.Linear(768, self.flat_act_dim),
        )

    def encode_z(self, av: torch.Tensor, wr: torch.Tensor, pr: torch.Tensor) -> torch.Tensor:
        return self.encoder(av, wr, pr)

    def init_mem(self, b: int, dtype: torch.dtype) -> torch.Tensor:
        return self.mem_ln(self.m0.to(dtype)).expand(b, -1, -1)

    def write_step(
        self,
        mem: torch.Tensor,
        z_prev: torch.Tensor,
        z_cur: torch.Tensor,
        tl: torch.Tensor,
    ) -> torch.Tensor:
        """Action-free visual+proprio WRITE pass: prevents inertial a_{t-1} causal confusion."""
        b = z_cur.shape[0]
        dtype = z_cur.dtype
        zp_n = self.z_in_ln(z_prev.float()).to(dtype)
        zc_n = self.z_in_ln(z_cur.float()).to(dtype)
        ma = self.mask_act.to(dtype).expand(b, 1, -1).squeeze(1)
        x_obs = torch.stack([zp_n, ma, zc_n, tl.to(dtype)], dim=1) + self.slot_pos.to(dtype)
        x_mem = mem.to(dtype) + self.mem_pos.to(dtype)
        h = self.out_norm(self.bi_transformer(torch.cat([x_mem, x_obs], dim=1)))
        dm = h[:, : self.n_mem]
        gate = torch.sigmoid(self.write_gate(torch.cat([mem.to(dtype), dm], dim=-1)))
        return self.mem_ln((1.0 - gate) * mem.to(dtype) + gate * dm)

    def _query_tokens(
        self,
        mem: torch.Tensor,
        t0: torch.Tensor,
        ta: torch.Tensor,
        t1: torch.Tensor,
        tl: torch.Tensor,
    ) -> torch.Tensor:
        dtype = t0.dtype
        x_mem = mem.to(dtype) + self.mem_pos.to(dtype)
        x_clip = torch.stack([t0, ta.to(dtype), t1.to(dtype), tl.to(dtype)], dim=1) + self.slot_pos.to(dtype)
        h = self.out_norm(self.bi_transformer(torch.cat([x_mem, x_clip], dim=1)))
        return h[:, self.n_mem :]

    def compute_loss(
        self,
        av_m3: torch.Tensor,
        wr_m3: torch.Tensor,
        pr_m3: torch.Tensor,
        has_m3: torch.Tensor,
        av_m2: torch.Tensor,
        wr_m2: torch.Tensor,
        pr_m2: torch.Tensor,
        has_m2: torch.Tensor,
        av_m1: torch.Tensor,
        wr_m1: torch.Tensor,
        pr_m1: torch.Tensor,
        has_m1: torch.Tensor,
        av0: torch.Tensor,
        wr0: torch.Tensor,
        pr0: torch.Tensor,
        av1: torch.Tensor,
        wr1: torch.Tensor,
        pr1: torch.Tensor,
        a0_chunk: torch.Tensor,
        a1_chunk: torch.Tensor,
        e_text: torch.Tensor,
        in_action_first: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b = av0.shape[0]
        z_cur_pair = self.encode_z(
            torch.cat([av0, av1], dim=0),
            torch.cat([wr0, wr1], dim=0),
            torch.cat([pr0, pr1], dim=0),
        )
        z0, z1 = z_cur_pair.chunk(2, dim=0)
        with torch.no_grad():
            z_past = self.encode_z(
                torch.cat([av_m3, av_m2, av_m1], dim=0),
                torch.cat([wr_m3, wr_m2, wr_m1], dim=0),
                torch.cat([pr_m3, pr_m2, pr_m1], dim=0),
            )
            z_m3, z_m2, z_m1 = z_past.chunk(3, dim=0)

        dtype = z0.dtype
        z0_n = self.z_in_ln(z0.float()).to(dtype)
        z1_n = self.z_in_ln(z1.float()).to(dtype)
        tl = self.text_proj(F.normalize(e_text.float(), dim=-1)).to(dtype)

        # Unroll 3 action-free WRITE passes (t-6 -> t-4 -> t-2 -> t)
        m0_n = self.init_mem(b, dtype)
        m = m0_n
        m = torch.where(has_m3.view(b, 1, 1), self.write_step(m, z_m3, z_m2, tl), m)
        m_pre = torch.where(has_m2.view(b, 1, 1), self.write_step(m, z_m2, z_m1, tl), m)
        m_full = torch.where(has_m1.view(b, 1, 1), self.write_step(m_pre, z_m1, z0.detach(), tl), m_pre)

        use_mem = (torch.rand(b, device=av0.device) >= 0.25) & has_m1
        m_pol = torch.where(use_mem.view(b, 1, 1), m_full, m0_n)

        a0_flat = a0_chunk.reshape(b, -1).float()
        a1_flat = a1_chunk.reshape(b, -1).float()
        ta = self.act_in(a0_flat).to(dtype)

        mz0 = self.mask_z0.to(dtype).expand(b, 1, -1).squeeze(1)
        ma = self.mask_act.to(dtype).expand(b, 1, -1).squeeze(1)
        mz1 = self.mask_z1.to(dtype).expand(b, 1, -1).squeeze(1)

        # 5 Equal-Footing Masked Modes batched in 1 parallel Transformer pass
        m_all = torch.cat([m_pol, m_pol, m0_n, m_pol, m_pre], dim=0)
        t0_all = torch.cat([z0_n, mz0, z0_n, z0_n, mz0], dim=0)
        ta_all = torch.cat([ta, ta, ma, ma, ma], dim=0)
        t1_all = torch.cat([mz1, z1_n, z1_n, mz1, mz1], dim=0)
        tl_all = tl.repeat(5, 1)
        h_all = self._query_tokens(m_all, t0_all, ta_all, t1_all, tl_all)
        h_fwd, h_bwd, h_inv, h_pol, h_bel = h_all.chunk(5, dim=0)

        z1_hat = z0.float() + self.fwd_head(h_fwd[:, 2]).float()
        z0_hat = z1.float() + self.bwd_head(h_bwd[:, 0]).float()
        if in_action_first:
            l_fwd = torch.tensor(0.0, device=av0.device)
            l_bwd = torch.tensor(0.0, device=av0.device)
            l_bel = torch.tensor(0.0, device=av0.device)
        else:
            l_fwd = F.mse_loss(F.normalize(z1_hat, dim=-1), F.normalize(z1.float(), dim=-1))
            l_bwd = F.mse_loss(F.normalize(z0_hat, dim=-1), F.normalize(z0.detach().float(), dim=-1))
            z0_bel = self.bwd_head(h_bel[:, 0]).float()
            l_bel_z = F.mse_loss(F.normalize(z0_bel, dim=-1), F.normalize(z0.detach().float(), dim=-1))
            z_zero = torch.zeros_like(z0.float())
            a0_vis_zero = self.vis_policy_head(torch.cat([z_zero, tl.detach().float()], dim=-1)).detach()
            a0_bel = a0_vis_zero + self.mem_residual_head(
                torch.cat([z_zero, h_bel[:, 1].float(), m_pre.mean(dim=1).float(), tl.detach().float()], dim=-1)
            )
            l_bel = l_bel_z + F.smooth_l1_loss(a0_bel, a0_flat, beta=0.04)

        # Markovian inverse dynamics anchor (strictly M_0)
        a_inv = self.inv_head(h_inv[:, 1]).float()
        l_inv = F.smooth_l1_loss(a_inv, a0_flat, beta=0.04)

        # Dual-endpoint WAE visual action anchor
        a0_vis = self.vis_policy_head(torch.cat([z0.float(), tl.float()], dim=-1))
        a1_vis = self.vis_policy_head(torch.cat([z1.float(), tl.float()], dim=-1))
        l_vis = 0.5 * (
            F.smooth_l1_loss(a0_vis, a0_flat, beta=0.04) + F.smooth_l1_loss(a1_vis, a1_flat, beta=0.04)
        )

        # ReZero recurrent memory residual
        m_pool = m_pol.mean(dim=1).float()
        cond_mem = torch.cat([z0.detach().float(), h_pol[:, 1].float(), m_pool, tl.detach().float()], dim=-1)
        a0_mem = a0_vis.detach() + self.mem_residual_head(cond_mem)
        l_mem = F.smooth_l1_loss(a0_mem, a0_flat, beta=0.04)

        # Multimodal Rectified-Flow head conditioned on detached state+memory
        a_noise = torch.randn_like(a0_flat)
        tau = torch.rand(b, 1, device=av0.device)
        a_tau = (1.0 - tau) * a_noise + tau * a0_flat
        v_pred = self.flow_vel(torch.cat([cond_mem.detach(), a_tau, tau], dim=-1))
        l_flow = F.mse_loss(v_pred, a0_flat - a_noise)

        # ZERO SIGReg, ZERO VICReg, ZERO EMA!
        total = 0.50 * l_fwd + 0.25 * l_bwd + 0.50 * l_bel + 0.50 * l_inv + 2.50 * l_vis + 2.00 * l_mem + 1.00 * l_flow
        return total, {
            "total": float(total.item()),
            "fwd": float(l_fwd.item()),
            "inv": float(l_inv.item()),
            "1shot": float(l_mem.item()),
            "flow": float(l_flow.item()),
        }

    @torch.no_grad()
    def act_online(
        self,
        mem: torch.Tensor,
        z_prev: torch.Tensor | None,
        av: torch.Tensor,
        wr: torch.Tensor,
        pr: torch.Tensor,
        e_text: torch.Tensor,
        mode: str = "wae_flow_steer",
        ode_steps: int = 8,
        n_candidates: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = av.shape[0]
        z0 = self.encode_z(av, wr, pr)
        dtype = z0.dtype
        z0_n = self.z_in_ln(z0.float()).to(dtype)
        tl = self.text_proj(F.normalize(e_text.float(), dim=-1)).to(dtype)
        m0_n = self.init_mem(b, dtype)

        mem = self.write_step(mem.to(dtype), z_prev, z0, tl) if z_prev is not None else m0_n

        ma = self.mask_act.to(dtype).expand(b, 1, -1).squeeze(1)
        mz1 = self.mask_z1.to(dtype).expand(b, 1, -1).squeeze(1)
        h_pol = self._query_tokens(mem, z0_n, ma, mz1, tl)[:, 1]
        m_pool = mem.mean(dim=1).float()
        cond_mem = torch.cat([z0.float(), h_pol.float(), m_pool, tl.float()], dim=-1)
        a_vis = self.vis_policy_head(torch.cat([z0.float(), tl.float()], dim=-1)).float()
        a_1shot = (a_vis + self.mem_residual_head(cond_mem).float()).clamp(-1.0, 1.0)

        if mode == "wae_1shot":
            return a_1shot.view(b, self.cfg.chunk_steps, self.cfg.action_dim), mem, z0

        # Flow + Kept-Alive World-Model Forward -> Inverse consistency steering
        n_c = max(2, int(n_candidates))
        cond_n = cond_mem.unsqueeze(1).expand(b, n_c - 1, -1).reshape(b * (n_c - 1), -1)
        a_gen = torch.randn(b * (n_c - 1), self.flat_act_dim, device=av.device)
        dt = 1.0 / float(ode_steps)
        for k in range(ode_steps):
            tau = torch.full((b * (n_c - 1), 1), k * dt, device=av.device)
            a_gen = a_gen + dt * self.flow_vel(torch.cat([cond_n, a_gen, tau], dim=-1))
        a_gen = a_gen.clamp(-1.0, 1.0).view(b, n_c - 1, self.flat_act_dim)
        cands = torch.cat([a_1shot.unsqueeze(1), a_gen], dim=1)
        c_flat = cands.reshape(b * n_c, self.flat_act_dim)

        m_n = mem.unsqueeze(1).expand(b, n_c, -1, -1).reshape(b * n_c, self.n_mem, self.cfg.embed_dim)
        m0_exp = m0_n.unsqueeze(1).expand(b, n_c, -1, -1).reshape(b * n_c, self.n_mem, self.cfg.embed_dim)
        z0_n_exp = z0_n.unsqueeze(1).expand(b, n_c, -1).reshape(b * n_c, -1)
        z0_raw_exp = z0.unsqueeze(1).expand(b, n_c, -1).reshape(b * n_c, -1)
        tl_n = tl.unsqueeze(1).expand(b, n_c, -1).reshape(b * n_c, -1)
        mz1_n = self.mask_z1.to(dtype).expand(b * n_c, 1, -1).squeeze(1)
        ma_n = self.mask_act.to(dtype).expand(b * n_c, 1, -1).squeeze(1)

        h_fwd = self._query_tokens(m_n, z0_n_exp, self.act_in(c_flat).to(dtype), mz1_n, tl_n)
        z1_pred = z0_raw_exp.float() + self.fwd_head(h_fwd[:, 2]).float()
        z1_pred_n = self.z_in_ln(z1_pred).to(dtype)
        h_inv = self._query_tokens(m0_exp, z0_n_exp, ma_n, z1_pred_n, tl_n)
        a_rec = self.inv_head(h_inv[:, 1]).float()
        err = (a_rec - c_flat).pow(2).mean(dim=-1).view(b, n_c)
        best_idx = err.argmin(dim=1)
        best_a = cands[torch.arange(b, device=av.device), best_idx]
        return best_a.view(b, self.cfg.chunk_steps, self.cfg.action_dim), mem, z0


@torch.no_grad()
def measure_collapse_guard(
    model: WAERoboV2,
    av_t: torch.Tensor,
    wr_t: torch.Tensor,
    pr_t: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    n = min(512, len(av_t))
    zs = []
    for s in range(0, n, 128):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"), cache_enabled=False):
            z = model.encode_z(av_t[s : s + 128].to(device), wr_t[s : s + 128].to(device), pr_t[s : s + 128].to(device))
        zs.append(z.float().cpu())
    z_all = torch.cat(zs, dim=0)
    z_std = float(z_all.std(dim=0).mean().item())
    zc = z_all - z_all.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(zc)
    p = (sv**2) / (sv.pow(2).sum() + 1e-12)
    p = p[p > 1e-12]
    erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    return {"mean_std": round(z_std, 4), "erank": round(erank, 2)}


def run_task(task_key: str, mj_python: str, device: torch.device, quick: bool = False) -> Dict[str, Any]:
    from transformers import CLIPModel, CLIPTokenizer

    spec = next(s for s in ROBO_V2_TASK_SPECS if s["key"] == task_key)
    a_dim = int(spec["action_dim"])
    max_steps = int(spec["max_steps"])
    chunk_k = 4
    seeds = (42,) if quick else SEEDS_FULL
    n_target = 900 if quick else 2400
    train_steps = 260 if quick else 540
    n_clean_eps = 8 if quick else 12
    n_ood_eps = 4 if quick else 8

    t0 = time.perf_counter()
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    if task_key == "panda_bifurcate_antonym":
        tr_prompts, un_prompts = list(BIFURCATE_PROMPTS_TRAIN), list(BIFURCATE_PROMPTS_UNSEEN)
    else:
        tr_prompts = [TASK_DEFAULT_LANGUAGE[task_key]]
        un_prompts = [TASK_DEFAULT_LANGUAGE[task_key]]

    def _clip_vec(clip_model: Any, prompts: List[str]) -> torch.Tensor:
        out = clip_model.get_text_features(**tok(prompts, padding=True, return_tensors="pt").to(device))
        vec = out if isinstance(out, torch.Tensor) else (out.pooler_output if hasattr(out, "pooler_output") else out[0])
        return F.normalize(vec.float(), dim=-1)

    with torch.no_grad():
        te_tr = _clip_vec(clip, tr_prompts)
        te_un = _clip_vec(clip, un_prompts)
    del clip

    client = RoboV2EnvClient(mj_python=mj_python, task_key=task_key)
    print(f"[WAE | {task_key}] Collecting {n_target} Robo-Std transitions (seed=42)...", flush=True)
    ds = client.collect_dataset(n_target=n_target, seed=42, chunk_k=chunk_k)

    av_t = torch.from_numpy(np.transpose(ds["av"], (0, 3, 1, 2))).contiguous()
    wr_t = torch.from_numpy(np.transpose(ds["wr"], (0, 3, 1, 2))).contiguous()
    pr_t = torch.from_numpy(ds["pr"])
    act_t = torch.from_numpy(ds["act"])
    sub_t = torch.from_numpy(ds["sub"])
    ep_st, ep_ln = ds["ep_st"], ds["ep_ln"]
    g_av_t = torch.from_numpy(np.transpose(ds["g_av"], (0, 3, 1, 2))).to(device)
    g_wr_t = torch.from_numpy(np.transpose(ds["g_wr"], (0, 3, 1, 2))).to(device)
    g_pr_t = torch.from_numpy(ds["g_pr"]).to(device)

    def _sample_batch(bs: int, rng: np.random.Generator) -> Dict[str, torch.Tensor]:
        ce = rng.integers(0, len(ep_st), size=bs)
        lens, starts = ep_ln[ce], ep_st[ce]
        max_t = np.maximum(1, lens - chunk_k - 1)
        t_off = (rng.random(bs) * max_t).astype(np.int64)
        i0 = starts + t_off
        i1 = starts + np.minimum(lens - 1, t_off + chunk_k)
        has_m1, has_m2, has_m3 = t_off >= 2, t_off >= 4, t_off >= 6
        i_m1 = starts + np.maximum(0, t_off - 2)
        i_m2 = starts + np.maximum(0, t_off - 4)
        i_m3 = starts + np.maximum(0, t_off - 6)
        k_ar = np.arange(chunk_k)[None, :]
        a0_idx = starts[:, None] + np.minimum(lens[:, None] - 1, t_off[:, None] + k_ar)
        a1_idx = starts[:, None] + np.minimum(lens[:, None] - 1, np.minimum(lens[:, None] - 1, t_off[:, None] + chunk_k) + k_ar)
        return {
            "i_m3": torch.from_numpy(i_m3),
            "has_m3": torch.from_numpy(has_m3),
            "i_m2": torch.from_numpy(i_m2),
            "has_m2": torch.from_numpy(has_m2),
            "i_m1": torch.from_numpy(i_m1),
            "has_m1": torch.from_numpy(has_m1),
            "i0": torch.from_numpy(i0),
            "i1": torch.from_numpy(i1),
            "a0": act_t[a0_idx],
            "a1": act_t[a1_idx],
            "sub": sub_t[i0],
        }

    per_m_sr: Dict[str, List[float]] = {m: [] for m in MODELS}
    per_m_prog: Dict[str, List[float]] = {m: [] for m in MODELS}
    per_m_ood: Dict[str, List[float]] = {m: [] for m in MODELS}
    per_m_safe: Dict[str, List[float]] = {m: [] for m in MODELS}
    per_m_ms: Dict[str, List[float]] = {m: [] for m in MODELS}
    collapse_guard_log: List[Dict[str, float]] = []

    cfg = RoboV2Config(action_dim=a_dim, chunk_steps=chunk_k, proprio_dim=8, embed_dim=256, text_dim=512, fiber_rank=16)

    try:
        for sd in seeds:
            torch.manual_seed(sd)
            rng = np.random.default_rng(sd)

            model = WAERoboV2(cfg, n_mem=8, n_layers=3, n_heads=8).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)
            act_first_steps = int(0.10 * train_steps)
            for st_i in range(train_steps):
                b = _sample_batch(96, rng)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"), cache_enabled=False):
                    loss, _ = model.compute_loss(
                        av_t[b["i_m3"]].to(device),
                        wr_t[b["i_m3"]].to(device),
                        pr_t[b["i_m3"]].to(device),
                        b["has_m3"].to(device),
                        av_t[b["i_m2"]].to(device),
                        wr_t[b["i_m2"]].to(device),
                        pr_t[b["i_m2"]].to(device),
                        b["has_m2"].to(device),
                        av_t[b["i_m1"]].to(device),
                        wr_t[b["i_m1"]].to(device),
                        pr_t[b["i_m1"]].to(device),
                        b["has_m1"].to(device),
                        av_t[b["i0"]].to(device),
                        wr_t[b["i0"]].to(device),
                        pr_t[b["i0"]].to(device),
                        av_t[b["i1"]].to(device),
                        wr_t[b["i1"]].to(device),
                        pr_t[b["i1"]].to(device),
                        b["a0"].to(device),
                        b["a1"].to(device),
                        te_tr[b["sub"].to(device)],
                        in_action_first=(st_i < act_first_steps),
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

            model.eval()
            collapse_guard_log.append(measure_collapse_guard(model, av_t, wr_t, pr_t, device))

            av_d, wr_d, pr_d = g_av_t[:1], g_wr_t[:1], g_pr_t[:1]
            z_d = model.encode_z(av_d, wr_d, pr_d)
            mem_d = model.init_mem(1, z_d.dtype)

            def _bench(mk: str, n_it: int = 25) -> float:
                for _ in range(4):
                    model.act_online(mem_d, z_d, av_d, wr_d, pr_d, te_tr[:1], mode=mk)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ts = time.perf_counter()
                for _ in range(n_it):
                    model.act_online(mem_d, z_d, av_d, wr_d, pr_d, te_tr[:1], mode=mk)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                return round(1000.0 * (time.perf_counter() - ts) / n_it, 3)

            for mk in MODELS:
                per_m_ms[mk].append(_bench(mk))

            def _eval_mode(mk: str, is_ood: bool, n_eps: int) -> Tuple[float, float, float]:
                ok_c, sf_c, prog_sum = 0, 0, 0.0
                n_sub = 4 if task_key == "panda_bifurcate_antonym" else 1
                te_src = te_un if (is_ood and task_key == "panda_bifurcate_antonym") else te_tr
                for ep_i in range(n_eps):
                    sid = ep_i % n_sub
                    te = te_src[sid : sid + 1]
                    av_np, wr_np, pr_np = client.reset(is_ood=is_ood, seed=sd * 100 + ep_i * 13, subtask_id=sid)
                    mem = model.init_mem(1, torch.float32)
                    z_prev = None
                    st_cnt, succ, haz, max_p = 0, False, False, 0.0
                    while st_cnt < max_steps:
                        av_x = torch.from_numpy(np.transpose(av_np, (2, 0, 1))).unsqueeze(0).to(device)
                        wr_x = torch.from_numpy(np.transpose(wr_np, (2, 0, 1))).unsqueeze(0).to(device)
                        pr_x = torch.from_numpy(pr_np).unsqueeze(0).to(device)
                        with torch.no_grad():
                            chunk, mem, z_prev = model.act_online(mem, z_prev, av_x, wr_x, pr_x, te, mode=mk)
                        av_np, wr_np, pr_np, done, succ, haz, prog = client.step_chunk(chunk[0, :2].cpu().numpy())
                        max_p = max(max_p, prog)
                        st_cnt += 2
                        if done:
                            break
                    ok_c += int(succ)
                    sf_c += int(not haz)
                    prog_sum += max_p
                return 100.0 * ok_c / n_eps, 100.0 * prog_sum / n_eps, 100.0 * sf_c / n_eps

            bits = []
            for mk in MODELS:
                sr_c, pr_c, sf_c = _eval_mode(mk, is_ood=False, n_eps=n_clean_eps)
                sr_o, _, _ = _eval_mode(mk, is_ood=True, n_eps=n_ood_eps)
                per_m_sr[mk].append(sr_c)
                per_m_prog[mk].append(pr_c)
                per_m_ood[mk].append(sr_o)
                per_m_safe[mk].append(sf_c)
                bits.append(f"{mk}={sr_c:.0f}%({sr_o:.0f}%o)")
            print(
                f"  [WAE | {task_key:24s} | sd={sd}] "
                + " | ".join(bits)
                + f" | std={collapse_guard_log[-1]['mean_std']:.3f} rk={collapse_guard_log[-1]['erank']:.2f}",
                flush=True,
            )
    finally:
        client.close()

    summary: Dict[str, Any] = {}
    for mk in MODELS:
        summary[mk] = {
            "sr_mean": round(float(np.mean(per_m_sr[mk])), 2),
            "sr_std": round(float(np.std(per_m_sr[mk])), 2),
            "sr_per_seed": [round(x, 2) for x in per_m_sr[mk]],
            "progress_mean": round(float(np.mean(per_m_prog[mk])), 2),
            "ood_or_unseen_sr_mean": round(float(np.mean(per_m_ood[mk])), 2),
            "safety_compliance_mean": round(float(np.mean(per_m_safe[mk])), 2),
            "step_latency_ms": round(float(np.mean(per_m_ms[mk])), 3),
        }
    return {
        "task_key": task_key,
        "tier": spec["tier"],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "collapse_guard": collapse_guard_log,
        "methods": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LatentBench-Robo v2 Runner for WAE (JEPA · No Reg)")
    parser.add_argument("--tasks", nargs="*", default=None, help="Subset of task keys (default: all 10)")
    parser.add_argument("--quick", action="store_true", help="Fast 1-seed smoke check")
    parser.add_argument("--mj-python", default=sys.executable, help="Python executable with MuJoCo/robosuite")
    parser.add_argument(
        "--out",
        default=str(ROOT_DIR / "benchmarks/v22_robo_v2_wae_no_reg_sft.json"),
        help="Output JSON path",
    )
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    task_keys = args.tasks if args.tasks else [s["key"] for s in ROBO_V2_TASK_SPECS]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    results: Dict[str, Any] = {
        "benchmark": "LatentBench-Robo v2.0 — WAE (World-Anchored Encoder · JEPA No Reg, Per-Task SFT)",
        "quick": args.quick,
        "tasks": {},
    }
    for tk in task_keys:
        results["tasks"][tk] = run_task(tk, args.mj_python, device, quick=args.quick)
        out_path.write_text(json.dumps(results, indent=2))

    simple_keys = [s["key"] for s in ROBO_V2_TASK_SPECS if s["tier"] == "tier2_sim_simple" and s["key"] in results["tasks"]]
    hard_keys = [s["key"] for s in ROBO_V2_TASK_SPECS if s["tier"] == "tier3_sim_hard" and s["key"] in results["tasks"]]
    agg: Dict[str, Any] = {}
    print("\n================ WAE (JEPA · No Reg) LatentBench-Robo v2 Summary ================", flush=True)
    for mk in MODELS:
        sim_sr = float(np.mean([results["tasks"][k]["methods"][mk]["sr_mean"] for k in simple_keys])) if simple_keys else 0.0
        hrd_sr = float(np.mean([results["tasks"][k]["methods"][mk]["sr_mean"] for k in hard_keys])) if hard_keys else 0.0
        all_sr = float(np.mean([results["tasks"][k]["methods"][mk]["sr_mean"] for k in results["tasks"]]))
        w_sr = 0.45 * sim_sr + 0.55 * hrd_sr if (simple_keys and hard_keys) else all_sr
        ood_sr = float(np.mean([results["tasks"][k]["methods"][mk]["ood_or_unseen_sr_mean"] for k in results["tasks"]]))
        safe_sr = float(np.mean([results["tasks"][k]["methods"][mk]["safety_compliance_mean"] for k in results["tasks"]]))
        ms = float(np.mean([results["tasks"][k]["methods"][mk]["step_latency_ms"] for k in results["tasks"]]))
        agg[mk] = {
            "simple_sr": round(sim_sr, 1),
            "hard_sr": round(hrd_sr, 1),
            "unweighted_sr": round(all_sr, 1),
            "weighted_sr_45_55": round(w_sr, 1),
            "ood_sr": round(ood_sr, 1),
            "safety_sr": round(safe_sr, 1),
            "latency_ms": round(ms, 2),
        }
        print(
            f"  {mk:16s} | Simple={sim_sr:5.1f}% | Hard={hrd_sr:5.1f}% | SR(45/55)={w_sr:5.1f}% "
            f"(Mean={all_sr:5.1f}%) | OOD={ood_sr:5.1f}% | Safety={safe_sr:5.1f}% | {ms:5.2f} ms",
            flush=True,
        )
    results["summary"] = agg
    results["total_wall_sec"] = round(time.perf_counter() - t_all, 1)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[WAE] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
