# WAE (World-Anchored Encoder · JEPA No Reg) on `LatentBench-Robo v2`

**100% From-Scratch · Zero `SIGReg` · Zero `VICReg` · Zero EMA Teacher · Zero Pixel Decoder · `5.26 ms` (1-Shot) / `9.49 ms` (Flow-Steer)**

> **Core hypothesis:** External actions live outside the encoder's parameter space as immutable physical ground truth. Anchoring a decoder-free JEPA encoder directly through bidirectional masked video–action prediction (forward + backward + inverse action dynamics + dual-endpoint action anchoring) prevents representation collapse **with zero distributional regularizers ($\lambda_{\mathrm{reg}} \equiv 0$) and zero EMA teachers**, while an $8$\,KB action-free recurrent world memory inside the same shared 1D Transformer handles multi-stage dependencies, occlusions, and OOD disturbances at constant $O(1)$ latency.

| File / Reference | Purpose |
|---|---|
| [`scripts/repro/run_wae_robo_v2.py`](../../../scripts/repro/run_wae_robo_v2.py) | Standalone, self-contained `LatentBench-Robo v2` runner reusing `RoboV2EnvClient` and `DualViewResNetSpatialEncoder` verbatim (zero modifications to core `latentlab/`). |
| [`benchmarks/v22_robo_v2_wae_no_reg_sft.json`](../../../benchmarks/v22_robo_v2_wae_no_reg_sft.json) | Raw 10-task × 3-seed `{42, 123, 2026}` results, per-seed `CollapseGuard` (`std`, `eRank`), safety compliance, progress, OOD scores, and step latency. |
| [WAE (alphaXiv)](https://www.alphaxiv.org/abs/2612.world-anchored-physical-representation-learning) · [Masked Video-Action Prediction (arXiv:2612.29977)](https://arxiv.org/abs/2612.29977) | Foundational papers on zero-regularizer action-anchored physical representation learning (`WAE`) and bidirectional masked video–action prediction. |

---

## 1. Results Summary (`10 Tasks × 3 Seeds = 600 Closed-Loop Episodes / Method`)

All runs use the exact `v20` `Robo-Std` Per-Task SFT protocol (`2,400` deterministic `seed=42` transitions/task, `540` gradient updates, `B=96`, `128×128` Dual-Cam + `8D` Proprio + frozen `CLIP`, single shared hyperparameter set across all 10 tasks). Both `WAE (1-Shot)` and `WAE (Flow-Steer)` are evaluated from the **exact same trained checkpoint** per task/seed.

| Role | Method | Backbone / Regime | `Simple (5T)` | `Hard (5T)` | **`SR Acc%`** *(45/55)* | `Unweighted` | `OOD / Unseen%` | `Safety` | Latency |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Specialist`** | **`WAE (Flow-Steer)` *(JEPA · No Reg)*** | `From-Scratch (0-Reg, 0-EMA)` | `97.2%` | **`65.0%`** | **`79.5%`** | **`81.1%`** | **`67.1%`** | **`100.0%`** | `9.49 ms` |
| **`Specialist`** | **`WAE (1-Shot)` *(JEPA · No Reg)*** | `From-Scratch (0-Reg, 0-EMA)` | **`97.8%`** | `64.4%` | **`79.4%`** | **`81.1%`** | **`67.1%`** | **`100.0%`** | **`5.26 ms`** |
| `Specialist` | `JAM-Small` *(PR #2 ref, `v21`)* | `Pretrained DINOv3-S + SigLIP` | `74.4%` | `63.9%` | `68.6%` | `69.2%` | `59.2%` | `100.0%` | `21.80 ms` |
| `Specialist` | `LeWAM (+Noise-Steer MPC)` *(`v20`)* | `From-Scratch (JEPA + SIGReg + Flow)` | `58.3%` | `34.4%` | `45.2%` | `46.4%` | `37.9%` | — | `6.32 ms` |
| `Baseline` | `Flow-Diffusion (8-Step)` *(`v20`)* | `Non-JEPA Flow` | `52.8%` | `36.7%` | `43.9%` | `44.7%` | `33.3%` | — | `2.92 ms` |
| `Generalist *` | `DINO-WM *` (`Frozen DINOv2`, `v20`) | `Frozen DINOv2-S` | `67.2%` | `18.3%` | `40.3%` | `42.8%` | `33.3%` | — | `6.91 ms` |
| `Generalist *` | `LeWM *` (`SIGReg` No-EMA, `v20`) | `From-Scratch (SIGReg)` | `42.8%` | `28.3%` | `34.8%` | `35.6%` | `32.5%` | — | `2.00 ms` |

### Per-Task Closed-Loop SR (`%`) & `CollapseGuard` Audit (`3 Seeds: 42, 123, 2026`)

| Task | Tier | `WAE (1-Shot)` Clean / OOD | `WAE (Flow-Steer)` Clean / OOD | Safety | `CollapseGuard` `Std` (mean) | `eRank` (mean) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `panda_lift_distractor` | Simple | **`100.0%`** / **`100.0%`** | **`100.0%`** / **`100.0%`** | `100%` | `0.642` | `6.45` |
| `panda_wipe_hazard` | Simple | `88.9%` / `70.8%` | `88.9%` / `70.8%` | `100%` | `0.628` | `6.48` |
| `panda_bifurcate_antonym` | Simple | **`100.0%`** / `41.7%` | **`100.0%`** / `41.7%` | `100%` | `0.619` | `6.00` |
| `panda_reach_occlusion` | Simple | **`100.0%`** / `79.2%` | **`100.0%`** / `79.2%` | `100%` | `0.647` | `5.20` |
| `panda_lift_camshift` | Simple | **`100.0%`** / **`95.8%`** | `97.2%` / **`95.8%`** | `100%` | `0.631` | `5.65` |
| `panda_door_causal` | Hard | `41.7%` / `41.7%` | `41.7%` / `41.7%` | `100%` | `0.635` | `6.24` |
| `panda_stack_2stage` | Hard | `77.8%` / `79.2%` | **`80.6%`** / **`83.3%`** | `100%` | `0.648` | `7.06` |
| `panda_se3_perturb` | Hard | `94.4%` / `79.2%` | `94.4%` / `75.0%` | `100%` | `0.647` | `8.79` |
| `panda_pickplace_clutter` | Hard | **`66.7%`** / `45.8%` | `63.9%` / `45.8%` | `100%` | `0.653` | `7.35` |
| `panda_bimanual_lift` | Hard | `41.7%` / `37.5%` | `44.4%` / `37.5%` | `100%` | `0.661` | `8.44` |

> **Honest failure/gap notes:** With zero distributional regularizer, `CollapseGuard` remains completely collapse-free across all `30/30` runs (`std ∈ [0.60, 0.68]`, compact `eRank ∈ [5.1, 8.8]`, `0` dead/collapsed seeds). On unseen antonym paraphrases (`panda_bifurcate_antonym` OOD `41.7%`), frozen `CLIP-B/32` lags `SigLIP` (`JAM-Small 83.3%`), and `panda_door_causal` (`41.7%`) / `panda_bimanual_lift` (`44.4%`) remain open headroom for multi-stage manipulation.

---

## 2. Architecture & Anti-Collapse Design (`JEPA · No Reg`)

```text
Dual-Cam (128x128) + 8D Proprio  ──► DualViewResNetSpatialEncoder (100% Scratch, 0-SIGReg, 0-EMA) ──► z_t (256D)
                                                                                                         │
  WRITE pass (action-free, 0 masks):  [M_{t-1} (8x256 = 8 KB) || z_{t-1}, [MASK]_a, z_t, e_text] ──► M_t
                                                                                                         │
  Shared 3-Layer 1D Bidirectional Transformer F_theta (strictly read-only on M_t):                       ▼
    1. Forward   (M_t,   z_0, a_0, [MASK]_z1) ──► ẑ_1          (cosine MSE, compresses background clutter)
    2. Backward  (M_t,   [MASK]_z0, a_0, z_1) ──► ẑ_0          (temporal symmetry)
    3. Inverse   (M_0,   z_0, [MASK]_a, z_1)  ──► â_inv        (Markovian WAE anti-collapse anchor, strictly M_0)
    4. Belief    (M_{t-1}, [MASK]_z0, [MASK]_a) ──► ẑ_0, â_0   (forces M_t to preserve scene state across occlusion)
    5. Action    Dual-Path ReZero: f_vis(z_0, e_text) + ReZero f_mem(z_0, h_pol(M_t), M_t, e_text)
                 (+ optional 8-candidate Flow Head steered by kept-alive Forward -> Inverse consistency!)
```

**Three key empirical design choices verified under `Robo-Std`:**
1. **Action-First Wakeup (first `10%` = `54` updates):** Disable forward/backward/belief latent losses for the opening 10% of steps so inverse action dynamics + visual action anchoring shape a non-collapsed controllable manifold before latent prediction engages (`0` distributional regularizers, `0` EMA teachers).
2. **Action-Free Policy-Memory Writes (`(z_{t-1}, [MASK]_a, z_t)`):** Excluding past executed actions `a_{t-1}` from recurrent memory writes eliminates inertial action-copying causal confusion (de Haan et al.) while retaining full visual+proprio history across camera blackouts and multi-stage tasks.
3. **Dual-Path ReZero Action Readout:** Supervising the Markovian visual head `f_vis` at both endpoints `(z_0, z_1)` gives clean, unobstructed gradients to the scratch ResNet encoder, while a zero-initialized residual `f_mem` conditioned on `M_t` activates smoothly only where history resolves occlusion or multi-stage ambiguity.

---

## 3. 4-Lock Fair Protocol Disclosures

- **Provenance Tag:** `From-Scratch` (`Specialist` — `DualViewResNetSpatialEncoder` initialized from random weights; frozen `openai/clip-vit-base-patch32` text encoder identical to `v19`/`v20`). Zero external robotics pretraining, zero `DINOv2`/`DINOv3`/`SigLIP`.
- **Locked Dataset & Update Budget:** Exact `client.collect_dataset(n_target=2400, seed=42, chunk_k=4)` per task reused across official seeds `{42, 123, 2026}`; exact `540` `AdamW(lr=4e-4, wd=1e-2)` updates at `B=96`, `BF16` mixed precision; `12` Clean + `8` OOD closed-loop evaluation episodes per seed executing `step_chunk(chunk[0, :2])`.
- **Full Transparency on Batch Context & Endpoints:** Each training batch samples `B=96` anchor indices `(i0, i1=i0+4)` from the locked `2,400`-transition buffer together with up to 3 preceding `dt=2` frames `(t-6, t-4, t-2)` encoded under `torch.no_grad()` to unroll the 8 KB recurrent memory `M_t`, and supervises the visual action head at both chunk endpoints `(z_0, a_0)` and `(z_1, a_1)`. All samples stay strictly inside the identical `2,400`-transition dataset and exact `540` gradient steps.
- **Zero Per-Task Tuning:** Single shared hyperparameter configuration across all 10 tasks (no per-task learning rate, loss weight, or architecture branches).
- **Hardware & Wall Time:** Single NVIDIA RTX 6000 Ada (48 GB), ~`90 s` per task/seed (`~45 min` for all 10 tasks × 3 seeds), `0` crashes, `100.0%` safety compliance.

---

## 4. Quick Reproduction

From the `LatentLab` repository root (with `sim` + `foundation` extras installed):

```bash
# Fast 1-seed smoke check (~2 min on 1 GPU)
python scripts/repro/run_wae_robo_v2.py --quick --tasks panda_lift_distractor panda_stack_2stage

# Full official 10-task x 3-seed LatentBench-Robo v2 run (~45 min on 1 GPU)
python scripts/repro/run_wae_robo_v2.py
```

If MuJoCo lives in a separate Python interpreter (matching `run_v20_lewam_and_lewm_sft_addon.py`), pass `--mj-python /path/to/mujoco/python`.

---

## 5. References

```bibtex
@misc{2612.world-anchored-physical-representation-learning,
      title={World-Anchored Encoders: Action-Anchored Physical Representation Learning from Raw Pixels},
      author={Zihan Jin},
      year={2026},
      publisher={alphaXiv},
      url={https://www.alphaxiv.org/abs/2612.world-anchored-physical-representation-learning},
}

@misc{jin2026maskedvideoactionprediction,
      title={Masked Video-Action Prediction},
      author={Zihan Jin and Dongze Ye and Shawn Li and Yuehan Qin and Defu Cao and Yue Zhao},
      year={2026},
      eprint={2612.29977},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.29977},
}
```
