# `LatentBench-Robo` — 3D Manipulation Sub-Benchmark (Track 1 Live · Track 2 WIP)

> [Main README](../README.md) · [中文版](README_ZH.md) · **[Submit &amp; Verify Rules](../docs/SUBMISSION_RULES.md)** · [PR #4 `WAE` JSON](../benchmarks/v22_robo_v2_wae_no_reg_sft.json) · [PR #3 `GramReg` JSON](../benchmarks/v21_robo_v2_with_jepa_gramreg.json) · [PR #2 `JAM-Small` JSON](../benchmarks/v21_robo_v2_jam_small_sft.json) · [v20 JSON](../benchmarks/v20_robo_v2_with_lewam_sft.json) · [v1 Archive](archive/v1_robo_lite.md)

**`LatentBench-Robo`** evaluates robotics world models, JEPA controllers, and non-JEPA baselines across self-contained 3D MuJoCo tasks (built-in `100%` scripted experts, **zero external dataset downloads**, `< 2 min` `--quick` mode):
- **Track 1 (`Robo-Std` · Live, `15` Models)**: Unified matched-budget SFT across **10 JEPA-tailored 3D MuJoCo tasks (`5 Simple + 5 Hard`)**.
- **Track 2 (`Beyond-BC / Robo-WM` · In Progress)**: Dedicated anti-BC world-model evaluation track currently under active development.

<p align="center">
  <img src="../assets/fig_7_latentbench_robo_v2.png" alt="LatentBench-Robo Track 1 Unified SFT Leaderboard" width="98%" />
</p>

---

## 1. Track 1 Unified Leaderboard (`15` Models · 3 Seeds · All Methods SFT)

> **Role Labels (By Architectural Design, Not Task History)**: **`Baseline`** = Non-JEPA control policy (`Flow-Diffusion`) · **`Generalist *`** = Domain-agnostic latent world-model / JEPA architecture whose core formulation is generic `(o_t, a_t) → z_{t+1}` dynamics without robotics-specific action-chunk flow or manipulation inductive bias (`DINO-WM`, `LeWM + GramReg`, `LeWM`, `LatentLab`, `TD-MPC2`) · **`Specialist`** = Purpose-built embodied / robotics architecture (`WAE`, `JAM-Small`, `GramReg-WAM`, `LeWAM`, `INTACT-Zero`).
>
> **Evaluation Scope**: All rows below use **Per-Task SFT** checkpoints (`2,400` seed-42 offline transitions/task × `3` seeds `42, 123, 2026`, `600` closed-loop episodes/model). **`SR Acc (%) = 0.45 × Simple (5T) + 0.55 × Hard (5T)`**. Latencies reflect each JSON's reported GPU (`H200` / `RTX 6000 Ada` / `RTX 3090`).

| Role | Method (`*` = Domain-General WM) | Backbone / Regime | `Simple (5T)` | `Hard (5T)` | **`SR Acc%`** | `OOD / Unseen%` | Latency | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Specialist`** | **WAE (`Flow-Steer` · No Reg)** *(0-Reg, 0-EMA)* | `Scratch WAE-JEPA + 8KB Mem` | 97.2% | **65.0%** | **`79.5%`** | **`67.1%`** | `9.49 ms` *(6000 Ada)* | [PR #4](https://github.com/WayneJin0918/LatentLab/pull/4) · [Guide](../docs/robo/wae/README.md) · [arXiv:2612.29977](https://arxiv.org/abs/2612.29977) |
| **`Specialist`** | **WAE (`1-Shot` · No Reg)** *(0-Reg, 0-EMA)* | `Scratch WAE-JEPA + 8KB Mem` | **97.8%** | 64.4% | **`79.4%`** | **`67.1%`** | `5.26 ms` *(6000 Ada)* | [PR #4](https://github.com/WayneJin0918/LatentLab/pull/4) · [Guide](../docs/robo/wae/README.md) |
| **`Specialist`** | **JAM-Small (`DINOv3-S + SigLIP`)** *(RGB+Lang, 64-clip)* | `Pretrained WAM (JEPA+VISReg)` | 74.4% | 63.9% | **`68.6%`** | `59.2%` | `21.8 ms` | [Mengmouxu/JAM](https://github.com/Mengmouxu/JAM) · [PR #2](https://github.com/WayneJin0918/LatentLab/pull/2) · [Guide](../docs/robo/jam/README.md) |
| **`Specialist`** | **GramReg-WAM (`1-Step PRAG-Reflow`)** | `Scratch GramReg WAM` | 56.1% | 50.0% | **`52.7%`** | 44.2% | `7.00 ms` *(3090)* | [TPFLegionaire/jepa-gramre](https://github.com/TPFLegionaire/jepa-gramre) · [PR #3](https://github.com/WayneJin0918/LatentLab/pull/3) |
| **`Specialist`** | **GramReg-WAM (`+PRAG-Steer MPC`)** | `Scratch GramReg WAM + MPC` | 57.2% | 48.3% | **`52.3%`** | 46.2% | `13.2 ms` *(3090)* | [TPFLegionaire/jepa-gramre](https://github.com/TPFLegionaire/jepa-gramre) · [PR #3](https://github.com/WayneJin0918/LatentLab/pull/3) |
| **`Specialist`** | **LeWAM (`+Noise-Steer MPC`)** | `Embodied WAM (JEPA+Flow)` | 58.3% | 34.4% | **`45.2%`** | `37.9%` | `6.32 ms` | [MinghaoFu/lewam](https://github.com/MinghaoFu/lewam) · [arXiv:2610.12818](https://arxiv.org/abs/2610.12818) |
| **`Baseline`** | **Flow-Diffusion (`8-Step`)** | `Non-JEPA Flow` | 52.8% | 36.7% | **`43.9%`** | 33.3% | `2.92 ms` | Rectified-Flow Action-Chunking Baseline |
| **`Specialist`** | **LeWAM (`Flow-JEPA` Direct)** | `Embodied WAM (JEPA+Flow)` | 60.6% | 28.3% | **`42.8%`** | 32.1% | `4.25 ms` | [MinghaoFu/lewam](https://github.com/MinghaoFu/lewam) |
| **`Generalist *`** | **DINO-WM `*` (`Frozen DINOv2`)** | `Frozen DINOv2-S` | 67.2% | 18.3% | **`40.3%`** | 33.3% | `6.91 ms` | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) |
| **`Generalist *`** | **LeWM + GramReg `*` (`KalmanBelief`)** | `Scratch GramReg JEPA` | 36.1% | 38.9% | **`37.6%`** | 34.2% | `6.87 ms` *(3090)* | [TPFLegionaire/jepa-gramre](https://github.com/TPFLegionaire/jepa-gramre) · [PR #3](https://github.com/WayneJin0918/LatentLab/pull/3) |
| **`Generalist *`** | **LeWM `*` (`SIGReg` No-EMA)** | `Scratch JEPA` | 42.8% | 28.3% | **`34.8%`** | 32.5% | **`2.00 ms`** | [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) |
| **`Generalist *`** | **LatentLab · HA-CALI + GRU `*`** | `Scratch JEPA` | 39.4% | 13.9% | **`25.4%`** | 24.6% | `2.53 ms` | Cross-Domain JEPA ([LatentLab](https://github.com/WayneJin0918/LatentLab)) |
| **`Generalist *`** | **TD-MPC2 `*` (`SimNorm` MPPI)** | `Scratch MBRL` | 31.1% | 0.6% | **`14.3%`** | 10.4% | `3.87 ms` | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) |
| **`Specialist`** | **INTACT-Zero (`Platonic Lang`)** | `Robo Keypoint JEPA` | 11.7% | 0.0% | **`5.2%`** | 5.8% | `2.84 ms` | Community repro ([open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)) |
| `Specialist` | INTACT-Zero (`Visual Goal`) | `Robo Keypoint JEPA` | 8.3% | 0.6% | `4.1%` | 3.3% | `2.28 ms` | Community repro (Oracle goal frame) |

<details>
<summary><b>Per-Task Closed-Loop SR (%) Breakdown across All 10 Tasks (15 Models)</b></summary>

| Role | Method | `LiftDist` | `WipeHaz` | `Bifurc` | `Occl` | `CamShft` | `Door` *(H)* | `Stack` *(H)* | `SE3-7D` *(H)* | `Clutt` *(H)* | `Biman-14D` *(H)* |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Specialist` | **WAE (`Flow-Steer` · PR #4)** | **100.0** | **88.9** | **100.0** *(42% uns.)* | **100.0** | 97.2 | 41.7 | **80.6** | 94.4 | 63.9 | 44.4 |
| `Specialist` | **WAE (`1-Shot` · PR #4)** | **100.0** | **88.9** | **100.0** | **100.0** | **100.0** | 41.7 | 77.8 | 94.4 | 66.7 | 41.7 |
| `Specialist` | **JAM-Small (`DINOv3-S + SigLIP` · PR #2)** | 52.8 | 86.1 | **100.0** *(83% uns.)* | 69.4 | 63.9 | 63.9 | 41.7 | **97.2** | 61.1 | **55.6** |
| `Specialist` | **GramReg-WAM (`PRAG-Reflow` · PR #3)** | 69.4 | 72.2 | **100.0** | 19.4 | 19.4 | 27.8 | 50.0 | 66.7 | **75.0** | 30.6 |
| `Specialist` | **GramReg-WAM (`+PRAG-Steer` · PR #3)** | 69.4 | 72.2 | **100.0** | 25.0 | 19.4 | 25.0 | 47.2 | 63.9 | 72.2 | 33.3 |
| `Specialist` | **LeWAM (`+Noise-Steer MPC`)** | 61.1 | 75.0 | 88.9 | 13.9 | 52.8 | **83.3** | 16.7 | 25.0 | 33.3 | 13.9 |
| `Baseline` | Flow-Diffusion (`8-Step`) | 50.0 | 58.3 | 88.9 | 36.1 | 30.6 | 41.7 | 25.0 | 69.4 | 19.4 | 27.8 |
| `Specialist` | **LeWAM (`Flow-JEPA`)** | 66.7 | 83.3 | 75.0 | 30.6 | 47.2 | 69.4 | 16.7 | 11.1 | 22.2 | 22.2 |
| `Generalist *` | **DINO-WM `*` (`DINOv2`)** | 69.4 | 58.3 | **100.0** | 66.7 | 41.7 | 41.7 | 0.0 | 38.9 | 2.8 | 8.3 |
| `Generalist *` | **LeWM + GramReg `*` (PR #3)** | 0.0 | 80.6 | **100.0** | 0.0 | 0.0 | 61.1 | 30.6 | 0.0 | 66.7 | 36.1 |
| `Generalist *` | **LeWM `*` (`SIGReg` No-EMA)** | 2.8 | 69.4 | **100.0** | 25.0 | 16.7 | 19.4 | 27.8 | 13.9 | 66.7 | 13.9 |
| `Generalist *` | **LatentLab · HA-CALI+GRU `*`** | 8.3 | 72.2 | 75.0 | 41.7 | 0.0 | 44.4 | 0.0 | 0.0 | 25.0 | 0.0 |
| `Generalist *` | TD-MPC2 `*` (`SimNorm`) | 0.0 | 63.9 | 91.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 |
| `Specialist` | INTACT-Zero (`Platonic Lang`) | 0.0 | 8.3 | 50.0 *(50% uns.)* | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `Specialist` | INTACT-Zero (`Visual Goal`) | 0.0 | 8.3 | 33.3 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 0.0 | 0.0 |

</details>

---

## 2. Key Findings

- **`WAE (PR #4)` sets a new Track 1 #1 (`79.5%` SR Acc / `67.1%` OOD) 100% from-scratch with zero distributional regularizers (`0-SIGReg`, `0-EMA`)**: Action-First warmup + Markovian inverse-dynamics anchoring + action-free `8 KB` recurrent memory writes prevent collapse across `30/30` runs (`CollapseGuard std ∈ [0.60, 0.68]`), hitting **`100%` on `Distractor`, `Bifurcate`, `Occlusion`, and `CamShift`**, **`80.6%` on `Stack-2Stage`**, and **`94.4%` on `SE3-7D`** at `5.26–9.49 ms/step` (`100%` safety; see full 4-Lock context & dual-endpoint disclosures in [`docs/robo/wae/README.md`](../docs/robo/wae/README.md)).
- **`JAM-Small (PR #2)` leads pretrained vision WAMs (`68.6% ± 4.4%` SR, `59.2%` OOD) using dual RGB + SigLIP only (no proprioception)**: Fine-tuning the last 8 `DINOv3-S/16` blocks with dual `VISReg` hits **`97.2%` on `SE3-7D`**, **`55.6%` on `Bimanual-14D`** (#1), and **`83.3%` unseen paraphrase SR on `Bifurcate`** (#1) at `21.8 ms/step` (`100%` safety).
- **`GramReg-WAM & LeWM + GramReg * (PR #3)` advance Kalman Gramian anti-collapse & 1-step PRAG-Reflow (`52.7%` SR / `50.0%` Hard)**: Contact-guarded Controllability-Kalman Gramian regularization + coupled 1-step PRAG-Reflow reaches **`52.7%` SR (`75.0%` on `Clutter` #1, `50.0%` on `Stack`, `66.7%` on `SE3-7D`)** at `7.00 ms` on RTX 3090 (`+7.5%` over `LeWAM`), while **`LeWM + GramReg *`** leads from-scratch domain-general `Generalist *` on `Hard-5T` (`38.9%`, `CausalLock 61.1%`, `Bimanual-14D 36.1%`) and `OOD` (`34.2%`).
- **`LeWAM (+Noise-Steer MPC)` (`45.2%` SR) & `DINO-WM *` (`40.3%`)**: `LeWAM` still holds the top score on **`CausalLock Door` (`83.3%`)**, while frozen `DINO-WM *` leads pretrained `Generalist *` on `Simple-5T` (`67.2%`).
- **`LeWM *` (`34.8%` @ `2.00 ms / 500 Hz`) & `LatentLab HA-CALI + GRU *` (`25.4%`, `97%` OOD retention)**: Remain the fastest scratch `Generalist *` anchors (`2.00–2.53 ms`).

---

## 3. Benchmark Suite & Protocol (`Robo-Std`)

<p align="center">
  <img src="../assets/demo_robo_simple_5t.gif" alt="LatentBench-Robo Simple-5T Live MuJoCo Demos" width="98%" /><br />
  <img src="../assets/demo_robo_hard_5t.gif" alt="LatentBench-Robo Hard-5T Live MuJoCo Demos" width="98%" /><br />
  <sub><i>Live 3D MuJoCo rollouts (<code>agentview</code> + bottom-right <code>wrist</code> PiP) across all 5 Simple (blue) &amp; 5 Hard (terracotta) JEPA-tailored tasks.</i></sub>
</p>

- **Interface**: `128×128` independent `agentview + wrist` dual cameras + `8D` proprioception + `CLIP-B/32` language embedding + `4D / 7D OSC_POSE / 8D 14-DoF Bimanual` continuous actions (`K=4` chunks, `2`-step replanning).
- **Locked Budget**: `2,400` self-generated transitions/task (`78%` scripted expert + `22%` noisy recovery), `540` training steps, `3` seeds (`42, 123, 2026`).

| Tier | Task | Action | Mechanism Probed |
| :---: | :--- | :---: | :--- |
| `Simple` | `PandaLift-Distractor-3D` | `4D` | Animated visual distractors & decoy blocks (anti-collapse) |
| `Simple` | `PandaWipe-HazardZone-3D` | `4D` | Dynamic forbidden tabletop hot-zone (counterfactual safety) |
| `Simple` | `PandaBifurcate-Antonym-3D` | `4D` | Pixel-identical start → 4 opposite goals + unseen paraphrases |
| `Simple` | `PandaReach-Occlusion-3D` | `4D` | Periodic 4-step camera blackouts (POMDP latent imagination) |
| `Simple` | `PandaLift-CamShift-3D` | `4D` | Extrinsic camera jitter + dynamic color-tint shift |
| **`Hard`** | `PandaDoor-CausalLock-3D` | `4D` | Non-monotonic latch unlock (`≥ 1.05 rad`) + irreversible lock-jam |
| **`Hard`** | `PandaStack-Subgoal2Stage-3D` | `4D` | 2-stage grasp → transport → stack task memory |
| **`Hard`** | `PandaSE3-Perturb-3D` | **`7D`** | `7-DoF OSC_POSE` yaw alignment + mid-episode lateral push recovery |
| **`Hard`** | `PandaPickPlace-Clutter-3D` | `4D` | Cluttered multi-bin obstacle clearance over partition wall |
| **`Hard`** | `PandaBimanual-SyncLift-3D` | **`8D`** | `14-DoF` dual-arm synchronized co-grasp & level pot lift |

---

## 4. Quick Start, Score Submission &amp; Verification Rules

> [!IMPORTANT]
> **Mandatory Verification Rule for Self-Reported Scores ([Full Rules](../docs/SUBMISSION_RULES.md)):**
> Every community score submission (PR or Issue) **must** attach:
> 1. **Full 3-seed run logs (`42, 123, 2026`)** — exact CLI command, git SHA, GPU model, wall-clock time, and per-task/per-seed `CollapseGuard` + eval output.
> 2. **Detailed per-task &amp; per-seed JSON (`benchmarks/<version>_<method>.json`)** — immutable new file with `sr_per_seed`, `ood_or_unseen_sr`, `safety_compliance`, `step_latency_ms`, `collapse_guard`, provenance, and 4-Lock protocol disclosures.
> 3. **Standalone runnable script &amp; method card** (`scripts/repro/run_<method>.py` + `docs/robo/<method>/README.md`) passing `ruff check` and `pytest -v tests/`.

```bash
# Fast <2-min single-task check (--quick: 1 seed, 900 transitions, zero downloads)
python3 scripts/repro/run_v20_lewam_and_lewm_sft_addon.py \
  --mode worker --task panda_door_causal --gpu 0 --quick \
  --mj-python "$LATENTBENCH_MUJOCO_PYTHON" --out /tmp/robo_quick.json

# Reproduce PR #3 (GramReg) / PR #4 (WAE) / v20 & re-render Figure 7
python3 scripts/repro/run_v21_jepa_gramreg_addon.py --mode coordinator --mj-python "$LATENTBENCH_MUJOCO_PYTHON" --out /tmp/v21_gramreg.json
python3 scripts/repro/run_wae_robo_v2.py --quick --tasks panda_lift_distractor panda_stack_2stage
python3 scripts/figures/render_v19_robo_v2_chart.py
```

**Open Community Solver TODOs**: `VLA-JEPA` · `WorldVLA` · `LeRobot (ACT / Diffusion)` · `OpenPI (π0)` · `DreamZero` · `NWM` · Single-weight 10-task multi-task generalist.
