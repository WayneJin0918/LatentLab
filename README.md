<div align="center">

<img src="assets/logo_latentlab.png" alt="LatentLab" width="360" />

<h3>Why JEPA, What JEPA: an open, reproducible benchmark &amp; toolbox for JEPA</h3>

<p>
  <a href="https://pypi.org/project/latent-lab-native/"><img src="https://img.shields.io/pypi/v/latent-lab-native?style=flat-square&color=1F9D55&logo=pypi&logoColor=white" alt="PyPI" /></a>
  <a href="https://waynejin0918.github.io/LatentLab/?lang=en"><img src="https://img.shields.io/badge/Blog%20%26%20Demo-Live-1A73E8?style=flat-square&logo=googlechrome&logoColor=white" alt="Blog & Demo" /></a>
  <a href="docs/RESULTS.md"><img src="https://img.shields.io/badge/Results-22%20Runs%20×%203%20Seeds-1F9D55?style=flat-square" alt="Results" /></a>
  <a href="docs/ROADMAP.md"><img src="https://img.shields.io/badge/Roadmap-Open%20TODOs-C96442?style=flat-square" alt="Roadmap" /></a>
  <a href="docs/SUBMISSION_RULES.md"><img src="https://img.shields.io/badge/Submit%20%26%20Verify-Logs%20%2B%20JSON-6F42C1?style=flat-square" alt="Submit & Verify Rules" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-202124?style=flat-square" alt="License" /></a>
  <a href="README_ZH.md"><img src="https://img.shields.io/badge/文档-中文-1A73E8?style=flat-square" alt="中文文档" /></a>
</p>

<p>
  <a href="#play-in-30-seconds">Play in 30s</a> ·
  <a href="#news">News</a> ·
  <a href="#latentbench-robo-track-2--primary-representation--generalization">Robo Track 2</a> ·
  <a href="#latentbench-robo-track-1-unified-sft-leaderboard">Robo Track 1</a> ·
  <a href="https://waynejin0918.github.io/LatentLab/leaderboard.html?lang=en">Interactive Leaderboard</a> ·
  <a href="docs/SUBMISSION_RULES.md">Submit &amp; Verify</a> ·
  <a href="#key-findings">Key Findings</a> ·
  <a href="#anti-collapse-zoo">Anti-Collapse Zoo</a> ·
  <a href="examples/README.md">Examples (00–08)</a>
</p>

<p>
  <sub><b>Repo:</b> <code>LatentLab</code> &nbsp;·&nbsp; <b>PyPI:</b> <code>latent-lab-native</code> &nbsp;·&nbsp; <b>CLIs:</b> <code>latentbench</code> (leaderboards, <code>--play</code>, <code>--doctor</code>, <code>--verify-submission</code>) &amp; <code>latentlab</code> (probes &amp; theses)</sub>
</p>

<br />

<img src="assets/latentlab_10s_hero.gif" alt="LatentLab 10s Hero Demo" width="92%" />

<sub><i>Single 3D POMDP planning rollout → 64×64 parallel Sim-Hard &amp; Sim-Simple worlds (3D MuJoCo Panda, Headless Chromium, Sokoban, ARC-AGI) → LatentLab.</i></sub>

</div>

<br />

## News

- **`[2026-12-29]`** **[Heuristic Code-Policy Reference](docs/robo/heuristic_code_policy/README.md)** (`0-Demo · 0-Weights`, credit [@trinkle23897](https://trinkle23897.github.io/beating-neural-nets/)) — `79.0%` Track 1 SR & `95.8%` Track 2 GenSR (`N/A` on WM/Platonic; robotics as a JEPA probe, not end-form).
- **`[2026-12-26]`** **[`LatentBench-Robo` Track 2 (Primary)](latentbench-robo/README.md)** released ([`v24`](benchmarks/v24_robo_platonic_action_primary.json)) — 20-model 3D generalization benchmark (`70%` Action + `30%` Platonic); `LeWAM` (`53.5`) & `DINO-WM *` (`51.2`) lead.
- **`[2026-12-26]`** **[Score Submission & Verification Rules](docs/SUBMISSION_RULES.md)** — PR/Issue score submissions require full 3-seed logs (`42, 123, 2026`) + per-task raw JSON under `benchmarks/`.
- **`[2026-12-26]`** **[`WAE`](docs/robo/wae/README.md) ([PR #4](https://github.com/WayneJin0918/LatentLab/pull/4))** & **`GramReg` ([PR #3](https://github.com/WayneJin0918/LatentLab/pull/3))** merged into Track 1 — `WAE` hits **#1 (`79.5%` SR, `0-Reg · 0-EMA`)** ([@Zihan-Zoe](https://github.com/Zihan-Zoe)); `GramReg-WAM` hits `52.7%` + Zoo #16 ([@TPFLegionaire](https://github.com/TPFLegionaire)).
- **`[2026-12-25]`** **[`JAM-Small`](docs/robo/jam/README.md) ([PR #2](https://github.com/WayneJin0918/LatentLab/pull/2))** — `68.6%` SR (`59.2%` OOD) on `LatentBench-Robo` Track 1 ([@Mengmouxu](https://github.com/Mengmouxu)).

<details>
<summary><i>Earlier releases</i></summary>

- **`[2026-12-24]`** **[`LatentBench-Robo`](latentbench-robo/README.md)** released — `LeWAM` (`45.2%`), `Flow-Diffusion` (`43.9%`), `DINO-WM` (`40.3%`), `LeWM` (`34.8%`), `LatentLab` (`25.4%`), `TD-MPC2` (`14.3%`).
- **`[2026-12-24]`** Community fairness audit ([Issue #1](https://github.com/WayneJin0918/LatentLab/issues/1)): exact KL in [`rl_infra.py`](latentlab/infra/rl_infra.py) & `HA-CALI` ablations.
- **`[2026-12-21]`** Open-sourced Pretrain / Latent-GRPO RL / Sparse MoE-JEPA scaling infra ([`latentlab/infra/`](latentlab/infra/)).
- **`[2026-12-21]`** Released 15-method Anti-Collapse Zoo ([`anti_collapse_zoo.py`](latentlab/models/anti_collapse_zoo.py)).
- **`[2026-12-21]`** Added Few-Step Reflow DiT & `Qwen3.5-2B + JEV` (`43.4 → 63.9`, [`v15`](benchmarks/v15_fewstep_dit_and_qwen_jev_head.json)).
- **`[2026-12-20]`** Launched 3-tier `Toy / Simple / Hard` suite & `512×` parallel fleet JEPA ([`v14`](benchmarks/v14_latentbench_3tier_sim_and_hard.json)).
- **`[2026-12-19]`** Initial release of `LatentLab` (`HA-CALI`, `DualStreamJEPA`, `<3 ms` CUDA Graph CEM).

</details>

<br />

## Play in 30 Seconds

| Environment | Install Command | What Runs Out of the Box | Time |
| :--- | :--- | :--- | :---: |
| **CPU / macOS** | `pip install latent-lab-native` | `latentbench --doctor`, `--leaderboard`, `--play 4/6/8`, Anti-Collapse &amp; Toy probes | `< 30s` |
| **Single CUDA GPU** | `pip install -e ".[dev]"` | All 9 single-file `examples/00..08`, `512×` fleet planner, `<3 ms` BF16 `CUDAGraph` CEM | `1–5 min` |
| **3D Sim &amp; Browser (`Robo` / `CUA`)** | `pip install -e ".[dev,sim]"` | 3D MuJoCo (`Franka Panda` EGL) &amp; Headless Chromium (`playwright install chromium`) | Track-dependent |
| **Pretrained Backbones / VLMs** | `pip install -e ".[dev,sim,foundation]"` | `DINO-WM`, `V-JEPA 2-AC`, `Qwen3.5-2B + JEV` LoRA/head evaluation | Track-dependent |

```bash
pip install latent-lab-native                    # Or from source: git clone ... && pip install -e ".[dev]"
latentbench --doctor                             # Check Python/PyTorch/CUDA/MuJoCo/Chromium & runnable tracks
latentbench --play 8                             # 2s CPU Track 2 playground (`--play` lists all 9 demos 00..08)
latentbench --leaderboard --track robo           # Inspect Track 2 (Primary) + Track 1 (SFT) leaderboards
```

---

## Overview

**LatentLab** is a clean, reproducible codebase for studying two questions under matched modest budgets (unscaled baselines as a starting point for community scaling), now organized into **3 vertical sub-benchmarks (`LatentBench-Robo`, `LatentBench-CUA`, `LatentBench-Gaming`)** plus a **Generalist All-in-One track** so domain-specialized community world models can plug in cleanly:

- **Why JEPA?** Where does fast multi-step counterfactual rollout in latent space beat `1B DiT` (incl. few-step distillation), `Qwen3.5-2B`, and RL/MPC — and how does it pair with VLMs?
- **What JEPA?** How do we prevent constant collapse and distractor variance hijacking, and what works across `Pretrain → SFT → RL`, search-free `INTACT-Zero`, foundation backbones (`DINO-WM` / `V-JEPA 2-AC`), parallel rollouts, and sparse MoE?

### Three Vertical Sub-Benchmarks & Community Tracks

| Sub-Benchmark | Status | Core `Simple` + `Hard` Tasks | Community Solvers |
| :--- | :---: | :--- | :--- |
| **`LatentBench-Robo`** | **Primary + Track 1 Live** | **Primary (`P1–P6`)**: Pure-3D semantic &amp; Platonic representation generalization (`arXiv:2405.07987`) · **Track 1 (`15` Models)**: 10 JEPA-tailored 3D MuJoCo SFT tasks (`5 Simple + 5 Hard`) | **Live**: `WAE (PR #4)`, `JAM-Small (PR #2)`, `GramReg (PR #3)`, `DINO-WM *`, `V-JEPA 2-AC *`, `LeWAM`, `LeWM *`, `LatentLab *`, `TD-MPC2 *`, `INTACT-Zero` · **Open TODO**: `VLA-JEPA`, `WorldVLA`, `LeRobot/OpenPI`, `DreamZero` |
| **`LatentBench-CUA`** | **P0 Open TODO** | `ChromiumDeploy-Sim`, `ChromiumFilter-Sim`, `ChromiumIncidentConsole-Hard` + NL Safety Shield | **P0 Open TODO**: `GUI-JEPA`, `WebDreamer`, `UI-TARS / OS-Atlas` · **P1**: `WMA-Agents`, `MobileDreamer` |
| **`LatentBench-Gaming`** | **P0 Open TODO** | `VoxelArena3D-Sim`, `Sokoban-2Box`, `DungeonKeyLava3D-Hard`, `Sokoban-3Box` + `ARC-Depth5` | **P0 Open TODO**: `DreamerV3`, `STORM`, `DIAMOND` · **P1**: `IRIS`, `iVideoGPT`, `JEPA-Anything` |

Run any track via CLI: `latentbench --leaderboard --track robo | cua | gaming | all` (or plug in a domain solver with `register_domain_solver`). **Submitting scores?** Follow **[`docs/SUBMISSION_RULES.md`](docs/SUBMISSION_RULES.md)** (full 3-seed logs + detailed per-task JSON required for verification).

---

## `LatentBench-Robo` Track 2 · Primary: Representation &amp; Generalization

> Full 20-model table, `P1–P6` breakdown &amp; reproduction guide: **[`latentbench-robo/README.md`](latentbench-robo/README.md)** ([中文版](latentbench-robo/README_ZH.md) · [arXiv:2405.07987](https://arxiv.org/abs/2405.07987)). Pure-3D high-level semantic control (`P1–P6`) weighted **70% Embodied Action Control &amp; Rollout Dynamics + 30% Proprio-Free Platonic Representation** across **20 models** (13 JEPA/WAM + `Qwen3.5-2B` &amp; `BC/IQL` refs).

<p align="center">
  <img src="assets/fig_8_latentbench_robo_track2.png" alt="LatentBench-Robo Primary: Action-First Representation & Generalization" width="96%" />
</p>

<p align="center">
  <img src="assets/demo_robo_track2_wm_6t.gif" alt="LatentBench-Robo Primary Pure-3D P1-P6 Demos" width="96%" /><br />
  <sub><i>Pure 3D MuJoCo rollouts (<code>P1–P6</code>, zero 2D overlays): unseen CIELAB colors, 4-object categories, En→Zh/Fr affordances, Panda→UR5e embodiment, +42° 3D view, and causal Door physics.</i></sub>
</p>

| Group | Top Methods (`3` Seeds · Locked `H=4`) | **`Primary`** | `ID-SR%` | `GenSR%` | `Sem/Caus%` | `R²(H1→4)%` | `PlatVis%` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Pretrained WAM`** | **LeWAM (`DINOv2 · Flow`)** / **JAM-Small (`PR #2`)** | **`53.5` / `46.1`** | **`80.5%`** / `72.2%` | **`41.7%`** / `20.8%` | **`29.2%`** / `18.8%` | **`25.3%`** / `24.4%` | `47.2%` / **`49.8%`** |
| **`Pretrained JEPA *`** | **DINO-WM `*` (`DINOv2`)** / **V-JEPA 2-AC `*`** | **`51.2` / `42.2`** | `77.8%` / `66.7%` | `37.5%` / `19.4%` | `29.2%` / `12.5%` | `23.2%` / `17.4%` | `47.1%` / `44.2%` |
| **`Scratch JEPA / WAM`** | **LatentLab `*`** / **LeWAM-Scr** / **GramReg (`PR #3`)** / **WAE (`PR #4`)** | **`42.4` / `39.8` / `35.1` / `31.8`** | `39–69%` | `15–29%` | `19–25%` | `1–16%` | `37–42%` |
| *`BC / VLM Refs`* | *Flow-Diff / MLP-BC (`BC`) · Qwen3.5 (`VLM`)* | *`35.7` / `35.5` · `25.7`* | *`56–83%`* | *`4–22%`* | ***`0.0%`*** | *N/A* | *`40–48%`* |
| *`Code-Policy Ref`* | *[**Heuristic Code-Policy (`0-Demo · Non-Neural`)**](docs/robo/heuristic_code_policy/README.md)* | *`52.1` *(Ctrl/55)** | ***`91.7%`*** | ***`95.8%`*** | ***`100.0%`*** | *N/A* | *N/A* |

> **Why Code-as-Policy Matters Here** *(credit: [Jiayi Weng / `@trinkle23897`](https://trinkle23897.github.io/beating-neural-nets/))*: Most endpoint robotics problems can indeed be solved at high SR with compact heuristic code (and we actively support using code to replace separately trained VLA/WAM policy heads). For **JEPA**, however, robotics in `LatentBench-Robo` is a **probing testbed** for world-model dynamics (`R²`, `Surprise`) and Platonic representation (`PlatVis`, `SemProbe`) — columns where a non-neural code policy is `N/A` — rather than JEPA's end-form.

---

## `LatentBench-Robo` Track 1 Unified SFT Leaderboard

> Dedicated sub-benchmark docs, 10-task breakdown &amp; quick-start: **[`latentbench-robo/README.md`](latentbench-robo/README.md)** ([中文版](latentbench-robo/README_ZH.md) · [Submit &amp; Verify Rules](docs/SUBMISSION_RULES.md))

<p align="center">
  <img src="assets/fig_7_latentbench_robo_v2.png" alt="LatentBench-Robo Track 1 Unified SFT Leaderboard" width="96%" />
</p>

<p align="center">
  <img src="assets/demo_robo_simple_5t.gif" alt="LatentBench-Robo Simple-5T Live MuJoCo Demos" width="96%" /><br />
  <img src="assets/demo_robo_hard_5t.gif" alt="LatentBench-Robo Hard-5T Live MuJoCo Demos" width="96%" /><br />
  <sub><i>Live 3D MuJoCo rollouts (<code>agentview</code> + bottom-right <code>wrist</code> PiP): 5 Simple (top) &amp; 5 Hard tasks incl. 7-DoF SE(3) &amp; 14-DoF Bimanual (bottom).</i></sub>
</p>

> **Role Labels (By Architectural Design, Not Task History)**: **`Baseline`** = Non-JEPA control policy (`Flow-Diffusion`) · **`Generalist *`** = Domain-agnostic latent world-model / JEPA architecture whose core formulation is generic `(o_t, a_t) → z_{t+1}` dynamics without robotics-specific action-chunk flow or manipulation inductive bias (`DINO-WM`, `LeWM`, `LeWM + GramReg`, `LatentLab`, `TD-MPC2`) · **`Specialist`** = Purpose-built embodied / robotics architecture (`WAE`, `JAM-Small`, `GramReg-WAM`, `LeWAM`, `INTACT-Zero`). All rows below use identical **Per-Task SFT** budgets (`2,400` seed-42 transitions/task × `3` seeds `42, 123, 2026`, `Robo-Std` `128×128` Dual-Cam + `8D` Proprio). Latencies reflect each JSON's reported GPU (`H200` / `RTX 6000 Ada` / `RTX 3090`).

| Role | Method (`*` = Domain-General WM) | Backbone / Regime | `Simple (5T)` | `Hard (5T)` | **`SR Acc%`** | `OOD / Unseen%` | Latency | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Specialist`** | **WAE (`Flow-Steer` · No Reg)** *(0-Reg, 0-EMA)* | `Scratch WAE-JEPA + 8KB Mem` | 97.2% | **65.0%** | **`79.5%`** | **`67.1%`** | `9.49 ms` *(6000 Ada)* | [PR #4](https://github.com/WayneJin0918/LatentLab/pull/4) · [Guide](docs/robo/wae/README.md) · [arXiv:2612.29977](https://arxiv.org/abs/2612.29977) |
| **`Specialist`** | **WAE (`1-Shot` · No Reg)** *(0-Reg, 0-EMA)* | `Scratch WAE-JEPA + 8KB Mem` | **97.8%** | 64.4% | **`79.4%`** | **`67.1%`** | `5.26 ms` *(6000 Ada)* | [PR #4](https://github.com/WayneJin0918/LatentLab/pull/4) · [Guide](docs/robo/wae/README.md) |
| *`Code-Policy Ref`* | *[**Heuristic Code-Policy (`0-Demo · 0-Weights`)**](docs/robo/heuristic_code_policy/README.md)* | *`Non-Neural CV + Servoing`* | *`86.7%`* | ***`72.8%`*** | ***`79.0%`*** | ***`77.9%`*** | ***`0.15 ms`*** *(CPU)* | [Guide](docs/robo/heuristic_code_policy/README.md) · [Credit: `@trinkle23897`](https://trinkle23897.github.io/beating-neural-nets/) |
| **`Specialist`** | **JAM-Small (`DINOv3-S + SigLIP`)** *(RGB+Lang, 64-clip)* | `Pretrained WAM (JEPA+VISReg)` | 74.4% | 63.9% | **`68.6%`** | `59.2%` | `21.8 ms` | [Mengmouxu/JAM](https://github.com/Mengmouxu/JAM) · [PR #2](https://github.com/WayneJin0918/LatentLab/pull/2) · [arXiv:2612.10944](https://arxiv.org/abs/2612.10944) |
| **`Specialist`** | **GramReg-WAM (`1-Step PRAG-Reflow`)** | `Scratch GramReg WAM` | 56.1% | 50.0% | **`52.7%`** | 44.2% | `7.00 ms` *(3090)* | [TPFLegionaire/jepa-gramre](https://github.com/TPFLegionaire/jepa-gramre) · [PR #3](https://github.com/WayneJin0918/LatentLab/pull/3) |
| **`Specialist`** | **GramReg-WAM (`+PRAG-Steer MPC`)** | `Scratch GramReg WAM + MPC` | 57.2% | 48.3% | **`52.3%`** | 46.2% | `13.2 ms` *(3090)* | [TPFLegionaire/jepa-gramre](https://github.com/TPFLegionaire/jepa-gramre) · [PR #3](https://github.com/WayneJin0918/LatentLab/pull/3) |
| **`Specialist`** | **LeWAM (`+Noise-Steer MPC`)** | `Embodied WAM (JEPA+Flow)` | 58.3% | 34.4% | **`45.2%`** | 37.9% | `6.32 ms` | [MinghaoFu/lewam](https://github.com/MinghaoFu/lewam) · [arXiv:2610.12818](https://arxiv.org/abs/2610.12818) |
| **`Baseline`** | **Flow-Diffusion (`8-Step`)** | `Non-JEPA Flow` | 52.8% | 36.7% | **`43.9%`** | 33.3% | `2.92 ms` | Rectified-Flow Action-Chunking Baseline |
| **`Specialist`** | **LeWAM (`Flow-JEPA` Direct)** | `Embodied WAM (JEPA+Flow)` | 60.6% | 28.3% | **`42.8%`** | 32.1% | `4.25 ms` | [MinghaoFu/lewam](https://github.com/MinghaoFu/lewam) |
| **`Generalist *`** | **DINO-WM `*` (`Frozen DINOv2`)** | `Frozen DINOv2-S` | 67.2% | 18.3% | **`40.3%`** | 33.3% | `6.91 ms` | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm) |
| **`Generalist *`** | **LeWM + GramReg `*` (`KalmanBelief`)** | `Scratch GramReg JEPA` | 36.1% | 38.9% | **`37.6%`** | 34.2% | `6.87 ms` *(3090)* | [TPFLegionaire/jepa-gramre](https://github.com/TPFLegionaire/jepa-gramre) · [PR #3](https://github.com/WayneJin0918/LatentLab/pull/3) |
| **`Generalist *`** | **LeWM `*` (`SIGReg` No-EMA)** | `Scratch JEPA` | 42.8% | 28.3% | **`34.8%`** | 32.5% | **`2.00 ms`** | [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) |
| **`Generalist *`** | **LatentLab · HA-CALI + GRU `*`** | `Scratch JEPA` | 39.4% | 13.9% | **`25.4%`** | 24.6% | `2.53 ms` | Cross-Domain JEPA ([LatentLab](https://github.com/WayneJin0918/LatentLab)) |
| **`Generalist *`** | **TD-MPC2 `*` (`SimNorm` MPPI)** | `Scratch MBRL` | 31.1% | 0.6% | **`14.3%`** | 10.4% | `3.87 ms` | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) |
| **`Specialist`** | **INTACT-Zero (`Platonic Lang`)** | `Robo Keypoint JEPA` | 11.7% | 0.0% | **`5.2%`** | 5.8% | `2.84 ms` | Community repro ([open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA)) |
| `Specialist` | INTACT-Zero (`Visual Goal`) | `Robo Keypoint JEPA` | 8.3% | 0.6% | `4.1%` | 3.3% | `2.28 ms` | Community repro (Oracle goal frame) |

<br />

### Three-Tier Evaluation Design

| Tier | Role | What It Tests |
| :--- | :--- | :--- |
| **Toy** | `Training Probe` | Online `<5s` health monitor ([`run_toy_training_probe`](latentbench/scoreboard.py), excluded from test scores) catching constant collapse, Fake-`eRank`, and variance hijacking. |
| **Simple** | `Standard Test` | Single-stage closed-loop sims (3D Panda lift/wipe, headless Chromium DOM, 3D arena, few-shot rules) against cross-paradigm pass lines. |
| **Hard** | `Open Frontier` | Multi-stage 3D latches/stacking, 3-stage browser flows, 3D POMDP dungeons, and Depth-5 OOD search — open for community scaling. |

---

## Key Findings

<p align="center">
  <img src="assets/fig_1_when_to_use_jepa.png" alt="Why JEPA: Cross-Paradigm Baselines, Few-Step DiT, and Qwen + JEV" width="96%" />
</p>

1. **Fast Multi-Step Planning vs. Few-Step DiT** — `2-Step Reflow` speeds up reactive diffusion `7.9×` (`49.6 → 51.5`), but multi-step MPC still invokes the `1B` backbone at every imagined step (`2.39 s / 512 worlds` even at `1-Step`). Compiled latent JEPA rolls out `512` worlds in **`53.8 ms`** (`44×–441×` faster), leading on deadlocks, 3D POMDPs, and articulated latches.
2. **System 2 VLM × System 1.5 JEPA (`Qwen3.5-2B + JEV`)** — Pairing `Qwen3.5-2B` semantics with a target-decoupled **`JEV` latent planning head** runs **`9.8×` faster** than AR action tokens (`446 ms` vs `4.35 s`) and raises Overall from `43.4` (`53.2` MLP) to **`63.9`** (**`30.6%` on `Sim-Hard`**).
3. **Imagined RL Needs Prior Anchoring** — Pure passive pretraining (`39.2`) lacks action causality; unanchored imagined RL (`48.9`) exploits world-model error within 3 steps. SFT-prior KL anchoring restores stability (`67.3`, `88.2` robustness).

| Method | Scope | Regime | Simple% | Hard% | Speed | Robust | **Comp. Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-2B | `Gen+LoRA` | `ZS / LoRA-SFT` | 28.2 | 18.0 | 34.6 | 62.4 | 43.4 |
| 1.03B DiT (2-Step Reflow) | `Specialist` | `Scratch+SFT` | 37.5 | 13.5 | 69.3 | 65.3 | 51.5 |
| **Qwen3.5-2B (+JEV Head)** | `Gen+JEV` | `Frozen+SFT` | 46.5 | **30.6** | 56.6 | 77.3 | **63.9** |
| JEPA (SFT) | `Specialist` | `Scratch+SFT` | 46.7 | 30.5 | 80.2 | 86.7 | 70.9 |
| **JEPA (512× Parallel)** | `Specialist` | `Scratch+SFT+RL` | **51.5** | 27.3 | **99.0** | **87.6** | **75.1** |

<details>
<summary><b>View full 13-model leaderboard (with Scope &amp; Regime tags) &amp; additional analysis figures</b></summary>

<br />

| Method | Scope | Regime | Simple% | Hard% | SR Acc% | Speed | Eff | Robust | **Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical MPC | `Zero-Train` | `Zero-Shot` | 14.3 | 15.0 | 14.7 | 83.9 | 36.0 | 45.9 | 40.6 |
| Qwen3.5-2B | `Gen+LoRA` | `ZS / LoRA-SFT` | 28.2 | 18.0 | 22.6 | 34.6 | 64.6 | 62.4 | 43.4 |
| Qwen3.5-2B (+MLP) | `Gen+Head` | `Frozen+SFT` | 32.7 | 18.1 | 24.6 | 61.4 | 70.3 | 72.8 | 53.2 |
| **Qwen3.5-2B (+JEV)** | `Gen+JEV` | `Frozen+SFT` | 46.5 | **30.6** | 37.8 | 56.6 | **100.0** | 77.3 | **63.9** |
| Pixel RL | `Specialist` | `Scratch RL` | 10.5 | 5.3 | 7.6 | 85.5 | 4.2 | 25.2 | 26.9 |
| 1.03B DiT (10-Step) | `Specialist` | `Scratch+SFT` | 41.2 | 17.8 | 28.4 | 47.0 | 74.7 | 61.1 | 49.6 |
| 1.03B DiT (2-Step) | `Specialist` | `Scratch+SFT` | 37.5 | 13.5 | 24.3 | 69.3 | 63.9 | 65.3 | 51.5 |
| JEPA (Pretrain Only) | `Specialist` | `No-SFT` | 14.8 | 9.4 | 11.8 | 73.6 | 33.7 | 54.6 | 39.2 |
| JEPA (Untuned) | `Specialist` | `Scratch+SFT` | 28.5 | 7.2 | 16.8 | 80.2 | 44.2 | 79.8 | 50.7 |
| JEPA (SFT) | `Specialist` | `Scratch+SFT` | 46.7 | 30.5 | 37.8 | 80.2 | **100.0** | 86.7 | 70.9 |
| JEPA (RL, No KL) | `Specialist` | `Scratch+SFT+RL` | 22.3 | 8.1 | 14.5 | 80.2 | 41.4 | 77.9 | 48.9 |
| JEPA (RL, +KL) | `Specialist` | `Scratch+SFT+RL` | 38.2 | 26.3 | 31.7 | 80.2 | 90.6 | **88.2** | 67.3 |
| **JEPA (512× Parallel)** | `Specialist` | `Scratch+SFT+RL` | **51.5** | 27.3 | **38.2** | **99.0** | **100.0** | 87.6 | **75.1** |

<p align="center">
  <img src="assets/fig_2_why_naive_jepa_fails.png" alt="Three-Stage Training Dynamics and Latency" width="96%" />
  <img src="assets/fig_3_is_world_model_thinking.png" alt="Where Multi-Step Latent Search Gains and Stalls" width="96%" />
  <img src="assets/fig_4_3tier_progression.png" alt="3-Tier Progression" width="88%" />
</p>

</details>

---

## Anti-Collapse Zoo

Preventing constant collapse (`Std → 0`) is not enough in control: task-agnostic regularizers often suffer **distractor variance hijacking**, spending `90%+` of latent variance on background noise. Across **16 methods** ([`anti_collapse_zoo.py`](latentlab/models/anti_collapse_zoo.py), 3 seeds, incl. [PR #3 `GramReg`](https://github.com/WayneJin0918/LatentLab/pull/3)), **`SIGReg`** (`29.2%`) and **`GramReg (Controllability + Kalman Gramian)`** (`100.0%` distractor CEM probe, [`v21b`](benchmarks/v21b_anti_collapse_zoo_gramreg_ablation.json)) lead EMA-free SSL, **Frozen `DINO-WM`** leads macro navigation (`59.4%`, `0%` 3D grasp), and **`EMA + SIGReg + HA-CALI`** reaches **`71.0%` controllable variance** and **`45.8%` 3D grasp**.

<p align="center">
  <img src="assets/fig_5_anti_collapse_ablation.png" alt="Anti-Collapse Ablation and Controllable Variance" width="96%" />
</p>

<details>
<summary><b>View full 16-method ablation table &amp; 26 credited open-source repositories</b></summary>

<br />

| Method | Family | Readout Grad → Enc | Std | eRank | Ctrl-Var | Clean (%) | OOD (%) | 3D Grasp (%) | Official Credits |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Unregularized | Control | Detached | 0.0002 | 48.8 *(Fake)* | 0.0% | 3.1 ± 2.6 | 4.2 | 0.0 | — |
| SimSiam | Asymmetric / EMA | Detached | 0.7945 | 3.7 | 48.7% | 30.2 ± 17.0 | 15.6 | 0.0 | [simsiam](https://github.com/facebookresearch/simsiam) |
| EMA + Target LN | Asymmetric / EMA | Detached | 0.1333 | 24.8 | 54.5% | 17.7 ± 2.9 | 14.6 | 0.0 | [ijepa](https://github.com/facebookresearch/ijepa) · [vjepa2](https://github.com/facebookresearch/vjepa2) · [spr](https://github.com/mila-iqia/spr) |
| DINO Centering | Asymmetric / EMA | Detached | 0.2036 | 22.5 | 50.8% | 25.0 ± 9.2 | 14.6 | 0.0 | [dino](https://github.com/facebookresearch/dino) · [dinov2](https://github.com/facebookresearch/dinov2) |
| Barlow Twins | Cov / Whitening | Detached | 0.0392 | **147.8** | 32.7% | 12.5 ± 2.6 | 14.6 | 8.3 | [barlowtwins](https://github.com/facebookresearch/barlowtwins) |
| VICReg | Cov / Whitening | Detached | 0.9278 | 59.1 | 9.3% | 20.8 ± 2.9 | 17.7 | 8.3 | [vicreg](https://github.com/facebookresearch/vicreg) · [eb_jepa](https://github.com/facebookresearch/eb_jepa) · [vicregl](https://github.com/facebookresearch/vicregl) |
| W-MSE | Cov / Whitening | Detached | 0.2757 | 5.3 | 14.3% | 5.2 ± 3.9 | 4.2 | 4.2 | [self-supervised](https://github.com/htdt/self-supervised) · [solo-learn](https://github.com/vturrisi/solo-learn) |
| MMCR | Cov / Whitening | Detached | 0.1958 | 28.7 | 10.6% | 3.1 ± 4.4 | 4.2 | 0.0 | [mmcr](https://github.com/ThomasYerxa/mmcr) |
| Align &amp; Uniform | Dist / Simplex | Detached | 0.2367 | 80.1 | 2.8% | 6.2 ± 8.8 | 11.5 | 0.0 | [align_uniform](https://github.com/ssnl/align_uniform) |
| SimNorm | Dist / Simplex | Task-Grounded | 0.1764 | 32.1 | 52.0% | 18.8 ± 11.7 | 10.4 | 4.2 | [tdmpc2](https://github.com/nicklashansen/tdmpc2) · [simplicial-embeddings](https://github.com/lavoiems/simplicial-embeddings) |
| **SIGReg** | Dist / Simplex | Detached | 0.9134 | 19.5 | 16.8% | 29.2 ± 6.4 | 19.8 | 4.2 | [lejepa](https://github.com/galilai-group/lejepa) · [le-wm](https://github.com/lucas-maes/le-wm) |
| SADL | Dist / Simplex | Detached | 0.6133 | 35.3 | 19.8% | 20.8 ± 6.4 | 5.2 | 4.2 | [SADL](https://github.com/zju3dv/SADL) |
| DISReg + C-SWM | Control-Grounded | Detached | 0.7456 | 30.8 | 21.8% | 21.9 ± 0.0 | 9.4 | 0.0 | [motion-jepa](https://github.com/mkarmann/motion-jepa) · [c-swm](https://github.com/tkipf/c-swm) · [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) |
| **DINO-WM (Frozen)** | Control-Grounded | Frozen Enc | 0.4130 | 18.9 | 23.1% | **59.4 ± 8.8** | **36.5** | 0.0 | [dino_wm](https://github.com/gaoyuezhou/dino_wm) · [dinov2](https://github.com/facebookresearch/dinov2) |
| **EMA + SIGReg + HA-CALI** | Control-Grounded | Task-Grounded | **0.9495** | 10.2 | **71.0%** | **52.1 ± 1.5** | **32.3** | **45.8** | [vjepa2](https://github.com/facebookresearch/vjepa2) · [le-wm](https://github.com/lucas-maes/le-wm) · [dreamerv3](https://github.com/danijar/dreamerv3) |
| **GramReg (Kalman Gramian)** *(PR #3)* | Control-Grounded | Detached *(No-EMA)* | 0.8200 | 3.4 | 14.2% *(IDM R² 90.1%)* | *100.0 (v21b probe)* | *100.0 (v21b)* | *69.4 (Robo Lift)* | [jepa-gramre](https://github.com/TPFLegionaire/jepa-gramre) · [stable-pretraining](https://github.com/galilai-group/stable-pretraining) |

**Factorized 2×2 Attribution Ablation (`EMA` × `HA-CALI` × `Readout Grad → Enc`, 3 seeds, [`v16b_hacali_readout_grad_attribution_ablation.json`](benchmarks/v16b_hacali_readout_grad_attribution_ablation.json)):**

| Arm | EMA | HA-CALI | Readout Grad → Enc | Ctrl-Var | Clean (%) | OOD (%) | 3D Grasp (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SIGReg` (No EMA) | ✗ | ✗ | Detached | 27.8% | 20.8 ± 5.3 | 10.4 | 12.5 |
| `SIGReg` (No EMA) | ✗ | ✗ | Task-Grounded | 39.2% | 30.2 ± 21.7 | **29.2** | 0.0 |
| `EMA + SIGReg` | ✓ | ✗ | Detached | 67.6% | 31.3 ± 5.1 | 25.0 | 0.0 |
| `EMA + SIGReg` | ✓ | ✗ | Task-Grounded | **72.5%** | 40.6 ± 2.6 | 25.0 | **33.3** |
| `EMA + SIGReg + HA-CALI` | ✓ | ✓ | Detached | 70.3% | 34.4 ± 9.2 | 24.0 | 4.2 |
| **`EMA + SIGReg + HA-CALI`** | ✓ | ✓ | **Task-Grounded** | 66.0% | **44.8 ± 7.8** | 27.1 | 29.2 |

> Attribution takeaway (per Issue #1): `EMA` (`+10.5 pts` Clean, `+39.8 pts` Ctrl-Var), non-detached `Task-Grounded` readout gradients (`+9.3 to +10.4 pts` Clean, unlocking `3D Grasp`), and `HA-CALI` (`+3.1 to +4.2 pts` Clean under matched readout mode) are each cleanly additive.

</details>

---

## Scaling Blueprints &amp; Experimental Infra (Community Open)

> **Scope &amp; Maturity Boundary (`Verified` vs. `Blueprint`):** All leaderboards above (`LatentBench-Robo`, 13-model cross-paradigm suite, 16-method Anti-Collapse Zoo) are **3-seed closed-loop verified** with archived JSON logs under [`benchmarks/`](benchmarks/). By contrast, the [`latentlab/infra/`](latentlab/infra/) modules below (paired with [`examples/05_scale_1b_jepa_3stage_todo.py`](examples/05_scale_1b_jepa_3stage_todo.py) and [`examples/07_jepa_pretrain_rl_moe_infra_todo.py`](examples/07_jepa_pretrain_rl_moe_infra_todo.py)) are **unit-tested reference blueprints &amp; single-node mechanism probes** — multi-node `1.1B–3.8B` convergence remains open for community co-exploration ([`docs/ROADMAP.md`](docs/ROADMAP.md)).

| Track | Module | Maturity | Verified Micro-Probe &amp; Open Multi-Node TODO |
| :--- | :--- | :---: | :--- |
| **Pretrain Infra** | [`pretrain_infra.py`](latentlab/infra/pretrain_infra.py) | `Micro-Probe + Dry-Run` | Context-only block masking (`3.39×` ViT speedup), async EMA stream, cross-rank isotropy, and `FSQ` unlabeled-video bridge. **`TODO-PRE-1..2`**: `FlexAttention` packing &amp; web-video streaming. |
| **Latent RL Infra** | [`rl_infra.py`](latentlab/infra/rl_infra.py) | `3-Seed Probe (v17b)` | `429.2k` imagined steps/s (`2,048` GPU worlds, `tanh`-squashed Normal + exact diagonal Gaussian KL): `KL-only` still hacks traps (`99.9%`), `Pessimism-only` cuts traps to `0.5%` (`KL=69.3`), and **`KL + Pessimism`** hits **`0.0%` traps** (`KL=6.2`, `+29.3%` true return over SFT, [`v17b`](benchmarks/v17b_rl_infra_fixed_kl_and_ablation.json)). **`TODO-RL-1..2`**: async Dyna calibration loop. |
| **Sparse MoE-JEPA** | [`moe_jepa.py`](latentlab/infra/moe_jepa.py) | `Micro-Probe + Dry-Run` | Shared inertial expert + aux-loss-free Top-K routing (`AuxFreeTopKRouter`, `JS/KL=0.167` regime specialization). **`TODO-MOE-1`**: `Grouped-GEMM` &amp; `EP`. |
| **1.1B–3.8B Scale** | [`scale_todo.py`](latentlab/infra/scale_todo.py) | `Blueprint (--dry-run)` | FSDP2 / EP blueprints for `Action-JEPA-1.1B-Dense` and `MoE-Action-JEPA-3.8B-A1.1B` (zero pretrained multi-node weights claimed). **`TODO-SCALE-1`**: multi-node `Pretrain → HA-CALI LoRA → Latent-GRPO`. |

---

## Contributing &amp; Score Submission

1. **Inspect tasks &amp; plug in a solver**: `latentbench --tiers` · [`examples/04_latentbench_leaderboard.py`](examples/04_latentbench_leaderboard.py) (`register_domain_solver` / `register_benchmark_task` in ~10 LOC).
2. **Run 3 locked seeds (`42, 123, 2026`)**: Follow the 4-Lock protocol (Data, Seed, Provenance, `CollapseGuard`) and archive raw per-task JSON under `benchmarks/` + plain-text logs ([`docs/SUBMISSION_RULES.md`](docs/SUBMISSION_RULES.md)).
3. **Verify locally before opening a PR** ([`CONTRIBUTING.md`](CONTRIBUTING.md)):
   ```bash
   latentbench --verify-submission benchmarks/<your_run>.json
   ruff check latentlab/ latentbench/ examples/ tests/ scripts/ && pytest -v tests/
   ```

---

## Project Layout

```text
LatentLab/
├── index.html                  # Interactive research blog & 10s hero demo
├── examples/                   # 9 single-file <10s playgrounds (00..08; `latentbench --play`)
├── latentbench-robo/           # LatentBench-Robo Track 2 (Primary) & Track 1 (SFT) docs
├── latentlab/                  # Core JEPA models, 16-method anti-collapse zoo, envs & fused infra
├── latentbench/                # 3-tier benchmark CLI, scoreboard & 10-LOC plugin API
├── scripts/                    # Categorized benchmark runners (`repro/`) & figure renderers (`figures/`)
├── benchmarks/                 # Archived 3-seed raw JSON logs (immutable ledger)
└── docs/                       # RESULTS.md, ROADMAP.md, SUBMISSION_RULES.md & LatentLab-Infra.md
```

## License

Released under the [Apache-2.0](LICENSE) License.
