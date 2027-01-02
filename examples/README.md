# `examples/` — 9 Single-File Playgrounds & Scaling Blueprints (`<10s` Quick-Play)

CleanRL / Karpathy-style standalone scripts (~100 LOC each) so you can **play with every core idea in LatentLab in seconds** — or launch any of them via `latentbench --play [0..8]`.

> **Environment Check:** Run `latentbench --doctor` first to see which optional accelerators/simulators (`CUDA`, `Triton`, `MuJoCo`, `Playwright`) are active on your machine.

## Part A · Verified Playgrounds (Backed by 3-Seed `benchmarks/*.json`)

| # | Script | Status | Hardware / Time | What You Can Play With | Quick Run |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **`00`** | [`00_fleet512_parallel_anchor.py`](00_fleet512_parallel_anchor.py) | `Verified` | `CPU / CUDA (~5s)` | **512-World Parallel JEPA + Latent RL** (`--quick` mode) | `python examples/00_fleet512_parallel_anchor.py --quick` |
| **`01`** | [`01_compare_when_to_use_jepa.py`](01_compare_when_to_use_jepa.py) | `Verified` | `CPU / CUDA (~5s)` | **Why JEPA?** Classical `<4ms` CV/PD vs action-grounded JEPA under distractors | `python examples/01_compare_when_to_use_jepa.py --quick` |
| **`02`** | [`02_train_dual_stream_jepa.py`](02_train_dual_stream_jepa.py) | `Verified` | `CPU / CUDA (~5s)` | **Dual-Stream Spatial Keypoint JEPA** + `CollapseGuard` anti-Fake-eRank check | `python examples/02_train_dual_stream_jepa.py --quick` |
| **`03`** | [`03_sub3ms_cudagraph_planner.py`](03_sub3ms_cudagraph_planner.py) | `Verified` | `CUDA best / CPU (~5s)` | **Sub-3ms Compiled Planner** (Triton + BF16 `CUDAGraph`, `2.90 ms / 345 Hz`) | `python examples/03_sub3ms_cudagraph_planner.py --quick` |
| **`04`** | [`04_latentbench_leaderboard.py`](04_latentbench_leaderboard.py) | `Verified` | `CPU (~2s)` | **3-Tier Leaderboard & 10-LOC Plugin API** (`register_domain_solver` / `register_benchmark_task`) | `python examples/04_latentbench_leaderboard.py` |
| **`06`** | [`06_anti_collapse_zoo_playground.py`](06_anti_collapse_zoo_playground.py) | `Verified` | `CPU (~5s)` | **16-Method Anti-Collapse Zoo Sandbox** (`SIGReg`, `GramReg`, `VICReg`, `HA-CALI`, etc.) | `python examples/06_anti_collapse_zoo_playground.py` |
| **`08`** | [`08_robo_track2_playground.py`](08_robo_track2_playground.py) | `Verified` | `CPU (~2s)` | **`LatentBench-Robo` Track 2 Playground** (`P1–P6` specs, live Platonic metrics & Top-10) | `python examples/08_robo_track2_playground.py` |

## Part B · Scaling Blueprints & Infra (`--dry-run` Verified · Community Open)

> These two scripts provide **unit-tested architecture & systems blueprints** (and single-node mechanism probes in `v17`/`v17b`). Multi-node `1.1B–3.8B` full training is open for community collaboration ([`docs/ROADMAP.md`](../docs/ROADMAP.md)).

| # | Script | Status | Hardware / Time | Blueprint Focus | Quick Dry-Run |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **`05`** | [`05_scale_1b_jepa_3stage_todo.py`](05_scale_1b_jepa_3stage_todo.py) | `Blueprint (Dry-Run)` | `CPU / CUDA (~3s)` | **1.08B Action-JEPA 3-Stage Blueprint** (`Pretrain → HA-CALI LoRA → Latent-GRPO`) | `python examples/05_scale_1b_jepa_3stage_todo.py --dry-run` |
| **`07`** | [`07_jepa_pretrain_rl_moe_infra_todo.py`](07_jepa_pretrain_rl_moe_infra_todo.py) | `Blueprint (Dry-Run)` | `CPU / CUDA (~3s)` | **Pretrain / Latent-GRPO / Sparse MoE-JEPA Infra** (`1.1B Dense → 3.8B-A1.1B MoE`) | `python examples/07_jepa_pretrain_rl_moe_infra_todo.py --dry-run` |

> **CLI Shortcut:** Run `latentbench --play` to see this menu from anywhere, or `latentbench --play 8` to run Example `08` directly.
