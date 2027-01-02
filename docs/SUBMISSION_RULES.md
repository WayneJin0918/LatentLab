# LatentLab Score Submission & Verification Rules (提交分数与复核规范)

> [Main README](../README.md) · [中文首页](../README_ZH.md) · [`LatentBench-Robo`](../latentbench-robo/README.md) · [Roadmap](ROADMAP.md) · [Results](RESULTS.md) · [Experiment Ledger](deep_dives/EXPERIMENT_LEDGER.md)

> [!IMPORTANT]
> **Mandatory Verification Policy (强制复核规则):**
> When submitting or self-reporting benchmark scores (via Pull Request or Issue) for **`LatentBench-Robo`** (Track 1 / upcoming Track 2), **`LatentBench-CUA`**, **`LatentBench-Gaming`**, or the **Anti-Collapse Zoo**, contributors **MUST** include **both (1) reproducible run logs and (2) detailed per-task, per-seed raw JSON** following the schema below.
>
> **所有社区自报分数（PR 或 Issue）必须按本规范同时提交「完整运行日志 (Logs)」与「逐任务/逐随机种子细节 JSON (Detailed JSON)」，以便维护者与社区独立核验（Verify）。仅提交汇总数字而缺少日志或明细 JSON 的成绩将标注为待复核，暂不合入官方榜单。**

---

## 1. Required Submission Artifacts (4 项必备提交材料)

Every score-reporting PR must provide the following four items:

### 1.1 Full Run Logs (`logs`) — 完整运行日志
Attach the full stdout/stderr training and evaluation logs across all **3 official seeds (`42, 123, 2026`)**:
- **Where to put them:**
  - Concise plain-text logs (`≤ 1 MB`): commit under `docs/<track>/<method>/logs/` (e.g., `docs/robo/my_method/logs/run_3seed.log`), **OR**
  - Larger logs (`> 1 MB`): attach as a `.log` / `.txt` file or immutable link directly in the PR description (never commit checkpoints `.pt`/`.safetensors` or huge binaries to git).
- **What the logs must contain:**
  1. **Exact CLI command(s)** executed and the **git commit SHA** (or release version) of `LatentLab` used.
  2. **Hardware & environment metadata**: GPU model (e.g., `H200`, `RTX 6000 Ada`, `RTX 3090`), GPU count, PyTorch / CUDA / MuJoCo versions, and wall-clock runtime.
  3. **Per-task & per-seed progress**: training loss checkpoints, **`CollapseGuard` health metrics** (`mean_std`, `erank`, `dead_pct`), and final Clean / OOD closed-loop episode outcomes per seed.

### 1.2 Detailed Per-Task & Per-Seed JSON (`benchmarks/<version>_<track>_<method>.json`) — 逐任务/逐种子细节 JSON
Save raw structured results to a **new versioned JSON file** under `benchmarks/` (**never overwrite** historical `benchmarks/*.json` files).

Minimum required structure (example for `LatentBench-Robo` Track 1):

```json
{
  "benchmark": "LatentBench-Robo",
  "track": "track1_robo_sft",
  "method_family": "YourMethod",
  "provenance": "From-Scratch | Frozen Pretrained | Pretrained Fine-Tuned | VLA-JEPA",
  "backbones": {
    "vision": "DualViewResNetSpatialEncoder (scratch) | DINOv3-S/16 | ...",
    "language": "openai/clip-vit-base-patch32 (frozen) | ..."
  },
  "hardware": {
    "gpu_name": "NVIDIA H200 SXM | RTX 6000 Ada | RTX 3090",
    "num_gpus": 1,
    "elapsed_sec": 2700.0
  },
  "protocol_disclosures": {
    "dataset_seed": 42,
    "transitions_per_task": 2400,
    "train_updates": 540,
    "batch_size": 96,
    "shared_hyperparams_across_tasks": true,
    "notes": "Explicitly disclose any multi-frame context, auxiliary losses, or backbone fine-tuning."
  },
  "seeds": [42, 123, 2026],
  "summary": {
    "your_method_key": {
      "simple_sr": 0.0,
      "hard_sr": 0.0,
      "unweighted_sr": 0.0,
      "weighted_sr_45_55": 0.0,
      "ood_sr": 0.0,
      "safety_sr": 100.0,
      "latency_ms": 0.0
    }
  },
  "tasks": {
    "panda_lift_distractor": {
      "tier": "tier2_sim_simple",
      "collapse_guard": [
        {"seed": 42, "mean_std": 0.65, "erank": 12.0, "dead_pct": 0.0},
        {"seed": 123, "mean_std": 0.64, "erank": 11.8, "dead_pct": 0.0},
        {"seed": 2026, "mean_std": 0.66, "erank": 12.1, "dead_pct": 0.0}
      ],
      "methods": {
        "your_method_key": {
          "sr_per_seed": [0.0, 0.0, 0.0],
          "sr_mean": 0.0,
          "sr_std": 0.0,
          "ood_or_unseen_sr_per_seed": [0.0, 0.0, 0.0],
          "ood_or_unseen_sr_mean": 0.0,
          "progress_mean": 0.0,
          "safety_compliance_mean": 100.0,
          "step_latency_ms": 0.0
        }
      }
    }
  }
}
```

> [!TIP]
> **Cross-GPU Latency Fairness (跨卡延迟对齐建议):**
> If you benchmark on a GPU different from `NVIDIA H200 SXM` (e.g., `RTX 3090`, `RTX 4090`, `RTX 6000 Ada`), please also include a quick same-GPU interleaved latency comparison against at least one reference baseline (e.g., `Flow-Diffusion` or `LeWAM`) in your JSON (see `same_gpu_interleaved_latency_ms` in [PR #3 `v21_robo_v2_with_jepa_gramreg.json`](../benchmarks/v21_robo_v2_with_jepa_gramreg.json)).

### 1.3 Reproducible Runner & Method Card — 可复现脚本与方法说明
- **Runner script (`scripts/repro/run_<method>_<track>.py`)**: standalone, zero hardcoded machine-local paths, supporting both `--quick` (1-seed fast smoke check) and full 3-seed reproduction.
- **Method card (`docs/<track>/<method>/README.md`)**: architecture summary, 4-Lock disclosures, exact CLI reproduction commands, and honest limitations/failure modes.
- Reference examples: [`docs/robo/wae/README.md`](robo/wae/README.md) ([PR #4](https://github.com/WayneJin0918/LatentLab/pull/4)), [`docs/robo/jam/README.md`](robo/jam/README.md) ([PR #2](https://github.com/WayneJin0918/LatentLab/pull/2)), and [`scripts/repro/run_v21_jepa_gramreg_addon.py`](../scripts/repro/run_v21_jepa_gramreg_addon.py) ([PR #3](https://github.com/WayneJin0918/LatentLab/pull/3)).

### 1.4 Clean CI & Maintainer Leaderboard Updates — 本地自检与榜单合入流程
- Pass automated submission verification and local checks before opening the PR:
  ```bash
  latentbench --verify-submission benchmarks/<version>_<track>_<method>.json
  ruff check latentlab/ latentbench/ examples/ tests/ scripts/
  pytest -v tests/
  ```
- **Do not** manually edit `README.md`, `README_ZH.md`, or overwrite `assets/fig_*.png` in your PR; maintainers will verify your logs + JSON and update the unified leaderboards and figures cleanly upon merge.

---

## 2. The 4-Lock Fairness Rules (四项公平锁定原则)

1. **Data Lock (数据锁定):** Use the exact locked dataset budget and `seed=42` data collection (e.g., `2,400` transitions/task for `LatentBench-Robo` Track 1) reused across all 3 training seeds.
2. **Seed Lock (种子锁定):** Report all **3 official seeds (`42, 123, 2026`)** with mean, std, and per-seed lists — never cherry-pick the best seed.
3. **Provenance Lock (来源透明):** Explicitly declare whether the vision/language/action backbones are `From-Scratch`, `Frozen Pretrained`, `Pretrained Fine-Tuned`, or `VLA-JEPA`, along with any extra batch context, auxiliary losses, or per-task tuning.
4. **Collapse & Safety Lock (健康与安全监控):** Report `CollapseGuard` (`mean_std`, `erank`, `dead_pct`) and safety compliance alongside closed-loop SR — never evaluate JEPA health by `eRank` or 1-step `L1` alone.

---

## 3. Copy-Paste PR Verification Checklist (PR 描述自检清单)

Copy this checklist into your PR description when reporting scores:

```markdown
### Score Verification Checklist
- [ ] **Run Logs Attached:** Full 3-seed (`42, 123, 2026`) training + evaluation logs included/linked, with exact CLI commands, git SHA, GPU model, and wall-clock time.
- [ ] **Detailed JSON Committed:** New immutable file added under `benchmarks/` with per-task & per-seed `sr_per_seed`, `ood_or_unseen_sr`, `safety_compliance`, `step_latency_ms`, and `collapse_guard` (`mean_std`, `erank`, `dead_pct`).
- [ ] **4-Lock Disclosures Complete:** Provenance (`From-Scratch` / `Pretrained`), locked dataset & update budget, batch context, and shared-hyperparameter status clearly documented.
- [ ] **Reproducible Code & Docs:** Standalone runner (`--quick` + full 3-seed) and `docs/<track>/<method>/README.md` added; zero hardcoded paths or checkpoints.
- [ ] **Local Checks Passed:** `ruff check` and `pytest -v tests/` pass cleanly; existing `benchmarks/*.json` untouched.
```
