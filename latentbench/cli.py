"""Unified CLI for `latentbench` v1.4: 3-Tier (Toy / Sim-Simple / Sim-Hard) x 4-Pillar x 5-Metric Leaderboard."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from latentlab.cli import print_catalog, print_summary, run_smoke_probe
from latentbench.doctor import print_environment_doctor, print_submission_verification
from latentbench.scoreboard import (
    COMMUNITY_HARD_CALL_TASKS,
    COMMUNITY_SOLVER_TODO_CALLS,
    LEADERBOARD_TRACK_SPECS,
    SUBBENCHMARK_NAMES,
    SUBBENCHMARK_SPECS,
    TIER_ROLES,
    TIER_TASK_CATALOG,
    group_subbenchmark_by_track,
    load_official_leaderboard,
    load_robo_platonic_primary_leaderboard,
    load_subbenchmark_leaderboard,
)
from latentlab.models.unified_baselines import PROBE_REGISTRY


def print_tiers_and_hard_calls() -> None:
    print("\n================ LATENTBENCH THREE-TIER FUNCTIONAL ROLES ================")
    tier_titles = {
        "tier1_toy": "TIER 1 · TOY -> TRAINING PROBE (Online <5s Training Health & Anti-Collapse Monitor)",
        "tier2_sim_simple": "TIER 2 · SIMPLE -> STANDARD TEST SUITE (Closed-Loop Benchmark Evaluation vs Pass Lines)",
        "tier3_sim_hard": "TIER 3 · HARD -> COMMUNITY FRONTIER (Unsaturated Open Frontier Co-Explored with Community)",
    }
    for t_key, title in tier_titles.items():
        role_meta = TIER_ROLES[t_key]
        print(f"\n[{title}]")
        print(f"  Role: {role_meta['short_zh']} ({role_meta['short_en']}) — {role_meta['summary_en']}")
        for pillar, tasks in TIER_TASK_CATALOG[t_key].items():
            print(f"  - {pillar.upper():9s}: " + "  |  ".join(tasks))

    print("\n================ 3 VERTICAL SUB-BENCHMARKS (ROBO / CUA / GAMING) ================")
    for d_key in SUBBENCHMARK_NAMES:
        sp = SUBBENCHMARK_SPECS[d_key]
        print(f"  * {sp['title']} ({sp['status']}): Simple={sp['simple_tasks']} | Hard={sp['hard_tasks']}")
        print(f"      Absorbed Grounding/Safety: {sp['absorbed_grounding']}")

    print("\n================ OPEN COMMUNITY SOLVER TODOS (ROBO P1 / CUA P0-P1 / GAMING P0-P1) ================")
    for item in COMMUNITY_SOLVER_TODO_CALLS:
        print(
            f"  [{item['id']:16s}] ({item['domain'].upper():6s} · {item['priority']}) -> "
            f"{item['name']} ({item['repo']}): {item['focus']}"
        )

    print("\n================ 12 OPEN COMMUNITY HARD-FRONTIER EXPANSION CALLS ================")
    for item in COMMUNITY_HARD_CALL_TASKS:
        print(f"  [{item['id']:11s}] ({item['pillar'].upper():9s} · {item['engine']:24s}) -> {item['name']}: {item['challenge']}")


def print_subbenchmark_leaderboard(domain: str, as_json: bool = False) -> None:
    entries = load_subbenchmark_leaderboard(domain)
    grouped = group_subbenchmark_by_track(entries)
    robo_primary = load_robo_platonic_primary_leaderboard() if domain == "robo" else None
    if as_json:
        payload: dict[str, object] = {
            "domain": domain,
            "tracks": {
                tid: {
                    "meta": LEADERBOARD_TRACK_SPECS[tid],
                    "entries": [e.to_summary_dict() for e in rows],
                }
                for tid, rows in grouped.items()
            },
        }
        if robo_primary is not None:
            payload["primary_representation_generalization"] = robo_primary
        print(json.dumps(payload, indent=2))
        return

    if robo_primary is not None:
        print("\n================ LATENTBENCH-ROBO PRIMARY: ACTION-FIRST REPRESENTATION & GENERALIZATION (P1-P6 · 3 SEEDS) ================")
        print("70% Embodied Action Control & Rollout Dynamics + 30% Platonic Geometry (arXiv:2405.07987) · 20 Models")
        phdr = (
            f"{'Method / Architecture':36s} | {'Role':19s} | {'Score':>5s} | {'ID%':>5s} {'Gen%':>5s} {'TTC':>6s} | "
            f"{'R2%':>5s} {'Surp%':>5s} | {'Plat%':>5s} {'Sem%':>5s}"
        )
        print(phdr)
        print("-" * len(phdr))
        for m in robo_primary.get("leaderboard", []):
            r2_s = f"{m['rollout_r2_mean']:5.1f}" if m.get("rollout_r2_mean") is not None else "  N/A"
            surp = f"{m['surprise_auroc_pct']:5.1f}" if m.get("surprise_auroc_pct") is not None else "  N/A"
            id_v = float(m.get("id_sr", 0.0))
            plat_v = float(m.get("platonic_sem_vis", m.get("platonic_mknn", 0.0)))
            print(
                f"{str(m['display_name'])[:36]:36s} | {str(m['role_label'])[:19]:19s} | "
                f"{m['primary_score']:5.1f} | {id_v:5.1f} {m['gen_sr']:5.1f} {m['ttc_gain']:+5.1f}% | "
                f"{r2_s} {surp} | {plat_v:5.1f} {m['sem_probe_pct']:5.1f}"
            )
        print("-" * len(phdr))

    sp = SUBBENCHMARK_SPECS[domain]
    print(f"\n================ {str(sp['title']).upper()} TRACK-SEPARATED LEADERBOARD ({sp['status']}) ================")
    print("Primary Metric: Closed-Loop Success Rate (SR Acc % = 0.45*Simple + 0.55*Hard) | Secondary: Latency / Rob / OOD R2 / Comp.Overall")
    hdr = (
        f"{'Method / Community Solver':40s} | {'SimS%':>5s} {'SimH%':>5s} {'SR%':>5s} | "
        f"{'ms':>6s} {'Spd':>5s} | {'Rob':>5s} {'R2':>5s} | {'Comp':>5s} (±SD)"
    )
    for tid, meta in LEADERBOARD_TRACK_SPECS.items():
        rows = grouped[tid]
        print(f"\n[{meta['short']}]  Scope={meta['scope']} | Regime={meta['regime']}")
        if not rows:
            print("  (Open Community Track — no submissions yet; see P1 TODOs below)")
            continue
        print(hdr)
        print("-" * len(hdr))
        for e in rows:
            print(
                f"{e.display_name[:40]:40s} | {e.sim_simple_acc:5.1f} {e.sim_hard_acc:5.1f} {e.acc:5.1f} | "
                f"{e.step_latency_ms:6.1f} {e.speed:5.1f} | {e.robust:5.1f} {e.grounding_score:5.1f} | "
                f"{e.overall:5.1f} (±{e.seed_std:.1f})"
            )
    print("-" * len(hdr))
    todos = [x for x in COMMUNITY_SOLVER_TODO_CALLS if x["domain"] == domain]
    if todos:
        print(f"Open Community TODOs for {sp['title']}: " + ", ".join(f"{t['name']} [{t['priority']}]" for t in todos))


def print_leaderboard(as_json: bool = False) -> None:
    entries = load_official_leaderboard()
    if as_json:
        print(json.dumps([e.to_summary_dict() for e in entries], indent=2))
        return

    print("\n================ LATENTBENCH v1.4 OFFICIAL 3-TIER x 4-PILLAR x 5-METRIC LEADERBOARD ================")
    hdr = (
        f"{'Entry / Baseline':40s} | {'Scope/Regime':18s} | {'Toy':>5s} {'SimS':>5s} {'SimH':>5s} | "
        f"{'CUA':>5s} {'Robo':>5s} {'Game':>5s} {'Grnd':>5s} | "
        f"{'SR%':>5s} {'Spd':>5s} {'Eff':>5s} {'Rob':>5s} | {'OVERALL':>7s} (±SD)"
    )
    print(hdr)
    print("-" * len(hdr))
    scope_short = {
        "zero_shot_rule": "ZeroTrain",
        "pretrained_generalist_plus_lora": "Gen+LoRA",
        "per_task_specialist": "Spec",
        "multitask_generalist": "Gen",
    }
    regime_short = {
        "zero_shot": "ZeroShot",
        "zero_shot_and_lora_sft": "ZS/SFT",
        "unsupervised_pretrain_no_sft": "NoSFT",
        "unsupervised_no_sft": "NoSFT",
        "scratch_sft": "SFT",
        "scratch_rl": "RL",
        "scratch_sft_plus_rl": "SFT+RL",
    }
    for e in entries:
        tag = f"{scope_short.get(e.weight_scope, 'Spec')}/{regime_short.get(e.training_regime, 'SFT')}"
        print(
            f"{e.display_name[:40]:40s} | {tag:18s} | {e.tier1_toy_acc:5.1f} {e.tier2_sim_simple_acc:5.1f} {e.tier3_sim_hard_acc:5.1f} | "
            f"{e.cua_acc:5.1f} {e.robo_acc:5.1f} {e.gaming_acc:5.1f} {e.grounding_acc:5.1f} | "
            f"{e.acc:5.1f} {e.speed:5.1f} {e.efficiency:5.1f} {e.robust:5.1f} | {e.overall:7.1f} (±{e.seed_std:.1f})"
        )
    print("-" * len(hdr))


PLAYABLE_EXAMPLES: list[tuple[str, str, str, list[str]]] = [
    ("0", "00_fleet512_parallel_anchor.py", "512-World Parallel JEPA + Latent RL (~5s)", ["--quick"]),
    ("1", "01_compare_when_to_use_jepa.py", "Why JEPA? Classical CV/PD vs JEPA under distractors (~5s)", ["--quick"]),
    ("2", "02_train_dual_stream_jepa.py", "Dual-Stream Spatial Keypoint JEPA + CollapseGuard (~5s)", ["--quick"]),
    ("3", "03_sub3ms_cudagraph_planner.py", "Sub-3ms Compiled CUDA-Graph CEM Planner (~5s)", ["--quick"]),
    ("4", "04_latentbench_leaderboard.py", "3-Tier Leaderboard & 10-LOC Plugin API (~2s CPU)", []),
    ("5", "05_scale_1b_jepa_3stage_todo.py", "1.08B Action-JEPA 3-Stage Blueprint (~3s CPU)", ["--dry-run"]),
    ("6", "06_anti_collapse_zoo_playground.py", "16-Method Anti-Collapse Zoo Sandbox (~5s CPU)", []),
    ("7", "07_jepa_pretrain_rl_moe_infra_todo.py", "Pretrain / Latent-GRPO / Sparse MoE Infra (~3s CPU)", ["--dry-run"]),
    ("8", "08_robo_track2_playground.py", "LatentBench-Robo Track 2 (P1-P6 + Platonic Metrics, ~2s CPU)", []),
]


def handle_play(selection: str) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    examples_dir = repo_root / "examples"
    norm = selection.strip().lstrip("0") or "0" if selection != "menu" else "menu"
    if norm == "menu":
        print("\n================ LATENTLAB QUICK-PLAY SANDBOX (examples/00..08) ================")
        for idx, fname, desc, extra in PLAYABLE_EXAMPLES:
            cmd = f"python examples/{fname}" + (f" {' '.join(extra)}" if extra else "")
            print(f"  [{idx}] {desc}")
            print(f"      $ {cmd}")
        print("\nRun any playground directly via: `latentbench --play <0..8>` (e.g. `latentbench --play 8`)")
        return

    match = next((item for item in PLAYABLE_EXAMPLES if item[0] == norm), None)
    if match is None:
        valid = ", ".join(item[0] for item in PLAYABLE_EXAMPLES)
        raise SystemExit(f"Unknown playground '{selection}'. Choose one of: {valid} (or omit value for menu).")
    _, fname, desc, extra = match
    script_path = examples_dir / fname
    if not script_path.is_file():
        raise SystemExit(
            f"Example script not found at {script_path}. Clone the repo (`git clone https://github.com/WayneJin0918/LatentLab.git`) to run local examples."
        )
    print(f"[latentbench --play {norm}] Running {fname}: {desc}\n")
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)
    raise SystemExit(subprocess.call([sys.executable, str(script_path), *extra], env=env))


def main(argv: list[str] | None = None) -> None:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    # Support subcommand aliases `latentbench doctor` and `latentbench verify-submission <path>`
    if raw_args and raw_args[0] == "doctor":
        raw_args = ["--doctor", *raw_args[1:]]
    elif raw_args and raw_args[0] == "verify-submission":
        raw_args = ["--verify-submission", *raw_args[1:]]

    ap = argparse.ArgumentParser(description="LatentBench v1.8: 3 Sub-Benchmarks (Robo/CUA/Gaming) & Generalist JEPA Suite")
    ap.add_argument(
        "--doctor",
        action="store_true",
        help="Check Python, PyTorch, CUDA/MPS, MuJoCo, Playwright & runnable tracks/examples",
    )
    ap.add_argument(
        "--verify-submission",
        nargs="+",
        default=None,
        metavar="JSON_PATH",
        help="Verify one or more benchmark submission JSON files against 4-Lock & CollapseGuard rules",
    )
    ap.add_argument(
        "--play",
        nargs="?",
        const="menu",
        default=None,
        metavar="ID",
        help="List all 9 quick-play demos (0..8) or run one directly (e.g. `--play 8`)",
    )
    ap.add_argument("--leaderboard", action="store_true", help="Print the LatentBench leaderboard")
    ap.add_argument(
        "--track",
        type=str,
        choices=["all", "robo", "cua", "gaming"],
        default="all",
        help="Leaderboard track: generalist 'all' or vertical sub-benchmark 'robo', 'cua', 'gaming'",
    )
    ap.add_argument("--tiers", action="store_true", help="Print 3-Tier roles, 3 Sub-Benchmarks & Community TODOs")
    ap.add_argument("--json", action="store_true", help="Emit output as JSON")
    ap.add_argument("--list", action="store_true", help="List registered baselines and diagnostic probes")
    ap.add_argument("--summary", action="store_true", help="Print experimental findings summary")
    ap.add_argument("--smoke-all", action="store_true", help="Run fast CPU smoke check across diagnostic probes")
    args = ap.parse_args(raw_args)

    if args.doctor:
        raise SystemExit(print_environment_doctor(as_json=args.json))

    if args.verify_submission is not None:
        raise SystemExit(print_submission_verification(args.verify_submission, as_json=args.json))

    if args.play is not None:
        handle_play(args.play)
        return

    if args.smoke_all:
        res = [run_smoke_probe(k) for k in sorted(PROBE_REGISTRY)]
        print(json.dumps({"total_probes": len(res), "all_ok": True, "probes": res}, indent=2))
        return
    if args.tiers:
        print_tiers_and_hard_calls()
    if args.list:
        print_catalog(None)
    if args.summary:
        print_summary("all")
    if args.leaderboard or (not args.list and not args.summary and not args.tiers):
        if args.track == "all":
            print_leaderboard(as_json=args.json)
        else:
            print_subbenchmark_leaderboard(args.track, as_json=args.json)


if __name__ == "__main__":
    main()
