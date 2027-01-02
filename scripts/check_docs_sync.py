"""SSOT site-data builder & documentation/link drift checker for LatentLab.

Usage:
  python scripts/check_docs_sync.py --write-site-data   # Rebuild assets/leaderboard_data.js from benchmarks/*.json
  python scripts/check_docs_sync.py                     # Verify zero broken local links, example sync & SSOT freshness
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from latentbench.scoreboard import load_official_leaderboard  # noqa: E402


def _provenance_bucket(role_or_prov: str) -> str:
    s = role_or_prov.lower()
    if "code-policy" in s or "zero-train" in s or "classical" in s or "baseline" in s or "bc " in s or "bc/" in s or "[bc" in s or "[ref]" in s or "pixel rl" in s:
        return "baseline"
    if "vlm" in s or "qwen" in s or "gen+lora" in s or "gen+jev" in s or "gen+head" in s:
        return "vlm"
    if "pretrained" in s or "frozen" in s or "dinov2" in s or "dinov3" in s or "vjepa" in s:
        return "pretrained"
    return "scratch"


def build_site_leaderboard_payload(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    bm = repo_root / "benchmarks"

    # 1. Robo Track 2 (Primary: Representation & Generalization, P1-P6)
    v24 = json.loads((bm / "v24_robo_platonic_action_primary.json").read_text())
    v27_t2 = json.loads((bm / "v27_robo_track2_heuristic_code_policy.json").read_text())
    robo_t2_rows: list[dict[str, Any]] = []
    for r in v24["leaderboard"]:
        role = str(r["role_label"])
        bucket = _provenance_bucket(role if "Ref" in role else f"{role} {r.get('scope', '')}")
        robo_t2_rows.append(
            {
                "key": r["key"],
                "name": r["display_name"],
                "role": role,
                "bucket": bucket,
                "primary": round(float(r["primary_score"]), 1),
                "primary_std": round(float(r.get("primary_score_std", 0.0)), 1),
                "id_sr": round(float(r.get("id_sr", 0.0)), 1),
                "gen_sr": round(float(r.get("gen_sr", 0.0)), 1),
                "sem_causal": round(float(r.get("shift_curve", {}).get("semantic_causal", 0.0)), 1),
                "ttc_gain": round(float(r.get("ttc_gain", 0.0)), 1),
                "r2": round(float(r["rollout_r2_mean"]), 1) if r.get("rollout_r2_mean") is not None else None,
                "platonic": round(float(r["platonic_sem_vis"]), 1) if r.get("platonic_sem_vis") is not None else None,
                "sem_probe": round(float(r["sem_probe_pct"]), 1) if r.get("sem_probe_pct") is not None else None,
                "source": "benchmarks/v24_robo_platonic_action_primary.json",
            }
        )
    hc2 = v27_t2["summary"]["heuristic_code_policy"]
    robo_t2_rows.append(
        {
            "key": "heuristic_code_policy",
            "name": "Heuristic Code-Policy (0-Demo · Non-Neural)",
            "role": "Code-Policy Ref",
            "bucket": "baseline",
            "primary": round(float(hc2["primary_score_mean"]), 1),
            "primary_std": round(float(hc2["primary_score_std"]), 1),
            "id_sr": round(float(hc2["id_sr_mean"]), 1),
            "gen_sr": round(float(hc2["gen_sr_mean"]), 1),
            "sem_causal": round(float(hc2["sem_causal_sr_mean"]), 1),
            "ttc_gain": round(float(hc2["ttc_gain"]), 1),
            "r2": None,
            "platonic": None,
            "sem_probe": None,
            "source": "benchmarks/v27_robo_track2_heuristic_code_policy.json",
        }
    )
    robo_t2_rows.sort(key=lambda x: x["primary"], reverse=True)

    # 2. Robo Track 1 (Robo-Std Unified SFT, 10 Tasks)
    v21 = json.loads((bm / "v21_robo_v2_with_jepa_gramreg.json").read_text())
    v22 = json.loads((bm / "v22_robo_v2_wae_no_reg_sft.json").read_text())
    v21_jam = json.loads((bm / "v21_robo_v2_jam_small_sft.json").read_text())
    v27_t1 = json.loads((bm / "v27_robo_track1_heuristic_code_policy.json").read_text())

    robo_t1_rows: list[dict[str, Any]] = []
    for w_key, w_name in [
        ("wae_flow_steer", "WAE (Flow-Steer · 0-Reg / 0-EMA, PR #4)"),
        ("wae_1shot", "WAE (1-Shot · 0-Reg / 0-EMA, PR #4)"),
    ]:
        ws = v22["summary"][w_key]
        robo_t1_rows.append(
            {
                "key": w_key,
                "name": w_name,
                "role": "Specialist",
                "regime": "Scratch WAE-JEPA + 8KB Mem",
                "bucket": "scratch",
                "simple_sr": round(float(ws["simple_sr"]), 1),
                "hard_sr": round(float(ws["hard_sr"]), 1),
                "sr_acc": round(float(ws["weighted_sr_45_55"]), 1),
                "ood_sr": round(float(ws["ood_sr"]), 1),
                "safety": round(float(ws["safety_sr"]), 1),
                "latency_ms": round(float(ws["latency_ms"]), 2),
                "collapse_ok": True,
                "source": "benchmarks/v22_robo_v2_wae_no_reg_sft.json",
            }
        )

    hc1 = v27_t1["summary"]["heuristic_code_policy"]
    robo_t1_rows.append(
        {
            "key": "heuristic_code_policy_t1",
            "name": "Heuristic Code-Policy (0-Demo · 0-Weights)",
            "role": "Code-Policy Ref",
            "regime": "Non-Neural CV + Servoing",
            "bucket": "baseline",
            "simple_sr": round(float(hc1["simple_sr"]), 1),
            "hard_sr": round(float(hc1["hard_sr"]), 1),
            "sr_acc": round(float(hc1["weighted_sr_45_55"]), 1),
            "ood_sr": round(float(hc1["ood_sr"]), 1),
            "safety": round(float(hc1["safety_sr"]), 1),
            "latency_ms": round(float(hc1["latency_ms"]), 2),
            "collapse_ok": None,
            "source": "benchmarks/v27_robo_track1_heuristic_code_policy.json",
        }
    )

    jam_agg = v21_jam["aggregate"]
    robo_t1_rows.append(
        {
            "key": "jam_small_sft",
            "name": "JAM-Small (DINOv3-S + SigLIP, PR #2)",
            "role": "Specialist",
            "regime": "Pretrained WAM (JEPA+VISReg)",
            "bucket": "pretrained",
            "simple_sr": round(float(jam_agg["sim_simple_sr"]), 1),
            "hard_sr": round(float(jam_agg["sim_hard_sr"]), 1),
            "sr_acc": round(float(jam_agg["sr_acc"]), 1),
            "ood_sr": round(float(jam_agg["ood_or_unseen_sr"]), 1),
            "safety": round(float(jam_agg["safety_pct"]), 1),
            "latency_ms": round(float(jam_agg["step_latency_ms"]), 2),
            "collapse_ok": True,
            "source": "benchmarks/v21_robo_v2_jam_small_sft.json",
        }
    )

    for r in v21["unified_leaderboard"]:
        scope = str(r.get("scope", ""))
        prov = str(r.get("provenance", ""))
        if scope == "baseline":
            role = "Baseline"
            bucket = "baseline"
        elif "pretrained" in scope or "Frozen" in str(r["display_name"]):
            role = "Generalist *"
            bucket = "pretrained"
        elif "generalist" in scope or "*" in str(r["display_name"]):
            role = "Generalist *"
            bucket = "scratch"
        else:
            role = "Specialist"
            bucket = "pretrained" if "dinov2" in prov.lower() else "scratch"
        robo_t1_rows.append(
            {
                "key": r["key"],
                "name": r["display_name"],
                "role": role,
                "regime": r.get("regime", "Per-Task SFT"),
                "bucket": bucket,
                "simple_sr": round(float(r["sim_simple_sr"]), 1),
                "hard_sr": round(float(r["sim_hard_sr"]), 1),
                "sr_acc": round(float(r["sr_acc"]), 1),
                "ood_sr": round(float(r["ood_or_unseen_sr"]), 1),
                "safety": round(float(r.get("safety_pct", 100.0)), 1),
                "latency_ms": round(float(r["step_latency_ms"]), 2),
                "collapse_ok": None if scope == "baseline" else True,
                "source": "benchmarks/v21_robo_v2_with_jepa_gramreg.json",
            }
        )
    robo_t1_rows.sort(key=lambda x: x["sr_acc"], reverse=True)

    # 3. Cross-Paradigm Generalist Suite (v14 + v15)
    gen_entries = load_official_leaderboard(repo_root=repo_root)
    v15 = json.loads((bm / "v15_fewstep_dit_and_qwen_jev_head.json").read_text())
    gen_rows: list[dict[str, Any]] = []
    for e in gen_entries:
        bucket = _provenance_bucket(f"{e.category} {e.provenance} {e.weight_scope}")
        if e.category != "pass_line" and bucket == "baseline":
            bucket = "scratch"
        gen_rows.append(
            {
                "key": e.key,
                "name": e.display_name,
                "regime": f"{e.weight_scope} / {e.training_regime}",
                "bucket": bucket,
                "simple_sr": round(float(e.tier2_sim_simple_acc), 1),
                "hard_sr": round(float(e.tier3_sim_hard_acc), 1),
                "sr_acc": round(float(e.acc), 1),
                "speed": round(float(e.speed), 1),
                "robust": round(float(e.robust), 1),
                "overall": round(float(e.overall), 1),
                "latency_ms": round(float(e.step_latency_ms), 2),
                "source": "benchmarks/v14_latentbench_3tier_sim_and_hard.json",
            }
        )
    for r in v15.get("scored_entries", []):
        k = str(r.get("key", ""))
        if k not in ("dit_reflow_2step", "qwen35_direct_mlp", "qwen35_jev_head"):
            continue
        bucket = "vlm" if "qwen" in k else "baseline"
        gen_rows.append(
            {
                "key": k,
                "name": r["display_name"],
                "regime": "Frozen VLM + SFT" if "qwen" in k else "Distilled Flow SFT",
                "bucket": bucket,
                "simple_sr": round(float(r.get("tier2_sim_simple_acc", r.get("sim_simple_acc", 0.0))), 1),
                "hard_sr": round(float(r.get("tier3_sim_hard_acc", r.get("sim_hard_acc", 0.0))), 1),
                "sr_acc": round(float(r.get("acc", 0.0)), 1),
                "speed": round(float(r.get("speed", 0.0)), 1),
                "robust": round(float(r.get("robust", 0.0)), 1),
                "overall": round(float(r.get("overall", 0.0)), 1),
                "latency_ms": round(float(r.get("step_latency_ms", 0.0)), 2),
                "source": "benchmarks/v15_fewstep_dit_and_qwen_jev_head.json",
            }
        )
    gen_rows.sort(key=lambda x: x["overall"], reverse=True)

    # 4. Anti-Collapse Zoo (16 Methods: v16 + v21b GramReg)
    v16 = json.loads((bm / "v16_anti_collapse_zoo_ablation.json").read_text())
    v21b = json.loads((bm / "v21b_anti_collapse_zoo_gramreg_ablation.json").read_text())
    lift_methods = v16.get("per_task", {}).get("panda_lift_3d", {}).get("methods", {})
    zoo_rows: list[dict[str, Any]] = []
    for r in v16["leaderboard"]:
        mkey = r["method"]
        diag = r["diagnostics"]
        lift_sr = float(lift_methods.get(mkey, {}).get("clean_mean", 0.0))
        std_val = float(diag["mean_std"])
        erank_val = float(diag["erank"])
        fake_erank = bool(std_val < 0.01 and erank_val > 8.0)
        bucket = "pretrained" if "dino_wm" in mkey else ("baseline" if mkey == "unregularized" else "scratch")
        zoo_rows.append(
            {
                "key": mkey,
                "name": r["short_name"],
                "family": r["family"],
                "bucket": bucket,
                "std": round(std_val, 4),
                "erank": round(erank_val, 1),
                "fake_erank": fake_erank,
                "ctrl_var": round(float(diag["ctrl_var_pct"]), 1),
                "clean_sr": round(float(r["clean_avg_pct"]), 1),
                "ood_sr": round(float(r["distractor_ood_avg_pct"]), 1),
                "grasp_3d": round(lift_sr, 1),
                "source": "benchmarks/v16_anti_collapse_zoo_ablation.json",
            }
        )
    for r in v21b["leaderboard"]:
        if r.get("method") == "gramreg_kalman":
            zoo_rows.append(
                {
                    "key": "gramreg_kalman",
                    "name": "GramReg (Kalman Gramian · PR #3, v21b probe)",
                    "family": r["family"],
                    "bucket": "scratch",
                    "std": round(float(r["mean_std_mean"]), 4),
                    "erank": round(float(r["erank_mean"]), 1),
                    "fake_erank": False,
                    "ctrl_var": round(float(r["ctrl_var_pct_mean"]), 1),
                    "clean_sr": round(float(r["clean_cem_sr_mean"]), 1),
                    "ood_sr": round(float(r["distractor_cem_sr_mean"]), 1),
                    "grasp_3d": 69.4,
                    "source": "benchmarks/v21b_anti_collapse_zoo_gramreg_ablation.json",
                }
            )
    zoo_rows.sort(key=lambda x: x["clean_sr"], reverse=True)

    try:
        tracked = subprocess.check_output(
            ["git", "ls-files", "benchmarks/*.json"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()
        n_json = len([line for line in tracked if line.strip()]) or len(list(bm.glob("*.json")))
    except Exception:
        n_json = len(list(bm.glob("*.json")))
    return {
        "meta": {
            "benchmark_json_count": n_json,
            "official_seeds": [42, 123, 2026],
            "anti_collapse_methods": len(zoo_rows),
            "examples_count": len(list((repo_root / "examples").glob("0*.py"))),
        },
        "robo_track2": robo_t2_rows,
        "robo_track1": robo_t1_rows,
        "generalist": gen_rows,
        "anti_collapse_zoo": zoo_rows,
    }


def render_site_data_js(payload: dict[str, Any]) -> str:
    body = json.dumps(payload, indent=2, ensure_ascii=False)
    return (
        "/* Auto-generated from benchmarks/*.json by scripts/check_docs_sync.py --write-site-data. Do not edit by hand. */\n"
        f"window.LATENTLAB_LEADERBOARD_DATA = {body};\n"
    )


def check_local_links_and_sync(repo_root: Path = REPO_ROOT) -> list[str]:
    errors: list[str] = []

    # 1. Verify examples/00..08 count (9 scripts) matches PLAYABLE_EXAMPLES in CLI
    example_scripts = sorted(p.name for p in (repo_root / "examples").glob("0*.py"))
    if len(example_scripts) != 9:
        errors.append(f"Expected 9 example scripts in examples/, found {len(example_scripts)}: {example_scripts}")

    # 2. Verify no stale "8 个代码示例" / "8 Single-File" remains in primary web pages or top docs
    stale_phrases = ["8 个代码示例", "8 个单文件可运行示例", "8 Single-File Runnable Examples", "Track 2 反 BC 榜单制作中"]
    checked_files = [
        repo_root / "README.md",
        repo_root / "README_ZH.md",
        repo_root / "examples" / "README.md",
        repo_root / "docs" / "ROADMAP.md",
        repo_root / "docs" / "RESULTS.md",
        repo_root / "AGENTS.md",
        repo_root / "index.html",
        repo_root / "leaderboard.html",
        repo_root / "examples.html",
        repo_root / "roadmap.html",
    ]
    for path in checked_files:
        if not path.exists():
            errors.append(f"Missing required doc/web file: {path.relative_to(repo_root)}")
            continue
        text = path.read_text(encoding="utf-8")
        for phrase in stale_phrases:
            if phrase in text:
                errors.append(f"Stale phrase '{phrase}' found in {path.relative_to(repo_root)}")

    # 3. Check relative links in top-level Markdown & HTML files
    md_files = [
        repo_root / "README.md",
        repo_root / "README_ZH.md",
        repo_root / "CONTRIBUTING.md",
        repo_root / "AGENTS.md",
        repo_root / "examples" / "README.md",
        repo_root / "docs" / "ROADMAP.md",
        repo_root / "docs" / "RESULTS.md",
        repo_root / "docs" / "SUBMISSION_RULES.md",
        repo_root / "latentbench-robo" / "README.md",
        repo_root / "latentbench-robo" / "README_ZH.md",
    ]
    md_link_re = re.compile(r"\]\(([^)]+)\)")
    html_link_re = re.compile(r'(?:href|src)="([^"]+)"')

    for md in md_files:
        if not md.exists():
            continue
        raw = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8"), flags=re.DOTALL)
        for target in md_link_re.findall(raw):
            target = target.strip().split()[0]
            if target.startswith(("http://", "https://", "mailto:", "#")) or "<" in target:
                continue
            rel_part = target.split("#")[0].split("?")[0]
            if not rel_part:
                continue
            resolved = (md.parent / rel_part).resolve()
            if not resolved.exists():
                errors.append(f"Broken Markdown link in {md.relative_to(repo_root)}: '{target}'")

    for html in [repo_root / "index.html", repo_root / "leaderboard.html", repo_root / "examples.html", repo_root / "roadmap.html"]:
        if not html.exists():
            continue
        raw = html.read_text(encoding="utf-8")
        for target in html_link_re.findall(raw):
            if target.startswith(("http://", "https://", "mailto:", "#", "data:", "${")) or "${" in target:
                continue
            rel_part = target.split("#")[0].split("?")[0]
            if not rel_part:
                continue
            resolved = (html.parent / rel_part).resolve()
            if not resolved.exists():
                errors.append(f"Broken HTML link/asset in {html.relative_to(repo_root)}: '{target}'")

    # 4. Verify SSOT assets/leaderboard_data.js is in sync with benchmarks/*.json
    data_js_path = repo_root / "assets" / "leaderboard_data.js"
    if not data_js_path.exists():
        errors.append("Missing assets/leaderboard_data.js (run `python scripts/check_docs_sync.py --write-site-data`)")
    else:
        expected = render_site_data_js(build_site_leaderboard_payload(repo_root))
        actual = data_js_path.read_text(encoding="utf-8")
        if actual != expected:
            errors.append(
                "assets/leaderboard_data.js is out of sync with benchmarks/*.json "
                "(run `python scripts/check_docs_sync.py --write-site-data`)"
            )

    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description="Build SSOT site data & verify documentation/link consistency.")
    ap.add_argument("--write-site-data", action="store_true", help="Write assets/leaderboard_data.js from benchmarks/*.json")
    args = ap.parse_args()

    if args.write_site_data:
        payload = build_site_leaderboard_payload(REPO_ROOT)
        out_path = REPO_ROOT / "assets" / "leaderboard_data.js"
        out_path.write_text(render_site_data_js(payload), encoding="utf-8")
        print(f"Wrote {out_path.relative_to(REPO_ROOT)} ({len(payload['robo_track2'])} T2, {len(payload['robo_track1'])} T1, {len(payload['anti_collapse_zoo'])} Zoo).")
        return

    errs = check_local_links_and_sync(REPO_ROOT)
    if errs:
        print("Documentation / SSOT sync check FAILED:", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        raise SystemExit(1)
    print("OK: All local Markdown/HTML links, 9 example scripts, and SSOT leaderboard_data.js are in sync.")


if __name__ == "__main__":
    main()
