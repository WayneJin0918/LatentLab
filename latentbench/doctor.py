"""Environment self-check (`latentbench --doctor`) and PR score submission verifier (`latentbench --verify-submission`)."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any, Callable

OFFICIAL_SEEDS = [42, 123, 2026]
FORBIDDEN_BINARY_SUFFIXES = {".pt", ".pth", ".safetensors", ".ckpt", ".bin", ".onnx", ".h5", ".pkl"}
LOCAL_PATH_PATTERNS = [
    re.compile(r"(?<![A-Za-z0-9_])/Users/[A-Za-z0-9._-]+/"),
    re.compile(r"(?<![A-Za-z0-9_])/home/[A-Za-z0-9._-]+/"),
    re.compile(r"(?<![A-Za-z0-9_])/root/"),
    re.compile(r"(?<![A-Za-z0-9_])/pfs/"),
    re.compile(r"[A-Za-z]:\\\\Users\\\\"),
]


def _default_module_probe(mod_name: str, dist_name: str | None = None) -> tuple[bool, str | None]:
    spec = importlib.util.find_spec(mod_name)
    if spec is None:
        return False, None
    pkg = dist_name or mod_name
    try:
        return True, importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return True, "installed"


def collect_environment_report(
    module_probe: Callable[[str, str | None], tuple[bool, str | None]] | None = None,
    torch_info_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect local Python, accelerator, and optional simulation/dev packages without crashing."""
    probe = module_probe or _default_module_probe
    py_ver = platform.python_version()
    py_ok = sys.version_info >= (3, 10)

    if torch_info_override is not None:
        t_info = dict(torch_info_override)
    else:
        has_torch, torch_ver = probe("torch", "torch")
        cuda_ok = False
        cuda_name: str | None = None
        cuda_count = 0
        mps_ok = False
        if has_torch:
            try:
                import torch

                torch_ver = getattr(torch, "__version__", torch_ver)
                cuda_ok = bool(torch.cuda.is_available())
                if cuda_ok:
                    cuda_count = int(torch.cuda.device_count())
                    cuda_name = str(torch.cuda.get_device_name(0))
                mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
                mps_ok = bool(mps_backend and mps_backend.is_available())
            except Exception:
                pass
        t_info = {
            "available": has_torch,
            "version": torch_ver,
            "cuda_available": cuda_ok,
            "cuda_device_count": cuda_count,
            "cuda_device_name": cuda_name,
            "mps_available": mps_ok,
        }

    opt_specs = [
        ("triton", "triton", "CUDA-Graph / Triton <3ms planner kernels"),
        ("mujoco", "mujoco", "3D physics engine for LatentBench-Robo"),
        ("robosuite", "robosuite", "Franka Panda / UR5e manipulation suites"),
        ("playwright", "playwright", "Headless Chromium DOM for LatentBench-CUA"),
        ("transformers", "transformers", "Pretrained DINOv2 / V-JEPA 2 / Qwen3.5 backbones"),
        ("peft", "peft", "LoRA fine-tuning adapters"),
        ("ruff", "ruff", "Linting gate before PR submission"),
        ("pytest", "pytest", "Unit-test gate before PR submission"),
    ]
    packages: dict[str, dict[str, Any]] = {}
    for mod, dist, role in opt_specs:
        ok, ver = probe(mod, dist)
        packages[mod] = {"available": ok, "version": ver, "role": role}

    has_cuda = bool(t_info.get("cuda_available"))
    has_robo_sim = packages["mujoco"]["available"]
    has_cua_sim = packages["playwright"]["available"]
    has_foundation = packages["transformers"]["available"] and packages["peft"]["available"]
    has_dev = packages["ruff"]["available"] and packages["pytest"]["available"]

    ready_tracks = [
        "Leaderboards, Anti-Collapse Zoo & Tier-1 Toy Probes (CPU ready)",
        "LatentBench-Gaming (VoxelArena3D, Dungeon3D, Sokoban, ARC — ready)",
    ]
    if has_robo_sim:
        ready_tracks.append("LatentBench-Robo Track 2 (Primary P1-P6) & Track 1 (3D MuJoCo SFT — ready)")
    if has_cua_sim:
        ready_tracks.append("LatentBench-CUA (Headless Chromium DOM — ready)")

    ready_examples = [
        "04_latentbench_leaderboard.py (CPU ~2s)",
        "06_anti_collapse_zoo_playground.py (CPU ~5s)",
        "08_robo_track2_playground.py (CPU ~2s)",
        "05_scale_1b_jepa_3stage_todo.py --dry-run (Blueprint ~3s)",
        "07_jepa_pretrain_rl_moe_infra_todo.py --dry-run (Blueprint ~3s)",
    ]
    if t_info["available"]:
        accel_note = "CUDA accelerated" if has_cuda else "CPU fallback mode"
        ready_examples.extend(
            [
                f"00_fleet512_parallel_anchor.py --quick ({accel_note})",
                f"01_compare_when_to_use_jepa.py --quick ({accel_note})",
                f"02_train_dual_stream_jepa.py --quick ({accel_note})",
                f"03_sub3ms_cudagraph_planner.py --quick ({'BF16 CUDAGraph active' if has_cuda else 'CPU fallback mode'})",
            ]
        )

    install_hints: list[str] = []
    if not has_dev:
        install_hints.append('pip install -e ".[dev]"                  # Install ruff + pytest + matplotlib')
    if not (has_robo_sim and has_cua_sim):
        install_hints.append('pip install -e ".[sim]" && playwright install chromium   # Enable 3D MuJoCo & Chromium CUA')
    if not has_foundation:
        install_hints.append('pip install -e ".[foundation]"           # Enable DINOv2 / V-JEPA 2 / Qwen3.5 LoRA')

    return {
        "core_ready": bool(py_ok and t_info["available"]),
        "python": {"version": py_ver, "ok": py_ok, "platform": platform.platform()},
        "torch": t_info,
        "optional_packages": packages,
        "ready_tracks": ready_tracks,
        "ready_examples": sorted(ready_examples),
        "install_hints": install_hints,
    }


def print_environment_doctor(as_json: bool = False) -> int:
    report = collect_environment_report()
    if as_json:
        print(json.dumps(report, indent=2))
        return 0 if report["core_ready"] else 1

    print("\n================ LATENTBENCH ENVIRONMENT DOCTOR ================")
    py = report["python"]
    t = report["torch"]
    py_tag = "OK" if py["ok"] else "UPGRADE (>=3.10 required)"
    print(f"  Python      : {py['version']} [{py_tag}] ({py['platform']})")
    if t["available"]:
        accel = (
            f"CUDA ({t['cuda_device_count']}x {t['cuda_device_name']})"
            if t["cuda_available"]
            else ("Apple MPS" if t["mps_available"] else "CPU-only")
        )
        print(f"  PyTorch     : {t['version']} [OK] · Accelerator: {accel}")
    else:
        print("  PyTorch     : MISSING (install via `pip install latent-lab-native`)")

    print("\n[Optional Dependencies]")
    for name, meta in report["optional_packages"].items():
        status = f"OK ({meta['version']})" if meta["available"] else "not installed"
        print(f"  - {name:13s}: {status:20s} | {meta['role']}")

    print("\n[Ready to Run Right Now]")
    for tr in report["ready_tracks"]:
        print(f"  * Track   : {tr}")
    print(f"  * Demos   : {len(report['ready_examples'])}/9 playgrounds runnable via `latentbench --play [0..8]`")

    if report["install_hints"]:
        print("\n[Optional Upgrade Commands]")
        for hint in report["install_hints"]:
            print(f"  $ {hint}")
    else:
        print("\n[All core + simulation + foundation + dev dependencies are installed!]")
    print("================================================================\n")
    return 0 if report["core_ready"] else 1


def verify_submission_file(target_path: str | Path) -> dict[str, Any]:
    """Validate a benchmark score submission JSON against LatentLab's 4-Lock & hygiene rules."""
    p = Path(target_path)
    errors: list[str] = []
    warnings: list[str] = []

    if not p.exists():
        return {"path": str(p), "valid": False, "errors": [f"File does not exist: {p}"], "warnings": []}

    if p.suffix.lower() in FORBIDDEN_BINARY_SUFFIXES:
        return {
            "path": str(p),
            "valid": False,
            "errors": [f"Forbidden binary/checkpoint file '{p.name}': never commit weights (.pt/.safetensors) to git."],
            "warnings": [],
        }
    if p.suffix.lower() != ".json":
        errors.append(f"Submission file must be a '.json' file under benchmarks/, got '{p.name}'.")

    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > 10.0:
        errors.append(f"Submission JSON is {size_mb:.1f} MB (> 10 MB limit); strip raw frame tensors or weights.")

    raw_text = p.read_text(encoding="utf-8", errors="replace")
    for pat in LOCAL_PATH_PATTERNS:
        m = pat.search(raw_text)
        if m:
            errors.append(f"Hardcoded machine-local path detected ('{m.group(0)}'); scrub local paths before submitting.")
            break

    for ext in FORBIDDEN_BINARY_SUFFIXES:
        # Allow HuggingFace reference hashes like "model.safetensors sha256=..." while catching local checkpoint dumps
        if f"/{ext}" in raw_text or re.search(rf"(benchmarks|outputs|data_cache)/\S+\{ext}\b", raw_text):
            errors.append(f"Reference to local checkpoint artifact ('*{ext}') found inside submission JSON.")
            break

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return {"path": str(p), "valid": False, "errors": [*errors, f"Invalid JSON syntax: {exc}"], "warnings": warnings}

    if not isinstance(data, dict):
        return {"path": str(p), "valid": False, "errors": [*errors, "Top-level JSON root must be an object/dict."], "warnings": warnings}

    # 1. Benchmark & non-quick check
    if not data.get("benchmark") or not isinstance(data.get("benchmark"), str):
        errors.append("Missing required top-level string field 'benchmark'.")

    if data.get("quick") is True or data.get("quick_mode") is True:
        errors.append("Smoke-test run detected ('quick=true'); official score submissions must run full evaluation.")

    # 2. Seed Lock: official 3 seeds [42, 123, 2026]
    seeds = data.get("seeds")
    agg_seed_keys = data.get("aggregate", {}).get("per_seed_sr_acc", {}) if isinstance(data.get("aggregate"), dict) else {}
    if seeds is None and isinstance(agg_seed_keys, dict) and agg_seed_keys:
        try:
            seeds = [int(k) for k in agg_seed_keys]
        except ValueError:
            seeds = None
    if not isinstance(seeds, list) or sorted(seeds) != OFFICIAL_SEEDS:
        errors.append(f"Seed Lock violation: 'seeds' must be {OFFICIAL_SEEDS}, got {seeds!r}.")

    # 3. Provenance Lock
    lb_list = data.get("leaderboard") or data.get("unified_leaderboard") or []
    is_multi_model_suite = isinstance(lb_list, list) and len(lb_list) >= 8 and "method_family" not in data
    has_top_prov = isinstance(data.get("provenance"), str) and len(data["provenance"].strip()) > 0
    has_entry_prov = isinstance(lb_list, list) and len(lb_list) > 0 and all(
        bool(item.get("provenance") or item.get("role_label") or item.get("scope") or item.get("family"))
        for item in lb_list
        if isinstance(item, dict)
    )
    has_backbones = isinstance(data.get("backbones"), dict) and len(data["backbones"]) > 0
    if not (has_top_prov or has_entry_prov or has_backbones):
        errors.append(
            "Provenance Lock violation: must declare 'provenance' (e.g. From-Scratch / Pretrained / Code-Policy) or per-entry provenance."
        )

    # 4. Hardware & Protocol Disclosures
    prot = data.get("protocol_disclosures")
    has_hw = (
        isinstance(data.get("hardware"), (dict, str))
        or isinstance(data.get("same_gpu_interleaved_latency_ms"), dict)
        or (isinstance(prot, dict) and bool(prot.get("hardware")))
    )
    if not has_hw:
        msg_hw = "Missing hardware metadata: include 'hardware' (GPU/CPU model & count) at top-level or in 'protocol_disclosures'."
        if is_multi_model_suite:
            warnings.append(msg_hw)
        else:
            errors.append(msg_hw)

    has_protocol = isinstance(prot, dict) or "score_formula" in data or "task_specs" in data
    if not has_protocol:
        warnings.append("Recommended 'protocol_disclosures' dict (dataset_seed, transitions_per_task, train_updates) is absent.")

    # 5. Per-Task / Per-Seed Details & CollapseGuard Lock
    tasks_obj = data.get("tasks") or data.get("per_task")
    if not tasks_obj and not lb_list:
        errors.append("Missing detailed results: include per-task 'tasks' / 'per_task' breakdown or 'leaderboard' entries.")

    prov_str = str(data.get("provenance", "")).lower()
    is_non_neural = "non-neural" in prov_str or "code-policy" in prov_str or "zero-train" in prov_str

    found_collapse_guard = is_non_neural or ("collapse_guard_mean_std" in str(data))
    if isinstance(tasks_obj, dict):
        for t_key, t_val in tasks_obj.items():
            if not isinstance(t_val, dict):
                continue
            cg = t_val.get("collapse_guard")
            if cg is not None:
                found_collapse_guard = True
                if isinstance(cg, list):
                    for row in cg:
                        if isinstance(row, dict):
                            m_std = float(row.get("mean_std", 1.0))
                            dead = float(row.get("dead_pct", 0.0))
                            if m_std < 0.005 or dead >= 95.0:
                                errors.append(
                                    f"CollapseGuard failure in task '{t_key}' (seed={row.get('seed')}): "
                                    f"mean_std={m_std}, dead_pct={dead}% (collapsed encoder)."
                                )
            # Check per-seed array lengths where present
            for k, v in t_val.items():
                if k.endswith("_per_seed") and isinstance(v, list) and len(v) != 3:
                    errors.append(f"Task '{t_key}' field '{k}' must report 3 seed values, got {len(v)}.")
            methods = t_val.get("methods")
            if isinstance(methods, dict):
                for m_name, m_val in methods.items():
                    if not isinstance(m_val, dict):
                        continue
                    if "diagnostics" in m_val or "mean_std" in m_val or "erank" in m_val:
                        found_collapse_guard = True
                    for mk, mv in m_val.items():
                        if mk.endswith("_per_seed") and isinstance(mv, list) and len(mv) != 3:
                            errors.append(f"Task '{t_key}' method '{m_name}' field '{mk}' must have 3 seed values, got {len(mv)}.")
                    if "step_latency_ms" not in m_val and "latency_ms" not in str(data.get("summary", "")):
                        warnings.append(f"Task '{t_key}' method '{m_name}' is missing 'step_latency_ms'.")

    if isinstance(lb_list, list):
        for item in lb_list:
            if isinstance(item, dict) and (
                "diagnostics" in item or "mean_std_mean" in item or "platonic_sem_vis" in item or "collapse_guard" in item
            ):
                found_collapse_guard = True

    if not found_collapse_guard:
        msg_cg = (
            "Collapse & Safety Lock violation: neural submissions must report CollapseGuard metrics "
            "('mean_std', 'erank', 'dead_pct') per task or in aggregate."
        )
        if is_multi_model_suite:
            warnings.append(msg_cg)
        else:
            errors.append(msg_cg)

    return {
        "path": str(p),
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }


def print_submission_verification(paths: list[str], as_json: bool = False) -> int:
    results = [verify_submission_file(p) for p in paths]
    all_ok = all(r["valid"] for r in results)
    if as_json:
        print(json.dumps({"all_valid": all_ok, "results": results}, indent=2))
        return 0 if all_ok else 1

    for r in results:
        tag = "PASS" if r["valid"] else "FAIL"
        print(f"[{tag}] {r['path']}")
        for err in r["errors"]:
            print(f"  [ERROR] {err}")
        for warn in r["warnings"]:
            print(f"  [WARN]  {warn}")
    return 0 if all_ok else 1
