"""Unit tests for `latentbench --doctor`, `latentbench --verify-submission`, and docs/SSOT sync checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from latentbench import cli as bench_cli
from latentbench.doctor import collect_environment_report, verify_submission_file
from scripts.check_docs_sync import check_local_links_and_sync

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_doctor_handles_missing_optional_deps_and_cpu_only() -> None:
    def fake_probe(mod: str, dist: str | None = None) -> tuple[bool, str | None]:
        if mod in ("torch", "pytest"):
            return True, "2.5.0"
        return False, None

    rep = collect_environment_report(
        module_probe=fake_probe,
        torch_info_override={
            "available": True,
            "version": "2.5.0",
            "cuda_available": False,
            "cuda_device_count": 0,
            "cuda_device_name": None,
            "mps_available": False,
        },
    )
    assert rep["core_ready"] is True
    assert rep["optional_packages"]["mujoco"]["available"] is False
    assert rep["optional_packages"]["playwright"]["available"] is False
    assert len(rep["ready_examples"]) == 9
    assert any(".[sim]" in hint for hint in rep["install_hints"])
    assert any(".[foundation]" in hint for hint in rep["install_hints"])


def test_doctor_full_sim_and_cuda_environment() -> None:
    rep = collect_environment_report(
        module_probe=lambda mod, dist=None: (True, "1.0.0"),
        torch_info_override={
            "available": True,
            "version": "2.5.0+cu124",
            "cuda_available": True,
            "cuda_device_count": 1,
            "cuda_device_name": "NVIDIA H200",
            "mps_available": False,
        },
    )
    assert rep["core_ready"] is True
    assert rep["install_hints"] == []
    assert any("LatentBench-Robo" in t for t in rep["ready_tracks"])
    assert any("LatentBench-CUA" in t for t in rep["ready_tracks"])


def test_cli_doctor_subcommand_and_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc1:
        bench_cli.main(["doctor", "--json"])
    assert exc1.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["core_ready"] is True

    with pytest.raises(SystemExit) as exc2:
        bench_cli.main(["--doctor"])
    assert exc2.value.code == 0
    out_txt = capsys.readouterr().out
    assert "LATENTBENCH ENVIRONMENT DOCTOR" in out_txt


@pytest.mark.parametrize(
    "rel_json",
    [
        "benchmarks/v21_robo_v2_with_jepa_gramreg.json",
        "benchmarks/v21_robo_v2_jam_small_sft.json",
        "benchmarks/v22_robo_v2_wae_no_reg_sft.json",
        "benchmarks/v24_robo_platonic_action_primary.json",
        "benchmarks/v27_robo_track1_heuristic_code_policy.json",
        "benchmarks/v27_robo_track2_heuristic_code_policy.json",
    ],
)
def test_verify_submission_accepts_official_verified_jsons(rel_json: str) -> None:
    res = verify_submission_file(REPO_ROOT / rel_json)
    assert res["valid"] is True, f"Unexpected errors on {rel_json}: {res['errors']}"


def test_verify_submission_rejects_checkpoints_and_bad_schemas(tmp_path: Path) -> None:
    # 1. Binary checkpoint must be blocked
    bad_pt = tmp_path / "weights.safetensors"
    bad_pt.write_bytes(b"fake_weights")
    res_pt = verify_submission_file(bad_pt)
    assert res_pt["valid"] is False
    assert any("never commit weights" in e for e in res_pt["errors"])

    # 2. Smoke-run / wrong seeds / hardcoded local path / Fake-eRank collapsed encoder must all be caught
    bad_json = tmp_path / "v99_bad_submission.json"
    bad_json.write_text(
        json.dumps(
            {
                "benchmark": "LatentBench-Robo",
                "provenance": "From-Scratch JEPA",
                "hardware": {"gpu_name": "RTX 4090", "log": "/Users/alice/private_dir/run.log"},
                "quick": True,
                "seeds": [42],
                "tasks": {
                    "panda_lift_distractor": {
                        "collapse_guard": [{"seed": 42, "mean_std": 0.0002, "erank": 52.1, "dead_pct": 100.0}],
                        "methods": {
                            "my_jepa": {
                                "sr_per_seed": [50.0],
                                "step_latency_ms": 3.2,
                            }
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res_bad = verify_submission_file(bad_json)
    assert res_bad["valid"] is False
    joined = " | ".join(res_bad["errors"])
    assert "Hardcoded machine-local path" in joined
    assert "Smoke-test run" in joined
    assert "Seed Lock violation" in joined
    assert "CollapseGuard failure" in joined

    # 3. Neural PR submission missing hardware & CollapseGuard must also be rejected
    no_cg_json = tmp_path / "v99_missing_cg.json"
    no_cg_json.write_text(
        json.dumps(
            {
                "benchmark": "LatentBench-Robo",
                "method_family": "MyNewJEPA",
                "provenance": "From-Scratch JEPA",
                "seeds": [42, 123, 2026],
                "tasks": {
                    "panda_lift_distractor": {
                        "methods": {"my_jepa": {"sr_per_seed": [60.0, 62.0, 61.0], "step_latency_ms": 4.1}}
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res_no_cg = verify_submission_file(no_cg_json)
    assert res_no_cg["valid"] is False
    assert any("Missing hardware metadata" in e for e in res_no_cg["errors"])
    assert any("Collapse & Safety Lock violation" in e for e in res_no_cg["errors"])

    # 4. CLI `verify-submission` exits non-zero on invalid file
    with pytest.raises(SystemExit) as exc:
        bench_cli.main(["verify-submission", str(bad_json)])
    assert exc.value.code == 1


def test_docs_links_and_ssot_site_data_are_in_sync() -> None:
    errs = check_local_links_and_sync(REPO_ROOT)
    assert errs == [], f"Docs/site sync drift detected: {errs}"
