## Summary

<!-- Briefly describe what this PR adds: new domain solver, diagnostic Sim-Hard task, anti-collapse regularizer, or bugfix/docs. -->

## Contribution Type

- [ ] **Score Submission** (`LatentBench-Robo` / `LatentBench-CUA` / `LatentBench-Gaming` / `Anti-Collapse Zoo`) — follow [`docs/SUBMISSION_RULES.md`](docs/SUBMISSION_RULES.md)
- [ ] **New Diagnostic Task / Solver Adapter / Next-Gen JEPA Module**
- [ ] **Infrastructure / Docs / Bugfix**

## 4-Lock & Hygiene Checklist

- [ ] **Local Gates Green:** `ruff check latentlab/ latentbench/ examples/ tests/ scripts/` and `pytest -v tests/` pass locally.
- [ ] **Lean Git History:** Zero `.pt` / `.safetensors` checkpoints, `data_cache/`, or hardcoded local paths committed; existing `benchmarks/*.json` files untouched.
- [ ] *(If reporting scores)* **3-Seed Raw JSON Verified:** Added a new immutable `benchmarks/<version>_<track>_<method>.json` across seeds `[42, 123, 2026]` with `CollapseGuard` metrics, and passed `latentbench --verify-submission benchmarks/<your_file>.json`.
- [ ] *(If reporting scores)* **Full Run Logs & Repro Runner Attached:** Included plain-text 3-seed logs (`docs/<track>/<method>/logs/` or PR attachment), standalone runner (`--quick` + full 3-seed), and method card (`docs/<track>/<method>/README.md`).
