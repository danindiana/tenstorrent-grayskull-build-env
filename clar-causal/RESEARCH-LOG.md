# CLAR-Causal Research Log

All stages, protocol hashes, failures, anomalies, and design decisions are recorded chronologically without overwriting prior entries.

---

## 2026-12-12 / Stage A — Prior Artifact Audit, Literature Review & Formalization

### Environment Verification
- Host: `Linux x86_64`, AMD Ryzen 7 7700 (8C/16T), 64 GB RAM.
- Physical Tenstorrent hardware verified live via `source env.sh && python3 verify_hardware.py`:
  - `Device 0`: Grayskull `e150` (`0000:01:00.0`, `12x9 = 108` worker cores, `1202 MHz`, PCIe Gen4×16) — `128×128` BF16 matmul PCC = `0.999889` (`PASSED`).
  - `Device 1`: Grayskull `e75` (`0000:10:00.0`, `11x8 = 88` worker cores, `1000 MHz`, PCIe Gen3×4 chipset-limited) — `128×128` BF16 matmul PCC = `0.999891` (`PASSED`).
- Critical hardware safety constraint discovered in `stress_tests/audit2.md`: two-process `ttnn` concurrency hangs `e75` on `tt-metal v0.55.0` (3/3 timeouts). Dual-card runs MUST use single-process `ttnn.CreateDevices([0, 1])`. `MathFidelity.HiFi2` is empirically the most accurate BF16 matmul fidelity on Grayskull (`fp32_dest_acc_en` is ignored).

### Prior Artifacts Inspected
- `hilbertbrane_research/` (Double Lock `D-H01`/`D-H02`, multi-timescale `D-H04`, granularity study).
- `tilebrane` repository (`https://github.com/danindiana/tilebrane`, commits `06e0035`, `4e6f270`, `b5ab18d`, `7e3872f`, `36d4d07`, `75b0990`) including Tilebrane v0.1.0/v0.2.0 and Minicolumn Round 1 & Round 2 (`R2-01`..`R2-08`).
- Key unresolved anomaly carried forward as design guard: Minicolumn `R2-08` `skip_soft` collapsed at $d=48$ OOD delay 32/48 (`~0.17–0.21`), hypothesized to stem from unused slots accumulating tiny filler blends (`g ~ 0.087`). CLAR's selective memory `CR-04` explicitly adds occupancy masking to test and eliminate this failure mode.

### Stage A Artifacts Completed Before Code
- `LITERATURE.md` (33 verified citations: 11 direct, 11 adjacent, 11 orthogonal, all with verified DOI/arXiv/proceedings IDs).
- `SPEC.md`, `FORMAL-SEMANTICS.md`, `CONSTRUCT-REGISTRY.md`, `CAUSAL-MODELS.md`, `IDENTIFIABILITY.md`, `COUNTEREVIDENCE.md`, `HYPOTHESES.md`, `EXPERIMENTS.md`, `INTERFACE-CONTRACT.md`, `protocols/protocol_v1.json`.
- Zero implementation code written prior to completing all formal specs.

---

## 2026-12-12 / Stage B — Transparent Reference & Synthetic Environments
- Implemented `reference/clocks.py`, `reference/exact_credit.py`, `environments/scms.py`.
- Verified `8/8` analytical tests in `tests/test_reference_and_envs.py`: exact observational equivalence KL=0 to `1e-15`, sharp Manski bounds `[-0.15, +0.85]`, BF16 slow-decay rounding-to-unity stall (`1000/1000` steps stalled at `1.0`) vs lazy guard (`< 0.02` err), Simpson reversal, non-convex Pareto unreachability by any positive linear scalarization.

## 2026-12-12 / Stage C — Matched Baselines (`dev` `[1001..1003]`)
- Ran `experiments/run_stage_c_baselines.py` (`results/stage_c_baselines_dev.json`).
- Key findings:
  - `B06_RUDDER` failed catastrophically on CC-06 spurious OOD reversal (`ood_mse = 4.818`, `spurious_credit = 1.007`).
  - All decaying/recurrent/RUDDER/GRU baselines collapsed on CC-02 (`t0_mae = 1.85–2.00`), while explicit $O(T\cdot D)$ `B12_EventLog_FullHistory` achieved `0.232`.
  - Discovered irreducible Bayes noise floor `Var(U_Y)+Var(U_R) = 0.260` on CC-06 (logged for pre-freeze protocol v2 revision).

## 2026-12-12 / Stage D & Stage E — CLAR Exploration, Mutation Testing & Hostile Fidelity Audit
- Ran `experiments/run_stage_d_explore.py` (`results/stage_d_clar_dev.json`) and initial `25/25` unit/differential/mutation tests.
- Invoked separate-context AI `Specification Fidelity Auditor` (`0b248462-c140-4abc-8ee1-1e0094475fde`), which caught **6 CRITICAL** and **9 HIGH** fidelity issues (CC-05 `mediator_confounding_possible` leak, CC-04 `(a+b>0.5)` oracle basis, CC-08 140× param mismatch & trivial `delta_leak=0`, CC-07 unrotated column slicing, H6 Bayes floor, dead `lazy_bf16_guard` in `MultiscaleEligibilityBank`, unvalidated `dtype`/`exclusions` in Callosum).
- Remediated all 6 CRITICAL and 9 HIGH issues, expanded mutation suite to `15/15` (`MUT-01`..`MUT-15`, `29/29` total tests passing), froze `protocols/protocol_v2.json` (`SHA-256: 3dc83429...`), preserving `protocol_v1.json` untouched.

## 2026-12-12 / Stage F — Frozen Confirmation (`[9001..9005]`)
- Executed reserved 5-seed confirmation across `run_stage_c_baselines.py --confirm`, `run_stage_d_explore.py --confirm`, and `run_stage_h_hermes.py --confirm`.
- Recorded **10 CONFIRMED**, **1 PARTIALLY FALSIFIED (`H2` CC-02: `0.717/0.708` MAE fails `< 0.15` due to seed-unstable gate BPTT, preserved without post-hoc re-running!)**, and **1 SKEPTICAL HARDWARE MODEL CONFIRMED / NAIVE DUAL-CARD FALSIFIED (`H11`)**.

## 2026-12-12 / Stage G — Live Physical Dual-Grayskull (`e150` + `e75`) Benchmarks
- First run without `enable_program_cache()` exposed a `32–40 ms` flat dispatch wall (`results/stage_g_grayskull_cc11_uncached.json`, preserved).
- With `enable_program_cache()` + single-process `ttnn.CreateDevices([0, 1])` + `MathFidelity.HiFi2`:
  - Confirmed live silicon BF16 slow-decay stall (`1.000` vs exact `0.6065`) and lazy-guard fix (`0.6367`, `20×` fewer ops).
  - Measured exact CPU-to-`e150` crossover around `D≈270` (`e150` reaches `7.96×` at `D=4096`, `PCC = 0.9957–0.9971`).
  - Measured synchronous dual-card `e150+e75` strictly slower (`1.13–1.41×`) than single `e150` across all scales, and pipelined 16-CF dual-card achieving only `1.07–1.15×` at `D=2048` (`0.97×` at `D=1024`).
- Generated 3 dark-theme confirmation plots in `clar-causal/diagrams/`.
