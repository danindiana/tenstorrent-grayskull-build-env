# Audit 2: `stress_tests/` after the audit-1 hardening pass

**Date:** 2026-12-10 · **Baseline commit:** `25a8617` (all changes below are uncommitted working-tree edits)
**Scope:** `telemetry.py`, `stress_common.py`, `run_all.sh`, `01`–`10` experiment scripts, `plot_results.py`, `README.md`, the regenerated `data/01_*` and `data/02_*`, and the still-legacy `data/03_*`–`05_*`.
**Method:** I read every file and cross-checked the regenerated Exp 01/02 JSON and CSV against each other, against the pre-audit run in `git HEAD`, and against the README. I checked the `ttnn` API claims against the vendored source in `../repos/tt-metal`. **Nothing was executed on hardware.**

Severity: **H** = produces wrong or misleading results, or is a safety gap · **M** = real bug or methodology weakness · **L** = polish.

---

## 0. Executive summary

Most of audit 1 has been addressed: fail-closed telemetry, device mapping checks, a shared clock, phase separation, repeats, separate stage timers, and PCIe link logging. The new data confirms several audit-1 suspicions. This pass found five things that matter most:

1. **A new performance anomaly in Exp 02 (H).** Batched bf16/HiFi4 GEMMs on the e150 now report **33.6 TFLOP/s at N=3072 and 30.3 at N=4096**. That is 60% above the 20.9 TFLOP/s the same card sustains in Exp 01 with the same dtype and fidelity. Single-shot timing at N=4096 also jumped from 19.1 (old run) to 29.8 TFLOP/s (new run) with essentially identical code. Either the timing is not capturing completion or a different kernel is selected at large N. It needs validating (**test 11**) before anyone quotes it.
2. **The telemetry thread is starved by the GIL (H, safety).** Sampling is nominally 4 Hz, but Exp 02 achieved **1.75 Hz**, with gaps up to **1.9 s** in 03/04 and **1.63 s** during `CreateDevices`. The thermal guard is blind during long C++ calls, and the SIGINT watchdog cannot interrupt them either (**test 12**).
3. **The idle floor is not constant (H, data-backed).** Post-open idle is 43 W (e150) / 25 W (e75). After stress, the same cards idle at **51–54 W / 38–41 W**. Exp 03 and test 10 subtract the *pre-stress* floor, which overstates marginal efficiency by up to 16 W on a 56 W-capped card (**test 13**).
4. **Repeat order is not actually randomized in 05, 08, 09 and 10 (M).** `random.Random(seed)` is re-created inside the list comprehension, so every repeat uses the same permutation. I introduced this in 08–10 in the previous round. Exp 03 does it correctly.
5. **The README, plots and three data files are stale (H, publication).** The README is unchanged and still quotes pre-audit numbers. The plots predate the regenerated data. `data/03`–`05` come from the old scripts, and the new `plot_05` silently draws **zero-height bars** from the old schema.

---

## 1. Status of audit-1 findings

| # | Topic | Status | Notes |
|---|---|---|---|
| 1 | Exp 05 "pipeline" not pipelined | **Addressed** | Relabelled `serial_*`, `execution_mode` field added; overlap moved to test 09 (not yet run). |
| 2 | Stage timers mixed I/O | **Fixed** | Five separate timers (H2D / S1 / handoff / S2 / D2H). |
| 3 | DP sweep 56–116 ms single trial | **Partly fixed** | Now 3 × 4 s windows, but repeat order is not randomized (§2 #9). |
| 4 | Exp 01 lockstep dual | **Labelled** | `dispatch_mode: lockstep_3_2`; free-running comparison in test 08 (not run). |
| 5 | Device init counted as idle | **Fixed, confirmed** | New data: `baseline_idle_pre_open` 250 MHz / 15 W, `device_init`, `idle_post_open` 1202 MHz / 43 W. |
| 6 | bf16 HiFi4 < LoFi accuracy | **Partly fixed** | Approx-mode confound removed in 03. Output dtype is still tied to input dtype; isolated by test 07, which has its own bugs (§2 #11, #12). 03 data not re-run. |
| 7 | Efficiency confounds | **Partly fixed** | AICLK, randomized order, repeats and marginal power added, but the floor is the wrong one (§2 #3). |
| 8 | PCIe topology unverified, tilize hypothesis | **Link fixed, confirmed** | `environment.pcie_links`: e150 16 GT/s ×16; e75 8 GT/s ×4 **on a card capable of 16 GT/s ×16**, so the e75 is slot-limited. Tilize hypothesis is still pending test 06. |
| 9 | Single-shot vs batched | **Fixed, but new anomaly** | See §2 #1. |
| 10 | README misstatements | **Open** | README is unchanged (§2 #5). |
| 11 | Exp 04 "cold start", mild torture | **Partly fixed** | Cooldown wait added; new pattern checks are degenerate (§2 #8). |
| 12 | Reference clamp mismatch | **Fixed** | |
| 13 | Guard fails open | **Fixed** | Start-time check plus streak of 8 consecutive `None` reads. |
| 14 | Guard cooperative, any-card | **Partly fixed** | Now device-aware with a SIGINT watchdog, but unwatched cards have no limit at all and the watchdog cannot pre-empt C++ (§2 #2, #4). |
| 15 | sysfs ↔ ttnn mapping | **Fixed** | `verify_device_mapping`, though devices leak if it raises (§2 #14). |
| 16 | `min([])` crash in 04 | **Fixed** | |
| 17 | Hard-coded 72.0 in JSON | **Fixed** | |
| 18 | Continue after trip | **Fixed** | `ThermalAbort` is raised everywhere. |
| 19 | Clock offset | **Fixed** | `recorder.now_elapsed()`. |
| 21 | sysfs reads in hot loop (03) | **Fixed** | 04 still reads per checkpoint (acceptable). |
| 22 | No repeats | **Fixed for throughput** | Accuracy in 03 is still measured once. |
| 23 | Allocator buildup in 02 | **Fixed** | |
| 24 | Plot crashes / clipping | **Fixed** | `_f()` coercion and data-derived limits. |
| 26 | No runner / preflight | **Fixed** | `run_all.sh` (see §2 #16). |

---

## 2. New findings

### Results integrity

| # | Sev | Where | Finding | Evidence | Recommendation |
|---|---|---|---|---|---|
| 1 | **H** | `02` batched + single-shot compute | **The e150 reports compute throughput above what the same card sustains elsewhere.** Batched bf16/HiFi4: 21.0 TF at N=2048, then **33.6 TF at 3072** and **30.3 TF at 4096**. Exp 01 sustains 20.9 TF at the same dtype and fidelity. The old run's single-shot figure at 4096 was 19.1 TF; the new run's is 29.8 TF with the same single-matmul-plus-sync loop. The e75 shows no jump (14.4 → 14.6 TF). Old vs new also disagree on D2H at N=1024 (1.57 vs 0.80 GB/s), so run-to-run variance is large. | `data/02_*` new vs `git show HEAD:…/02_pcie_roofline_results.json` | Don't publish the ≥3072 figures. Validate with **test 11**: output correctness for every N, linear scaling of time with GEMM count, a dependent-chain timing that cannot be overlapped or elided, and TF/GHz consistency. |
| 2 | **H** | `telemetry.py` sampling thread | **GIL starvation.** The recorder is a Python thread, and ttnn calls that hold the GIL (program JIT compile, `CreateDevices`, large `from_torch` / `to_torch`) stop it. While stopped, there is no sampling, no guard, and no watchdog. | Exp 02: 24 samples in 13.7 s = **1.75 Hz**; max gaps 1.89 s (04), 1.78 s (03, first config, which means compile), 1.69 s (02), 1.63 s (01 `device_init`). | Move sampling to a separate **process** (`multiprocessing`) that writes to a pipe or shared memory, or call through a ttnn API that releases the GIL. Report effective Hz and max gap in every result JSON. **Test 12** quantifies it. |
| 3 | **H** | `03`, `10` marginal power | **The idle floor is state-dependent, and the scripts subtract the wrong one.** The floor is measured once, after open but before any stress. | Exp 01 new data: e150 `idle_post_open` 43 W → `cooldown_1/2`, `final_cooldown` **51–53.6 W**; e75 25 W → **38–41 W** (e75 is 57–66 °C at that point). | Model the floor as a function of temperature (leakage), or measure it immediately after each config. **Test 13** fits `P_idle(T)` and checks for hysteresis. |
| 4 | **H** | `01`, `03`, `04`, `10` via `set_watch_devices([id])` | **Unwatched cards have no thermal limit at all.** During an e150-only phase the idle e75 is exempt from the guard. The e75 idles at 57–66 °C after stress (final cooldown 61.8–66.1 °C), about 6 °C below the guard and about 9 °C below the hardware throttle. | `telemetry._run`: the trip condition requires `dev.device_id in watch_ids` | Keep a hard limit (for example 75 °C) on **all** devices, and use `watch` only to decide which card's soft limit aborts the current phase. |
| 5 | **H** | `README.md`, `plots/` | **Published artifacts are stale.** The README is unchanged: it still says "96.3% scaling", "H2D 0.73 / D2H 1.57 GB/s", "19.13 TF at 4096", "e75 ~700–891 MHz" and "balances stage compute". It doesn't mention 06–10, `run_all.sh`, or the audit corrections. `plots/*.png` (13:15) predate the regenerated `data/01`, `02` (13:32). | New data: dual 33.158 / (20.886 + 13.743) = **95.75%**; e75 AICLK **582–1000 MHz, mean 668** (solo) and **568–1000, mean 664** (dual). | Re-run 03–05, regenerate the plots, and rewrite the README from the JSON (ideally generated, not hand-typed). |
| 6 | **M** | `data/03`–`05` + `plot_results.py` | **Mixed data generations.** `data/03`–`05` are pre-audit outputs (no `aborted`, no `environment`, old keys). `plot_05` reads `stage1_compute_ms` etc. via `.get(..., 0.0)`, so the committed 05 data renders as **all-zero stacked bars** under an "(Audited) … 3 × 4 s windows" title. | `05_dual_pipeline_results.json` keys: `avg_stage1_ms`, `avg_handoff_ms` | Have each plot fail loudly on a schema mismatch, or support both schemas; add a `schema_version` field. |
| 7 | **M** | `stress_common.environment()` | **Fabricated and incomplete provenance.** `getattr(ttnn, "__version__", "v0.55.0")` writes "v0.55.0" even when the version is unknown, and the committed JSON contains exactly that string. `git_commit` records `25a8617` while the working tree was dirty, so the code that produced the data is not identifiable. | `data/01_thermal_stress_summary.json → environment` | Use `None` when the version is unknown, or read `git describe` in `$TT_METAL_HOME`. Record `git status --porcelain` / `git diff | sha256`. |
| 8 | **M** | `04` pattern checks | **Both new data-pattern checks are degenerate.** `zeros`: output is the constant `sin(0) + 0.1·exp(0) = 0.1`. `alternating_sign`: every row of `w1` is identical, so `x @ w1 = w1_row · Σₖ x[i,k] = 0`, giving the same constant 0.1. Neither exercises the datapath. They also run once, cold, not under heat, and have no pass/fail criterion. | Easy to check on CPU (in test 15). | Use patterns with non-zero products: checkerboard on both operands with matching phase, walking-ones exponents, max-magnitude bf16, denormals. Run them inside the heat loop and assert they match their golden. |
| 9 | **M** | `05`, `08`, `09`, `10` | **Repeat order is not randomized.** `[c for _ in range(R) for c in random.Random(seed).sample(...)]` builds a fresh, identically-seeded RNG for every repeat, so all repeats use one permutation and any drift still lines up with config. (Exp 03 builds the RNG once, which is correct.) | Source | Create `rng = random.Random(seed)` once, outside the comprehension. Test 15 lints for this. |
| 10 | **M** | `03`, `04`, `08`, `10` cooldown targets | **`wait_until_below` silently times out**, and no script records whether the target temperature was reached. **08 is the worst case:** `START_TEMP_C = 55` with no `device_id`, so it waits on the **max over both cards**. The e75 never idles below about 57 °C after stress, so all 12 waits burn the full 120 s (about 24 min). 10 (e75 target 58 °C, 150 s × 15) and 03 (e75 60 °C) are at risk of the same thing. | Exp 01: e75 `cooldown_2` min 56.96 °C, `final_cooldown` min 61.82 °C | Return `(temps, reached: bool)`, store it per run, and use per-device targets derived from the measured idle equilibrium. |
| 11 | **M** | `07` factor D | **`fp32_dest_acc_en` is silently ignored on Grayskull,** so factor D will print two identical results that look like a valid "no effect" finding rather than "skipped". | `ttnn/cpp/.../compute_kernel_config.cpp`: `GrayskullComputeKernelConfig` has no `fp32_dest_acc_en` field; `get_compute_kernel_config_args` forces `false`. | Drop factor D, or record it as `unsupported_on_grayskull`. |
| 12 | **M** | `07` reference | The "original inputs" reference is built from `a_pt`, which is already cast to bf16, so for bf16 the "original" and "quantized" references are identical. The docstring promises separation from FP32. Test 07 also uses N=1024, while the anomaly was seen at N=2048 (where K, and so accumulation depth, doubles). | Source | Keep FP32 originals for `ref_orig`; include N=2048 so the anomaly is reproduced before it is decomposed. |
| 13 | **M** | `09` | (a) `resident_compute_ms` falls back to `h = x` when `ttnn.clone` is missing, and `forward_dev` then deallocates `x`, so the next repeat crashes. `ttnn.clone` does exist in v0.55, so the fallback is dead but dangerous code. (b) The "overlapped" pipeline has **two threads driving the same device** (handoff thread `from_torch` to card B while the stage-B thread runs matmuls on card B). That is riskier than the documented one-thread-per-device. (c) If stage B dies, stage A and the handoff thread block forever on the bounded queues and leak while holding device tensors. (d) No `check_guard` in the overlapped path. (e) `LAYERS_TOTAL`, `FLOPS_PER_LAYER` unused. | Source; `ttnn/cpp/ttnn/operations/data_movement/clone/clone_pybind.cpp` | Do the H2D inside the stage-B thread; use `put(timeout=)` / poison pills on error; check the guard in each thread. |
| 14 | **M** | `01`–`10` main | `verify_device_mapping(devs)` and `enable_program_cache()` run **before** the `try/finally: CloseDevices`, so a mapping mismatch (the case it exists to catch) leaves devices open. In 08, `Card(...)` constructors are also outside the `try`. | Source | Open devices, then immediately enter the `try`. |
| 15 | **M** | `telemetry.py` watchdog | The SIGINT watchdog (a) cannot interrupt a hung C++ call, because Python handlers run only between bytecodes on the main thread, which is exactly the hang case. (b) It raises `KeyboardInterrupt`, which no script catches, so `aborted` is never set on that path. (c) If it lands during `finally` cleanup, it can interrupt `stop_and_save` / `save_json` and lose data. | Source | Escalate to `os._exit` / `SIGKILL` from an external process after a longer grace period. Catch `KeyboardInterrupt` alongside `ThermalAbort`. |
| 16 | **M** | `run_all.sh` | `set -e` aborts the whole suite (and skips plots) on any non-zero exit, including a clean thermal-abort exit code 2. There is no cooldown between experiments, so each starts from whatever state the previous one left. Results overwrite `data/` in place, which is how the folder ended up with mixed generations. There is no log file. | Source | Write to `data/runs/<timestamp>/`, `tee` a log, add an inter-experiment cooldown, and continue on exit 2 while recording it. |
| 17 | L | `03` | `peak_temp_c` is the max of per-run **window means**, not a peak. `tflops_per_marginal_watt` is reported as `0.0` when marginal ≤ 1 W, which reads as "terrible" rather than "undefined". | Source | Rename; use `None`. |
| 18 | L | `04` | `temp_start_c` is `min(temps)`, not the first checkpoint's temperature. | Source | Use `checkpoints[0]["temp_c"]`. |
| 19 | L | `06` | The docstring says bf16 **and bfloat8_b**, but `DTYPES` has only bf16. `nbytes` assumes 2 bytes/elem. Batched compute uses HiFi2, while 02 uses HiFi4, so the two crossover figures are not comparable. | Source | Align. |
| 20 | L | `10` | `print(f"{m['power_w']:.1f}")` and `summarize([... None ...])` crash if a window got no telemetry rows, which is plausible given #2. | Source | Guard against `None`. |
| 21 | L | `telemetry.verify_device_mapping` | The check is skipped silently when `tt_card_type` isn't exactly `e150` / `e75` (`exp is None`). | Source | Fail on unknown card types, or warn loudly. |
| 22 | L | `stress_common` / `telemetry` | Recorder start-up validation is duplicated (`make_recorder` and `start()`). | Source | Keep one. |

### Hardware observations worth recording in the README

- The **e75 is negotiating Gen3 ×4 but supports Gen4 ×16** (`max_link_*`). Its transfer results are slot-limited, not card-limited. Moving it to a CPU-attached ×16 slot is a free experiment.
- Under load the e75 averages **~665 MHz**, 67% of its 1000 MHz fmax, while holding its ~56 W cap. Every e75 throughput number is a power-capped number.
- The e150 never throttles (1202 MHz throughout), peaks at **46 °C** and draws ~110 W, well below its 170 W limit. That leaves a lot of thermal and power headroom.

---

## 2b. Addendum: results from tests 06 and 07 (finished 13:48, during this audit)

Tests 06 and 07 were run while this audit was being written; both finished with `aborted: null`. I read their JSON. They settle several open questions:

- **The tilize hypothesis is confirmed (audit-1 #8).** The e150 does ROW_MAJOR H2D at **2.79 GB/s** against **0.53–0.56 GB/s** for TILE (5×), and ROW_MAJOR D2H peaks at **7.64 GB/s** against 0.82 GB/s for TILE. Host-side tilize/untilize, not PCIe, limits `from_torch` / `to_torch` with TILE. With tiling out of the way, the link difference shows: e75 ROW_MAJOR H2D plateaus at **0.98 GB/s**, 2.8× below the e150, which fits its Gen3 ×4 link.
- **The large-N throughput jump reproduces at a different fidelity (strengthens #1).** Test 06's batched bf16/**HiFi2** e150 figure is 22.6 TF at N=2048 but **40.1 TF at N=4096**. The e75 goes from 17.3 to 20.5 TF. Run test 11 before trusting any N ≥ 3072 number.
- **Factor D is a no-op, as predicted (#11).** `fp32_dest_acc` True/False gives bit-identical error (0.0336) on both cards.
- **The `ref_orig` bug is confirmed (#12).** For bf16 inputs, the "original" and "quantized" rel-L2 are identical in every row.
- **New: accuracy is not monotonic in fidelity, and approx mode has no effect.** With bf16 in and out (N=1024, both cards bit-identical), rel-L2 is HiFi4 **3.36%**, HiFi2 **2.25%**, LoFi **3.56%**, and `math_approx_mode` changes nothing. So the Exp 03 "HiFi4 < LoFi" inversion was not the approx-mode confound. HiFi2 is the most accurate setting, and an error of about 3% persists even against the quantized-input reference, which points to accumulation or packing rather than input rounding. The next step is to repeat at N=2048 with fp32 `ref_orig` (#12) and vary K alone.
- **New: output format dominates error.** With bf16 inputs, bf8_b output gives 12.5% error and **bf4_b output 86%**. With bf4_b *input* and bf16 output the error is only 16.6% (3.2% vs the quantized inputs). Exp 03's `bfloat4_b` PCC of 0.407 therefore comes almost entirely from the **4-bit output**, not 4-bit weights. The README's "4-bit block quantization loses accuracy on uncalibrated Gaussian inputs" is wrong. Use bf16 (or bf8_b) outputs with bf4_b inputs.

---

## 3. Recommendations, in priority order

1. **Freeze publication.** Don't update the README with 02's ≥3072 numbers until test 11 passes.
2. **Make the guard robust:** move the sampler out of process, put a hard limit on all cards, and use an external kill on hang (#2, #4, #15).
3. **Fix the RNG-per-repeat bug, per-device cooldown targets, and leak-on-verify** (#9, #10, #14). All small edits.
4. **Re-run 03, 04, 05** with the new scripts so `data/` is one generation, then regenerate plots and the README from JSON.
5. **Fix 04's patterns, 07's reference and factor D, and 09's threading** before running them (#8, #11–#13).
6. **Make `run_all.sh` write timestamped run directories,** and record dirty-tree state in `environment` (#7, #16).

---

## 4. New tests (written, **not run**)

| Script | Hardware | Targets | What it decides |
|---|---|---|---|
| `11_gemm_timing_validation.py` | yes, ~4 min | #1 | Are the >30 TF e150 readings real? Output PCC per N, time-vs-count linearity (R², slope), dependent-chain timing, readback-fenced timing, TF/GHz consistency. |
| `12_telemetry_gil_starvation.py` | yes, ~2 min, no sustained heat | #2, #15 | Effective sample rate and max gap under each kind of main-thread work (sleep, open, JIT compile, big H2D/D2H, long sync). Also measures guard detection and reaction latency by lowering the soft limit in-flight. |
| `13_idle_floor_hysteresis.py` | yes, ~9 min | #3 | `P_idle(T)` per card: linear fit, plus a check of whether pre- and post-stress idle power match at equal temperature (leakage vs state). Its output is the floor model for 03 and 10. |
| `14_multiprocess_dual_scaling.py` | yes, ~5 min | audit-1 #4, #8 of test 08 | Dual-card scaling with **one OS process per card** (no shared GIL), solo vs dual, randomized and repeated. If 08 (threads) is lower than 14 (processes), the gap is host contention, not hardware. |
| `15_test_harness_units.py` | **no** (pytest, CPU only) | #4, #7, #8, #9, #6, audit-1 #13/#15 | Unit tests for telemetry fail-closed behaviour, watch/hard limits, numeric sort, mapping verification, stats helpers and per-device cooldown, plus `xfail(strict=True)` regressions that document the open bugs and flip to failures once fixed. |

Run 15 with the tt-metal venv (`../repos/tt-metal/python_env/bin/python -m pytest stress_tests/15_test_harness_units.py -v`); the system `python3` has no pytest or matplotlib. Tests 11–14 are not yet in `run_all.sh`.
