# Audit: `stress_tests/` (Grayskull e150 + e75)

Scope: `telemetry.py`, `01`–`05` experiment scripts, `plot_results.py`, `README.md`, and the committed `data/` results.
Method: static read of every file, plus cross-checking each README number against `data/*.json|csv`. **No experiments were re-run** (hardware untouched).

Severity: **H** = invalidates or misstates a published conclusion · **M** = real bug or methodology weakness · **L** = polish.

---

## 1. Findings that affect the published conclusions

| # | Sev | Where | Finding |
|---|---|---|---|
| 1 | H | `05` pipeline + README Exp 05 | **The "pipeline" does not pipeline.** `run_step` runs stage 1 → host handoff → stage 2 strictly serially for one batch, so there is no overlap and placement only changes the *sum* of stage times. Measured: forward 53,632 vs inverted 52,969 samples/s, a 1.2% difference (`effective_tflops` 2.531 vs 2.499). The README says the forward placement "balances stage compute much better". Balance only matters if stages overlap, so that claim is unsupported. |
| 2 | H | `05` stage timers | "Stage 1" time includes the input H2D `from_torch`, and "Stage 2" includes the final D2H `to_torch`. The README's stage-compute figures (6.22 / 4.82 ms, 9.27 / 3.52 ms) are therefore compute plus host I/O on the first and last card. Because the e75 has slower host I/O, this biases the forward-vs-inverted comparison. |
| 3 | H | `05` data-parallel + README | Each DP configuration runs only 12 rounds, **56–116 ms total** (see `duration_s` in the JSON). That is a single trial with no repeats and no variance, so the "+9.7% over naive" and "91.3% of theoretical" results are within plausible noise. The README's justification is a compute ratio of 1.475 (`108×1202 / 88×1000`), but the measured solo ratio is 22.35 / 17.76 = **1.26**. The optimum by measurement is about 5.6:4.4, and 6:4 happens to be nearest on an integer grid. The "theoretical compute ratio" argument is not what the data shows. |
| 4 | H | `01` dual phase + README Exp 01 | **The 96.3% dual-card scaling figure is partly an artifact of lockstep dispatch.** The loop issues a fixed 3:2 batch to each card, then calls `synchronize_device` on both, so each card waits for the other every iteration. The result is a rigidly fixed ratio (69,702 / 46,468 = 1.500) and per-card dual numbers that are not independent measurements. Free-running per-card dispatch is needed to measure real coupling. Solo phases use `seed 100+id` data and the dual phase uses seed 2026 with the same data on both cards, which is a minor extra confound for power. |
| 5 | H | `01` phase labelling | `set_phase("baseline_idle")` is called, then 10 s of sleep, then `CreateDevices` runs **still inside `baseline_idle`**. Device init (firmware load, clock ramp) is attributed to idle. The data shows it: `baseline_idle` e150 `aiclk_max = 1202`, `power_max = 43 W`, `current_max = 51 A`, against a true idle of 250 MHz / 15 W in `init`. Any idle-baseline figure derived from that phase is contaminated. |
| 6 | H | `03` + README Exp 03 | `bfloat16/HiFi4` shows **worse** accuracy than `bfloat16/LoFi` (PCC 0.999321 vs 0.999630, rel-L2 5.4% vs 3.2%), and the README presents LoFi as a "sweet spot". Higher fidelity should not be less accurate. That points to a measurement confound, and it needs explaining rather than celebrating. Candidates: (a) `math_approx_mode=True` is set **only** for LoFi, so fidelity and approx mode are confounded; (b) the reference is computed from unquantized FP32 inputs, so input quantization is mixed with compute error; (c) the output is also quantized (`dtype=dt_val`), so output format is mixed with input format. Also, an L2 error of about 5% for bf16×bf16 is roughly 10× what 8-bit-mantissa rounding alone would give, which suggests reduced-precision accumulation, and nobody has isolated that. |
| 7 | H | `03` efficiency claims | "e75 leads in efficiency across every format" is confounded. (a) The e75 runs **power-capped at ~53–56 W in all 8 configs**, so its TFLOP/s reflects firmware clock throttling, not just format. AICLK is not recorded in Exp 03, so this can't be checked. (b) Efficiency divides by **total board power**, which includes an idle floor of ~51 W on the e150 against ~25–38 W on the e75 (`cooldown_2` in Exp 01). Marginal power (active minus idle) would be the fair figure. (c) Configs run in a fixed order, slow to fast, on a card that is drifting hotter (e75 peak temp 60.5 → 66.9 °C), with no randomization or repeats. |
| 8 | H | README Exp 02 | **"CPU tilization dominates PCIe" is a hypothesis, not a finding.** The script never varies layout (`ROW_MAJOR` vs `TILE`) or pinning, and never reads the actual negotiated PCIe link (`current_link_speed` / `current_link_width`). The Gen4×16 vs Gen3×4 topology is asserted, not verified. The docstring also promises the "exact matrix dimension where each card crosses from PCIe-bound to compute-bound", but `compute_time_fraction` peaks at **22%** at N=128 and at most 8.6% (e75) / 4.2% (e150) at N=4096. No crossover occurs in the swept range, and the script doesn't say so. |
| 9 | M | Exp 02 vs 01 | Exp 02 "on-device compute" (e150 N=2048: **13.2 TF**, e75: **7.2 TF**) is far below Exp 01's sustained figures (**20.8 / 13.8 TF**) for the same shape. Cause: Exp 02 times one GEMM plus one `synchronize_device` per iteration, so it is launch/sync-latency-bound. The README quotes 19.13 / 8.08 TF at N=4096 as "on-device compute" without that caveat. It also says "~4.2% compute time fraction" as if it applied to both cards (the e75 is 8.6%). |
| 10 | M | README Exp 01 | AICLK ranges are misquoted. README: e75 "~700–891 MHz" (solo) and "~650–830 MHz" (dual). Data: **591–891 MHz** and **568–830 MHz**. The "e75 warmed 38.7 → 46.9 °C because of e150 exhaust" is causal speculation: the e75's own idle draw (25–26 W at 1000 MHz) and its post-init warm-up are not controlled for, and the 46.85 °C max occurs in `cooldown_1`, not in the e150 stress phase (45.57 °C). |
| 11 | M | `04` + README Exp 04 | The "cold-start golden" is not cold for the e75: the e75 starts at **59.9 °C** (it was already hot from earlier experiments and idle draw), while the e150 starts at 35.1 °C. The torture is also mild: peaks 41.3 °C (e150) and 65.8 °C (e75), both far below the 72 °C guard. "Zero SDC" is true for this workload, but it is a self-consistency check with one fixed input and one op chain. It would not catch a deterministic error that is identical every run. The golden is only compared against itself plus an FP32 PCC. There is no data-pattern sensitivity (all-zeros, all-ones, alternating bits) and no inputs that vary. "Cross-SKU bit-exact" is a nice result, but it is one data point. |
| 12 | L | `04` | The FP32 reference clamps `y` to [-2, 2] before `exp`, while the device chain does not (`ttnn.exp(y)`). With these magnitudes the clamp probably never fires, but the reference is not the same function as the device chain. |

---

## 2. Bugs and robustness

| # | Sev | File:line | Issue | Fix |
|---|---|---|---|---|
| 13 | M | `telemetry.py` (guard in `_run`) | **Guard fails open.** If hwmon is missing, or a sysfs read raises, `temp_c` is `None` and the guard is silently skipped. A run proceeds with no thermal protection and no warning. | At `start()`, require at least one valid temperature per device, otherwise raise. Count consecutive `None` reads at runtime and trip after N. |
| 14 | M | `telemetry.py` | The guard is **cooperative only**: it is polled by the workload between dispatches. A long single dispatch, or a hung `synchronize_device`, is never interrupted. It also trips on **either** card, so an idle, warm e75 can abort an e150-only phase. | Make the trip device-aware (per-experiment device set) and add a watchdog that calls `os._exit` or SIGINT after a grace period. |
| 15 | M | `telemetry.py` `discover_devices` | Assumes the sysfs index (`tenstorrent!N`) equals the `ttnn` device id, and scripts hard-code "device 0 = e150". Nothing checks this. If enumeration order changes, every label, plot and conclusion silently swaps. `sorted()` is also lexicographic (`!10` < `!2`). | Verify via `dev.arch()` / core grid vs `tt_card_type` at start, and sort numerically. |
| 16 | M | `04_...py` (`min(temps)` in the print) | `min(temps)` / `max(temps)` raise `ValueError` on an empty list. Because the thermal flag is **sticky**, a trip during the e150 run makes the e75 loop skip entirely, `checkpoints` is empty, the script crashes, and `04_sdc_determinism_results.json` is never written. | Guard with `if temps`, and write partial results in a `finally`. |
| 17 | M | `01_...py` summary | `thermal_limit_c` is hard-coded to `72.0` in the JSON rather than read from the recorder. | Use `recorder.thermal_limit_c`. |
| 18 | M | `01_...py` | If the guard trips, later phases still run: `run_*_phase` loops exit instantly, then the script prints plausible-looking "0 GEMMs" lines and keeps sleeping through cooldowns. A trip should abort the whole experiment. | Raise on trip. |
| 19 | L | `01_...py` | `t_global_start` (perf_counter) is taken before `recorder.start()` resets its own t0, so the throughput CSV and telemetry CSV timelines are offset by a small amount. | Share one t0. |
| 20 | L | `01_...py` | Per-window throughput is computed from a window that is only checked after a whole batch plus sync, so windows are ≥ 2 s and slightly uneven. | Fine for plots, but note it. |
| 21 | L | `03_...py` | Power is sampled by calling `sample_device` (several sysfs reads) inside the hot dispatch loop after every 4-GEMM batch. It adds host overhead and double-counts the recorder's job. The recorder already samples at 4 Hz. | Average recorder rows for the config's time window. |
| 22 | L | `03_...py` | `PCC` and `rel_l2` are measured on a single un-repeated run, with no seeds varied, no distributions other than a scaled Gaussian. | Add repeats and varied distributions. |
| 23 | L | `02_...py` | H2D loop keeps `repeats` tensors resident, then all are deallocated after D2H. Fine at 32 MB × 3, but it perturbs allocator state between sizes, and the first measured H2D follows a warmup of a *different* allocation pattern. | Deallocate between phases or interleave. |
| 24 | L | `plot_results.py` | `float(r["temp_c"])` etc. raise on empty-string cells (the recorder writes `None` as ""), so a single missing sample crashes plot 01. Plot 01 also hard-codes `ylim(10, 38)` and plot 03 hard-codes `xlim`/`ylim` and annotation offsets, so new data outside those ranges is silently clipped. Plot 04 hard-codes `ylim(0.998, 1.0002)`, which would clip a real failure. | Filter blanks; derive limits from data. |
| 25 | L | `plot_results.py` plot 04 | `step` is defined inside the `for card` loop and reused for `ax2` correctly, but the green "exact" markers are drawn only for sampled points, so a bad checkpoint between samples is shown only by the separate red `x`. This is fine, but the legend has no entry for red `x`. | Add a legend entry. |
| 26 | L | repo | `__pycache__/` is untracked and `.gitignore`d. OK. No pinned requirements, no `run_all.sh`, no check that `../env.sh` was sourced. | Add a runner and a preflight. |

---

## 3. Methodology improvements (apply to the whole suite)

1. **Repeats and variance.** Every number in the README is a single trial. Run ≥ 5 repeats and report median and range, especially Exp 03 (8 s windows) and Exp 05 (tens of ms).
2. **Common thermal start.** Add `wait_until_below(temp, timeout)` between phases and configs so each starts from the same temperature. Randomize config order.
3. **Record AICLK in every experiment's result rows.** Exp 03's efficiency story depends on it.
4. **Report marginal, not board, power** (active − measured idle floor taken *after* device open).
5. **Log environment** into every JSON: PCIe link speed/width per card, driver/firmware versions, ambient proxy, git commit, `ttnn` version.
6. **Make the guard fail closed** (see #13/#14) and abort the experiment on a trip.
7. **Separate hypotheses from observations in the README.** Findings 6, 8 and 10 above are currently stated as facts.
8. **Sanity-check hardware claims with a probe**, not prose (link width, core grid, TDP).

## 4. README corrections to make

- Exp 01: AICLK ranges → 591–891 / 568–830 MHz; soften "chassis thermal coupling"; flag lockstep caveat on 96.3%; flag contaminated idle baseline.
- Exp 02: relabel "on-device compute" as latency-bound single-shot; mark the tilize explanation as a hypothesis (see test 06); drop "crosses from PCIe-bound to compute-bound" or state that it never does.
- Exp 03: remove "sweet spot" framing for `bf16/LoFi` until the fidelity-vs-accuracy inversion is explained (test 07); caveat efficiency comparisons (test 10).
- Exp 04: say the e75 was not cold-started; state that it is a self-consistency check.
- Exp 05: replace "balances stage compute" with the measured 1.2% difference; note the pipeline is serial; note the DP sweep is tens of ms.

## 5. Verified correct

- README arithmetic matches the data: 33.26 / 34.53 = 96.3%; 36.613 / 22.354 = 1.64×; 36.613 / (22.354 + 17.761) = 91.3%; bf16/LoFi power ratio 77.6/103.6 ≈ −25%; e75-vs-e150 efficiency ratios fall in +13%…+31%.
- SHA-256 over the `int16` view of the bf16 output is a valid raw-bit hash, and golden hashes do match across cards (`832c77c71a5144e9`).
- Zero mismatches / NaN in `04` data (3,263 and 2,682 checkpoints) is consistent with the JSON.
- Telemetry CSVs contain no blank cells, so the current plots are not affected by #24.

## 6. New tests (written, **not run**)

| Script | Targets finding(s) | Question |
|---|---|---|
| `06_pcie_layout_isolation.py` | 8, 9 | Is host tilize/untilize the bottleneck? Real link width/speed? True PCIe-bound vs compute-bound crossover with batched compute. |
| `07_accuracy_confound_isolation.py` | 6 | Does HiFi4 < LoFi accuracy survive when input dtype, output dtype, approx mode and reference are decoupled and repeated? |
| `08_free_running_dual_scaling.py` | 4, 3 | Real dual-card scaling with independent per-card threads vs lockstep, plus dispatch-batch amortization. |
| `09_overlapped_pipeline.py` | 1, 2 | Does an actually-overlapped micro-batch pipeline reward balanced placement? Clean stage-compute vs I/O split. |
| `10_idle_floor_and_marginal_efficiency.py` | 5, 7 | Idle floor after device open, marginal power, AICLK-aware efficiency with randomized order, repeats and common thermal start. |

Shared helpers live in `stress_common.py`. Every script uses a fail-closed thermal guard and a 72 °C limit. Run them one at a time, since they share the cards.
