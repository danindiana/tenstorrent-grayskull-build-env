# CLAR-Causal Round 3 — Adaptive Dual-Card Tenstorrent Grayskull Investigation (`HARDWARE-R3`)

## 1. Live Hardware Environment & Methodology (`CLAR-R3-08`)

Executed directly on physical **Tenstorrent Grayskull e150** (device 0, 108 worker cores @ 1202 MHz, PCIe Gen4×16, live active power `~51 W`) and **Tenstorrent Grayskull e75** (device 1, 72 worker cores @ 1000 MHz, PCIe Gen3×4 slot-limited, live active power `~33 W`) via single-process `ttnn.CreateDevices([0, 1])`, `enable_program_cache()`, `MathFidelity.HiFi4`, and **true non-blocking dual hardware command-queue overlap** (eliminating Python thread/GIL contention!).

Per `AUDIT-R3` (`HIGH-05`, `MED-06`):
- `W1_TinyExact_FP64` runs in **true `torch.float64`** with 8 untimed warmups + 32 timed iterations.
- `DUAL_ASYNC` includes **real amortized PCIe Callosum snapshot transfers** (`to_torch` + `from_torch` every 4 iterations) alongside non-blocking concurrent `e150` + `e75` execution.
- All board serial numbers are strictly redacted from logs and JSON telemetry.

## 2. Per-Workload Live Hardware Latency (ms, Warm Program Cache, `n = 20–32` Iters)

| Workload | Precision | Scheduler Choice | `CPU_ONLY` | `E150_ONLY` | `E75_ONLY` | `DUAL_SYNC` | `DUAL_BATCHED` | `DUAL_ASYNC` | `DUAL_ASYNC / E150` |
|---|---|---|---|---|---|---|---|---|---|
| `W1_TinyExact_FP64` (`D=256, B=32`) | `fp64` | **`CPU_ONLY`** | `0.257` | `0.143*` | `0.175*` | `0.332*` | `0.198*` | `0.172*` | `0.831×` *(dual loses!)* |
| `W2_Light_D1024` (`N_cf=12`) | `bf16` | **`E150_ONLY`** | `2.218` | **`0.567`** | `0.692` | `1.039` | `0.672` | `0.574` | `0.988×` *(e150 wins!)* |
| `W3_Moderate_D2048` (`N_cf=12`) | `bf16` | `E150_ONLY` | `11.440` | `2.355` | `2.993` | `3.173` | `1.984` | **`1.867`** | `1.261×` |
| `W4_HeavyBalanced` (`B=256, D=2048`) | `bf16` | **`DUAL_ASYNC`** | `129.254` | `11.524` | `14.280` | `15.592` | `8.099` | **`7.665`** | **`1.503×`** |
| `W5_HeavyLarge` (`B=256, D=3072`) | `bf16` | **`DUAL_ASYNC`** | `279.027` | `16.175` | `21.562` | `22.734` | `11.516` | **`10.659`** | **`1.517×`** |

*\*BF16 devices cannot satisfy W1's exact FP64 constraint (`MaxAbs = 0.080` vs FP64 `0.0`).*

## 3. Aggregate Mixed-Stream Comparison (Full Precision-Constrained vs. BF16-Eligible)

| Policy | Full Stream (`W1..W5`) Mean / p95 / Energy | BF16-Eligible (`W2..W5`) Mean / p95 / Energy | Speedup vs. `E150_ONLY` (`W1..W5`) |
|---|---|---|---|
| `CPU_ONLY` | `422.20 ms` / `428.43 ms` / `14776.9 mJ` | `421.94 ms` / `428.15 ms` / `14767.9 mJ` | `0.073×` |
| `E150_ONLY` | `30.76 ms` / `30.93 ms` / `1585.1 mJ` | `30.62 ms` / `30.78 ms` / `1577.8 mJ` | `1.000×` |
| `E75_ONLY` | `39.70 ms` / `40.07 ms` / **`1346.0 mJ`** | `39.53 ms` / `39.88 ms` / **`1340.3 mJ`** | `0.775×` *(Lowest Energy!)* |
| `DUAL_SYNC` | `42.87 ms` / `43.40 ms` / `3662.2 mJ` | `42.54 ms` / `43.01 ms` / `3634.2 mJ` | `0.718×` *(Always loses!)* |
| `DUAL_BATCHED` | `22.47 ms` / `26.02 ms` / `1918.4 mJ` | `22.27 ms` / `25.74 ms` / `1901.8 mJ` | `1.369×` |
| `DUAL_ASYNC` | `20.94 ms` / `25.80 ms` / `1787.7 mJ` | **`20.77 ms`** / `25.45 ms` / `1773.3 mJ` | `1.469×` *(Violates W1 FP64)* |
| **`ADAPTIVE_SCHEDULER`** | **`21.50 ms` / `25.65 ms` / `1726.2 mJ`** | `21.25 ms` / **`25.37 ms`** / `1717.2 mJ` | **`1.431×` (`17.05%` p95 cut!)** |

## 4. Multi-Metric Numerical + Behavioral Fidelity & Snapshot Staleness Guard

- **Why PCC Alone Is Insufficient (`MUT-R3-17`):** On `W5_HeavyLarge` (`D=3072`, `HiFi4`), `e150` achieves `PCC = 0.99882` and `Spearman = 0.99890`, **yet `MaxAbs = 0.330`, `RelL2 = 0.0717`, and `behavioral_action_agreement = 0.875`** (`12.5%` argmax decision flips on narrow logit margins!). This empirically confirms why CLAR routes exact-precision control and slow exponential decay to CPU FP64/FP32 while reserving BF16 Grayskull for high-throughput matrix projections.
- **`AsyncSnapshotGuard` (`MUT-R3-10`):** Across 9 injected proposals (`4` fresh `age <= 4`, `3` stale `age = 5, 8, 12`, `1` old `model_epoch`, `1` old `schema_ver`), the guard accepted `4/4` fresh updates and rejected **`5/5` (`100%`)** stale/mismatched updates with exact zero state corruption (`final_theta_l2 = 0.28284 == expected_clean_theta_l2 = 0.28284`).

![Live Dual-Card Grayskull Scheduling & Persistent Hermes Evaluation](diagrams/fig_r3_06_hardware_and_hermes.png)
