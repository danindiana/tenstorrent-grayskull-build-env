# Heterogeneous Grayskull Execution (`e150` + `e75` + CPU, Section 25)

**Status:** Confirmed experimental result (**Topology D `CPU CLAR-Plan + e150 LLM` RECOMMENDED**; dual-card concurrency provides negligible end-to-end gain `0.30%` at `+64.4%` board power -> **Section 33 stop condition honored**)  
**Implementation:** [`hardware/heterogeneous_r7.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/hardware/heterogeneous_r7.py)  
**Primary Results:** [`results/r7_hardware_topologies_confirm.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_hardware_topologies_confirm.json), [`diagrams/fig_r7_04_live_e150_longctx_and_hw.png`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/diagrams/fig_r7_04_live_e150_longctx_and_hw.png)

---

## 1. Physical Hardware Inventory & UMD Serialization Constraint

- **Device 0 (`/dev/tenstorrent/0`):** Tenstorrent Grayskull `e150` (`12×9 = 108` worker cores, `1202 MHz`, `8.0 GB` LPDDR4-3700, `PCIe Gen4 ×16`, `170 W` TDP, `tt-metal v0.55.0`).
- **Device 1 (`/dev/tenstorrent/1`):** Tenstorrent Grayskull `e75` (`11×8 = 88` worker cores, `1000 MHz`, `8.0 GB` LPDDR4X-3200, `56 W` TDP, `tt-metal v0.55.0`).
- **Host CPU:** AMD Ryzen 7 7700 (`8C/16T`, AVX-512 + AVX-512 BF16, `61.95 GB` RAM).
- **Critical Systems Constraint:** Opening `/dev/tenstorrent/0` and `/dev/tenstorrent/1` from two *separate* OS processes deadlocks the `tt-umd` driver. True dual-card concurrent execution requires single-process `ttnn.CreateDevices([0, 1])` dispatch.

---

## 2. Live Kernel & Executive Measurements (Untouched Confirm, `seed = 79101`)

Workload: Batched Class C prospective trajectory rollout (`B = 128` candidate plans, `D = 2048` features, `H = 8` rollout steps, `bfloat8_b` weights / `bfloat16` activations) plus live SQLite + `D = 16` hierarchical CLAR-Plan executive latency (`r7_hardware_topologies_confirm.json`):

| Measured Component | Latency (ms) | Speedup vs CPU FP32 | External Decision Regret | Live `tt-smi` Telemetry |
|---|---:|---:|---:|---|
| CPU CLAR-Plan executive (SQLite + `D=16` plan, live) | `9.568` | — | `0.0` (Class A exact) | CPU |
| CPU FP64 trajectory reference | `28.694` | `0.341×` | `0.000000` (reference) | CPU |
| CPU FP32 trajectory rollout | `9.777` | `1.000×` | `0.000000` | CPU |
| **Grayskull `e150` trajectory rollout (live)** | **`2.122`** | **`4.608×`** (`13.52×` vs FP64) | **`0.000445`** | `44.0 W`, `31.8°C` |
| **Grayskull `e75` trajectory rollout (live)** | **`2.375`** | **`4.116×`** (`12.08×` vs FP64) | **`0.000445`** | `28.0 W`, `46.3°C` |
| **Single-process Dual Lockstep `e150 + e75` (live)** | **`2.518`** | `1.786×` dual overlap eff. | `0.000445` | `45.0 W` (`31.6°C`) + `29.0 W` (`47.1°C`) = **`74.0 W`** |

**Measured LLM Turn Reference Components (`256`-tok prefill + `20`-tok decode, `qwen3:4b-q4_K_M`, `bfp8`, verified benchmark artifacts):**
- `e150` native `ttnn` (`e150_qwen3_benchmark.json`): **`3,230.06 ms`** (`210.46 ms` prefill + `20 × 150.98 ms` decode)
- `e75` native `ttnn` (`e75_qwen3_benchmark.json`): **`4,815.87 ms`** (`309.87 ms` prefill + `20 × 225.30 ms` decode)
- CPU Ollama (`e150_qwen3_benchmark.json` comparison): **`12,226.55 ms`** (`30.11 tok/s` prefill + `5.37 tok/s` decode)

---

## 3. End-to-End Topology Comparison (Topologies A, B, C, D)

Combining live-measured executive/kernel timings and live `tt-smi` power with verified LLM turn latencies (`LOW-L1` explicitly labels analytical overlap projections):

| Topology | Placement | End-to-End Turn (ms) | Accelerator Power (W) | Projection Type | Verdict |
|---|---|---:|---:|---|---|
| **Topology A** | CPU exec + `e150` LLM + `e75` traj | `3,239.63` | `74.0` | `analytical_overlap_from_measured_components` | Only `9.77 ms` (`0.30%`) faster than D at `+29 W` (`+64.4%`) power |
| **Topology B** | CPU exec + `e75` LLM + `e150` traj | `4,825.44` | `74.0` | `analytical_overlap_from_measured_components` | `1.49×` slower than A/D (LLM decode dominates!) |
| **Topology C** | CPU LLM + Dual GS planner | `12,238.64` | `74.0` | `analytical_sum_from_measured_components` | `3.77×` slower — catastrophic inversion |
| **Topology D (RECOMMENDED)** | **CPU CLAR-Plan + CPU FP32 rollout + `e150` LLM** | **`3,249.40`** | **`45.0`** | `live_single_card_sum_from_measured_components` | **Best efficiency: `99.70%` of Topology A speed, `-39.2%` board power, zero dual-UMD risk** |

---

## 4. Scientific Stop Condition & Hardware Recommendation

1. **Kernel-level Class C Grayskull speedup is real (`4.61×` on `e150`, `4.12×` on `e75`) with tiny behavioral regret (`0.000445`)**, confirming Round 6's behavioral numerical fidelity finding on prospective trajectory rollouts.
2. **HOWEVER, Amdahl's Law dominates complete agent workflows:** LLM decode on `e150` takes `3,230.06 ms` (`99.4%` of turn latency), whereas CPU CLAR-Plan executive (`9.568 ms`) plus CPU FP32 rollout (`9.777 ms`) takes only **`19.345 ms`** total (`0.60%` of turn latency!).
3. **Section 33 Stop Condition Honored:** Offloading `9.78 ms` of rollout math to `e75` in Topology A saves only **`9.77 ms` (`0.30%`)** end-to-end while adding **`+29.0 W`** board power (`45 W -> 74 W`) and requiring single-process dual-card UMD orchestration. Therefore, **Topology D (`CPU CLAR-Plan executive + single Grayskull e150 for LLM inference`) is the recommended production topology** unless batched candidate planning scales by $\ge 50\times$ (e.g., $B \ge 4096$ deep rollouts per turn).
4. **Protocol Chronology Note:** Before running `--mode hardware`, a non-scientific JSON key lookup typo (`e150_bench["models"]` -> `e150_bench["throughput_and_power"]`) in `hardware/heterogeneous_r7.py` raised `KeyError` prior to opening devices; the key lookup was fixed, manifest re-frozen to `e8f547204e2abed9...`, `34/34` tests verified, and `--mode hardware` executed once cleanly. Neither `r7_core_confirm.json` nor `r7_live_e150_confirm.json` was altered or rerun.
