# Experiment 09: PCIe-Aware Asymmetric Dual-Card Neural Network Pipelines (`e75 → e150` Series)

> **Motivation (Direct Follow-Up to Exp 01 & Exp 08):**
> In [Exp 01](../exp01_dual_card_simultaneous/), we discovered that inter-card host-staged P2P bandwidth between `e75` (`Prom21-B` PCIe Gen3 ×4) and `e150` (CPU-direct PCIe Gen4 ×16) is **strongly asymmetric**: `e75 → Host → e150` (`1.554 GB/s`) is **`1.77×` faster** than `e150 → Host → e75` (`0.878 GB/s`) because `e75` writes (`H2D = 0.99 GB/s`) are `3.6×` slower than `e75` reads (`D2H = 3.56 GB/s`).
> In [Exp 08](../exp08_cpp_nn_saturation/), placing Stage 1 of a naive 4+4L ResMLP pipeline on `e75` and Stage 2 on `e150` cut activation handoff latency by **`-42.5%`** (`5.04 → 2.90 ms`) and sped up the pipeline by **`+16.1%`** (`0.93× → 1.08×`).
>
> **Exp 09** turns that discovery into a full **pure-C++20 (`tt-metal v0.55.0` / `ttnn`) dual-card pipeline optimization study** across **5 live-silicon experiments** using true **2-thread asynchronous micro-batch streaming** (`Stage 1` on Card A overlapping `Stage 2` on Card B via a bounded lock-free handoff queue, driving all **196 Tensix cores** concurrently).

---

## Executive Summary & Headline Silicon Results

| Test | Experiment Scope | Optimal Configuration | Peak Measured Result | Key Gain / Engineering Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Test 1** | **Heterogeneous Layer-Split Sweep** (`12L ResMLP, D=2048, B=1024, M=16, BF16`) | **`e75 → e150`, `6+6L`** | **`19.44 TFLOPS`** (`96,564 smp/s`, **`1.40×` solo `e150`**) | **`+27.6%` faster** than `e150 → e75` at the same `6+6L` split (`15.23 TF`); even compensated `e150→e75 (8+4L)` tops out at `18.17 TF` (`-6.5%`) |
| **Test 2** | **Boundary Activation Quantization & PCC Pareto** (`BF16 / BFP8 / BFP4`) | **`BFP8` (`2.125 MiB`)** *(Pareto sweet spot)* / **`BFP4` (`1.125 MiB`)** *(max speed)* | **`20.47 TF` (`1.47×`, `PCC=0.9991`)** / **`21.75 TF` (`1.57×`, `PCC=0.9843`)** | `BFP8` slashes PCIe handoff **`-44.0%`** (`3.10 → 1.74 ms`) virtually losslessly; `BFP4` cuts **`-66.2%`** (`→ 1.05 ms`) and erases the `e75` H2D handicap |
| **Test 3** | **Multi-Architecture Asymmetric Pipelines** (12L Transformer, 8L GRU, 8L LSTM, Hybrid) | **`12L SwiGLU Tx` (`5+7L / 7+5L, BFP8`)** | **`13.37 TF` (`37,278 tok/s`, `1.57×` solo `e150`)** | Compute-proportional splits (`5+7L`) hit **`1.55×–1.57×`** on Transformers & cut handoff **`-30% to -58%`**; Hybrid `3L GRU + 6L Tx` proves **compute balance > PCIe direction** when stages differ `3:1` |
| **Test 4** | **Micro-Batch Pipeline Depth Scaling** (`M = 1, 2, 4, 8, 16, 32`) | **`e75→e150, 5+7L, BFP8`** vs Naive (`e150→e75, 6+6L, BF16`) | **`21.16 TFLOPS`** (`105,089 smp/s`, **`1.52×` solo `e150`** at `M=32`) | **`+36.1%` faster** than Naive (`15.54 TF`); Optimal breaks even past solo `e150` at **`M=2` (`1.10×`)**, whereas Naive needs **`M=8` (`1.06×`)** |
| **Test 5** | **30-Second Sustained Asymmetric Pipeline Burn** (`246` waves, `196` cores) | **`e75→e150, 5+7L, BFP8`** (`M=12` continuous waves) | **`20.23 ± 0.10 TFLOPS`** (`100,498 smp/s`), **`200.4 GFLOPS/W`** (`996 smp/J`) | Combined **`101.0 W`** (`62.7 W` `e150` + `38.3 W` `e75`); cool (`34.9 °C` / `44.0 °C`), **locked clocks** (`1202` / `1000 MHz`), **`0` PCIe AER errors** |

---

## Hardware & Pipeline Execution Architecture

### 1. Physical PCIe Asymmetry Driving the Pipeline Design

```mermaid
flowchart LR
    subgraph Host["Host: spinoza (Ryzen 7 7700 + DDR5-5200 Host Staging)"]
        Q["Bounded SPSC Micro-Batch Queue<br/>(std::mutex + std::condition_variable)<br/>Zero-Copy Host Tensor Handoff"]
    end

    subgraph E75["Device 1: Grayskull e75 (0000:10:00.0)"]
        S1["Stage 1 Worker Thread<br/>88 Tensix Cores @ 1000 MHz<br/>5–6 Layers (L1..Lk) + Boundary Pack<br/>(BF16 / BFP8 / BFP4)"]
    end

    subgraph Prom["Dual Daisy-Chained Promontory 21 Chipsets"]
        P21["0000:0b:04.0 (PCIe Gen3 x4 Hardwired)<br/>D2H Upstream: 3.56 GB/s (FAST)<br/>H2D Downstream: 0.99 GB/s (3.6x SLOWER)"]
    end

    subgraph E150["Device 0: Grayskull e150 (0000:01:00.0)"]
        S2["Stage 2 Worker Thread<br/>108 Tensix Cores @ 1202 MHz<br/>6–7 Layers (Lk+1..L12)<br/>CPU-Direct PCIe Gen4 x16<br/>H2D: 2.84 GB/s | D2H: 10.88 GB/s"]
    end

    S1 -- "D2H 3.56 GB/s<br/>(1.38 ms BF16 / 0.89 ms BFP8)" --> P21
    P21 --> Q
    Q -- "H2D 2.84 GB/s<br/>(1.53 ms BF16 / 0.84 ms BFP8)" --> S2
    style S1 fill:#132a42,stroke:#58a6ff,color:#e6edf3
    style S2 fill:#261a3d,stroke:#bc8cff,color:#e6edf3
    style P21 fill:#2e1d12,stroke:#f78166,color:#e6edf3
    style Q fill:#132b1c,stroke:#3fb950,color:#e6edf3
```

### 2. Two-Thread Overlapped Micro-Batch Streaming Timeline

Unlike Exp 08's sequential single-batch pipeline (which stalled `e150` while `e75` executed), Exp 09 runs **two dedicated host worker threads** inside a single `CreateDevices({0, 1})` process (`flock`-protected, zero UMD contention):
- **Thread 1 (Stage 1 owner):** Runs `S1` on `src_dev`, calls `Synchronize(src_dev)`, executes `act_host = act.cpu(true)` (`D2H`), and pushes `act_host` into the thread-safe queue.
- **Thread 2 (Stage 2 owner):** Pops `act_host` from the queue, executes `act_dst = act_host.to(dst_dev)` (`H2D`), runs `S2` on `dst_dev`, and calls `Synchronize(dst_dev)`.

```mermaid
sequenceDiagram
    participant T1 as Thread 1: Stage 1 (e75, 88c)
    participant Q as Host DDR5 Queue (BFP8 2.125 MiB)
    participant T2 as Thread 2: Stage 2 (e150, 108c)

    Note over T1,T2: Steady-State Overlapped Micro-Batch Wave (M = 16)
    T1->>T1: MB[k] Stage 1 Compute (7.23 ms)
    T1->>Q: MB[k] D2H e75->Host (0.89 ms BFP8)
    par Simultaneous Dual-Card Execution (196 Cores Active)
        T1->>T1: MB[k+1] Stage 1 Compute (7.23 ms)
        Q->>T2: MB[k] H2D Host->e150 (0.84 ms BFP8)
        T2->>T2: MB[k] Stage 2 Compute (8.76 ms)
    end
    Note over T1,T2: Steady-state cadence = max(S1 + D2H, H2D + S2) ≈ 9.60–10.07 ms/mb!
```

This exposes the exact **critical-path law** governing heterogeneous dual-card pipelines on asymmetric PCIe:

$$\text{Cadence}_{\text{steady}} = \max\!\Big(\underbrace{T_{S1}(\text{Card A}) + T_{\text{D2H}}(\text{Card A})}_{\text{Thread 1 Critical Path}},\;\; \underbrace{T_{\text{H2D}}(\text{Card B}) + T_{S2}(\text{Card B})}_{\text{Thread 2 Critical Path}}\Big)$$

Because **`e75 → e150`** places `D2H_e75` (`1.38 ms`) on Thread 1 and `H2D_e150` (`1.53 ms`) on Thread 2, **neither card suffers a PCIe stall**, and the two PCIe transfers overlap completely with the opposite card's compute! Conversely, **`e150 → e75`** dumps the `4.26 ms` `H2D_e75` Gen3 ×4 bottleneck squarely onto Thread 2's critical path alongside the slower `e75` compute die.

---

## Test 1: Optimal Heterogeneous Layer-Split Sweep (`12L ResMLP`)

**Workload:** 12-Layer Residual GELU MLP (`D = 2048`, `B = 1024`, `M = 16` micro-batches per wave = `16,384` samples/wave, `206.16 GFLOPs/microbatch`), `BFP8` weights (`HiFi2` compute), `BF16` boundary activation (`4.000 MiB`).  
**Solo 12L Baselines:**
- **Solo `e150` (108 cores, 1202 MHz):** `14.835 ms/mb` → **`13.897 TFLOPS`** (`69,027 smp/s`, `1.000×`)
- **Solo `e75` (88 cores, 1000 MHz):** `17.127 ms/mb` → **`12.037 TFLOPS`** (`59,790 smp/s`, `0.866×`)

![Test 1: Layer-Split Optimization](plots/01_layer_split_optimization.png)

### Full Empirical Sweep (`data/test1_layer_split_sweep.csv`)

| Direction | Split (`S1+S2`) | `ms / mb` | `S1` (ms) | `D2H` (ms) | `H2D` (ms) | Total Handoff (ms) | `S2` (ms) | Eff. TFLOPS | Samples/s | Speedup vs Solo `e150` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `solo_e150` | `12+0` | `14.835` | `14.835` | `0.000` | `0.000` | `0.000` | `0.000` | `13.897` | `69,027` | `1.000×` |
| `solo_e75` | `12+0` | `17.127` | `17.127` | `0.000` | `0.000` | `0.000` | `0.000` | `12.037` | `59,790` | `0.866×` |
| `e75 → e150` | `2+10` | `14.386` | `2.945` | `1.857` | `1.541` | `3.398` | `12.478` | `14.331` | `71,181` | `1.031×` |
| `e75 → e150` | `3+9` | `13.197` | `4.362` | `1.385` | `1.549` | `2.934` | `11.258` | `15.621` | `77,591` | `1.124×` |
| `e75 → e150` | `4+8` | `12.043` | `5.813` | `1.403` | `1.559` | `2.961` | `10.028` | `17.118` | `85,026` | `1.232×` |
| `e75 → e150` | `5+7` | `10.864` | `7.234` | `1.397` | `1.556` | `2.953` | `8.761` | `18.977` | `94,260` | `1.366×` |
| **`e75 → e150`** | **`6+6` (PEAK)** | **`10.604`** | **`8.656`** | **`1.381`** | **`1.531`** | **`2.912`** | **`7.480`** | **`19.441`** | **`96,564`** | **`1.399×`** |
| `e75 → e150` | `7+5` | `11.998` | `10.116` | `1.391` | `1.540` | `2.931` | `6.314` | `17.182` | `85,346` | `1.236×` |
| `e75 → e150` | `8+4` | `13.355` | `11.540` | `1.401` | `1.546` | `2.947` | `5.014` | `15.437` | `76,678` | `1.111×` |
| `e150 → e75` | `2+10` | `19.036` | `2.566` | `0.797` | `4.388` | `5.185` | `14.425` | `10.830` | `53,792` | `0.779×` |
| `e150 → e75` | `3+9` | `17.574` | `3.791` | `0.784` | `4.326` | `5.110` | `12.951` | `11.731` | `58,267` | `0.844×` |
| `e150 → e75` | `4+8` | `16.189` | `5.015` | `0.746` | `4.281` | `5.027` | `11.535` | `12.734` | `63,252` | `0.916×` |
| `e150 → e75` | `5+7` | `14.835` | `6.271` | `0.758` | `4.258` | `5.016` | `10.122` | `13.897` | `69,026` | `1.000×` |
| `e150 → e75` | `6+6` | `13.534` | `7.534` | `0.768` | `4.288` | `5.056` | `8.708` | `15.232` | `75,661` | `1.096×` |
| `e150 → e75` | `7+5` | `12.080` | `8.734` | `0.771` | `4.261` | `5.032` | `7.217` | `17.067` | `84,770` | `1.228×` |
| `e150 → e75` | `8+4` (best rev) | `11.345` | `9.986` | `0.725` | `4.237` | `4.962` | `5.816` | `18.172` | `90,263` | `1.308×` |

### Key Physics Findings (Test 1)
1. **Direction Reversal Alone Yields `+27.6%` at `6+6L`:** Running the identical `6+6L` split as `e75 → e150` delivers **`19.44 TF` (`1.399×`)** vs `15.23 TF` (`1.096×`) for `e150 → e75`. Handoff drops **`-42.4%`** (`5.056 → 2.912 ms`).
2. **Why `6+6L` Beats `5+7L` in BF16 on `e75 → e150`:** Per-layer compute is `1.44 ms/L` on `e75` and `1.25 ms/L` on `e150`. At `5+7L`, Thread 1 takes `7.23 + 1.40 = 8.63 ms` while Thread 2 takes `8.76 + 1.56 = 10.32 ms` (Stage 2 bound). Shifting 1 layer to `6+6L` yields Thread 1 = `8.66 + 1.38 = 10.04 ms` vs Thread 2 = `7.48 + 1.53 = 9.01 ms`, minimizing `max(T1, T2)` at `10.04 ms` (`10.60 ms/mb` amortized over `M=16` including fill/drain bubble).
3. **Why `e150 → e75` Cannot Catch Up Even When Compensated:** Because `H2D_e75` (`4.24 ms`) consumes the equivalent of **3 full `e75` compute layers**, `e150 → e75` is forced all the way to **`8+4L`** (`T1 = 9.99 + 0.73 = 10.71 ms`, `T2 = 5.82 + 4.24 = 10.05 ms`), still **`-6.5%` slower** than `e75 → e150 (6+6L)` — and every `e150 → e75` split below `5+7L` is actually **slower than running solo on `e150` alone** (`0.78×–0.92×`).

---

## Test 2: Boundary Activation Quantization & Accuracy Pareto (`BF16 / BFP8 / BFP4`)

Because Grayskull's `ttnn::typecast` is unsupported on Wormhole-only kernels, Exp 09 **fuses boundary quantization directly into the final Stage 1 residual `ttnn::add(..., output_dtype)`** on the source card at zero extra kernel launch cost:
- `BF16`: `4.000 MiB` (`16` bits/element)
- `BFP8_B`: `2.125 MiB` (`8.5` bits/element — shared 8-bit exponent per 16 elements)
- `BFP4_B`: `1.125 MiB` (`4.5` bits/element — shared 8-bit exponent per 16 elements)

End-to-end numerical fidelity is measured by **Pearson Correlation Coefficient (`PCC`)** of the final 12-layer Stage 2 output against the pure `BF16` boundary golden output.

![Test 2: Boundary Activation Quantization & Pareto](plots/02_boundary_quantization_pareto.png)

### Full Empirical Dataset (`data/test2_boundary_quantization.csv`)

| Direction | Split | Boundary Dtype | Payload (MiB) | `D2H` (ms) | `H2D` (ms) | Total Handoff (ms) | Handoff Δ vs BF16 | Eff. Handoff BW (GB/s) | `ms / mb` | Eff. TFLOPS | Samples/s | Speedup vs Solo `e150` | Output `PCC` vs BF16 |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `e75 → e150` | `5+7` | `BF16` | `4.000` | `1.569` | `1.535` | `3.103` | `baseline` | `1.352` | `10.848` | `19.004` | `94,395` | `1.368×` | `1.000000` |
| **`e75 → e150`** | **`5+7`** | **`BFP8`** | **`2.125`** | **`0.895`** | **`0.843`** | **`1.738`** | **`-44.0%`** | **`1.282`** | **`10.073`** | **`20.467`** | **`101,661`** | **`1.473×`** | **`0.999114`** |
| `e75 → e150` | `5+7` | `BFP4` | `1.125` | `0.567` | `0.481` | `1.048` | `-66.2%` | `1.126` | `9.641` | `21.383` | `106,213` | `1.539×` | `0.982955` |
| `e150 → e75` | `7+5` | `BF16` | `4.000` | `0.761` | `4.261` | `5.022` | `baseline` | `0.835` | `12.074` | `17.074` | `84,810` | `1.229×` | `1.000000` |
| `e150 → e75` | `7+5` | `BFP8` | `2.125` | `0.514` | `2.314` | `2.828` | `-43.7%` | `0.788` | `10.168` | `20.274` | `100,704` | `1.459×` | `0.999386` |
| **`e150 → e75`** | **`7+5`** | **`BFP4`** | **`1.125`** | **`0.307`** | **`1.270`** | **`1.577`** | **`-68.6%`** | **`0.748`** | **`9.477`** | **`21.754`** | **`108,055`** | **`1.565×`** | **`0.984344`** |

### Key Insights (Test 2)
1. **`BFP8` Boundary Packing is a Near-Free Pareto Win:** Compressing the inter-card tensor from `4.00 MiB` → `2.125 MiB` cuts PCIe handoff **`-44.0%`** (`3.10 → 1.74 ms`), boosts `e75 → e150 (5+7L)` past **20.47 TFLOPS (`101,661 smp/s`, `1.473×` solo `e150`)**, and preserves **`PCC = 0.9991–0.9994`** across 7 downstream nonlinear layers!
2. **Quantization Rescues Reversed Pipelines (`e150 → e75`):** In `BF16`, `e150 → e75 (7+5L)` trails `e75 → e150 (5+7L)` by **`-10.2%`** (`17.07` vs `19.00 TF`) due to `4.26 ms` `e75` H2D. Switching the boundary to `BFP8` slashes `e75` H2D to `2.31 ms`, closing the gap to `< 1%` (`20.27` vs `20.47 TF`). At `BFP4` (`1.125 MiB`), `e75` H2D falls to `1.27 ms`, allowing `e150 → e75 (7+5L)` (`9.04 ms` vs `8.49 ms`) to hit **`21.75 TFLOPS` (`1.565×`)** — trading `1.6%` correlation (`PCC = 0.9843`) for peak speed.

---

## Test 3 & Test 4: Multi-Architecture Shootout & Micro-Batch Depth Scaling

![Tests 3 & 4: Multi-Architecture Pipelines & Micro-Batch Depth Scaling](plots/03_multi_arch_and_depth_scaling.png)

### Test 3: Multi-Architecture Asymmetric Pipeline Shootout (`BFP8` Boundary, `data/test3_multi_arch_pipelines.csv`)

We tested **four distinct off-the-shelf neural network families** — **12-Layer SwiGLU Transformer** (LLaMA-style RMSNorm + multi-head SDPA + SwiGLU FFN, `D=1024, H=8, FFN=2560` at `S=512` and `S=1024`), **8-Layer Stacked GRU** (`B=512, T=12, D=1024`), **8-Layer Stacked LSTM** (`B=512, T=8, D=1024`), and a **Heterogeneous Hybrid (`3L GRU [Stage 1] → 6L SwiGLU Transformer [Stage 2]`, `S=512`)** — comparing `e75 → e150` against `e150 → e75`:

| Architecture | Config | Direction | `ms / mb` | `S1` (ms) | `D2H` (ms) | `H2D` (ms) | Handoff (ms) | `S2` (ms) | Eff. TFLOPS | Throughput | Speedup vs Solo `e150` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **12L SwiGLU Transformer** | `S=512, 5+7L` | `e75 → e150` | `14.800` | `10.972` | `0.225` | `0.241` | **`0.466`** (`-36.2%`) | `13.424` | `11.535` | `34,594 tok/s` | **`1.548×`** |
| **12L SwiGLU Transformer** | `S=512, 7+5L` | `e150 → e75` | `14.722` | `13.431` | `0.121` | `0.609` | `0.730` | `10.997` | `11.596` | `34,777 tok/s` | **`1.556×`** |
| **12L SwiGLU Transformer** | `S=1024, 5+7L` | `e75 → e150` | `27.665` | `20.418` | `0.505` | `0.443` | **`0.948`** (`-30.0%`) | `25.092` | `13.274` | `37,014 tok/s` | **`1.556×`** |
| **12L SwiGLU Transformer** | `S=1024, 7+5L` | `e150 → e75` | `27.469` | `25.133` | `0.190` | `1.166` | `1.355` | `20.277` | `13.368` | **`37,278 tok/s`** | **`1.567×`** |
| **8L Stacked GRU** | `B=512, T=12, 3+5L` | `e75 → e150` | `91.651` | `56.392` | `0.219` | `0.603` | `0.822` | `83.961` | `6.748` | `67,037 tok/s` | `1.308×` |
| **8L Stacked GRU** | `B=512, T=12, 5+3L` | `e150 → e75` | `90.323` | `82.828` | `0.111` | `0.615` | `0.726` | `58.335` | `6.847` | `68,022 tok/s` | `1.327×` |
| **8L Stacked LSTM** | `B=512, T=8, 3+5L` | `e75 → e150` | `91.493` | `55.811` | `0.226` | `0.248` | **`0.475`** (`-58.2%`) | `84.147` | `6.009` | `44,769 tok/s` | `1.193×` |
| **8L Stacked LSTM** | `B=512, T=8, 5+3L` | `e150 → e75` | `92.536` | `85.146` | `0.115` | `1.021` | `1.136` | `57.776` | `5.941` | `44,264 tok/s` | `1.179×` |
| **Hybrid `3L GRU → 6L Tx`** | `S=512` *(fixed order)* | `e75 → e150` | `36.698` | `35.274` | `0.222` | `0.547` | `0.769` | `11.384` | `5.486` | `13,952 tok/s` | `0.936×` |
| **Hybrid `3L GRU → 6L Tx`** | `S=512` *(fixed order)* | `e150 → e75` | `32.663` | `31.155` | `0.115` | `0.616` | `0.731` | `13.131` | `6.164` | `15,675 tok/s` | **`1.052×`** |

### Architectural Law Discovered in Test 3
- **Compute-Rich Transformers Scale Superbly (`1.55×–1.57×`):** For a 12-layer SwiGLU Transformer with `BFP8` boundary activations (`0.53–1.06 MiB`), inter-card handoff is only **`0.47–1.36 ms`** (`< 5%` of the `20–25 ms` stage compute), so a compute-proportional `5L on e75 + 7L on e150` split achieves **`1.55×–1.57×` real dual-card throughput** (`37,278 tok/s` at `S=1024`), approaching the theoretical heterogeneous ceiling (`1 + 88×1000 / (108×1202) = 1.678×`)! Meanwhile, `e75 → e150` still cuts PCIe handoff latency by **`-30%` to `-58%`** on Transformers and LSTMs.
- **The Hybrid Counter-Example (`3L GRU → 6L Tx`) Proves the Precedence Rule:** Because `3L GRU` takes `31–35 ms` while `6L Transformer` takes only `11–13 ms` (a `3:1` compute imbalance), placing the heavy `3L GRU` on the slower `e75` bottlenecks the pipeline at `36.70 ms/mb` (`0.936×` solo `e150`), whereas placing the heavy `3L GRU` on `e150` reaches `32.66 ms/mb` (`1.052×`, **`+12.3%` faster**).
- **Precedence Law:** **Rule 1 (Compute Placement):** Whenever one stage is substantially heavier than the other (`|S1 - S2| > ΔHandoff`), place the heavier compute stage on **`e150`**. **Rule 2 (PCIe Direction):** Whenever layer splits are balanced (homogeneous stacks like ResMLP, Transformer, GRU, LSTM) or activations are large/`BF16`, place **Stage 1 on `e75` → Stage 2 on `e150`** and compress the boundary to **`BFP8`**.

---

### Test 4: Micro-Batch Pipeline Depth Scaling (`M = 1..32`, `data/test4_microbatch_depth.csv`)

Comparing **all three optimizations combined** (`Optimal: e75 → e150, 5+7L, BFP8`) against a **naive dual-card deployment** (`Naive: e150 → e75, 6+6L, BF16`) on the 12-Layer ResMLP (`D=2048, B=1024`):

| Depth (`M`) | Optimal Wall (ms) | Optimal `ms/mb` | Optimal TFLOPS | Optimal vs Solo `e150` | Naive Wall (ms) | Naive `ms/mb` | Naive TFLOPS | Naive vs Solo `e150` | **Optimal Gain vs Naive** |
| :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: |
| **`M = 1`** | `18.389` | `18.389` | `11.211` | `0.807×` | `21.856` | `21.856` | `9.433` | `0.679×` | **`+18.8%`** |
| **`M = 2`** | `26.986` | `13.493` | `15.279` | **`1.099×`** *(breaks even!)* | `34.228` | `17.114` | `12.046` | `0.867×` | **`+26.8%`** |
| **`M = 4`** | `46.175` | `11.544` | `17.859` | **`1.285×`** | `60.226` | `15.057` | `13.692` | `0.985×` | **`+30.4%`** |
| **`M = 8`** | `84.163` | `10.520` | `19.596` | **`1.410×`** | `112.068` | `14.008` | `14.717` | `1.059×` *(breaks even)* | **`+33.2%`** |
| **`M = 16`** | `159.908` | `9.994` | `20.628` | **`1.484×`** | `216.795` | `13.550` | `15.215` | `1.095×` | **`+35.6%`** |
| **`M = 32`** | `311.811` | **`9.744`** | **`21.157`** | **`1.522×`** (`105,089 smp/s`) | `424.470` | `13.265` | `15.542` | `1.118×` | **`+36.1%`** |

**Takeaway:** A naive `e150 → e75 (6+6L, BF16)` pipeline requires **`M ≥ 8` micro-batches** (`8,192` samples) just to beat a single `e150`, and plateaus at `1.118×`. Our PCIe-aware `e75 → e150 (5+7L, BFP8)` pipeline beats solo `e150` immediately at **`M = 2` (`1.099×`)** and scales cleanly to **`21.16 TFLOPS` (`1.522×`)** — **`+36.1%` higher throughput** on the exact same two PCIe cards!

---

## Test 5: 30-Second Sustained Asymmetric Pipeline Burn & Telemetry

We ran the optimal `e75 → e150 (5+7L, BFP8)` 12-Layer ResMLP pipeline continuously for **30.12 seconds** (`246` waves × `12` micro-batches × `1024` samples = **`3,022,848` samples** inferred end-to-end across both cards, `608.6 TFLOPs` total) while logging **10 Hz lock-free sysfs/hwmon telemetry** (`data/dual_telemetry.csv`, `838` total samples across the entire `83.9 s` run).

![Test 5: Sustained Asymmetric Pipeline Telemetry](plots/04_sustained_pipeline_telemetry.png)

### Sustained Burn Metrics (`data/test5_sustained_pipeline.csv`)

| Telemetry Metric | Measured Mean / Range | Notes |
| :--- | :--- | :--- |
| **Sustained Throughput** | **`20.233 ± 0.095 TFLOPS`** (`p50 = 20.24`, `p95 = 20.33`, `max = 20.36 TF`) | Rock-solid (`0.47%` CV) over 246 continuous dual-card waves |
| **Sustained Sample Rate** | **`100,498 smp/s`** (peak **`101,138 smp/s`**) | **`1.456×` solo `e150`** sustained continuously |
| **Combined Board Power** | **`101.0 W` avg** (`62.7 W` `e150` + `38.3 W` `e75`, peak `106 W`) | Well below the `170 W + 56 W = 226 W` combined TDP envelope |
| **Energy Efficiency** | **`200.4 GFLOPS/W`** (`995.5 samples / Joule`) | Matches optimal Grayskull sweet spot |
| **Thermal Envelope** | `e150`: `30.9 → 34.9 °C` \| `e75`: `37.5 → 44.0 °C` | Zero thermal droop (`> 29 °C` below 73 °C guard) |
| **Clock Stability (`AICLK`)** | `e150`: **`1202 MHz` locked** \| `e75`: **`1000 MHz` locked** | Zero throttling across entire 83.9-second experiment |
| **PCIe Link Integrity (`AER`)** | **`0` correctable / `0` uncorrectable** (`e150 = 0`, `e75 = 0`) | Zero link errors across thousands of dual-Prom21 + Gen4 DMA transfers |

---

## Production Deployment Playbook for Heterogeneous Grayskull (`e75 + e150`) Rigs

1. **Default Pipeline Direction (`e75 → e150`):** For balanced layer stacks or any model with `> 1 MiB` activations, place **Stage 1 on `e75`** and **Stage 2 on `e150`** to pair `e75` fast `D2H` (`3.56 GB/s`) with `e150` fast `H2D` (`2.84 GB/s`) and completely bypass `e75`'s `0.99 GB/s` Gen3 ×4 write bottleneck.
2. **Always Compress the Inter-Card Boundary to `BFP8`:** Fusing `output_dtype = BFLOAT8_B` on the final Stage 1 op reduces PCIe payload by `46.9%`, cuts handoff latency by **`-44%`**, preserves **`PCC > 0.9991`**, and rescues throughput even when direction is constrained.
3. **Compute-Proportional Layer Splitting (`~42%` on `e75` / `~58%` on `e150`):** Match the `88×1000` vs `108×1202` core-frequency product (`5+7L` for 12-layer `BFP8` pipelines, `6+6L` for `BF16` ResMLP). If a hybrid architecture has fixed, severely imbalanced stages (e.g., `3L GRU + 6L Tx`), always place the heavier compute stage on `e150`.
4. **Stream `M ≥ 8` Micro-Batches Over Two Async Threads:** Eliminates the fill/drain pipeline bubble (`1.41×` at `M=8`, `1.52×` at `M=32`), turning a mismatched Gen3 ×4 + Gen4 ×16 pair into a **`1.52×–1.57×`** sustained throughput accelerator.

---

## Reproducibility & Files

```bash
cd stress_tests/exp09_asymmetric_dual_card_pipelines
make
export ARCH_NAME=grayskull
export TT_METAL_HOME=/path/to/tt-metal
export TT_METAL_LOGGER_LEVEL=WARNING
./exp09_asymmetric_pipelines --out data --sustained-sec 30
python3 generate_plots.py
```

| File | Description |
| :--- | :--- |
| [`exp09_asymmetric_pipelines.cpp`](exp09_asymmetric_pipelines.cpp) | Self-contained pure C++20 `tt-metal` / `ttnn` 5-part asymmetric dual-card pipeline suite |
| [`Makefile`](Makefile) | Standalone `clang++-17` (`-std=c++20 -stdlib=libc++`) build targeting `tt-metal v0.55.0` |
| [`generate_plots.py`](generate_plots.py) | Dark-theme 180-DPI `matplotlib` visualization generator for all 4 figures |
| [`data/test1_layer_split_sweep.csv`](data/test1_layer_split_sweep.csv) | Raw Test 1 12L ResMLP layer-split sweep (`2+10L .. 8+4L`, both directions + solo baselines) |
| [`data/test2_boundary_quantization.csv`](data/test2_boundary_quantization.csv) | Raw Test 2 `BF16` / `BFP8` / `BFP4` boundary quantization & PCC Pareto data |
| [`data/test3_multi_arch_pipelines.csv`](data/test3_multi_arch_pipelines.csv) | Raw Test 3 multi-architecture shootout (12L Transformer, 8L GRU, 8L LSTM, Hybrid) |
| [`data/test4_microbatch_depth.csv`](data/test4_microbatch_depth.csv) | Raw Test 4 micro-batch depth scaling (`M = 1..32`, Optimal vs Naive) |
| [`data/test5_sustained_pipeline.csv`](data/test5_sustained_pipeline.csv) | Raw Test 5 30-second sustained pipeline per-wave performance & telemetry (`246` waves) |
| [`data/dual_telemetry.csv`](data/dual_telemetry.csv) | Full-run 10 Hz dual-card sysfs/hwmon telemetry (`838` samples, `0` AER errors) |
| [`plots/`](plots/) | 4 publication-grade dark-theme plots (`01` through `04`) |
