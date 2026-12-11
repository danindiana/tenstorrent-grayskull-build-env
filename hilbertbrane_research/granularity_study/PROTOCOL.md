# Frozen Experimental Protocol — Computational Granularity & Minimal Hardware-Native Primitive Study

**Workspace:** `hilbertbrane_research/granularity_study/`  
**Protocol Freeze Timestamp:** `2026-12-10 17:48 CST`  
**Seeds:** Dev `[101, 102, 103]` · Validation `[201, 202, 203]` · **Untouched Confirmation `[301, 302, 303]`** (run once with frozen hyperparameters; no post-hoc changes to acceptance thresholds).

---

## 1. Research Objective

Discover the **smallest hardware-native computational primitive** capable of useful sensorimotor learning (`T1`, `T4`), delayed recall (`T2`), in-episode partial-cue associative recall (`T3`), rapid reversal adaptation (`T5`), and continual retention without replay (`T6`) — by treating **computational granularity** as an independent experimental variable under **matched parameter, memory, communication, and FLOP budgets**, and testing each mechanism **independently before combining them**.

---

## 2. Computational Granularity Taxonomy (Iso-Budget Matched at $D = 128$, $P_{\text{rec}} = 8{,}192$)

All architectures share sensory input dimension $D_{\text{in}} = 32$ and $K = 4$ discrete actions (`T1`–`T6` from `../src/tasks.py`). For the core granularity comparison at state dimension $D = 128$, every model is constrained to an **identical recurrent parameter budget $P_{\text{rec}} = 8{,}192$** (64 nonzeros/row; total core weights $P_{\text{core}} = 12{,}800$: $W_{\text{in}} = 4{,}096$, $W_{\text{rec}} = 8{,}192$, $W_{\text{out}} = 512$):

| Granularity Class | Block Width $b$ | # Blocks $M$ | Local Intra-Block Structure | Inter-Block Hilbert Coupling | $P_{\text{rec}}$ | Recurrent FLOPs / Tick / Sample | Inter-Block Comm (BF16 Bytes / Tick / Sample) |
|---|---:|---:|---|---|---:|---:|---:|
| **G1 — Scalar Point-Unit** | `1` | `128` | Diagonal/scalar ($1\times 1$) | 64 Hilbert-nearest scalar neighbors | `8,192` | `16,384` | `128 × 64 × 2 = 16,384 B` (irregular scalar gather) |
| **G2a — Small Vector Block** | `4` | `32` | Dense $4\times 4$ (`16` params/blk) | 15 Hilbert-neighbor $4\times 4$ blocks | `8,192` | `16,384` | `32 × 15 × 4 × 2 = 3,840 B` |
| **G2b — Medium Vector Block** | `8` | `16` | Dense $8\times 8$ (`64` params/blk) | 7 Hilbert-neighbor $8\times 8$ blocks | `8,192` | `16,384` | `16 × 7 × 8 × 2 = 1,792 B` |
| **G2c — Large Vector Block** | `16` | `8` | Dense $16\times 16$ (`256` params/blk) | 3 Hilbert-neighbor $16\times 16$ blocks | `8,192` | `16,384` | `8 × 3 × 16 × 2 = 768 B` |
| **G2d — Tile Microcolumn** | `32` | `4` | Dense $32\times 32$ (`1024` params/blk) | 1 Hilbert-ring neighbor $32\times 32$ block | `8,192` | `16,384` | `4 × 1 × 32 × 2 = 256 B` (64× less comm than G1!) |
| **G3 — Matrix-Recurrent Unit** | `32` (`S ∈ R^{8×24}` fast matrix) | `4` (`+` fast state) | Fast outer-product matrix state $S(t) = \gamma S(t-1) + v_t k_t^\top$ (zero slot buffer!) | Hilbert-ring inter-block coupling | `~8,192` | `16,384 + 2 d_k d_v` | `256 B` (fast matrix stays local in block SRAM!) |
| **G4 — Associative-Memory Microcolumn** | `32` (`+` Hopfield slots) | `4` | Dense $32\times 32$ + continuous Hopfield $\operatorname{softmax}(\beta q K^\top) V$ | Hilbert-ring inter-block coupling | `8,192 + 16` | `16,384 + 2 T (d_k + d_v)` | `256 B` (memory slots stay resident on-device) |
| **Positive Control: Iso-Param `BPTT-GRU`** | — | `H = 52` | Dense gated GRU trained via exact BPTT + Adam | All-to-all | `8,112` (`3×52²`) | `~26,208` | N/A (monolithic) |

*Note on inter-block Hilbert geometry:* Blocks $m \in \{0, \dots, M-1\}$ are ordered along a 3D Hilbert/Z-order curve; each block receives from itself plus its $r = (64/b) - 1$ nearest neighbors along the Hilbert ordering (wrapping toroidally), preserving 3D spatial locality at the inter-block level while giving dense matrix compute inside every block!

---

## 3. Four Frozen Experimental Suites

### Suite 1 — Independent Single-Mechanism Isolation (Tested Independently BEFORE Combining)
Starting from a clean minimal **Base-0** ($D=128$, scalar sparse $b=1$ Hilbert graph with $P_{\text{rec}} = 8{,}192$, single fast leak $\lambda = 0.78$, **scalar 3-factor reward**, no fast memory, no consolidation, no context gating), turn on **ONE mechanism at a time** (on validation seeds `[201, 202, 203]`, across `T1`–`T6`):

1. **`+M1` (Dense Local Recurrence ONLY):** Switch $b=1$ scalar sparse → $b=32$ dense local microcolumn blocks at exact matched $P_{\text{rec}}=8{,}192$ (still scalar 3-factor reward!). Also test `+M1` *given* `+M2` (vector credit) so we measure both standalone and conditional contributions!
2. **`+M2` (Vector-Valued Credit Assignment ONLY):** Switch scalar 3-factor reward → forward-local `DFA-eprop` vector credit (still $b=1$ scalar sparse, $\lambda=0.78$, no fast memory, no consolidation!).
3. **`+M3` (Multi-Timescale State Retention ONLY):** Switch $\lambda=0.78$ → variance-normalized log-spaced $\lambda_d \in [0.50, 0.992]$ (tested both standalone on Base-0 AND paired with `+M2` so T2 delayed recall can actually be read out!).
4. **`+M4a` / `+M4b` (Fast Associative Memory ONLY):** Add **M4a** (G3 pure outer-product matrix state $S_t = \gamma S_{t-1} + v_t k_t^\top$, zero slot buffer) or **M4b** (G4 continuous Hopfield slot memory $\operatorname{softmax}(\beta q K^\top) V$), tested standalone and with `+M2` on T2 & T3!
5. **`+M5a` / `+M5b` (Slow Synaptic Consolidation ONLY):** Add **M5a** (online local Fisher/importance anchor $\Omega \odot (W - W^*)^2$ alone, NO context gating!) vs. **M5b** (local consolidation + context-dependent block gating `XdG`) on T5 & T6!
6. **`+M6` (Sparse Inter-Block Communication Topology):** Hold $b=32$, $M=4$, and `+M2+M3` fixed; compare inter-block coupling density & geometry:
   - `M6-isolated` ($r = 0$, pure block-diagonal, $0$ B/tick inter-block comm)
   - `M6-hilbert-ring` ($r = 1$, 1 Hilbert neighbor, `256` B/tick)
   - `M6-random-sparse` ($r = 1$, random permutation neighbor, `256` B/tick)
   - `M6-dense-all` ($r = 3$, all-to-all $128\times 128$, `768` B/tick, $2\times$ recurrent params)

### Suite 2 — Granularity Sweep (`G1`–`G4` & $b \in \{1, 4, 8, 16, 32\}$) Under Exact Iso-Budget
With working vector credit (`+M2`) and multi-timescale retention (`+M3`) held constant, sweep granularity $b \in \{1, 4, 8, 16, 32\}$ (iso-param $P_{\text{rec}} = 8{,}192$) PLUS **G3 (Matrix-Recurrent)** and **G4 (Hopfield Associative)** across `T1`–`T6`, comparing accuracy, parameter count, state bytes, FLOPs/tick, and inter-block communication bytes/tick.

### Suite 3 — Minimal Primitive Size Search (Untouched Confirmation Seeds `[301, 302, 303]`)
Shrink the winning hardware-native primitive (`Tilebrane-Min` with both **G3 pure matrix-recurrent** and **G4 Hopfield associative** variants) down to:
- **$M = 1$ single `32×32` tile** ($D = 32$, only `2,180` total params!)
- **$M = 2$ Hilbert-coupled `32×32` tiles** ($D = 64$, `6,404` total params!)
- **$M = 4$ Hilbert-coupled `32×32` tiles** ($D = 128$, `12,804` total params!)
Compare directly against **iso-parameter `BPTT-GRU` and `BPTT-GRU + EWC`** positive controls ($H \in \{16, 32, 52, 128\}$) across all 6 tasks (`T1`–`T6`) on untouched confirmation seeds `[301, 302, 303]`.

### Suite 4 — Physical Dual-Tenstorrent Grayskull (`e150` + `e75`) Utilization, Agreement & Live Learning
1. **Granularity Hardware Utilization Audit (`e150`):** Measure actual wall-clock latency, measured effective TFLOP/s, **% of measured `e150` `HiFi2`/`LoFi` peak** (`33.65`–`41.61 TF/s`), **% of theoretical peak** (`e150` `108 cores × 1.202 GHz × 1024 MACs/cyc × 2 = 265.9 TF/s` peak LoFi / `~66.5 TF/s` HiFi4 — explicitly distinguishing measured utilization from theoretical!), SRAM/DRAM footprint, and PCIe traffic across granularities `b = 1` (sparse emulation), `b = 8, 16, 32`, `G3` matrix-recurrent, `G4` Hopfield, and scale sweep $M \in \{1, 2, 4, 16, 32, 64, 128\}$ ($D = 32 \dots 4096$, batch $B = 32, 64, 256$).
2. **Numerical Agreement vs. Independent CPU FP32 Reference (`e150` & `e75`):** Verify forward rollouts, fast matrix-recurrent / Hopfield recall, and on-device `DFA-eprop` updates (`PCC`, `rel_L2`, max abs diff) in native `bfloat16 / HiFi2`.
3. **Live On-Device End-to-End Learning (`e150` & `e75`):** Actually train the minimal hardware-native primitive **live on physical Grayskull silicon** across **T1 (classification), T2 (delayed recall), T3 (associative recall), T4 (context-dependent action), T5 (mapping reversal), and T6 (continual retention)** — demonstrating learning, delayed recall, and continual adaptation on real silicon before claiming any resolution!
4. **Dual-Card `CreateDevices([0, 1])` Scaling (`e150 + e75`):** Measure resident dual-card async lockstep (`3:2`) throughput, power, and temperature with fail-closed `hwmon` thermal guard (`72.0 °C` soft / `75.0 °C` hard).
