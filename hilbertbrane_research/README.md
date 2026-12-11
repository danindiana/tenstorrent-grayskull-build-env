# Hilbertbrane Computational Morphogenesis — Independent Research Workspace

Independent theoretical, algorithmic, and physical-hardware investigation into how a virtual neuromorphic substrate can reliably acquire sensorimotor behavior, associative recall, persistent memory, and continual learning — validated on our physical dual Tenstorrent Grayskull (`e150` + `e75`) accelerator system (`tt-metal v0.55.0`).

---

## Executive Highlights

- **Stage A — First-Principles Diagnosis (`HYPOTHESES.md`, `D-H01`–`D-H10`):** Identified a **double lock** between scalar three-factor credit SNR collapse (`D-H01`: `28.5%` scalar 3-factor vs. `87.5%` local DFA vector broadcast on the exact same spiking graph) and low motor fan-in + unaligned readout cancellation (`D-H02`: `k=3` caps at `38.2%` even with vector credit; raising fan-in + aligned credit reaches `98.8%`), while cleanly **falsifying 3 hypotheses** (`H06`: 1–8 tick synaptic delays *helped* delayed memory `+5.4 pp`; `H09`: WTA alone cannot rescue sub-noise motor pools; `H10`: randomizing Hilbert locality *degraded* motor decoding).
- **Stage D — 6-Task Confirmation Benchmark (`RESULTS.md`, Untouched Seeds `[301, 302, 303]`):** Our hardware-native **`Tilebrane-CMS`** architecture (`32`-wide Tenstorrent-tile cortical microcolumns + variance-normalized multi-timescale LRU recurrence + `XdG` context gating + continuous Hopfield fast associative memory + forward-local `DFA-eprop` with zero BPTT) is the **only** evaluated model passing all **6 / 6** frozen criteria (`T1=100%`, `T2=100%`, `T3=86.8%`, `T4=100%`, `T5=100%`, `T6=100% B / 100% RetA`, `0.0 pp` forgetting) — outperforming `BPTT-GRU` (`4/6`), `BPTT-GRU+EWC` (`4/6`), spiking `EProp-ALIF` (`3/6`), and `Hilbertbrane-Mini` (`0/6`).
- **Stage E — Physical Dual-Grayskull Verification (`HARDWARE-FINDINGS.md`, `E1`–`E4`):**
  - Numerical agreement vs. CPU FP32 across `T1`–`T4`: `logits_pcc = 0.9976–0.99996`, `hopfield_pcc = 0.99990`, **`100.0%` top-1 agreement** (identical on `e150` and `e75`).
  - Resident `e150` scales to **`11.98×` CPU FP32** at $D=4096$ (`M=128` microcolumns, `66.75 MB`) with **`241×` less PCIe traffic** than host-stepped execution.
  - 100%-on-device `bfloat16 / HiFi2` local `DFA-eprop` training on `e150` achieved **`100.0%` on T1, T4, and T6 (both B and RetA)** with `0` NaN/Inf (`35.5 °C` peak).

![Stage D 6-Task Confirmation Heatmap](plots/02_stage_d_6task_heatmap.png)
![Stage E Physical Grayskull Benchmarks](plots/04_stage_e_grayskull_scaling.png)

---

## Deliverables Index

| Document / Folder | Description |
|---|---|
| [`FINAL-REPORT.md`](FINAL-REPORT.md) | Executive conclusions, 7-dimension bottleneck decomposition, epistemic boundaries & roadmap |
| [`RESULTS.md`](RESULTS.md) | Complete Stage A, Stage D (validation + untouched confirmation + ablations) & Stage E findings |
| [`HARDWARE-FINDINGS.md`](HARDWARE-FINDINGS.md) | Physical dual-Grayskull (`e150` + `e75`) descriptors, micro-ops, agreement, scaling & on-device training |
| [`HYPOTHESES.md`](HYPOTHESES.md) | 12 mathematically formulated, ranked falsifiable hypotheses (`H01`–`H12`) |
| [`LITERATURE.md`](LITERATURE.md) | 15 verified citations (DOIs/arXiv) with extracted computational mechanisms |
| [`FORMAL-MODELS.md`](FORMAL-MODELS.md) | Symbolic mathematical models & analytical failure bounds |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | Frozen protocols, seed splits (`dev / val / confirmation`) & acceptance criteria |
| [`RESEARCH-LOG.md`](RESEARCH-LOG.md) | Chronological research record |
| [`src/`](src/) & [`tests/`](tests/) | Executable Python/PyTorch/`ttnn` code & unit tests (`7/7` passing) |
| [`results/`](results/) & [`plots/`](plots/) | Raw JSON/CSV experiment outputs, `hwmon` telemetry & 180-DPI plots |
| [`granularity_study/`](granularity_study/PROTOCOL.md) | Companion mechanism-isolation & microcolumn-granularity sweep study (Suites 1–4) |
| [`MANIFEST.json`](MANIFEST.json) & [`run_repro.sh`](run_repro.sh) | SHA-256 artifact manifest & one-command end-to-end reproduction script |

---

## Reproducing All Experiments

```bash
source ../env.sh
./run_repro.sh
```
