# Exp 07: Extended 3-Minute Dual-Card (196-Core) High-Entropy Thermal Equilibrium Soak & Bit-Exact SDC Verification

**Host:** `spinoza` | **API:** `CreateDevices({0, 1})` saturating **all 196 Tensix cores (`108` e150 + `88` e75)** concurrently for **180.25 seconds**  
**Workload:** High-entropy pseudo-random (`mt19937(42)`, `[-0.08, +0.08]`) `32×32` BF16 `HiFi4` `matmul_tiles` (`28 × 64 × 4 = 7,168` tile matmuls per core per launch) with continuous 64-bit FNV-1a bit-exact output verification across every core every 1 second!

---

## 1. Executive Summary & Three Landmark Silicon Findings

![3-Minute 196-Core Thermal Equilibrium Soak and SDC](plots/01_thermal_soak_and_sdc_equilibrium.png)

| Metric | Grayskull `e150` (`108` cores) | Grayskull `e75` (`88` cores) | Combined / Notes |
| :--- | ---: | ---: | :--- |
| **Soak Duration** | `180.25 s` | `180.25 s` | Continuous dual-card burn |
| **All-Core Kernel Launches** | **`199,716`** | **`89,322`** | **`289,038` total launches** |
| **Core-Tile Verifications** | **`19,332`** (`19.80 M` BF16 elems) | **`15,752`** (`16.13 M` BF16 elems) | **`35,084` tiles (`574.8 M` bits checked!)** |
| **Cross-Core Bit Diffs (Cold)** | **`0`** (`108/108` identical) | **`0`** (`88/88` identical) | 100% deterministic silicon |
| **Cross-Card Bit Diffs (`e150` vs `e75`)** | — | — | **`0 / 1,024` elements** (bit-identical across dies!) |
| **Thermal-Soak SDC Bit Mismatches** | **`0`** | **`0`** | **ZERO Silent Data Corruption!** |
| **Peak / Steady Power Draw** | **`172 W` peak** (`169–170 W` steady) | **`55–56 W`** (pinned to TDP wall) | **`225 W` peak combined dual-card power!** |
| **Thermal Trajectory (`0 → 180 s`)** | `37.4 °C → 55.3 °C` (**equilibrium at ~90 s!**) | `44.6 °C → 67.0 °C` (approaching ~68 °C) | Both well below `75 °C` thermal throttle |
| **`AICLK` Trajectory (`0 → 180 s`)** | `1193 → 1180–1202 MHz` (`-1.8%`) | **`663 → 481–490 MHz` (`-27.5%`!)** | Static leakage feedback inside `56 W` TDP! |
| **Sustained `HiFi4` Throughput** | **`56.3–57.1 TFLOPS`** | **`22.8 → 19.2 TFLOPS`** | `75.5–79.9 TFLOPS` combined `HiFi4` |
| **PCIe AER Errors** | **`0`** | **`0`** | Zero link errors at `225 W` combined load |

---

## 2. Deep-Dive Physics: Why High-Entropy Inputs Hit `225 W` & Exposed Thermal-Leakage Feedback

```mermaid
flowchart TD
    ENT["High-Entropy Random BF16 Matrices\nMax CMOS Bit-Toggle Activity alpha\n(vs Uniform 0.02f in Exp 01/02)"]
    P150["e150 Dynamic Power Jumps 93W -> 170W!\nHits 100% of 170W TDP Wall\nEquilibrates at 55.3 C | 1180-1202 MHz"]
    P75["e75 Pinned Hard Against 56W TDP Wall\nInitial AICLK Immediately Cut to 663 MHz"]
    LEAK["e75 Heats 44.6 C -> 67.0 C\n(Accelerated by 170W e150 Chassis Exhaust!)\nExponential Static Leakage P_leak(T) Rises"]
    GOV["Remaining Dynamic Budget Shrinks\nP_dyn = 56W - P_leak(T)\nARC Governor Trims AICLK: 663 -> 481 MHz (-27.5%)\nThroughput Drifts 22.8 -> 19.2 TFLOPS"]
    SDC["Continuous Bit-Exact FNV-1a Check\n574.8 MILLION BITS VERIFIED\n0 SDC BIT FLIPS | 0 PCIe AER ERRORS"]

    ENT --> P150
    ENT --> P75
    P150 -.->|"Chassis Exhaust Heat"| LEAK
    P75 --> LEAK
    LEAK --> GOV
    P150 --> SDC
    GOV --> SDC

    style SDC fill:#1b5e20,color:#ffffff
    style GOV fill:#e65100,color:#ffffff
```

### Three Major Engineering Insights

1. **Data-Dependent Switching Power (`93 W → 172 W` on `e150`!):**
   In Exp 01 and Exp 02, feeding uniform `0.02f` matrices into the *exact same* `compute_fpu_saturate.cpp` kernel drew `93 W` on `e150` and `56 W` (`970 MHz`) on `e75`. Switching to **high-entropy pseudo-random `[-0.08, +0.08]` BF16 inputs** maximized bit-flipping activity factor $\alpha$ inside every Tensix multiplier tree ($P_{\text{dyn}} = \alpha C V^2 f$), driving `e150` straight to **`172 W`** (`100%` of its `170 W` TDP limit) and forcing `e75` immediately down to **`663 MHz`** inside its `56 W` TDP budget!
2. **Live Capture of Subthreshold Leakage Feedback on `e75` (`663 → 481 MHz` at `67 °C`):**
   Notice that `e75` never approached its `75 °C` thermal throttle limit (peaking at `67.0 °C`), yet its `AICLK` drifted steadily downward from `663 MHz` (`t=1s`, `44.6 °C`) → `519 MHz` (`t=60s`, `57.8 °C`) → `494 MHz` (`t=120s`, `63.3 °C`) → **`481 MHz`** (`t=180s`, `67.0 °C`) while total board power stayed pinned at **`54–55 W`**. As silicon junction temperature rises by `+22.4 °C`, exponential CMOS leakage current ($P_{\text{leak}} \propto e^{T/T_0}$) consumes a progressively larger fraction of the fixed `56 W` TDP envelope, leaving less headroom for dynamic switching power and causing ARC to trim clock frequency by `-27.5%`. **Cooling the `e75` (or giving it fresh intake air separated from the `170 W` `e150` exhaust) directly buys back sustained clock speed even below `75 °C`!**
3. **Zero Silent Data Corruption (SDC) Across 574.8 Million Verified Bits:**
   Even while driving both cards simultaneously at `225 W` combined power and active dynamic V/F modulation (`663 ↔ 871 ↔ 481 MHz` on `e75`), **every single one of the `35,084` core-tile readbacks matched the cold baseline bit-for-bit (`0` mismatches)**, and `e150` and `e75` produced **bit-identical BF16 results (`0 / 1,024` diffs)** across independent dies!

---

## 3. Reproduce

```bash
source ../../env.sh
cd stress_tests/exp07_thermal_soak_sdc
make
TT_METAL_LOGGER_LEVEL=WARNING ./exp07_soak_sdc --sec 180 --out data
python3 generate_plots.py
```
