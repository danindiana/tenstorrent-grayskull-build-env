# Exp 02: Dual-Engine "Power Virus" (`MXU + SFPU + NoC`) & 20 Hz `dI/dt` Transient Characterization

**Host:** `spinoza` | **Cards:** Grayskull `e150` (`108` cores, `170 W` TDP) & `e75` (`88` cores, `56 W` TDP)  
**Sampling:** 20 Hz (`50 ms` interval) lock-free Linux `hwmon` (`power1_input`, `curr1_input`, `in0_input`, `temp1_input`) + `sysfs` (`tt_aiclk`, PCIe AER).

---

## 1. Motivation & Microarchitectural Hypothesis

Every Grayskull Tensix core contains **two distinct execution engines** inside its `TRISC` compute cluster — the **Matrix Engine (FPU/MXU)** and the **Special Function Vector Unit (SFPU: `exp`, `gelu`, `sqrt`)** — alongside two RISC-V data-movement cores (**BRISC** and **NCRISC**) driving the 2D Torus NoC.

Conventional wisdom assumes that firing **MXU + SFPU + NoC simultaneously** creates the highest possible silicon switching power ("Power Virus"). This experiment tests that hypothesis directly on live Grayskull silicon using four custom bare-metal TT-Metalium kernels, followed by a **6-cycle rapid `dI/dt` load-step test** (`2.0 s Idle ↔ 2.0 s Full Load` sampled at `20 Hz`):

```mermaid
flowchart TD
    subgraph Regimes["4 Custom All-Core Silicon Power Regimes (108c e150 | 88c e75)"]
        R1["1. Pure MXU LoFi\nBack-to-back 4x DST matmul_tiles\n100% MXU Duty Cycle"]
        R2["2. Pure MXU HiFi4\n4-pass BF16 matmul_tiles\nHighest MXU Switching Density"]
        R3["3. Pure SFPU Vector\ncopy_tile + gelu + exp + sqrt\n100% Vector Engine"]
        R4["4. Interleaved MXU + SFPU + NoC\nmatmul_tiles + gelu/exp/sqrt\n+ Concurrent BRISC/NCRISC DRAM DMA"]
    end

    FIND["Key Microarchitectural Discovery:\nTRISC MATH Thread Serializes MXU & SFPU\n-> Pure MXU Draws +26W MORE (e150) & +13W MORE (e75)\nThan Interleaved MXU+SFPU!"]

    R1 --> FIND
    R2 --> FIND
    R3 --> FIND
    R4 --> FIND
```

---

## 2. Engine-Level Power, Current & Vcore Droop Results

![Engine Power and Vcore Droop](plots/01_engine_power_and_droop.png)

### Grayskull `e150` (`108` Cores, `170 W` TDP, Constant-Value Input Matrices)

| Profile | Avg Power | Peak Power | Peak Current | Avg `Vcore` | `Vcore` Span | Peak Temp | `AICLK` Range | Max `dI/dt` | AER Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| **`mxu_lofi`** | `88.0 W` | **`89.0 W`** | **`104.0 A`** | `0.860 V` | `7.0 mV` | `35.8 °C` | `1202–1202 MHz` | **`418 A/s`** | `0` |
| **`mxu_hifi4`** | **`88.8 W`** | **`89.0 W`** | **`104.0 A`** | `0.860 V` | **`9.0 mV`** | `38.5 °C` | `1202–1202 MHz` | `259 A/s` | `0` |
| **`sfpu_vector`** | `56.0 W` | `56.0 W` | `65.0 A` | `0.860 V` | `1.0 mV` | `36.4 °C` | `1202–1202 MHz` | `100 A/s` | `0` |
| **`power_virus_full`** | `62.9 W` | `63.0 W` | `73.0 A` | `0.860 V` | `4.0 mV` | `36.5 °C` | `1202–1202 MHz` | `120 A/s` | `0` |
| **`didt_step_6x2s`** | `56.7 W` | `63.0 W` | `73.0 A` | `0.860 V` | `4.0 mV` | `36.1 °C` | `1202–1202 MHz` | `140 A/s` | `0` |

### Grayskull `e75` (`88` Cores, `56 W` TDP, Constant-Value Input Matrices)

| Profile | Avg Power | Peak Power | Peak Current | Avg `Vcore` | `Vcore` Span | Peak Temp | `AICLK` Range | Max `dI/dt` | AER Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| **`mxu_lofi`** | `53.5 W` | **`55.0 W`** | `73.0 A` | `0.758 V` | `18.0 mV` | `52.4 °C` | `973–1000 MHz` | **`159 A/s`** | `0` |
| **`mxu_hifi4`** | **`54.4 W`** | **`55.0 W`** | **`74.0 A`** | `0.755 V` | **`20.0 mV`** | `54.9 °C` | **`964–1000 MHz`** | **`159 A/s`** | `0` |
| **`sfpu_vector`** | `36.0 W` | `36.0 W` | `47.0 A` | `0.760 V` | `2.0 mV` | `54.0 °C` | `1000–1000 MHz` | `0 A/s` | `0` |
| **`power_virus_full`** | `40.6 W` | `42.0 W` | `56.0 A` | `0.760 V` | `6.0 mV` | `55.4 °C` | `1000–1000 MHz` | `100 A/s` | `0` |
| **`didt_step_6x2s`** | `35.1 W` | `42.0 W` | `56.0 A` | `0.760 V` | `6.0 mV` | `54.9 °C` | `1000–1000 MHz` | `100 A/s` | `0` |

---

## 3. 20 Hz `dI/dt` Transient & VRM Regulation Trace

![20 Hz dI/dt Transient Trace](plots/02_20hz_didt_transients.png)

### Key Architectural Discoveries

1. **Why Pure MXU Draws `+41%` More Power Than Interleaved `MXU + SFPU + NoC`:**
   On Grayskull, both `matmul_tiles` (MXU) and `gelu_tile`/`exp_tile`/`sqrt_tile` (SFPU) execute on the single-issue `TRISC` `MATH` thread targeting the shared `DST` register file. Because SFPU transcendental ops (`gelu`/`exp`/`sqrt`) take significantly more cycles per tile while toggling far fewer multipliers (`56 W` on `e150` vs `89 W` for pure MXU), interleaving SFPU ops **serializes and dilutes MXU duty cycle**, dropping total board power from `89 W → 63 W` (`e150`) and `55 W → 42 W` (`e75`).
2. **Data-Entropy Amplification (Cross-Reference with Exp 07!):**
   Notice that here with uniform `0.25f` inputs, pure `HiFi4` MXU drew `89 W` on `e150` and `55 W` on `e75`. In **[Exp 07](../exp07_thermal_soak_sdc/)**, feeding **high-entropy pseudo-random BF16 matrices** into the *exact same* `compute_fpu_saturate.cpp` kernel nearly **doubled dynamic CMOS bit-toggle activity ($\alpha$ in $P = \alpha C V^2 f$)**, driving `e150` straight to its **`170 W` TDP wall** and forcing `e75` down to **`663 MHz`**! Thus, **high-entropy pure `HiFi4` MXU is the true Grayskull silicon power virus**.
3. **VRM & Voltage Regulation Quality:**
   - `e150`'s heavy multi-phase VRM holds `Vcore` within **`9.0 mV` (`0.855–0.864 V`)** even during `418 A/s` current transitions up to `104 A`.
   - `e75` shows **`18–20 mV`** `Vcore` excursions (`0.746–0.766 V`) during `mxu_hifi4` — which is intentional **ARC dynamic V/F droop** (`1000 → 964 MHz`) enforcing the `56 W` TDP limit, NOT VRM instability.

---

## 4. Reproduce

```bash
source ../../env.sh
cd stress_tests/exp02_power_virus_fpu_sfpu
make
TT_METAL_LOGGER_LEVEL=WARNING ./exp02_power_virus --device 0 --out data
TT_METAL_LOGGER_LEVEL=WARNING ./exp02_power_virus --device 1 --out data
python3 generate_plots.py
```
