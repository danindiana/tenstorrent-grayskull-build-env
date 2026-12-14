# CLAR-R6-07: Behavioral Numerical Fidelity on Tenstorrent Grayskull (`e150` & `e75`)

**Source artifact:** [`results/r6_07_behavioral_fidelity_confirm.json`](results/r6_07_behavioral_fidelity_confirm.json) (`split=confirm`, fresh untouched confirmation seeds `69021..69025`, executed on idle AMD Ryzen 7 7700 8-core AVX-512 CPU + live Tenstorrent Grayskull `e150` (`device_id=0`, `1202 MHz`) + live Tenstorrent Grayskull `e75` (`device_id=1`, `1000 MHz`), `nvidia_available = false`, `100%` SHA-256 manifest integrity verified).

---

## 1. Preregistered Operational Classes & Tolerances (Frozen Before Confirmation)

Per Sections 15 and 22 (`MUT-R6-20`), tolerances were frozen prior to running confirmation and **never relaxed**:

| Class | Operation Type | Preregistered Requirement |
|---|---|---|
| **Class A** | Exactness-critical (deterministic verification, permissions, contracts) | `0.0%` disagreement vs exact CPU FP64 (`max_disagreement = 0.0`) |
| **Class B** | Precision-sensitive estimation (causal effects, structural scoring) | External decision regret $\le 0.003$ AND speedup $> 1.0\times$ vs CPU FP32 |
| **Class C** | Approximate candidate generation (retrieval, counterfactual scoring) | External decision regret $\le 0.015$, `top1_in_top5_recall >= 0.95`, AND end-to-end speedup $\ge 1.5\times$ vs CPU FP32 |

External regret $D_{\mathrm{regret}} = U_{\mathrm{env}}(a^*) - U_{\mathrm{env}}(\hat{a})$ is evaluated against an **independently generated ground-truth environment utility** $U_{\mathrm{env}}$ (not the same numerical scoring pipeline).

---

## 2. Live Hardware Confirmation Results (Untouched Seeds `69021..69025`, Idle CPU)

### Class A (Exactness-Critical Verification — Kept Strictly on CPU FP64)
- **`131 / 131` checks**, **`0` disagreements (`0.0%`)**, **`class_a_pass = true`**.

### Class C & Class B Sweep Across Dimensions ($B=128$, 4 Layers, `640` Queries per Dim on `e150`; `128` Queries on `e75`)

| Device & Dim | CPU FP64 (ms) | CPU FP32 (ms) | Grayskull Class C E2E (ms) *(H2D / K / D2H)* | Class C Speedup vs FP32 *(vs FP64)* | Argmax Flips | Top-1 in Top-5 | External Regret $D_{\mathrm{regret}}$ | Power (W) | Energy (mJ/op) | Class C Pass? | Class B Mixed E2E (ms) *(Speedup / Rerank% / Regret)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| `e150`, $D=512$ | `1.449` | `0.644` | `1.609` *(0.21 / 1.14 / 0.26)* | `0.401×` *(0.900×)* | `6.41%` | `1.0000` | `0.004892` | `44.0` | `70.8` | **FAIL** *(slower)* | `3.080` (`0.209×`, `29.5%`, `0.00000`) |
| `e150`, $D=1024$ | `4.444` | `1.532` | `2.198` *(0.39 / 1.39 / 0.42)* | `0.697×` *(2.022×)* | `9.84%` | `1.0000` | `0.008724` | `44.0` | `96.7` | **FAIL** *(slower)* | `5.763` (`0.266×`, `33.1%`, `0.00032`) |
| **`e150`, $D=2048$** | `13.851` | `7.536` | **`3.514`** *(0.74 / 1.98 / 0.79)* | **`2.145×`** *(3.942×)* | `13.28%` | **`1.0000`** | **`0.012022`** | `46.0` | `161.6` | **PASS** | `17.782` (`0.424×`, `34.8%`, `0.00108`) |
| **`e75`, $D=2048$** | `13.851` | `7.536` | **`3.254`** | **`2.316×`** *(4.257×)* | `14.84%` | **`1.0000`** | **`0.012711`** | **`32.0`** | **`104.1`** | **PASS** | N/A |
| **`e150`, $D=3072$** | `31.554` | `15.615` | **`4.090`** *(1.02 / 2.29 / 0.79)* | **`3.818×`** *(7.716×)* | `17.50%` | **`0.9984`** | **`0.014113`** | `50.0` | `204.5` | **PASS** | `37.915` (`0.412×`, `35.8%`, `0.00278`) |

*(CPU FP32 vs CPU FP64 had `0.0%` argmax flips and `0.000000` external regret at all four dimensions. Idle board power: `e150 = 16.0 W`, `e75 = 18.0 W`.)*

---

## 3. Core Scientific Findings (H-R6-08 CONFIRMED with Sharp Regime Boundaries)

1. **Argmax Disagreement Severely Overstates Behavioral Error (H-R6-08 Confirmed):**
   - At $D=2048$ and $D=3072$, Grayskull BFP8/BF16 disagrees with CPU FP64 on **`13.28%–17.50%`** of argmax indices (`85–112` flips out of `640` queries). Under Round 5's rigid FP64 argmax-equivalence rule, this forced `88.3%` reranking and destroyed speed (`0.35×` CPU).
   - Measuring **actual external decision regret** reveals why: most flips occur between near-tied top candidates, so mean external regret is only **`0.0120` ($D=2048$ `e150`), `0.0127` ($D=2048$ `e75`), and `0.0141` ($D=3072$ `e150`)**—all strictly within the preregistered $\le 0.015$ tolerance—while **`99.84%–100.0%`** of true FP64 winners remain inside Grayskull's top-5!
   - End-to-end speedup reaches **`2.15×–3.82×` over AVX-512 CPU FP32** (`3.94×–7.72×` over CPU FP64), and **`e75` delivers `2.32×` speedup at `35.6%` lower energy per op than `e150`** (`104.1 mJ` vs `161.6 mJ`, `32 W` vs `46 W`).
2. **Sharp Negative Boundaries (Where CPU MUST Be Retained):**
   - **Small dense workloads ($D \le 1024$):** PCIe H2D+D2H + dispatch overhead makes `e150` **slower** than AVX-512 CPU FP32 (`0.40×` at $D=512$, `0.70×` at $D=1024$). Retain CPU!
   - **Class B selective FP64 reranking:** Even reranking only `30%–36%` of low-margin queries still slows end-to-end execution to **`0.21×–0.42×` of CPU FP32** across all dimensions! Therefore, **Class B precision-sensitive estimation should run natively on CPU FP32/FP64**, not mixed-precision Grayskull reranking.
   - **Class A exactness-critical operations:** Always remain 100% on CPU FP64 (`0/131` disagreements).
3. **Practical Hardware Routing Rule:** Route **large ($D \ge 2048$) Class C approximate candidate generation and native LLM prefill/batched decode** to Grayskull (`e75`/`e150`), while keeping **Class A verification, Class B causal/statistical estimators, and small ($D \le 1024$) operators** on CPU.
