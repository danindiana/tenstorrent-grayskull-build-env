# CLAR-R4-01: Cooperative Learning vs. Modular Coexistence (`COOPERATIVE-LEARNING.md`)

**Hypothesis Tested:** `H-R4-01` — Typed inter-module communication produces positive directed transfer $T_{i\to j} > 0$ that survives shuffled-message controls, post-training communication lesions, and matched-information baselines.
**Confirmation Split:** Untouched one-shot `confirm` (`n = 20`, seeds `[49001..49020]`).
**Verdict:** **Confirmed experimental result (with Limitation `[LIM-05]`)**.

---

## 1. Experimental Design (9 Distinct Non-Aliased Conditions)

Four modules operate over shared nonstationary mixed-observation causal streams:
- `M0_Discovery` (covariance-contrast unmixing),
- `M1_SelectiveMemory` (post-shift episodic/associative retention),
- `M2_Interaction` (sparse pairwise interaction discovery),
- `M3_Revision` (CUSUM unannounced shift detection + adaptation; given fair dense all-pairs features even in isolation).

All 9 conditions (`C1..C9`) are distinct, non-aliased evaluations (remediating Round 3's `R3-REG-04` and Pass 1 `HIGH-04`):
1. `C1_Isolated`: Every module runs independently on its own local raw stream.
2. `C2_SharedObsOnly`: Raw observational stream pooled across modules (no typed causal messages).
3. `C3_SharedRepOnly`: Only unmixing map $W_{\mathrm{iso}}$ shared from `M0` to `M2`/`M3`.
4. `C4_ForwardCausalHypChain`: One-way forward chain `M0 -> M2 -> M3` (no feedback).
5. `C5_FeedbackLearningSignals`: Feedback signals only (`M3 -> M1` shift alert, `M1 -> M0` burst mask).
6. `C6_BidirectionalCoop`: Full bidirectional loop `M1 -> M0 -> M2 -> M3 -> M1`.
7. `C7_ShuffledMsgControl`: Identical message dimensions, norms, and spectra, randomly permuted/rotated.
8. `C8_PostTrainCommLesion`: Trains `C6` then severs live inter-module communication at evaluation.
9. `C9_CentralizedDensePoly`: Monolithic dense all-pairs polynomial ridge on raw $X$.

---

## 2. Confirmation Results (`n = 20`, `[49001..49020]`)

| Metric | `C1_Isolated` | `C6_BidirectionalCoop` | `C7_ShuffledMsgControl` | Paired `C6 - C7` (95% Bootstrap CI) |
|---|---:|---:|---:|---|
| `M0_mcc` (higher=better) | `0.9925 ± 0.0029` (worst `0.9847`) | **`0.9936 ± 0.0022`** (worst `0.9881`) | `0.9925` | `+0.0010` (negligible — `[LIM-05]`) |
| `M1_post_mae` (lower=better) | `1.509` | **`0.2657 ± 0.1156`** (worst `0.6725`) | `1.0251 ± 0.1620` | **`-0.7594`** `[-0.8334, -0.6830]` (excl. 0) |
| `M2_int_mse` (lower=better) | `1.456` | **`0.0785 ± 0.0500`** (worst `0.2073`) | `1.2361 ± 0.4705` | **`-1.1576`** `[-1.3617, -0.9675]` (excl. 0) |
| `M3_rev_mae` (lower=better) | `0.505` | **`0.1976 ± 0.0411`** (worst `0.2919`) | `1.0229 ± 0.1247` | **`-0.8254`** `[-0.8810, -0.7692]` (excl. 0) |

See [fig_r4_01_cooperation_transfer_matrix.png](diagrams/fig_r4_01_cooperation_transfer_matrix.png) and [TRANSFER-MATRIX.md](TRANSFER-MATRIX.md) for the complete 4×4 single-edge transfer ($\mathbf T$) and interference ($\mathbf J$) matrices.

---

## 3. Honest Negative & Nuanced Findings (`[LIM-05]`)

- **Three single-edge transfers are strongly positive:** `M0->M2 (+1.3778)`, `M0->M3 (+0.5569)`, and `M3->M1 (+0.5605)`.
- **Two edges do NOT show meaningful standalone gains:** `M1->M0` is negligible (`+0.0010` MCC, because isotropic bursts preserve covariance contrast eigenstructure), and isolated `M2->M3` **without `M0` unmixing is negative (`-0.2619`)**, proving that sending sparse pair indices extracted in entangled raw coordinates actively hurts revision until `M0` unmixes the space first.
- **Conclusion:** Genuine cooperative learning beyond modular coexistence is confirmed for `M0->M2`, `M0->M3`, and `M3->M1`, surviving shuffled-message and post-training lesion controls with 95% CIs far from zero.
