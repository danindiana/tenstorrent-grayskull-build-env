# CLAR-Causal Round 7: Artifact-Level Verification of Round 6 & Hardware Workstreams

**Audit Timestamp:** `2026-12-13` | **Parent Commit Verified:** `0d0e937` (`danindiana/tenstorrent-grayskull-build-env`, clean `git status`)

---

## 1. Repository & Companion Hardware Workstream Verification

| Repository / Artifact | Verified Local Path | Verified Commit / Tag | Verified Status |
|---|---|---|---|
| Parent repo (`tenstorrent-grayskull-build-env`) | `.` | `0d0e937` (`main`) | Clean; Rounds 1–6 preserved untouched |
| Round 6 confirmation JSON (live LLM) | `clar-causal/round6/results/r6_suite_confirm.json` | SHA-256 frozen `manifest` (`17` files) | Present (`242 KB`, `N=100`, `2,306` live calls) |
| Round 6 confirmation JSON (`R6-07` hardware) | `clar-causal/round6/results/r6_07_behavioral_fidelity_confirm.json` | Fresh seeds `69021..69025` | Present (`12 KB`, idle CPU + `e150`/`e75`) |
| Standalone `grayskull-e75-qwen3` | `grayskull-e75-qwen3/` | `d1220f0` (`v0.1.0`, `v0.2.0`, `v0.3.0`) | Verified (`17/17` Qwen3 + `9/9` DeepSeek-R1 pytest) |
| Standalone `grayskull-e150-qwen3` | `grayskull-e150-qwen3/` | `7a0c761` (`v0.1.0`) | Verified (`26/26` pytest; `18/18` NIAH `2K–40K`) |
| External `hermes` CLI | `which hermes` | N/A | **NOT INSTALLED** (`HERMES_COMPATIBLE_LIVE_LLM_HARNESS` retained) |

---

## 2. Direct Programmatic Verification of All Section 3 Round 6 Claims

Programmatic verification against [`../round6/results/r6_suite_confirm.json`](../round6/results/r6_suite_confirm.json) and [`../round6/results/r6_07_behavioral_fidelity_confirm.json`](../round6/results/r6_07_behavioral_fidelity_confirm.json) confirmed **19 / 19 exact numerical matches**:

- Unmodified `qwen3:4b`: `65/100` | `H_correct_novel`: `86/100 (+21/-0)` | `failure_triggered`: `82/100 (+17/-0)` | `clar_selective_post_fail`: `81/100 (+16/-0)`
- `semantic_rag`: `65/100 (+7/-7)` | `I_misleading_v1`: `53/100 (+3/-15)` | `F_length_matched_placebo`: `66/100 (+3/-2)`
- `minimal_procedure`: `62.5` mean tok (`64`-tok cap = `58.0` tok, `-48.4%` overhead tok vs `full_prose`) | `RECIPIENT_REQUESTED`: `0/25` advised
- `corr(C_hist, V_comm) = -0.868` | Non-FastICA synergy: `+0.3722` & `+1.4194` | Ungated retrieval: `57–63/100` | Persistent `C/D/E`: `64/100` vs frozen `A/B`: `68/100`
- `R6-07` live Grayskull: `e150` `2.145×` ($D=2048$) & `3.818×` ($D=3072$), `e75` `2.316×` at `32.0 W` (`104.113 mJ/op`), external regret `0.01202–0.01411`, Class A `0/131` disagreements.

---

## 3. Three Skeptical Mechanism Audits Required by Section 3

### 3.1 Compute-Matched Meta-Learning (`0.5039` vs `0.5052` at `54,400` ops)
- **Metric direction:** Higher is better (`mean_utility = p_pass - 2.0 * p_harm - token_cost`).
- **Uncertainty:** Paired mean difference (`bounded_advisory_meta - strong_tuned_frozen`) is **`-0.0013`**, bootstrap 95% CI **`[-0.0121, +0.0106]`** across `20` confirmation seeds.
- **Preregistered acceptance criterion:** `meta_strictly_beats_all_conventional` required strictly positive CI lower bound (`ci_low > 0`) vs every conventional comparator under matched lifecycle compute (`54,400 == 54,400` ops).
- **Exact epistemic classification:** **Hypothesis H-R6-06 (superiority) is CONTRADICTED** (CI straddles zero and point estimate is slightly negative, while zero-tuning `frozen_default` achieves `0.5036` at `16,000` ops — `3.4×` cheaper). Note carefully: we do **not** claim strict inferiority of meta-learning relative to `strong_tuned_frozen` (CI includes positive values up to `+0.0106`, and meta-learning achieved lower `p_harm = 0.0050` vs `0.0125`), but it fails to justify its complexity or offline compute budget as a default.

### 3.2 Deployable vs. Privileged Information in `H_correct_novel` and `failure_triggered`
Direct source inspection of [`../round6/experiments/run_r6_suite.py`](../round6/experiments/run_r6_suite.py) (`lines 206–410`):
- **`H_correct_novel` (`86/100`, `+21/-0`):** Uses benchmark-authored `tk.novel_principle` — **PRIVILEGED diagnostic upper bound on content quality**, NOT deployable retrieval.
- **`failure_triggered` (`82/100`, `+17/-0`) & `clar_selective_post_fail` (`81/100`, `+16/-0`):** Uses **STRICTLY DEPLOYABLE information** — seeded exclusively from real observable `dev` LLM execution traces (`_seed_advisor_from_real_dev_traces`, zero `tk.novel_principle`, zero `expected=`) plus public verifier `error_class` and a generic verification nudge when no historical match passes threshold.

### 3.3 Why Zero Observed Harm (`+17/-0`) Was Partially Guaranteed by Experimental Construction
Direct inspection of [`../round6/experiments/run_r6_suite.py`](../round6/experiments/run_r6_suite.py) **`lines 372–380`**:
```python
# POST_FIRST_FAIL: Turn 1 runs unmodified first! Zero harm on Turn-1 passes!
if base_entry["ver"].passed:
    rec = copy.deepcopy(base_rec)
```
- **Critical Skeptical Finding:** In Round 6's single-turn tasks, `failure_triggered` and `clar_selective_post_fail` **never intervene when Turn 1 passes (`Y_0 = 1`)**, so `p_harm = P(Y_a = 0, Y_0 = 1) = 0` holds **identically by construction**!
- **Why this is NOT a universal safety guarantee:** In multi-step, long-horizon environments with **irreversible actions, destructive side effects, or finite budgets**, waiting for an action to fail can be **unrecoverable**! Round 7 directly tests this limitation in `CLAR-R7-05` by comparing purely reactive `failure_triggered` supervision against **`failure + prospective-precondition`** supervision on long-horizon tasks containing irreversible hazards.
