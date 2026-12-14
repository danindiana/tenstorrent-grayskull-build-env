# CLAR-R6-03B: Communication Timing & Cognitive Interference

**Source artifact:** [`results/r6_suite_confirm.json`](results/r6_suite_confirm.json) (`R6-03_encoding_and_timing.timing_points`, $N=25$ balanced confirmation tasks, baseline unmodified `12/25 = 48.0%`, frozen recipient `qwen3:4b-q4_K_M`, all multi-turn LLM calls and token costs billed honestly via [`communication/timing.py`](communication/timing.py)).

---

## 1. Timing Modes Evaluated (8 Intervention Points, $N=25$)

| Timing Mode | Mean LLM Calls | Advised (`/25`) | Pass (`/25`) | $\Delta p$ | 95% CI | Help / Harm | McNemar $p$ | Total Tok ($\Delta$ Tok) | Adv Tok | Mean Lat (ms) | Passes/1k Tok | Harm-Pen. Util |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| *Unmodified Baseline* | `1.00` | `0` | `12/25 (48.0%)` | `+0.000` | `[+0.000, +0.000]` | `+0 / -0` | `1.0000` | `4,167 (+0)` | `0` | — | `2.88` | `+0.0000` |
| `PRE_TASK` | `1.00` | `25` | `20/25 (80.0%)` | `+0.320` | `[+0.160, +0.520]` | `+8 / -0` | `0.0078` | `5,845 (+1,678)` | `1,675` | `6,423.1` | `3.42` | `+0.3066` |
| `POST_FIRST_OBS` | `1.00` | `25` | `19/25 (76.0%)` | `+0.280` | `[+0.000, +0.520]` | `+10 / -3` | `0.0923` | `5,930 (+1,763)` | `1,756` | `5,503.1` | `3.20` | `+0.1459` |
| **`POST_FIRST_FAIL`** | `1.52` | `13` | **`24/25 (96.0%)`** | **`+0.480`** | **`[+0.280, +0.680]`** | **`+12 / -0`** | **`0.0005`** | `7,800 (+3,633)` | `1,305` | `5,462.9` | `3.08` | `+0.4509` |
| `POST_REPEAT_FAIL` | `1.72` | `5` | `22/25 (88.0%)` | `+0.400` | `[+0.200, +0.600]` | `+10 / -0` | `0.0019` | `8,357 (+4,190)` | `542` | `5,836.9` | `2.63` | `+0.3665` |
| `PRE_DECISION` | `2.00` | `25` | `17/25 (68.0%)` | `+0.200` | `[+0.040, +0.360]` | `+5 / -0` | `0.0625` | `10,980 (+6,813)` | `2,602` | `7,622.6` | `1.55` | `+0.1455` |
| `VERIFICATION` | `2.00` | `25` | `19/25 (76.0%)` | `+0.280` | `[+0.120, +0.480]` | `+7 / -0` | `0.0156` | `10,974 (+6,807)` | `2,577` | `9,196.5` | `1.73` | `+0.2255` |
| **`RECIPIENT_REQUESTED`** | `2.00` | **`0`** | **`12/25 (48.0%)`** | **`+0.000`** | `[+0.000, +0.000]` | `+0 / -0` | `1.0000` | `8,183 (+4,016)` | **`0`** | `5,452.3` | `1.47` | **`-0.0321`** |
| **`ADAPTIVE_LEARNED`** | **`1.28`** | `15` | **`24/25 (96.0%)`** | **`+0.480`** | **`[+0.280, +0.680]`** | **`+12 / -0`** | **`0.0005`** | **`6,547 (+2,380)`** | `1,181` | `5,537.9` | **`3.67`** | **`+0.4610`** |

---

## 2. Behavioral Interference & Mechanistic Findings

1. **Timing Dramatically Changes Both Accuracy and Harm for the Exact Same Message:**
   - Delivering the same content at `POST_FIRST_FAIL` or `ADAPTIVE_LEARNED` achieves **`24/25 (96.0%, +12/-0, p=0.0005)`**, versus `20/25 (80%)` at `PRE_TASK` and `17/25 (68%)` at `PRE_DECISION`.
   - **Premature Mid-Stream Interference (`POST_FIRST_OBS`):** Injecting advice right after an initial observation (before knowing whether the recipient's draft will pass) breaks **`3` previously passing tasks** (`+10/-3`, dropping McNemar to nonsignificant $p = 0.0923$ and collapsing utility to `+0.1459`).
   - **Late / Unconditional Two-Turn Overhead (`PRE_DECISION`, `VERIFICATION`):** Always invoking a second pass doubles LLM calls (`2.00`) and blows token expenditure to `~10,980` tokens (`+6,810` overhead, `1.55–1.73` passes/1k tok) while underperforming `POST_FIRST_FAIL` (`24/25`) because the model anchors to its own already-emitted draft.
2. **Recipient-Requested Advice Completely Fails (`0/25` Requests):**
   - Under `RECIPIENT_REQUESTED`, the frozen `qwen3:4b-q4_K_M` model was explicitly given a tool/prompt option to request advice when uncertain. It requested advice on **`0/25` tasks**—even on the `13/25` tasks it failed—spending `+4,016` extra prompt/deliberation tokens for **`0` rescues (`-0.0321` utility)**.
   - **Conclusion:** Small-to-midsize LLMs exhibit severe metacognitive overconfidence; relying on self-requested help is strictly dominated by external verifier-triggered intervention.
3. **Why `ADAPTIVE_LEARNED` Beats `POST_FIRST_FAIL` on Efficiency (`3.67` vs `3.08` passes/1k tok):**
   - When the advisor holds high-confidence structured advice and predicts high failure risk, `ADAPTIVE_LEARNED` intervenes `PRE_TASK` (1 LLM call) on hard tasks and falls back to `POST_FIRST_FAIL` otherwise—matching `POST_FIRST_FAIL`'s **`24/25 (96.0%, +12/-0)`** ceiling while cutting mean LLM calls from `1.52 → 1.28` and overhead tokens by **34.5%** (`+2,380` vs `+3,633`).
   - **Caveat:** `R6-03` uses high-quality content objects $K_t$ to isolate timing/encoding; on real deployable retrieval (`R6-02/09`), where candidate quality is uncertain, unconditional `POST_FIRST_FAIL` remains safer because it strictly guarantees `0` pre-task harms.
4. **Behavioral Cognitive Interference Decomposition (`R6-01`, $N=100$):**
   - Separating length interference (`lenH` = harm rate of `F_length_matched_placebo`) from semantic interference (`semH` = excess harm beyond length-matched placebo):
     - Length-only interference (`F_length_matched_placebo`): `lenH = +0.020` (`2/100` tasks perturbed negatively by neutral text).
     - Semantic interference of misleading advice (`I_misleading_v1`): **`semH = +0.130`** (`15/100` total harmed = `2%` length perturbation + `13%` active semantic hijacking).
     - Semantic interference of random historical advice (`E_random_advice`): `semH = +0.040` (`6/100` harmed).
     - Actionable novel/redundant advice (`H_correct_novel`, `G_correct_redundant`): `semH = -0.020` (`0/100` harmed — actively protects against length perturbation).
