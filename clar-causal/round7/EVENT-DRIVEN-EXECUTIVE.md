# Event-Driven Executive Supervision (`CLAR-R7-05`)

**Status:** Confirmed experimental result (`H-R7-05` **CONFIRMED**; deterministic `failure_plus_prospective` ties `learned_executive` -> **RETAIN DETERMINISTIC POLICY** per Section 13 & 33)  
**Implementation:** [`executive/event_executive.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/executive/event_executive.py), [`environments/planning_benchmarks.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/environments/planning_benchmarks.py)  
**Primary Results:** [`results/r7_core_confirm.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_core_confirm.json), [`diagrams/fig_r7_02_executive_and_repair.png`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/diagrams/fig_r7_02_executive_and_repair.png)

---

## 1. Motivation & Noisy-Detector Stress Test

Round 6 established that purely reactive `failure_triggered` communication (`82/100`, `+17/-0`) outperformed ungated continuous/RAG advice — *provided* failures are recoverable. Round 7 directly tests the failure mode of purely reactive supervision: **irreversible hazards** (e.g., executing a destructive operation with an unmet precondition) under a **realistic noisy precondition detector** (`6%` false-positive rate, `5%` miss rate — added after Audit `MEDIUM-2`).

Supported typed interventions (`10` total): `SILENCE`, `REQUEST_VERIFICATION`, `REQUEST_INFORMATION`, `REMIND_PRECONDITION`, `RECOMMEND_PROCEDURE`, `PROPOSE_LOCAL_REPAIR`, `PROPOSE_REPLAN`, `REPORT_RESOURCE_CONFLICT`, `REQUEST_AUTHORIZATION`, `ABSTAIN`.

---

## 2. Untouched Confirmation Results (`n = 20` Episodes, 8 Policies)

Verbatim confirmation outcomes from `r7_core_confirm.json` (`R7-05_executive_supervision`):

| Supervisory Policy | Verified Completion | Irreversible Failure Rate | Total Interventions | Supervisory Tokens | Harmful Interventions |
|---|---:|---:|---:|---:|---:|
| `unmodified` | `3/20` (`15.0%`) | `50.0%` | `0` | `0` | `0` |
| `recipient_requested` | `3/20` (`15.0%`) | `50.0%` | `0` | `0` | `0` |
| `failure_triggered` *(Round 6 reactive default)* | `10/20` (`50.0%`) | `50.0%` | `7` | `84` | `0` |
| `continuous` *(always advise)* | `16/20` (`80.0%`) | `0.0%` | `160` | `1,600` | **`9`** |
| `periodic` *(every $k$ steps)* | `18/20` (`90.0%`) | `0.0%` | `60` | `600` | **`2`** |
| **`failure_plus_prospective`** *(deterministic)* | **`20/20` (`100.0%`)** | **`0.0%`** | **`32`** | **`359`** | **`0`** |
| `learned_executive` | `20/20` (`100.0%`) | `0.0%` | `32` | `359` | `0` |
| `oracle_executive` *(privileged upper bound)* | `20/20` (`100.0%`) | `0.0%` | `23` | `207` | `0` |

**Primary Paired Contrast (`failure_plus_prospective` vs purely reactive `failure_triggered`):**
- $\Delta p = \mathbf{+0.50}$ (`+10/20` episodes), bootstrap 95% CI = **`[0.25, 0.75]`** (strictly positive!).

---

## 3. Key Scientific Conclusions

1. **Purely reactive supervision fails catastrophically on irreversible hazards:** `failure_triggered` recovers every *recoverable* fault (`+7/20` over `unmodified`), but suffers the exact same `50.0%` irreversible failure rate as `unmodified` because waiting for failure is already too late once an irreversible action fires.
2. **Recipient-requested supervision remains inert (`0` requests):** Replicating Round 6's `0/25` finding, the recipient never self-requests guidance (`3/20`, `0` interventions).
3. **Continuous & periodic guidance incur real cognitive-interference harm:** `continuous` (`1,600` tokens) causes **`9` harmful interventions** (`4` lost episodes -> `80%`), and `periodic` (`600` tokens) causes **`2` harmful interventions** (`90%`).
4. **Proactive precondition gating eliminates irreversible failure at low token cost:** `failure_plus_prospective` achieves `20/20` (`100%`) completion with `0%` irreversible failures and `0` harmful interventions using `359` tokens across `20` episodes (`17.95` tok/episode, `4.46×` cheaper than `continuous`), though the `6%` detector FP rate caused `9` extra conservative interventions vs `oracle_executive` (`32` vs `23` interventions; `359` vs `207` tokens).
5. **Section 13 & 33 Stop Condition Honored — Retain Deterministic Policy:** `learned_executive` achieved **identical** numbers to deterministic `failure_plus_prospective` (`20/20`, `32` interventions, `359` tokens). Because the learned policy showed zero measurable improvement over the simple deterministic rule, CLAR-Plan retains **deterministic `failure_plus_prospective`** as its default executive policy.
6. **Caution from Live LLM Confirmation (`R7-09`):** While `failure_plus_prospective` had `0` harmful interventions in the structured `R7-05` simulator, unconditional pre-task briefing injection on live Grayskull `e150` Qwen3 4B (`r7_cfm_int_01`) caused `-1/6` anchoring harm on a task the unmodified model already solved. Zero harm in `R7-05` must **not** be generalized to unsolicited pre-task prompting.
