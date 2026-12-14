# CLAR-Causal Round 7 — CLAR-Plan
## Persistent Strategic Intelligence, Hierarchical Planning, and Event-Driven Executive Control

Round 7 builds, adversarially audits, and evaluates **CLAR-Plan**, a persistent analytical-causal executive planning substrate backed by transactional SQLite WAL storage, sealed HMAC verification, sparse BIC prospective world models, causal plan repair, deterministic proactive+reactive supervision, and native Tenstorrent Grayskull `e150`/`e75` execution (zero Ollama runtime).

---

## Headline Untouched Confirmation Scorecard

| Investigation | Confirmation Result | Verdict |
|---|---|---|
| **`R7-01` Persistent Strategic State** | `9/9` modes PASS; real `os._exit(0)` crash (`PID 999304 -> 999305`); `0` dup actions; `25`-tok briefing | **CONFIRMED** |
| **`R7-02` Prospective World Models** | OOD $H=16$ MAE: `learned_scm = 0.1397` vs `recurrent_mlp = 1.2399` (`+1.100`, CI `[0.669, 1.520]`) | **CONFIRMED** (`MEDIUM-L1`) |
| **`R7-03` Anti-Filler Depth ($D=4\dots 256$)** | `htn`/`clar` viable through $D=256$ (`185×`/`72×` fewer exp than capped A* at $D=64$); `goap_backward` fastest on det. chains | **CONFIRMED vs flat** |
| **`R7-04` 6D Resource Planning** | `clar_resource_aware = 20/20` (`100%`) vs `resource_blind = 0/20` (planning overhead billed) | **CONFIRMED** |
| **`R7-05` Executive Supervision** | `failure_plus_prospective = 20/20` (`0%` irrev fail) vs `failure_triggered = 10/20` (`+50%`, CI `[0.25, 0.75]`); ties learned gate | **CONFIRMED (retain det.)** |
| **`R7-06` Dynamic Causal Plan Repair** | `clar_causal_repair`: `100%` feas, `89.75%` preserved, `0` repeats, `0.9083` prob vs `full_restart` (`0%` pres, `4.45` rep) | **CONFIRMED** |
| **`R7-07` Plan Credit & Cooperation** | 3-credit split (`+0.85/+0.42/-0.18`); $I_{AB} = +0.4275$ (`[0.364, 0.493]`); **backward-GOAP `coop_gain = 0.0`** | **PARTIAL (`MEDIUM-L2`)** |
| **`R7-08` Decisive Integrated (A–I)** | `G/H_clar_plan = 95%` vs `D_goal_graph = 25%` (`+70%`), `E_htn = 50%` (`+45%`), `A/C = 0%` (`+95%`); `H` ties `G` | **CONFIRMED (`H=G` tie)** |
| **`R7-09` Live `e150` `4K–40K` Long-Context** | `199`-tok CLAR (`2.65s`, `137.7 J`, PASS) beats `10.7K–40.9K` full history (`33–127s`, `1.7–6.6 kJ`, FAIL at `40K`); ties TF-IDF RAG (`250` tok, `2.79s`) | **CONFIRMED vs long-ctx** |
| **`R7-09` Live `e150` Single-Turn Workflows** | **`G_clar_plan_briefing = 3/6` (`50%`) WORSE than `A/B/C = 4/6` (`66.7%`)** (`-1/6` pre-task anchoring harm!) | **CONTRADICTED** |
| **`R7-10` Cross-Family Transfer** | Adaptive WM cuts held-out permuted MAE `5.59×` (`0.3170 -> 0.0567`), beats continual (`95%` vs `50%`), **ties frozen (`95%`)** | **PARTIAL** |
| **Sec 25 Hardware Topologies (Live)** | `e150`/`e75` kernels `4.61×`/`4.12×` vs FP32 (`0.000445` regret), **BUT Topology D (`CPU+e150`, `3.25s`, `45W`) beats dual Topology A (`3.24s`, `74W`)** | **TOPOLOGY D RECOMMENDED** |

---

## Navigation Index (All 23 Required Reports)

- **Core Synthesis:** [`FINAL-REPORT-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/FINAL-REPORT-R7.md) | [`RESULTS-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/RESULTS-R7.md) | [`COUNTEREVIDENCE-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/COUNTEREVIDENCE-R7.md) | [`AUDIT-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/AUDIT-R7.md)
- **Foundations & Protocol:** [`REPRODUCTION-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/REPRODUCTION-R7.md) | [`ARCHITECTURAL-DISPOSITIONS-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/ARCHITECTURAL-DISPOSITIONS-R7.md) | [`SPEC-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/SPEC-R7.md) | [`FORMAL-SEMANTICS-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/FORMAL-SEMANTICS-R7.md) | [`CONSTRUCT-REGISTRY-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/CONSTRUCT-REGISTRY-R7.md) | [`HYPOTHESES-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/HYPOTHESES-R7.md) | [`EXPERIMENTS-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/EXPERIMENTS-R7.md)
- **Subsystem Investigations:** [`PERSISTENT-STRATEGIC-STATE.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/PERSISTENT-STRATEGIC-STATE.md) | [`PROSPECTIVE-WORLD-MODELS.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/PROSPECTIVE-WORLD-MODELS.md) | [`HIERARCHICAL-PLANNING.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/HIERARCHICAL-PLANNING.md) | [`EVENT-DRIVEN-EXECUTIVE.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/EVENT-DRIVEN-EXECUTIVE.md) | [`PLAN-REPAIR.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/PLAN-REPAIR.md) | [`PLAN-CREDIT.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/PLAN-CREDIT.md) | [`PROCEDURE-COMPOSITION.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/PROCEDURE-COMPOSITION.md) | [`RESOURCE-CONSTRAINED-PLANNING.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/RESOURCE-CONSTRAINED-PLANNING.md) | [`LONG-CONTEXT-COMPARISON.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/LONG-CONTEXT-COMPARISON.md) | [`HERMES-INTEGRATION-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/HERMES-INTEGRATION-R7.md) | [`HARDWARE-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/HARDWARE-R7.md)

---

## Reproducibility Commands

```bash
source env.sh
# 1. Run full unit, differential, 25 mandatory behavioral mutation, and regression test suite (34 tests)
pytest -q clar-causal/round7/tests/ clar-causal/round7/mutation_tests/ clar-causal/round7/regression_corpus/

# 2. Run 12-stage real OS-crash E2E demonstration
python clar-causal/round7/experiments/run_r7_e2e_demo.py

# 3. Verify 20-module SHA-256 frozen manifest integrity
python -c "import json, hashlib, pathlib; r=pathlib.Path('clar-causal/round7'); m=json.loads((r/'protocols/implementation_manifest_r7.json').read_text()); assert all(hashlib.sha256((r/k).read_bytes()).hexdigest()==v for k,v in m['files'].items()); print('OK:', len(m['files']), 'frozen modules verified')"
```
