# CLAR-Causal Round 7: Architectural Dispositions & Design Policy

Entering Round 7, architectural choices are strictly governed by verified Rounds 1–6 evidence (not biological analogy or speculation):

## 1. Retained Foundations
- **CLAR-Minimal analytical-neural core** (`252K` FLOPs, `184×` cheaper than modular neural).
- **Exact transactional historical event ledger** (append-only provenance, never overwritten by LLM narratives).
- **Retrospective causal inference** (`0` catastrophic failures across 300 R5 runs; `98.8%` ambiguity abstention).
- **Conditional cooperative learning** (proven non-FastICA sign-flipping synergy in R6-06A).
- **Typed computational operators & conditional contracts** (`validate_advisory_contract`, zero tool privilege escalation).
- **Explicit uncertainty, analytical temporal dynamics, deterministic drift detection, independent executable verification.**

## 2. Default Communication & Executive Supervision Policy
- **Normal execution:** Silence (`SILENCE` / `ABSTAIN`) is the default; never dump raw ledgers or continuous guidance into every LLM prompt.
- **Reactive repair:** Failure-triggered concise procedural messages (`minimal_procedure`, targeting ~64 tokens where feasible — never treated as universally optimal).
- **Proactive prevention (new in Round 7):** Intervene *before* action execution strictly when prospective guards detect:
  1. Irreversible / destructive actions with unmet prerequisites.
  2. Critical precondition or authorization violations.
  3. Predicted resource exhaustion or invalidated assumptions.
  4. Session restoration after process crash/interruption (concise structured strategic briefing).

## 3. Suspended or Rejected as Defaults
- Fixed neural reservoirs; unmotivated explicit geometric architectures.
- Ungated retrieval / conventional RAG (`R6-04`: `57–63/100`; `R6-09`: `+7/-7`).
- Continuous unsolicited advice (`R6-02`: `63/100`, `6` harms).
- General compute-expensive meta-learning (`R5`/`R6-06B`: fails compute-matched superiority vs tuned frozen).
- Passive pre-task online adaptation on 1-shot novel streams (`R6-10`: collapses to `95%` abstention, `64/100` vs `68/100` frozen).
- Universal FP64 reranking for Class C approximate candidate generation (`R6-07`: destroys speedup to `0.21×–0.42×`).

## 4. Hardware & LLM Runtime Policy for Round 7
- **Local LLM execution:** Default to our native standalone **Tenstorrent Grayskull `e150` (`device_id=0`)** `ttnn` engine (`grayskull-e150-qwen3/qwen3_e150_ttnn.py`, `qwen3:4b-q4_K_M`, `1,216 tok/s` prefill, native `4K–16K` DRAM + `32K–40K` Host-RAM offload, zero Ollama daemon dependency) serialized cleanly in a single process to avoid UMD multi-process locking.
- **CPU execution preserved strictly for:** Persistent SQLite executive state, transactional verification (Class A), exact dependency graphs, authorization checks, and small dense ops ($D \le 1024$).
- **External Hermes status:** External `hermes` CLI is not installed on host; all live integrations are explicitly classified as `HERMES_COMPATIBLE_LIVE_LLM_HARNESS`.
