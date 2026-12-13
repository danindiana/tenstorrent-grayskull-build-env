# CLAR-Causal Round 5 — Live Frozen-Weight LLM Benchmarks (`R5-09`)

> **Classification:** Confirmed Live-LLM Experimental Result (`qwen3:4b-q4_K_M`, `/no_think`, `temperature=0.0`, 18 untouched confirmation tasks, `H-R5-09: PARTIALLY_SUPPORTED`).

---

## 1. Benchmark Protocol & Honesty Guarantees

`benchmarks/live_llm_benchmark.py` runs **100% real live HTTP inference** against local frozen-weight Ollama `qwen3:4b-q4_K_M` (`temperature=0.0`, `seed=42`, `/no_think`) on **18 strictly unseen confirmation tasks** across three families (`6` executable Python/NumPy sandbox debugging tasks, `6` causal-inference/identifiability analytical tasks, `6` hardware/contract systems-diagnosis tasks):
- **Zero fabricated outcomes:** Every software task splices the LLM's output into real Python code and executes unit assertions inside an allow-listed sandbox (`MUT-R5-16`).
- **Zero synthetic sabotage & zero oracle hints:** Prior history is seeded strictly from genuine live `dev` execution traces (real LLM passes & real LLM failures, `3/6` unmodified on `dev`), with zero hand-written oracle gold rules.
- **Strict Ollama token conservation (`MUT-R5-18`):** Every advisor token is billed verbatim via `prompt_eval_count` and `eval_count` (`prompt_tokens >= base_prompt_tokens` enforced strictly).

---

## 2. One-Shot Confirmation Results (`18` Live Verified Tasks)

| Advisor Comparator | Verified Passed | Completion % | Total Tokens | Advisor Prompt Tokens | **Passes / 1k Tokens** | Abstain % |
|---|---:|---:|---:|---:|---:|---:|
| **`clar_frozen`** *(causal credit filter + fixed $\psi_0$)* | **`11 / 18`** | **`61.1%`** | **`2,746`** | `+261` | **`4.01`** | `72.2%` |
| `handwritten_rule_advisor` *(static domain checklist)* | **`11 / 18`** | **`61.1%`** | `3,385` | `+936` | `3.25` | `0.0%` |
| `unmodified_llm` *(detached baseline)* | `10 / 18` | `55.6%` | `2,505` | `0` | `3.99` | `100.0%` |
| `clar_minimal_adaptive` *(online $\psi_t$ adaptation)* | `10 / 18` | `55.6%` | `2,785` | `+299` | `3.59` | `66.7%` |
| `semantic_rag_advisor` *(lexical RAG, no credit filter)* | `8 / 18` | `44.4%` | `4,032` | `+1,564` | `1.98` | `0.0%` |
| `exact_ledger_advisor` *(verbatim history, no filter)* | `8 / 18` | `44.4%` | `4,068` | `+1,600` | `1.97` | `0.0%` |

---

## 3. Key Scientific Takeaways (`H-R5-09: PARTIALLY_SUPPORTED`)

1. **Naive history injection actively harms a frozen 4B LLM:** Both `exact_ledger_advisor` (`8/18`, `44.4%`, `4,068` tok) and `semantic_rag_advisor` (`8/18`, `44.4%`, `4,032` tok) **degraded completion by `-11.1%` below the unmodified LLM (`10/18`)** while inflating token cost by **`+62%`** because unfiltered retrieval injected failed/irrelevant historical traces into the 4B model's context!
2. **Causal credit filtering + calibrated abstention (`clar_frozen`) is genuinely protective and token-efficient:** `clar_frozen` abstained on `72.2%` of tasks where verified support was weak, spending only **`+261` advisor tokens** (`6×` less than RAG/ledger) to achieve **`11/18 (61.1%)`** and the **highest verified pass-per-1k-tokens efficiency (`4.01`)** of all 6 systems — matching `handwritten_rule_advisor` (`11/18`) at **`675` fewer advisor tokens** (`3.6×` lower prompt overhead).
3. **Why `H-R5-09` is `PARTIALLY_SUPPORTED` rather than `CONFIRMED`:** The gain over `unmodified_llm` is modest (`+1/18` task, `11/18` vs `10/18`, within small-sample noise), and enabling online meta-adaptation (`clar_minimal_adaptive`) slightly lowered abstention (`72.2% -> 66.7%`), causing one extra noisy hint and dropping completion back to **`10/18` (`55.6%`)**.

![Live LLM Hermes Benchmark & Operator Composition](diagrams/fig_r5_05_live_llm_hermes_and_operators.png)
