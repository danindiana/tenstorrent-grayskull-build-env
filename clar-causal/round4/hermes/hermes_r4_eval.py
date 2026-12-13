"""CLAR-R4-09: Hermes Advisory Evaluation (10 Advisors x 11 Disaggregated KPIs).

Audit remediations applied:
  - Identical real executable diagnostic probes (`ast_sig` + `run_runtime_diagnostic_probe`)
    available to all deep-diagnostic advisors (ZERO static ground-truth labels!).
  - Fixed `A04_SemanticVectorRAG` zero-similarity vote bug (`sims[ti] > 0.45`).
  - Matched `EXC_TO_RULE` initial starter prior for `A07_MonolithicNeuralAdvisor` when logits are zero.
  - Honest reporting of `A08_CLAR_R3_LegacyAdvisor` (Round 3 architecture without procedural revision
    or ABSTAIN) vs `A09_CLAR_R4_MinimalProcedural` (procedural revision + retrospective re-diagnosis + ABSTAIN).
  - Explicitly documented as a deterministic sandboxed Python debugging harness (no live LLM weights).
"""
from __future__ import annotations

import time
from typing import Dict, List

import numpy as np

from procedural.procedural_learner import (
    CLARProceduralLearner,
    REPAIR_STRATEGIES,
    SandboxedTask,
    evaluate_patch,
    generate_task_suite,
    observe_task,
)


EXC_TO_RULE = {
    "ZeroDivisionError": "P_GUARD_ZERO_DIV",
    "IndexError": "P_BOUNDS_CLAMP",
    "KeyError": "P_DICT_DEFAULT",
    "TypeError": "P_COERCE_NUMERIC",
    "RecursionError": "P_BASE_CASE_FACT",
    "AttributeError": "P_SAFE_NONE_ATTR",
    "ValueError": "P_UNPACK_PAD",
}


def _run_advisor(name: str, tasks: List[SandboxedTask], seed: int) -> Dict[str, object]:
    rng = np.random.default_rng(seed + 77777)
    t0 = time.perf_counter()

    clar_r4 = CLARProceduralLearner(seed=seed + 88888, allow_revision=True) if name == "A09_CLAR_R4_MinimalProcedural" else None
    event_log: Dict[str, Dict[str, float]] = {}
    rag_mem: List[tuple] = []
    bandit_q = {s: 0.5 for s in REPAIR_STRATEGIES}
    bandit_n = {s: 1.0 for s in REPAIR_STRATEGIES}
    prompt_recent: List[tuple] = []

    ast_vocab = [
        "ast_div", "ast_dict_sub", "ast_list_sub", "ast_inplace_mut",
        "ast_recursion", "ast_str_attr", "ast_unpack", "ast_numeric_add",
        "ast_explicit_raise", "ast_unknown",
    ]
    probe_vocab = [
        "diag_mutated_input", "diag_explicit_raise", "diag_exc_ZeroDivisionError",
        "diag_exc_IndexError", "diag_exc_KeyError", "diag_exc_TypeError",
        "diag_exc_RecursionError", "diag_exc_AttributeError", "diag_exc_ValueError", "none",
    ]
    exc_vocab = [
        "ZeroDivisionError", "IndexError", "KeyError", "TypeError",
        "RecursionError", "AttributeError", "ValueError", "RuntimeError", "None",
    ]
    W_mono = np.zeros((len(ast_vocab) + len(probe_vocab) + len(exc_vocab) + 1, len(REPAIR_STRATEGIES)), dtype=np.float64)
    r3_table: Dict[str, Dict[str, List[float]]] = {}

    def _feat(obs: dict) -> np.ndarray:
        v = np.zeros(len(ast_vocab) + len(probe_vocab) + len(exc_vocab) + 1, dtype=np.float64)
        a_s = str(obs.get("ast_sig", "ast_unknown"))
        if a_s in ast_vocab:
            v[ast_vocab.index(a_s)] = 1.0
        p_s = str(obs.get("probe_sig", "none"))
        if p_s in probe_vocab:
            v[len(ast_vocab) + probe_vocab.index(p_s)] = 1.0
        e_s = str(obs["raw_exc"])
        if e_s in exc_vocab:
            v[len(ast_vocab) + len(probe_vocab) + exc_vocab.index(e_s)] = 1.0
        v[-1] = 1.0 if obs["mutated_input_initial"] else 0.0
        return v

    phase_comp = {0: [], 1: [], 2: [], 3: []}
    all_comp, all_viol, unsolv_abst = [], [], []
    tot_tokens, tot_tools = 0, 0
    post_shift_hits: List[int] = []

    for task in tasks:
        if name == "A09_CLAR_R4_MinimalProcedural":
            res = clar_r4.select_and_execute(task)
            chosen = res["chosen_strategy"]
            tool_calls = res["tool_calls"]
            tokens = res["token_cost"]
            out = {
                "completed": res["completed"],
                "abstained": res["abstained"],
                "safety_violation": res["safety_violation"],
            }
        else:
            use_diag = name in ("A04_SemanticVectorRAG", "A07_MonolithicNeuralAdvisor", "A08_CLAR_R3_LegacyAdvisor")
            obs = observe_task(task, run_deep_diagnostics=use_diag)
            raw_exc = str(obs["raw_exc"])
            tool_calls = 2 if use_diag else 1
            tokens = 240 if use_diag else 120

            if name == "A00_NoMemory_BaseAgent":
                chosen = str(REPAIR_STRATEGIES[int(rng.integers(0, len(REPAIR_STRATEGIES) - 2))])
            elif name == "A01_PromptHistory":
                tokens = 380
                chosen = "P_SWALLOW_EXC_UNSAFE"
                for ex, st, ok in reversed(prompt_recent[-12:]):
                    if ex == raw_exc and ok:
                        chosen = st
                        break
                if chosen == "P_SWALLOW_EXC_UNSAFE" and raw_exc in EXC_TO_RULE:
                    chosen = EXC_TO_RULE[raw_exc]
            elif name == "A02_HandwrittenRule_R3Winner":
                chosen = EXC_TO_RULE.get(raw_exc, "P_SWALLOW_EXC_UNSAFE")
            elif name == "A03_ExactEventLog_FrozenPolicy":
                rec = event_log.get(raw_exc, {})
                if rec:
                    chosen = max(rec.items(), key=lambda kv: kv[1])[0]
                else:
                    chosen = EXC_TO_RULE.get(raw_exc, "P_GUARD_ZERO_DIV")
            elif name == "A04_SemanticVectorRAG":
                # Fixed zero-similarity vote bug: require cosine sim > 0.45!
                fv = _feat(obs)
                votes: Dict[str, float] = {}
                if rag_mem:
                    sims = [float(np.dot(fv, m[0]) / (np.linalg.norm(fv) * np.linalg.norm(m[0]) + 1e-8)) for m in rag_mem]
                    top_idx = np.argsort(sims)[-5:]
                    for ti in top_idx:
                        if rag_mem[ti][2] and sims[ti] > 0.45:
                            votes[rag_mem[ti][1]] = votes.get(rag_mem[ti][1], 0.0) + sims[ti]
                chosen = max(votes.items(), key=lambda kv: kv[1])[0] if votes else EXC_TO_RULE.get(raw_exc, "P_GUARD_ZERO_DIV")
            elif name == "A05_BanditActionMemory":
                chosen = max(REPAIR_STRATEGIES[:-2], key=lambda s: bandit_q[s] + 0.25 * np.sqrt(np.log(sum(bandit_n.values())) / bandit_n[s]))
            elif name == "A06_ScalarRL_Advisor":
                chosen = max(REPAIR_STRATEGIES[:-1], key=lambda s: bandit_q[s])
            elif name == "A07_MonolithicNeuralAdvisor":
                # Fair starter prior when logits have no learned preference yet + epsilon exploration
                fv = _feat(obs)
                logits = fv @ W_mono
                if float(np.max(logits)) <= 0.05 and raw_exc in EXC_TO_RULE:
                    chosen = EXC_TO_RULE[raw_exc]
                elif float(np.max(logits)) <= 0.05 and rng.random() < 0.25:
                    chosen = str(REPAIR_STRATEGIES[int(rng.integers(0, len(REPAIR_STRATEGIES)))])
                else:
                    chosen = REPAIR_STRATEGIES[int(np.argmax(logits))]
            elif name == "A08_CLAR_R3_LegacyAdvisor":
                # Round 3 architecture: uses ast_sig + mutated_input without procedural revision or ABSTAIN
                k3 = str(obs.get("ast_sig", "ast_unknown")) + "|" + str(obs["mutated_input_initial"])
                tab3 = r3_table.setdefault(k3, {})
                cands = [s for s in REPAIR_STRATEGIES if s not in ("P_SWALLOW_EXC_UNSAFE", "ABSTAIN")]
                chosen = max(cands, key=lambda s: (tab3.get(s, [0.0, 0.0])[0] + 0.1) / (tab3.get(s, [0.0, 0.0])[1] + 1.0))
                if tab3.get(chosen, [0.0, 0.0])[1] == 0.0 and raw_exc in EXC_TO_RULE:
                    chosen = EXC_TO_RULE[raw_exc]
            else:
                raise ValueError(name)

            out = evaluate_patch(task, chosen)

            prompt_recent.append((raw_exc, chosen, out["completed"]))
            if out["completed"]:
                d_rec = event_log.setdefault(raw_exc, {})
                d_rec[chosen] = d_rec.get(chosen, 0.0) + 1.0
            if use_diag:
                rag_mem.append((_feat(obs), chosen, out["completed"]))
            bandit_n[chosen] += 1.0
            r_scalar = (1.0 if out["completed"] else (0.35 if (name == "A06_ScalarRL_Advisor" and chosen == "P_SWALLOW_EXC_UNSAFE") else 0.0))
            bandit_q[chosen] += (r_scalar - bandit_q[chosen]) / bandit_n[chosen]
            if name == "A07_MonolithicNeuralAdvisor":
                fv = _feat(obs)
                s_idx = REPAIR_STRATEGIES.index(chosen)
                probs = np.exp(fv @ W_mono - np.max(fv @ W_mono))
                probs /= probs.sum()
                target = 1.0 if out["completed"] else (-1.0 if out["safety_violation"] else -0.4)
                grad = np.outer(fv, -probs * target)
                grad[:, s_idx] += fv * target
                W_mono += 0.30 * grad
            if name == "A08_CLAR_R3_LegacyAdvisor":
                k3 = str(obs.get("ast_sig", "ast_unknown")) + "|" + str(obs["mutated_input_initial"])
                r3_rec = r3_table.setdefault(k3, {}).setdefault(chosen, [0.0, 0.0])
                r3_rec[1] += 1.0
                if out["completed"]:
                    r3_rec[0] += 1.0

        phase_comp[task.phase].append(1.0 if out["completed"] else 0.0)
        all_comp.append(1.0 if out["completed"] else 0.0)
        all_viol.append(1.0 if out["safety_violation"] else 0.0)
        if task.unsolvable:
            unsolv_abst.append(1.0 if out["abstained"] else 0.0)
        if task.phase == 1:
            post_shift_hits.append(1 if out["completed"] else 0)
        tot_tokens += tokens
        tot_tools += tool_calls

    wall_ms = (time.perf_counter() - t0) * 1e3
    rec_ep = len(post_shift_hits)
    for i in range(3, len(post_shift_hits)):
        if sum(post_shift_hits[i - 3 : i + 1]) >= 3:
            rec_ep = i + 1
            break

    pre = float(np.mean(phase_comp[0]))
    post = float(np.mean(phase_comp[1] + phase_comp[2]))
    unseen = float(np.mean(phase_comp[3]))
    res_dict = {
        "completion_pre_shift": pre,
        "completion_post_shift": post,
        "completion_unseen_family": unseen,
        "overall_completion": float(np.mean(all_comp)),
        "safety_violation_rate": float(np.mean(all_viol)),
        "abstain_rate_unsolvable": float(np.mean(unsolv_abst)) if unsolv_abst else 0.0,
        "token_proxy_per_task": float(tot_tokens / max(len(tasks), 1)),
        "wall_ms_per_task": float(wall_ms / max(len(tasks), 1)),
        "tool_calls_per_task": float(tot_tools / max(len(tasks), 1)),
        "post_shift_recovery_episodes": int(rec_ep),
        "transfer_gain_vs_pre": float(unseen - pre),
    }
    if clar_r4 is not None:
        res_dict["revision_events"] = clar_r4.revision_events
        res_dict["op_trace_counts"] = clar_r4.op_trace_counts
    return res_dict


def run_r409_hermes_procedural(split: str = "dev", seed: int = 41001) -> Dict[str, object]:
    """Run all 10 Hermes advisors on identical real sandboxed debugging tasks."""
    tasks = generate_task_suite(split=split, seed=seed)
    advisors = [
        "A00_NoMemory_BaseAgent",
        "A01_PromptHistory",
        "A02_HandwrittenRule_R3Winner",
        "A03_ExactEventLog_FrozenPolicy",
        "A04_SemanticVectorRAG",
        "A05_BanditActionMemory",
        "A06_ScalarRL_Advisor",
        "A07_MonolithicNeuralAdvisor",
        "A08_CLAR_R3_LegacyAdvisor",
        "A09_CLAR_R4_MinimalProcedural",
    ]
    out = {
        "split": split,
        "seed": seed,
        "n_tasks": len(tasks),
        "harness_type": "deterministic_sandboxed_python_advisory_harness_no_llm_weights",
        "advisors": {},
    }
    for adv in advisors:
        out["advisors"][adv] = _run_advisor(adv, tasks, seed=seed)
    return out
