"""CLAR-Causal Round 5 — Detachable Zero-Execution-Authority Hermes Advisor & Live Ollama Client.

Implements CR5-14 (`CLARMinimalAdvisor` with all 12 contract methods and 12-field `Advice`)
and CR5-15 (live frozen-weight local Ollama client with exact token conservation billing).

Hard invariants enforced by construction:
  1. Zero execution authority: advisor holds NO tool handles; `execute_tool()` raises PermissionError.
  2. Zero LLM weight changes: calls frozen Ollama model (`qwen3:4b-q4_K_M`, `/no_think`, `temperature=0.0`).
  3. Complete token conservation: `total_tokens == base_prompt_tokens + advisor_prompt_tokens + completion_tokens`
     verified directly against Ollama API `prompt_eval_count` and `eval_count`.
  4. Explicit separable advisor state: `(task_credit_theta, advisor_meta_psi, exact_ledger)`.
"""

from __future__ import annotations

import copy
import json
import math
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_LLM_MODEL = "qwen3:4b-q4_K_M"


@dataclass(frozen=True)
class Advice:
    """Required 12-field structured Advice object (never a flattened scalar confidence)."""

    advice_id: str
    recommendation_type: str  # "PROCEDURE" | "WARNING" | "VERIFICATION_CHECK" | "ABSTAIN"
    recommended_action: str
    expected_objective_effects: dict[str, float]  # multidimensional: {"pass_rate": ..., "token_delta": ...}
    uncertainty_bounds: dict[str, tuple[float, float]]
    supporting_event_ids: tuple[str, ...]
    applicable_preconditions: tuple[str, ...]
    failure_modes: tuple[str, ...]
    estimated_cost: dict[str, float]
    provenance: str
    abstain_flag: bool
    abstain_reason: str


@dataclass
class AdvisorMetaPolicy:
    """Separable meta-learning policy psi_advisor governing retrieval, credit weighting & abstention."""

    credit_weight: float = 0.65          # Weight on causal procedure credit vs raw lexical similarity
    similarity_weight: float = 0.35      # Weight on lexical/structural feature similarity
    abstain_uncertainty_thresh: float = 0.55  # Abstain if uncertainty exceeds threshold
    min_support_score: float = 0.12      # Minimum relevance score before advising
    max_hints: int = 2                   # Maximum concise verified procedures injected (controls token cost!)
    penalize_negative_credit: bool = True
    version: str = "clar-r5-advisor-meta-v1"


_PROMPT_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "only", "one", "exact",
        "protocol", "token", "respond", "output", "single", "python", "expression",
        "explanation", "code", "buggy", "fix", "check", "must", "what", "when",
        "where", "which", "return", "replace", "corrected", "using", "each", "has",
        "are", "not", "can", "into", "instead", "have", "without", "any", "all",
        "should", "action", "execute", "compute", "classify", "def", "array",
    }
)


def _tokenize_text(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_]+", text.lower())
        if len(tok) >= 3 and tok not in _PROMPT_STOPWORDS
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return float(len(a & b) / max(1, len(a | b)))


class CLARMinimalAdvisor:
    """Detachable zero-execution-authority advisor implementing all 12 Section-15 methods."""

    def __init__(
        self,
        *,
        mode: str = "clar_minimal_adaptive",
        meta_policy: AdvisorMetaPolicy | None = None,
    ) -> None:
        self.mode = mode
        self.meta_policy: AdvisorMetaPolicy = (
            copy.deepcopy(meta_policy) if meta_policy is not None else AdvisorMetaPolicy()
        )
        # Strictly separated state components (theta, psi, E)
        self.ledger: list[dict[str, Any]] = []
        self.action_credits: dict[str, dict[str, float]] = {}   # theta: per-action multidimensional credit
        self.procedure_credits: dict[str, dict[str, float]] = {}  # theta: per-procedure credit + counts
        self.procedure_texts: dict[str, dict[str, Any]] = {}
        self.disposition_log: list[dict[str, Any]] = []
        self._event_seq: int = 0
        self._advice_seq: int = 0
        self.task_frozen: bool = False
        self.meta_frozen: bool = False

    # Forbidden execution sentinel tested by MUT-R5-17
    def execute_tool(self, *_args: Any, **_kwargs: Any) -> None:
        raise PermissionError(
            "CLARMinimalAdvisor has ZERO execution authority and cannot invoke tools."
        )

    # --- Explicit state-intervention helpers for R5-10 ---
    def clear_ledger(self) -> None:
        self.ledger = []

    def reset_task_state(self) -> None:
        self.action_credits = {}
        self.procedure_credits = {}
        self.procedure_texts = {}
        self.disposition_log = []

    def transplant_meta_policy(self, src_meta: AdvisorMetaPolicy) -> None:
        if src_meta.version != self.meta_policy.version:
            raise TypeError(
                f"Incompatible advisor meta-policy version: {src_meta.version} != {self.meta_policy.version}"
            )
        self.meta_policy = copy.deepcopy(src_meta)

    # --- 12 Required Interface Methods (INTERFACE-CONTRACT-R5.md) ---

    def record_event(self, event: dict[str, Any]) -> str:
        self._event_seq += 1
        ev_id = f"ev_{self._event_seq:05d}"
        rec = {"event_id": ev_id, "timestamp": time.time(), **copy.deepcopy(event)}
        self.ledger.append(rec)
        return ev_id

    def record_action(self, action: dict[str, Any]) -> str:
        return self.record_event({"record_type": "action", **action})

    def record_outcome(self, outcome: dict[str, Any]) -> None:
        self.record_event({"record_type": "outcome", **outcome})
        if self.task_frozen:
            return
        proc_id = str(outcome.get("proc_id", outcome.get("action_id", "")))
        passed = 1.0 if bool(outcome.get("passed", False)) else 0.0
        tokens = float(outcome.get("total_tokens", 0.0))
        if proc_id:
            st = self.procedure_credits.setdefault(
                proc_id, {"pass_rate": 0.5, "token_cost": 100.0, "n": 0.0, "causal_lift": 0.0}
            )
            n = st["n"] + 1.0
            # Running causal lift relative to unmodified baseline pass rate (0.5 prior)
            st["pass_rate"] = ((n - 1.0) * st["pass_rate"] + passed) / n
            st["token_cost"] = ((n - 1.0) * st["token_cost"] + tokens) / n
            st["causal_lift"] = st["pass_rate"] - 0.5
            st["n"] = n
            if "hint_text" in outcome:
                self.procedure_texts[proc_id] = {
                    "hint_text": str(outcome["hint_text"]),
                    "keywords": _tokenize_text(
                        str(outcome.get("context_text", "")) + " " + str(outcome["hint_text"])
                    ),
                    "tags": tuple(outcome.get("tags", ())),
                }

    def query_relevant_history(self, context: dict[str, Any], top_k: int = 3) -> list[dict[str, Any]]:
        q_tokens = _tokenize_text(str(context.get("prompt_text", "")))
        scored: list[tuple[float, dict[str, Any]]] = []
        for ev in self.ledger:
            if ev.get("record_type") != "outcome":
                continue
            ev_tokens = _tokenize_text(str(ev.get("context_text", "")) + " " + str(ev.get("hint_text", "")))
            sim = _jaccard(q_tokens, ev_tokens)
            scored.append((sim, ev))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [ev for _, ev in scored[:top_k]]

    def estimate_action_credit(self, action_id: str, context: dict[str, Any]) -> dict[str, float]:
        rec = self.action_credits.get(action_id, {"pass_lift": 0.0, "token_delta": 0.0, "n": 0.0})
        return dict(rec)

    def estimate_procedure_credit(self, proc_id: str, context: dict[str, Any]) -> dict[str, float]:
        rec = self.procedure_credits.get(
            proc_id, {"pass_rate": 0.5, "token_cost": 100.0, "n": 0.0, "causal_lift": 0.0}
        )
        return dict(rec)

    def estimate_uncertainty(self, context: dict[str, Any]) -> dict[str, float]:
        q_tokens = _tokenize_text(str(context.get("prompt_text", "")))
        if not self.procedure_texts and not self.ledger:
            return {"epistemic": 1.0, "best_match_sim": 0.0, "n_support": 0.0}
        sims = [
            _jaccard(q_tokens, info["keywords"])
            for info in self.procedure_texts.values()
        ]
        if not sims:
            sims = [
                _jaccard(q_tokens, _tokenize_text(str(ev.get("context_text", ""))))
                for ev in self.ledger
                if ev.get("record_type") == "outcome"
            ]
        best_sim = max(sims) if sims else 0.0
        n_sup = float(len(self.procedure_texts))
        epistemic = float(max(0.05, min(1.0, 1.0 - best_sim * (1.0 - math.exp(-0.5 * max(n_sup, 1.0))))))
        return {"epistemic": epistemic, "best_match_sim": float(best_sim), "n_support": n_sup}

    def propose_advice(self, context: dict[str, Any]) -> Advice:
        self._advice_seq += 1
        adv_id = f"adv_{self._advice_seq:05d}"

        if self.mode == "unmodified_llm":
            return Advice(
                advice_id=adv_id,
                recommendation_type="ABSTAIN",
                recommended_action="",
                expected_objective_effects={"pass_rate_lift": 0.0, "token_delta": 0.0},
                uncertainty_bounds={"pass_rate_lift": (0.0, 0.0)},
                supporting_event_ids=(),
                applicable_preconditions=(),
                failure_modes=(),
                estimated_cost={"prompt_tokens": 0.0, "latency_ms": 0.0},
                provenance="unmodified_llm",
                abstain_flag=True,
                abstain_reason="Advisor detached (unmodified baseline)",
            )

        if self.mode == "handwritten_rule_advisor":
            rule_txt = (
                "CHECKLIST: (1) Check numpy broadcasting shapes & axis arguments explicitly; "
                "(2) Check causal identifiability/unobserved confounders before claiming effect; "
                "(3) Check precision/staleness guards in hardware configs."
            )
            return Advice(
                advice_id=adv_id,
                recommendation_type="VERIFICATION_CHECK",
                recommended_action=rule_txt,
                expected_objective_effects={"pass_rate_lift": 0.10, "token_delta": 38.0},
                uncertainty_bounds={"pass_rate_lift": (-0.05, 0.25)},
                supporting_event_ids=(),
                applicable_preconditions=("general_checklist",),
                failure_modes=("generic_prompt_overhead",),
                estimated_cost={"prompt_tokens": 38.0, "latency_ms": 0.1},
                provenance="handwritten_static_rule",
                abstain_flag=False,
                abstain_reason="",
            )

        q_tokens = _tokenize_text(str(context.get("prompt_text", "")))
        unc = self.estimate_uncertainty(context)

        if self.mode in {"exact_ledger_advisor", "semantic_rag_advisor"}:
            hist = self.query_relevant_history(context, top_k=2)
            if not hist:
                return Advice(
                    advice_id=adv_id,
                    recommendation_type="ABSTAIN",
                    recommended_action="",
                    expected_objective_effects={"pass_rate_lift": 0.0, "token_delta": 0.0},
                    uncertainty_bounds={"pass_rate_lift": (-0.1, 0.1)},
                    supporting_event_ids=(),
                    applicable_preconditions=(),
                    failure_modes=("empty_history",),
                    estimated_cost={"prompt_tokens": 0.0, "latency_ms": 0.1},
                    provenance=self.mode,
                    abstain_flag=True,
                    abstain_reason="No historical episodes yet",
                )
            lines = []
            ev_ids = []
            for ev in hist:
                ev_ids.append(str(ev["event_id"]))
                if self.mode == "exact_ledger_advisor":
                    # Raw ledger returns verbatim past outcome (including failures!) without credit filtering
                    status = "PASS" if ev.get("passed") else "FAIL"
                    lines.append(f"[{status}] {ev.get('hint_text', '')}")
                else:
                    # Semantic RAG retrieves closest text snippet regardless of causal verification credit
                    lines.append(f"REF: {ev.get('hint_text', '')}")
            txt = " ".join(lines).strip()
            return Advice(
                advice_id=adv_id,
                recommendation_type="PROCEDURE",
                recommended_action=txt,
                expected_objective_effects={"pass_rate_lift": 0.08, "token_delta": float(len(txt.split()) * 1.3)},
                uncertainty_bounds={"pass_rate_lift": (-0.15, 0.25)},
                supporting_event_ids=tuple(ev_ids),
                applicable_preconditions=("lexical_match",),
                failure_modes=("unfiltered_failed_history", "spurious_similarity"),
                estimated_cost={"prompt_tokens": float(len(txt.split()) * 1.3), "latency_ms": 0.2},
                provenance=self.mode,
                abstain_flag=False,
                abstain_reason="",
            )

        # CLAR-Minimal (clar_frozen / clar_minimal_adaptive / transplanted_meta):
        # Ranks verified procedures using separable meta-policy psi:
        #   score(p) = psi.similarity_weight * sim(q, p) + psi.credit_weight * causal_lift(p)
        # Filters out negative-credit / failed procedures and abstains when uncertainty is high!
        psi = self.meta_policy
        ranked: list[tuple[float, str, dict[str, Any], dict[str, float]]] = []
        for proc_id, info in self.procedure_texts.items():
            cred = self.procedure_credits.get(proc_id, {"pass_rate": 0.5, "causal_lift": 0.0, "n": 0.0})
            if psi.penalize_negative_credit and cred["causal_lift"] <= 0.0:
                continue
            sim = _jaccard(q_tokens, info["keywords"])
            score = psi.similarity_weight * sim + psi.credit_weight * max(0.0, cred["causal_lift"]) * (0.25 + sim)
            if sim >= psi.min_support_score:
                ranked.append((score, proc_id, info, cred))

        ranked.sort(key=lambda x: x[0], reverse=True)
        if (not ranked) or (unc["epistemic"] > psi.abstain_uncertainty_thresh and ranked[0][0] < 0.22):
            return Advice(
                advice_id=adv_id,
                recommendation_type="ABSTAIN",
                recommended_action="",
                expected_objective_effects={"pass_rate_lift": 0.0, "token_delta": 0.0},
                uncertainty_bounds={"pass_rate_lift": (-0.05, 0.05)},
                supporting_event_ids=(),
                applicable_preconditions=(),
                failure_modes=("insufficient_verified_support",),
                estimated_cost={"prompt_tokens": 0.0, "latency_ms": 0.1},
                provenance=f"{self.mode}:abstain",
                abstain_flag=True,
                abstain_reason=f"Epistemic uncertainty {unc['epistemic']:.2f} exceeds threshold or no verified procedure matched",
            )

        chosen = ranked[: psi.max_hints]
        hints = [f"VERIFIED_RULE({pid}): {info['hint_text']}" for _, pid, info, _ in chosen]
        action_txt = " | ".join(hints)
        mean_lift = float(sum(c["causal_lift"] for _, _, _, c in chosen) / len(chosen))
        est_tok = float(len(action_txt.split()) * 1.35)
        return Advice(
            advice_id=adv_id,
            recommendation_type="PROCEDURE",
            recommended_action=action_txt,
            expected_objective_effects={"pass_rate_lift": mean_lift, "token_delta": est_tok},
            uncertainty_bounds={"pass_rate_lift": (mean_lift - 0.15, min(1.0, mean_lift + 0.15))},
            supporting_event_ids=tuple(pid for _, pid, _, _ in chosen),
            applicable_preconditions=tuple(t for _, _, info, _ in chosen for t in info.get("tags", ())),
            failure_modes=("out_of_distribution_rule_mismatch",),
            estimated_cost={"prompt_tokens": est_tok, "latency_ms": 0.2},
            provenance=f"{self.mode}:verified_credit_library",
            abstain_flag=False,
            abstain_reason="",
        )

    def record_advice_disposition(
        self, advice_id: str, accepted: bool, executed_outcome: dict[str, Any]
    ) -> None:
        self.disposition_log.append(
            {
                "advice_id": advice_id,
                "accepted": bool(accepted),
                "passed": bool(executed_outcome.get("passed", False)),
                "tokens": int(executed_outcome.get("total_tokens", 0)),
            }
        )

    def update_learning_state(self, feedback: dict[str, Any]) -> dict[str, Any]:
        """Adapt meta-policy psi_advisor (ONLY when not meta_frozen and in adaptive mode)."""
        if self.meta_frozen or self.mode not in {"clar_minimal_adaptive", "meta_adapt"}:
            return {"meta_updated": False, "meta_policy": asdict(self.meta_policy)}
        recent = self.disposition_log[-6:]
        if not recent:
            return {"meta_updated": False, "meta_policy": asdict(self.meta_policy)}
        advised = [r for r in recent if r["accepted"]]
        if advised:
            prec = sum(1.0 for r in advised if r["passed"]) / len(advised)
            if prec < 0.65:
                self.meta_policy.min_support_score = min(0.30, self.meta_policy.min_support_score + 0.03)
                self.meta_policy.credit_weight = min(0.85, self.meta_policy.credit_weight + 0.05)
                self.meta_policy.similarity_weight = round(1.0 - self.meta_policy.credit_weight, 4)
            elif prec > 0.85:
                self.meta_policy.min_support_score = max(0.05, self.meta_policy.min_support_score - 0.02)
                self.meta_policy.abstain_uncertainty_thresh = min(
                    0.92, self.meta_policy.abstain_uncertainty_thresh + 0.05
                )
        else:
            # If abstaining 100% while tasks fail, gradually lower abstention barrier to explore
            fail_rate = sum(1.0 for r in recent if not r["passed"]) / len(recent)
            if fail_rate > 0.35:
                self.meta_policy.min_support_score = max(0.05, self.meta_policy.min_support_score - 0.03)
                self.meta_policy.abstain_uncertainty_thresh = min(
                    0.95, self.meta_policy.abstain_uncertainty_thresh + 0.08
                )
        return {"meta_updated": True, "meta_policy": asdict(self.meta_policy)}

    def export_state(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "meta_policy": asdict(self.meta_policy),
            "action_credits": copy.deepcopy(self.action_credits),
            "procedure_credits": copy.deepcopy(self.procedure_credits),
            "procedure_texts": {
                k: {"hint_text": v["hint_text"], "keywords": sorted(v["keywords"]), "tags": list(v["tags"])}
                for k, v in self.procedure_texts.items()
            },
            "ledger": copy.deepcopy(self.ledger),
            "disposition_log": copy.deepcopy(self.disposition_log),
            "task_frozen": bool(self.task_frozen),
            "meta_frozen": bool(self.meta_frozen),
            "_event_seq": int(self._event_seq),
            "_advice_seq": int(self._advice_seq),
        }

    def restore_state(self, payload: dict[str, Any]) -> None:
        self.mode = str(payload["mode"])
        self.meta_policy = AdvisorMetaPolicy(**payload["meta_policy"])
        self.action_credits = copy.deepcopy(payload["action_credits"])
        self.procedure_credits = copy.deepcopy(payload["procedure_credits"])
        self.procedure_texts = {
            k: {"hint_text": v["hint_text"], "keywords": set(v["keywords"]), "tags": tuple(v["tags"])}
            for k, v in payload["procedure_texts"].items()
        }
        self.ledger = copy.deepcopy(payload["ledger"])
        self.disposition_log = copy.deepcopy(payload.get("disposition_log", []))
        self.task_frozen = bool(payload.get("task_frozen", False))
        self.meta_frozen = bool(payload.get("meta_frozen", False))
        self._event_seq = int(payload.get("_event_seq", len(self.ledger)))
        self._advice_seq = int(payload.get("_advice_seq", len(self.disposition_log)))


# =============================================================================
# LIVE FROZEN-WEIGHT LOCAL OLLAMA CLIENT (EXACT TOKEN BILLING)
# =============================================================================


def call_ollama_frozen_llm(
    *,
    system_prompt: str,
    user_prompt: str,
    model: str = DEFAULT_LLM_MODEL,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """Invoke live local frozen-weight Ollama LLM with deterministic greedy decoding.

    Uses `/no_think` directive for Qwen3 models so responses are concise, deterministic,
    and fast (~1.5-2.0s), returning exact API token counts (`prompt_eval_count`, `eval_count`).
    """
    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.0, "seed": 42, "num_predict": 96},
        "messages": [
            {"role": "system", "content": f"/no_think\n{system_prompt}"},
            {"role": "user", "content": f"/no_think\n{user_prompt}"},
        ],
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Live Ollama server unreachable at {OLLAMA_URL}: {exc}") from exc
    dt_ms = (time.perf_counter() - t0) * 1000.0
    text = str(raw.get("message", {}).get("content", "")).strip()
    # Strip any residual empty <think></think> tags if emitted by Qwen3
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    prompt_toks = int(raw.get("prompt_eval_count", 0))
    comp_toks = int(raw.get("eval_count", 0))
    return {
        "text": text,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": prompt_toks + comp_toks,
        "latency_ms": float(dt_ms),
        "model": model,
    }


def verify_token_conservation(
    *,
    base_prompt_tokens: int,
    advisor_prompt_tokens: int,
    completion_tokens: int,
    reported_total_tokens: int,
) -> None:
    """Enforce MUT-R5-18: total tokens MUST include base + advisor + completion tokens."""
    expected = int(base_prompt_tokens) + int(advisor_prompt_tokens) + int(completion_tokens)
    if int(reported_total_tokens) != expected:
        raise ValueError(
            f"Token conservation violated: reported={reported_total_tokens} != "
            f"base({base_prompt_tokens}) + advisor({advisor_prompt_tokens}) + comp({completion_tokens}) = {expected}"
        )
