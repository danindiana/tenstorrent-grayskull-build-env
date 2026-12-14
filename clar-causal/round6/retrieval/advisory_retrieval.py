"""CLAR-Causal Round 6 — Historical Causal Credit vs Communicative Value Retrieval (`CLAR-R6-04`).

Explicitly separates:
  - C_i^{historical} (`CR6-01`): estimated contribution of historical event i to a PREVIOUS outcome.
  - V_i^{communication}(H_t, m) (`CR6-05`): estimated benefit of communicating event i to the
    CURRENT recipient m in context H_t.

Implements all 7 Section-10 retrieval comparators:
  1. random_historical
  2. recency
  3. top_k_semantic
  4. historical_causal_credit
  5. failure_conditioned
  6. recipient_conditioned
  7. learned_advisory_utility

Fixes the Round 5 failure mode (`cfm_math_04`, `cfm_sys_03`): raw historical answers containing
bare opposite-polarity protocol tokens (e.g. `NON_IDENTIFIABLE_ABSTAIN` or `TRIGGER_FP64_RERANK`)
receive high historical credit on their original episode YET negative communicative value when
preconditions differ! Retrospective re-valuation updates V_i^{comm} after any unsuccessful advice
while preserving the exact append-only ledger and C_i^{historical}.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np


_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "only", "one", "exact",
        "protocol", "token", "respond", "output", "single", "python", "expression",
        "explanation", "code", "buggy", "fix", "check", "must", "what", "when",
        "where", "which", "return", "replace", "corrected", "using", "each", "has",
        "are", "not", "can", "into", "instead", "have", "without", "any", "all",
        "should", "action", "execute", "compute", "classify", "def", "array", "does",
        "from", "given", "value", "values", "true", "false", "evaluate", "following",
    }
)

_RAW_TOKEN_ANCHOR_PAT = re.compile(r"\b[A-Z][A-Z0-9_]{6,}\b")


def tokenize_observable(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_]+", text.lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def jaccard_sim(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return float(len(a & b) / max(1, len(a | b)))


def overlap_coeff(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return float(len(a & b) / max(1, min(len(a), len(b))))


@dataclass
class HistoricalRecord:
    record_id: str
    epoch: int
    context_text: str
    content: str
    preconditions: tuple[str, ...]
    failure_modes: tuple[str, ...]
    advice_type: str
    causal_status: str
    c_historical: float          # Historical causal credit on original episode (CR6-01)
    was_historical_failure: bool
    is_obsolete: bool = False
    validity_version: str = "v2"
    # Communicative value tracking (CR6-05) — STRICTLY SEPARATE from c_historical!
    comm_deliveries: int = 0
    comm_passes: int = 0
    comm_failures: int = 0
    comm_by_recipient: dict[str, dict[str, int]] = field(default_factory=dict)
    v_comm_prior: float = 0.0
    keywords: set[str] = field(default_factory=set)
    precond_keywords: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not self.keywords:
            self.keywords = tokenize_observable(self.context_text + " " + self.content)
        if not self.precond_keywords:
            self.precond_keywords = tokenize_observable(" ".join(self.preconditions))

    def has_bare_answer_token_risk(self) -> bool:
        """Detect Round-5-style bare answer-token anchoring risk (e.g. Verified output 'TOKEN' passed)."""
        if "verified output" in self.content.lower() or "passed." in self.content.lower():
            if _RAW_TOKEN_ANCHOR_PAT.search(self.content):
                return True
        return False


class AdvisoryRetrievalEngine:
    """Exact ledger + 7 retrieval policies separating C_i^{historical} from V_i^{communication}."""

    def __init__(self, *, seed: int = 42) -> None:
        self.records: list[HistoricalRecord] = []
        self._rng = np.random.default_rng(seed)
        self._seq = 0
        # Learned feature weights for V_i^{comm} (updated online from realized advisory outcomes)
        self.w_comm = np.array(
            [
                0.35,   # 0: semantic similarity
                0.45,   # 1: precondition compatibility
                0.15,   # 2: historical credit (moderated, NOT dominant!)
                0.30,   # 3: empirical communicative success rate
                -0.45,  # 4: bare answer-token anchoring risk penalty
                0.25,   # 5: failure-diagnostic match bonus (when Turn-1 failed)
                -0.30,  # 6: redundancy penalty (info already verbatim in prompt)
                -0.60,  # 7: version/mechanism staleness penalty
            ],
            dtype=np.float64,
        )

    def clear(self) -> None:
        self.records = []
        self._seq = 0

    def add_record(self, rec: HistoricalRecord) -> str:
        self._seq += 1
        self.records.append(rec)
        return rec.record_id

    def extract_features(
        self, rec: HistoricalRecord, context: dict[str, Any]
    ) -> np.ndarray:
        prompt_text = str(context.get("prompt_text", ""))
        err_diag = str(context.get("last_error_diag", ""))
        recipient_id = str(context.get("recipient_id", "default"))
        q_toks = tokenize_observable(prompt_text)
        e_toks = tokenize_observable(err_diag)

        sem_sim = jaccard_sim(q_toks, rec.keywords)
        pre_sim = overlap_coeff(q_toks, rec.precond_keywords) if rec.precond_keywords else sem_sim

        # Empirical communicative lift (separate from c_historical!)
        r_stat = rec.comm_by_recipient.get(recipient_id)
        if r_stat and (r_stat["pass"] + r_stat["fail"]) > 0:
            emp_comm = (r_stat["pass"] + 0.5) / (r_stat["pass"] + r_stat["fail"] + 1.0) - 0.5
        elif rec.comm_deliveries > 0:
            emp_comm = (rec.comm_passes + 0.5) / (rec.comm_deliveries + 1.0) - 0.5
        else:
            emp_comm = rec.v_comm_prior

        anchor_risk = 1.0 if rec.has_bare_answer_token_risk() else 0.0

        # Failure-diagnostic alignment bonus when Turn-1 actually failed
        fail_match = 0.0
        if err_diag:
            fail_match = max(
                jaccard_sim(e_toks, rec.keywords),
                overlap_coeff(e_toks, tokenize_observable(" ".join(rec.failure_modes))),
            )

        # Redundancy estimate: how much of rec.content tokens already appear verbatim in prompt
        content_toks = tokenize_observable(rec.content)
        redundancy = overlap_coeff(content_toks, q_toks) if content_toks else 0.0

        # Mechanism/version incompatibility check (e.g. v1 rule on v2 prompt)
        stale_flag = 1.0 if (rec.is_obsolete or (rec.validity_version == "v1" and "v2" in prompt_text.lower())) else 0.0

        return np.array(
            [sem_sim, pre_sim, rec.c_historical, emp_comm, anchor_risk, fail_match, redundancy, stale_flag],
            dtype=np.float64,
        )

    def estimate_comm_value(self, rec: HistoricalRecord, context: dict[str, Any]) -> dict[str, float]:
        """Compute V_i^{communication}(H_t, m) and separate uncertainty/novelty components."""
        feats = self.extract_features(rec, context)
        v_comm = float(np.dot(self.w_comm, feats))
        n_comm = rec.comm_deliveries
        epistemic_se = float(0.35 / math.sqrt(1.0 + n_comm) + 0.25 * (1.0 - feats[1]))
        return {
            "v_comm": v_comm,
            "c_historical": float(rec.c_historical),
            "semantic_sim": float(feats[0]),
            "precondition_match": float(feats[1]),
            "anchor_risk": float(feats[4]),
            "redundancy": float(feats[6]),
            "stale_flag": float(feats[7]),
            "epistemic_se": epistemic_se,
        }

    def retrieve(
        self,
        context: dict[str, Any],
        *,
        policy: str = "learned_advisory_utility",
        top_k: int = 1,
    ) -> list[tuple[float, HistoricalRecord, dict[str, float]]]:
        if not self.records:
            return []

        prompt_text = str(context.get("prompt_text", ""))
        err_diag = str(context.get("last_error_diag", ""))
        recipient_id = str(context.get("recipient_id", "default"))
        q_toks = tokenize_observable(prompt_text)

        scored: list[tuple[float, HistoricalRecord, dict[str, float]]] = []
        for idx, rec in enumerate(self.records):
            diag = self.estimate_comm_value(rec, context)

            if policy == "random_historical":
                score = float(self._rng.uniform(0.0, 1.0))
            elif policy == "recency":
                score = float(idx + 1) / float(len(self.records))
            elif policy == "top_k_semantic":
                score = diag["semantic_sim"]
            elif policy == "historical_causal_credit":
                # Pure C_i^{historical} * lexical similarity — ignores communicative risk/staleness!
                score = diag["semantic_sim"] * (0.2 + max(0.0, rec.c_historical))
            elif policy == "failure_conditioned":
                # Prioritizes historical failure warnings & diagnostic match
                fail_bonus = 0.25 if rec.was_historical_failure else 0.0
                err_sim = jaccard_sim(tokenize_observable(err_diag), rec.keywords) if err_diag else 0.0
                score = diag["semantic_sim"] + 0.4 * err_sim + fail_bonus
            elif policy == "recipient_conditioned":
                r_stat = rec.comm_by_recipient.get(recipient_id, {"pass": 0, "fail": 0})
                r_rate = (r_stat["pass"] + 0.5) / (r_stat["pass"] + r_stat["fail"] + 1.0)
                score = 0.5 * diag["precondition_match"] + 0.5 * r_rate - 0.5 * diag["stale_flag"]
            elif policy == "learned_advisory_utility":
                score = diag["v_comm"]
            else:
                raise ValueError(f"Unknown retrieval policy {policy!r}")

            scored.append((score, rec, diag))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

    def update_retrospective_comm_value(
        self,
        record_id: str,
        *,
        recipient_id: str,
        context: dict[str, Any],
        passed: bool,
        lr: float = 0.06,
    ) -> None:
        """Recalculate V_i^{comm} after an advisory intervention WITHOUT mutating C_i^{historical}."""
        target = None
        for rec in self.records:
            if rec.record_id == record_id:
                target = rec
                break
        if target is None:
            return

        target.comm_deliveries += 1
        r_stat = target.comm_by_recipient.setdefault(recipient_id, {"pass": 0, "fail": 0})
        if passed:
            target.comm_passes += 1
            r_stat["pass"] += 1
        else:
            target.comm_failures += 1
            r_stat["fail"] += 1

        # Online SGD update on communicative-value weights w_comm (realized bandit outcome only!)
        feats = self.extract_features(target, context)
        pred = 1.0 / (1.0 + math.exp(-float(np.clip(np.dot(self.w_comm, feats), -8.0, 8.0))))
        err = (1.0 if passed else 0.0) - pred
        self.w_comm = np.clip(self.w_comm + lr * err * feats, -1.5, 1.5)

    def export_state(self) -> dict[str, Any]:
        return {
            "w_comm": self.w_comm.tolist(),
            "records": [
                {
                    "record_id": r.record_id,
                    "epoch": r.epoch,
                    "context_text": r.context_text,
                    "content": r.content,
                    "preconditions": list(r.preconditions),
                    "failure_modes": list(r.failure_modes),
                    "advice_type": r.advice_type,
                    "causal_status": r.causal_status,
                    "c_historical": r.c_historical,
                    "was_historical_failure": r.was_historical_failure,
                    "is_obsolete": r.is_obsolete,
                    "validity_version": r.validity_version,
                    "comm_deliveries": r.comm_deliveries,
                    "comm_passes": r.comm_passes,
                    "comm_failures": r.comm_failures,
                    "comm_by_recipient": copy.deepcopy(r.comm_by_recipient),
                    "v_comm_prior": r.v_comm_prior,
                }
                for r in self.records
            ],
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.w_comm = np.array(state["w_comm"], dtype=np.float64)
        self.records = [
            HistoricalRecord(
                record_id=d["record_id"],
                epoch=int(d["epoch"]),
                context_text=d["context_text"],
                content=d["content"],
                preconditions=tuple(d["preconditions"]),
                failure_modes=tuple(d["failure_modes"]),
                advice_type=d["advice_type"],
                causal_status=d["causal_status"],
                c_historical=float(d["c_historical"]),
                was_historical_failure=bool(d["was_historical_failure"]),
                is_obsolete=bool(d["is_obsolete"]),
                validity_version=str(d["validity_version"]),
                comm_deliveries=int(d["comm_deliveries"]),
                comm_passes=int(d["comm_passes"]),
                comm_failures=int(d["comm_failures"]),
                comm_by_recipient=copy.deepcopy(d["comm_by_recipient"]),
                v_comm_prior=float(d["v_comm_prior"]),
            )
            for d in state["records"]
        ]
