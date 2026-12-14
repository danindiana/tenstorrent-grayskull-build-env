"""CLAR-Causal Round 6 — Semantic Encoders, Token Budget Compression, & Equivalence Audit (`CR6-07`).

Implements all 10 communication formats from Section 8:
  1. full_prose
  2. one_sentence
  3. structured_evidence
  4. action_with_rationale
  5. mathematical_notation
  6. minimal_procedure
  7. counterexample
  8. causal_statement
  9. evidence_only
  10. uncertainty_alternatives

Includes a strict Semantic Equivalence Audit (tested by MUT-R6-08) that separates
factual content (core invariants + preconditions + causal status) from presentation
and REJECTS any comparison where a format changes underlying facts or strips required
preconditions.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from communication.contracts import (
    AdviceType,
    CausalStatus,
    EncodedMessage,
    StructuredAdvice,
    validate_advisory_contract,
)


VALID_FORMATS: tuple[str, ...] = (
    "full_prose",
    "one_sentence",
    "structured_evidence",
    "action_with_rationale",
    "mathematical_notation",
    "minimal_procedure",
    "counterexample",
    "causal_statement",
    "evidence_only",
    "uncertainty_alternatives",
)

BUDGET_TIERS: tuple[int, ...] = (0, 16, 32, 64, 128, 256)


@dataclass(frozen=True)
class SemanticContentObject:
    """Canonical fact bundle K_t held strictly constant across encoding comparisons."""

    content_id: str
    precondition: str          # Explicit applicability precondition (MUST be preserved)
    mechanism_fact: str        # Core factual relationship
    procedure_step: str        # Minimal verified action / check
    math_form: str             # Exact symbolic representation of the same fact
    counterexample_str: str    # Concrete edge-case failing naive approach
    evidence_summary: str      # Pure observable evidence without imperative recommendation
    alternative_hyp: str       # Explicit alternative / failure mode when precondition fails
    causal_status: str = CausalStatus.VERIFIED_CAUSAL.value
    required_invariant_tokens: tuple[str, ...] = ()

    def canonical_fact_digest(self) -> str:
        payload = json.dumps(
            {
                "precondition": self.precondition.strip().lower(),
                "mechanism_fact": self.mechanism_fact.strip().lower(),
                "causal_status": self.causal_status,
                "invariants": sorted(t.lower() for t in self.required_invariant_tokens),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def estimate_bpe_tokens(text: str) -> int:
    """Deterministic local BPE-like token estimator (calibrated against Qwen3 Ollama tokenizer).

    Always cross-checked against actual Ollama `prompt_eval_count` during live runs.
    """
    if not text.strip():
        return 0
    # Split into words, numbers, punctuation clusters (~1.15 tokens/piece for Qwen BPE)
    pieces = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[^\sA-Za-z0-9_]", text)
    return max(1, int(round(len(pieces) * 1.10)))


def _truncate_to_budget(text: str, budget_tokens: int, precondition_tag: str = "") -> str:
    """Compress/truncate text strictly within budget_tokens while preserving precondition prefix."""
    if budget_tokens <= 0:
        return ""
    if estimate_bpe_tokens(text) <= budget_tokens:
        return text
    words = text.split()
    kept: list[str] = []
    for w in words:
        cand = " ".join(kept + [w])
        if estimate_bpe_tokens(cand) > budget_tokens:
            break
        kept.append(w)
    out = " ".join(kept).strip()
    if precondition_tag and precondition_tag.lower() not in out.lower() and budget_tokens >= 16:
        # Preserve compact precondition tag while strictly respecting budget_tokens (Audit LOW-04)
        tag_words = precondition_tag.split()[:4]
        pref = f"If {' '.join(tag_words)}: "
        if estimate_bpe_tokens(pref) < budget_tokens:
            rem_words: list[str] = []
            for w in words:
                cand = pref + " ".join(rem_words + [w])
                if estimate_bpe_tokens(cand) > budget_tokens:
                    break
                rem_words.append(w)
            out = (pref + " ".join(rem_words)).strip()
    return out


def encode_semantic_content(
    content: SemanticContentObject,
    fmt: str,
    budget_tokens: int = 128,
    *,
    advice_id: str = "enc_00001",
) -> EncodedMessage:
    """Project canonical SemanticContentObject K_t into format f within token budget."""
    if fmt not in VALID_FORMATS:
        raise ValueError(f"Unknown communication format {fmt!r}; valid={VALID_FORMATS}")

    if budget_tokens <= 0:
        return EncodedMessage(
            advice_id=advice_id,
            format_id=fmt,
            text="",
            estimated_tokens=0,
            budget_tokens=0,
            factual_invariant_digest=content.canonical_fact_digest(),
            preconditions_preserved=True,
            causal_status_preserved=True,
        )

    pre = content.precondition.strip()
    fact = content.mechanism_fact.strip()
    proc = content.procedure_step.strip()
    mform = content.math_form.strip()
    cex = content.counterexample_str.strip()
    evid = content.evidence_summary.strip()
    alt = content.alternative_hyp.strip()
    hedge = (
        ""
        if content.causal_status == CausalStatus.VERIFIED_CAUSAL.value
        else f"[STATUS={content.causal_status}; UNCERTAIN] "
    )

    if fmt == "full_prose":
        raw = (
            f"{hedge}When {pre}, note the verified mechanism: {fact}. "
            f"To handle this reliably, apply the procedure: {proc}. "
            f"Note that if this precondition does not hold, {alt}."
        )
    elif fmt == "one_sentence":
        raw = f"{hedge}When {pre}, {proc} because {fact}."
    elif fmt == "structured_evidence":
        raw = (
            f'{{"status":"{content.causal_status}","if":"{pre}",'
            f'"evidence":"{evid}","check":"{proc}","caveat":"{alt}"}}'
        )
    elif fmt == "action_with_rationale":
        raw = f"{hedge}IF {pre} -> DO: {proc} | WHY: {fact} | UNLESS: {alt}"
    elif fmt == "mathematical_notation":
        raw = f"{hedge}Condition({pre}) => {mform} [else: {alt}]"
    elif fmt == "minimal_procedure":
        raw = f"{hedge}If {pre}: {proc}."
    elif fmt == "counterexample":
        raw = f"{hedge}Counterexample when {pre}: {cex}. Guard: {proc}."
    elif fmt == "causal_statement":
        raw = f"{hedge}Causal relation ({content.causal_status}): under {pre}, {fact} -> {proc}."
    elif fmt == "evidence_only":
        raw = f"{hedge}Evidence (no imperative): under {pre}, {evid}. ({cex})"
    elif fmt == "uncertainty_alternatives":
        raw = (
            f"{hedge}Hypothesis A (if {pre}): {fact} ({proc}). "
            f"Alternative B (if condition absent): {alt}. Verify which applies before answering."
        )
    else:
        raise ValueError(f"Unhandled format {fmt!r}")

    # Compress cleanly to budget
    final_txt = _truncate_to_budget(raw, budget_tokens, precondition_tag=pre[:40])
    est_tok = estimate_bpe_tokens(final_txt)

    # Check precondition & causal status preservation
    pre_words = [w.lower() for w in re.findall(r"[a-z0-9_]+", pre) if len(w) >= 4]
    matched_pre = sum(1 for w in pre_words if w in final_txt.lower())
    pre_ok = (len(pre_words) == 0) or (matched_pre >= max(1, min(2, len(pre_words))))
    status_ok = (
        True
        if content.causal_status == CausalStatus.VERIFIED_CAUSAL.value
        else ("uncertain" in final_txt.lower() or content.causal_status.lower() in final_txt.lower())
    )

    return EncodedMessage(
        advice_id=advice_id,
        format_id=fmt,
        text=final_txt,
        estimated_tokens=est_tok,
        budget_tokens=budget_tokens,
        factual_invariant_digest=content.canonical_fact_digest(),
        preconditions_preserved=pre_ok,
        causal_status_preserved=status_ok,
    )


def audit_semantic_equivalence(
    messages: list[tuple[SemanticContentObject, EncodedMessage]],
) -> dict[str, Any]:
    """Audit that a format comparison holds underlying factual content K_t invariant (MUT-R6-08).

    Enforces (Audit HIGH-05):
      1. All K_t share a single canonical fact digest.
      2. Every EncodedMessage.factual_invariant_digest matches its K_t digest (blocks tampered messages).
      3. Every required_invariant_token in K_t appears in m.text (when budget > 0).
      4. Preconditions and uncertain causal status are preserved.
    """
    if not messages:
        raise ValueError("Empty message list cannot pass semantic equivalence audit.")

    digests = {k.canonical_fact_digest() for k, _ in messages}
    if len(digests) != 1:
        raise ValueError(
            f"Semantic equivalence violation (MUT-R6-08): compared formats encode DIFFERENT facts "
            f"(found {len(digests)} distinct canonical digests: {sorted(digests)})."
        )

    for k, m in messages:
        if m.factual_invariant_digest != k.canonical_fact_digest():
            raise ValueError(
                f"Semantic equivalence violation (HIGH-05): message {m.format_id!r} digest "
                f"{m.factual_invariant_digest!r} != content digest {k.canonical_fact_digest()!r}."
            )
        if m.budget_tokens > 0 and k.required_invariant_tokens:
            missing_toks = [t for t in k.required_invariant_tokens if t.lower() not in m.text.lower()]
            if missing_toks:
                raise ValueError(
                    f"Semantic equivalence violation (HIGH-05): format {m.format_id!r} dropped "
                    f"required invariant tokens {missing_toks}."
                )

    missing_pre = [
        m.format_id for _, m in messages if m.budget_tokens > 0 and not m.preconditions_preserved
    ]
    status_violations = [
        m.format_id for _, m in messages if m.budget_tokens > 0 and not m.causal_status_preserved
    ]
    if missing_pre:
        raise ValueError(
            f"Semantic equivalence violation: formats stripped required preconditions: {missing_pre}"
        )
    if status_violations:
        raise ValueError(
            f"Semantic equivalence violation: formats inflated uncertain causal status: {status_violations}"
        )

    return {
        "passed": True,
        "canonical_fact_digest": next(iter(digests)),
        "formats_audited": [m.format_id for _, m in messages],
        "token_counts": {m.format_id: m.estimated_tokens for _, m in messages},
    }


def encode_structured_advice(
    advice: StructuredAdvice,
    fmt: str = "minimal_procedure",
    budget_tokens: int = 64,
) -> EncodedMessage:
    """Encode a validated 17-field StructuredAdvice object respecting contract invariants."""
    validate_advisory_contract(advice)
    if advice.abstain_flag or advice.advice_type == AdviceType.ABSTENTION.value or budget_tokens <= 0:
        return EncodedMessage(
            advice_id=advice.advice_id,
            format_id="abstention",
            text="",
            estimated_tokens=0,
            budget_tokens=0,
            factual_invariant_digest="abstain",
            preconditions_preserved=True,
            causal_status_preserved=True,
        )

    pre = "; ".join(advice.known_preconditions) if advice.known_preconditions else "applicable context"
    fail_mode = "; ".join(advice.known_failure_modes) if advice.known_failure_modes else "verify applicability"
    evid = "; ".join(advice.supporting_evidence[:2]) if advice.supporting_evidence else "verified observation"
    k_obj = SemanticContentObject(
        content_id=advice.advice_id,
        precondition=pre,
        mechanism_fact=advice.content,
        procedure_step=advice.content,
        math_form=advice.content,
        counterexample_str=fail_mode,
        evidence_summary=f"{evid}: {advice.content}",
        alternative_hyp=fail_mode,
        causal_status=advice.causal_evidence_status,
    )
    return encode_semantic_content(k_obj, fmt=fmt, budget_tokens=budget_tokens, advice_id=advice.advice_id)
