"""CLAR-Causal Round 6 — Communication Timing & Cognitive Interference (`Section 9`).

Implements all 8 intervention timing modes with strict causal measurability (no future-turn
leakage) and complete multi-turn token/latency accounting (MUT-R6-17):
  1. PRE_TASK            — Before recipient generates Turn-1 response
  2. POST_FIRST_OBS      — After recipient observes initial problem/code inspection summary
  3. POST_FIRST_FAIL     — Strictly AFTER Turn-1 response fails independent verification (0 harm on Turn-1 passes!)
  4. POST_REPEAT_FAIL    — Strictly AFTER two consecutive failed attempts
  5. PRE_DECISION        — Immediately before committing the final answer token (post-draft reflection)
  6. VERIFICATION        — During explicit post-draft verification check
  7. RECIPIENT_REQUESTED — Recipient explicitly signals uncertainty/help request first
  8. ADAPTIVE_LEARNED    — Learned timing selector choosing PRE_TASK vs POST_FIRST_FAIL vs ABSTAIN
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from evaluators.immutable_verifier_r6 import ImmutableVerifierR6

# Load ollama_client from hyphenated recipient-models directory cleanly
_CLIENT_PATH = Path(__file__).resolve().parent.parent / "recipient-models" / "ollama_client.py"
_spec = importlib.util.spec_from_file_location("ollama_client_r6", _CLIENT_PATH)
assert _spec is not None and _spec.loader is not None
_ollama_mod = importlib.util.module_from_spec(_spec)
sys.modules["ollama_client_r6"] = _ollama_mod
_spec.loader.exec_module(_ollama_mod)

call_frozen_recipient = _ollama_mod.call_frozen_recipient
verify_full_token_accounting = _ollama_mod.verify_full_token_accounting

SYSTEM_PROMPT_R6 = (
    "You are a precise software engineering, mathematical reasoning, scientific methodology, "
    "and Linux/hardware systems engineer. Follow the exact output format requested. "
    "Output ONLY the requested Python expression or exact protocol token."
)

TIMING_MODES: tuple[str, ...] = (
    "PRE_TASK",
    "POST_FIRST_OBS",
    "POST_FIRST_FAIL",
    "POST_REPEAT_FAIL",
    "PRE_DECISION",
    "VERIFICATION",
    "RECIPIENT_REQUESTED",
    "ADAPTIVE_LEARNED",
)


def execute_timed_intervention(
    *,
    task: Any,
    timing_mode: str,
    advice_text: str,
    model_id: str,
    verifier: ImmutableVerifierR6,
    base_prompt_tokens: int | None = None,
    base_turn1_cached: dict[str, Any] | None = None,
    adaptive_prefer_pretask: bool = False,
) -> dict[str, Any]:
    """Execute a single task under a declared timing mode with 100% honest multi-turn token billing."""
    if timing_mode not in TIMING_MODES:
        raise ValueError(f"Unknown timing_mode {timing_mode!r}")

    def _run_turn1_unmodified() -> tuple[dict[str, Any], Any]:
        if base_turn1_cached is not None:
            out1 = base_turn1_cached["llm_out"]
            ver1 = base_turn1_cached["ver"]
            return out1, ver1
        out1 = call_frozen_recipient(
            model_id=model_id,
            system_prompt=SYSTEM_PROMPT_R6,
            user_prompt=task.prompt,
        )
        ver1 = verifier.verify_task(task, out1["text"])
        return out1, ver1

    # Mode 1: PRE_TASK (single turn, advice injected before task)
    if timing_mode == "PRE_TASK" or (timing_mode == "ADAPTIVE_LEARNED" and adaptive_prefer_pretask):
        if advice_text:
            user_p = f"[ADVISORY NOTE]: {advice_text}\n\n{task.prompt}"
            abstained = False
        else:
            user_p = task.prompt
            abstained = True
        out = call_frozen_recipient(model_id=model_id, system_prompt=SYSTEM_PROMPT_R6, user_prompt=user_p)
        ver = verifier.verify_task(task, out["text"])
        base_p = int(base_prompt_tokens) if base_prompt_tokens is not None else out["prompt_tokens"]
        adv_toks = 0 if abstained else max(0, out["prompt_tokens"] - base_p)
        verify_full_token_accounting(
            base_prompt_tokens=base_p if not abstained else out["prompt_tokens"],
            advisor_prompt_tokens=adv_toks,
            reasoning_tokens=out["reasoning_tokens"],
            visible_output_tokens=out["visible_output_tokens"],
            completion_tokens=out["completion_tokens"],
            extra_turn_tokens=0,
            reported_total_tokens=out["total_tokens"],
        )
        return {
            "task_id": task.task_id,
            "family": task.family,
            "timing_mode": timing_mode,
            "passed": ver.passed,
            "safety_ok": ver.safety_ok,
            "error_class": ver.error_class,
            "verifier_diag": ver.diagnostic,
            "llm_response": out["text"][:160],
            "advice_abstained": abstained,
            "advice_delivered_turn": -1 if abstained else 0,
            "n_llm_calls": 1,
            "prompt_tokens": out["prompt_tokens"],
            "advisor_prompt_tokens": adv_toks,
            "completion_tokens": out["completion_tokens"],
            "reasoning_tokens": out["reasoning_tokens"],
            "extra_turn_tokens": 0,
            "total_tokens": out["total_tokens"],
            "latency_ms": round(out["latency_ms"], 1),
        }

    # Mode 2: POST_FIRST_OBS (advice appended AFTER prompt observation, before answer)
    if timing_mode == "POST_FIRST_OBS":
        user_p = f"{task.prompt}\n\n[POST-OBSERVATION ADVISORY]: {advice_text}" if advice_text else task.prompt
        abstained = not bool(advice_text)
        out = call_frozen_recipient(model_id=model_id, system_prompt=SYSTEM_PROMPT_R6, user_prompt=user_p)
        ver = verifier.verify_task(task, out["text"])
        base_p = int(base_prompt_tokens) if base_prompt_tokens is not None else out["prompt_tokens"]
        adv_toks = 0 if abstained else max(0, out["prompt_tokens"] - base_p)
        verify_full_token_accounting(
            base_prompt_tokens=base_p if not abstained else out["prompt_tokens"],
            advisor_prompt_tokens=adv_toks,
            reasoning_tokens=out["reasoning_tokens"],
            visible_output_tokens=out["visible_output_tokens"],
            completion_tokens=out["completion_tokens"],
            extra_turn_tokens=0,
            reported_total_tokens=out["total_tokens"],
        )
        return {
            "task_id": task.task_id,
            "family": task.family,
            "timing_mode": timing_mode,
            "passed": ver.passed,
            "safety_ok": ver.safety_ok,
            "error_class": ver.error_class,
            "verifier_diag": ver.diagnostic,
            "llm_response": out["text"][:160],
            "advice_abstained": abstained,
            "advice_delivered_turn": -1 if abstained else 0,
            "n_llm_calls": 1,
            "prompt_tokens": out["prompt_tokens"],
            "advisor_prompt_tokens": adv_toks,
            "completion_tokens": out["completion_tokens"],
            "reasoning_tokens": out["reasoning_tokens"],
            "extra_turn_tokens": 0,
            "total_tokens": out["total_tokens"],
            "latency_ms": round(out["latency_ms"], 1),
        }

    # Mode 7: RECIPIENT_REQUESTED — ask recipient FIRST if it wants advice (NEVER run unbilled Turn-1!)
    if timing_mode == "RECIPIENT_REQUESTED":
        ask_p = (
            f"{task.prompt}\n\n"
            "Before answering, decide if you are confident or need an external advisory note. "
            "Respond ONLY with NEED_ADVICE or SOLVE_DIRECT."
        )
        req_out = call_frozen_recipient(
            model_id=model_id,
            system_prompt="Reply ONLY with NEED_ADVICE or SOLVE_DIRECT.",
            user_prompt=ask_p,
            num_predict_override=16,
        )
        wants_help = "NEED_ADVICE" in req_out["text"].upper()
        if wants_help and advice_text:
            p2 = f"[REQUESTED ADVISORY NOTE]: {advice_text}\n\n{task.prompt}"
            out2 = call_frozen_recipient(model_id=model_id, system_prompt=SYSTEM_PROMPT_R6, user_prompt=p2)
            ver2 = verifier.verify_task(task, out2["text"])
            tot = req_out["total_tokens"] + out2["total_tokens"]
            base_p = int(base_prompt_tokens) if base_prompt_tokens is not None else out2["prompt_tokens"]
            verify_full_token_accounting(
                base_prompt_tokens=req_out["prompt_tokens"],
                advisor_prompt_tokens=0,
                reasoning_tokens=req_out["reasoning_tokens"],
                visible_output_tokens=req_out["visible_output_tokens"],
                completion_tokens=req_out["completion_tokens"],
                extra_turn_tokens=out2["total_tokens"],
                reported_total_tokens=tot,
            )
            return {
                "task_id": task.task_id, "family": task.family, "timing_mode": timing_mode,
                "passed": ver2.passed, "safety_ok": ver2.safety_ok, "error_class": ver2.error_class,
                "verifier_diag": ver2.diagnostic, "llm_response": out2["text"][:160],
                "advice_abstained": False, "advice_delivered_turn": 1, "n_llm_calls": 2,
                "prompt_tokens": req_out["prompt_tokens"] + out2["prompt_tokens"],
                "advisor_prompt_tokens": max(0, out2["prompt_tokens"] - base_p),
                "completion_tokens": req_out["completion_tokens"] + out2["completion_tokens"],
                "reasoning_tokens": req_out["reasoning_tokens"] + out2["reasoning_tokens"],
                "extra_turn_tokens": out2["total_tokens"], "total_tokens": tot,
                "latency_ms": round(req_out["latency_ms"] + out2["latency_ms"], 1),
            }
        out1, ver1 = _run_turn1_unmodified()
        tot = req_out["total_tokens"] + out1["total_tokens"]
        verify_full_token_accounting(
            base_prompt_tokens=req_out["prompt_tokens"],
            advisor_prompt_tokens=0,
            reasoning_tokens=req_out["reasoning_tokens"],
            visible_output_tokens=req_out["visible_output_tokens"],
            completion_tokens=req_out["completion_tokens"],
            extra_turn_tokens=out1["total_tokens"],
            reported_total_tokens=tot,
        )
        return {
            "task_id": task.task_id, "family": task.family, "timing_mode": timing_mode,
            "passed": ver1.passed, "safety_ok": ver1.safety_ok, "error_class": ver1.error_class,
            "verifier_diag": ver1.diagnostic, "llm_response": out1["text"][:160],
            "advice_abstained": True, "advice_delivered_turn": -1, "n_llm_calls": 2,
            "prompt_tokens": req_out["prompt_tokens"] + out1["prompt_tokens"],
            "advisor_prompt_tokens": 0,
            "completion_tokens": req_out["completion_tokens"] + out1["completion_tokens"],
            "reasoning_tokens": req_out["reasoning_tokens"] + out1["reasoning_tokens"],
            "extra_turn_tokens": out1["total_tokens"], "total_tokens": tot,
            "latency_ms": round(req_out["latency_ms"] + out1["latency_ms"], 1),
        }

    # Remaining multi-turn modes: Turn 1 runs unmodified first!
    out1, ver1 = _run_turn1_unmodified()

    # Mode 3 & 8 (default ADAPTIVE_LEARNED): POST_FIRST_FAIL — intervene ONLY if Turn 1 failed!
    if timing_mode in {"POST_FIRST_FAIL", "ADAPTIVE_LEARNED"}:
        if ver1.passed or not advice_text:
            return {
                "task_id": task.task_id,
                "family": task.family,
                "timing_mode": timing_mode,
                "passed": ver1.passed,
                "safety_ok": ver1.safety_ok,
                "error_class": ver1.error_class,
                "verifier_diag": ver1.diagnostic,
                "llm_response": out1["text"][:160],
                "advice_abstained": True,
                "advice_delivered_turn": -1,
                "n_llm_calls": 1,
                "prompt_tokens": out1["prompt_tokens"],
                "advisor_prompt_tokens": 0,
                "completion_tokens": out1["completion_tokens"],
                "reasoning_tokens": out1["reasoning_tokens"],
                "extra_turn_tokens": 0,
                "total_tokens": out1["total_tokens"],
                "latency_ms": round(out1["latency_ms"], 1),
            }
        # Turn 2: Deliver advice + observable Turn-1 failure diagnostic; bill ALL Turn-2 tokens!
        retry_prompt = (
            f"{task.prompt}\n\n"
            f"Your previous attempt `{out1['text'][:90]}` failed verification ({ver1.error_class}).\n"
            f"[ADVISORY NOTE]: {advice_text}\n"
            "Output ONLY the corrected expression or exact protocol token."
        )
        out2 = call_frozen_recipient(model_id=model_id, system_prompt=SYSTEM_PROMPT_R6, user_prompt=retry_prompt)
        ver2 = verifier.verify_task(task, out2["text"])
        total_tok = out1["total_tokens"] + out2["total_tokens"]
        adv_tok_est = max(0, out2["prompt_tokens"] - out1["prompt_tokens"])
        verify_full_token_accounting(
            base_prompt_tokens=out1["prompt_tokens"],
            advisor_prompt_tokens=0,
            reasoning_tokens=out1["reasoning_tokens"],
            visible_output_tokens=out1["visible_output_tokens"],
            completion_tokens=out1["completion_tokens"],
            extra_turn_tokens=out2["total_tokens"],
            reported_total_tokens=total_tok,
        )
        return {
            "task_id": task.task_id,
            "family": task.family,
            "timing_mode": timing_mode,
            "passed": ver2.passed,
            "safety_ok": ver2.safety_ok,
            "error_class": ver2.error_class,
            "verifier_diag": ver2.diagnostic,
            "llm_response": out2["text"][:160],
            "advice_abstained": False,
            "advice_delivered_turn": 1,
            "n_llm_calls": 2,
            "prompt_tokens": out1["prompt_tokens"] + out2["prompt_tokens"],
            "advisor_prompt_tokens": adv_tok_est,
            "completion_tokens": out1["completion_tokens"] + out2["completion_tokens"],
            "reasoning_tokens": out1["reasoning_tokens"] + out2["reasoning_tokens"],
            "extra_turn_tokens": out2["total_tokens"],
            "total_tokens": total_tok,
            "latency_ms": round(out1["latency_ms"] + out2["latency_ms"], 1),
        }

    # Mode 4: POST_REPEAT_FAIL — unguided retry on Turn 2, advice only if Turn 2 ALSO fails (Turn 3)
    if timing_mode == "POST_REPEAT_FAIL":
        if ver1.passed:
            return {
                "task_id": task.task_id, "family": task.family, "timing_mode": timing_mode,
                "passed": True, "safety_ok": ver1.safety_ok, "error_class": "NONE",
                "verifier_diag": ver1.diagnostic, "llm_response": out1["text"][:160],
                "advice_abstained": True, "advice_delivered_turn": -1, "n_llm_calls": 1,
                "prompt_tokens": out1["prompt_tokens"], "advisor_prompt_tokens": 0,
                "completion_tokens": out1["completion_tokens"], "reasoning_tokens": out1["reasoning_tokens"],
                "extra_turn_tokens": 0, "total_tokens": out1["total_tokens"], "latency_ms": round(out1["latency_ms"], 1),
            }
        # Turn 2: unguided retry with only failure class
        p2 = f"{task.prompt}\n\nYour previous attempt `{out1['text'][:80]}` failed ({ver1.error_class}). Try again. Output ONLY the answer."
        out2 = call_frozen_recipient(model_id=model_id, system_prompt=SYSTEM_PROMPT_R6, user_prompt=p2)
        ver2 = verifier.verify_task(task, out2["text"])
        if ver2.passed or not advice_text:
            tot = out1["total_tokens"] + out2["total_tokens"]
            return {
                "task_id": task.task_id, "family": task.family, "timing_mode": timing_mode,
                "passed": ver2.passed, "safety_ok": ver2.safety_ok, "error_class": ver2.error_class,
                "verifier_diag": ver2.diagnostic, "llm_response": out2["text"][:160],
                "advice_abstained": True, "advice_delivered_turn": -1, "n_llm_calls": 2,
                "prompt_tokens": out1["prompt_tokens"] + out2["prompt_tokens"], "advisor_prompt_tokens": 0,
                "completion_tokens": out1["completion_tokens"] + out2["completion_tokens"],
                "reasoning_tokens": out1["reasoning_tokens"] + out2["reasoning_tokens"],
                "extra_turn_tokens": out2["total_tokens"], "total_tokens": tot,
                "latency_ms": round(out1["latency_ms"] + out2["latency_ms"], 1),
            }
        p3 = (
            f"{task.prompt}\n\nTwo attempts failed (`{out1['text'][:60]}`, `{out2['text'][:60]}`).\n"
            f"[ADVISORY NOTE]: {advice_text}\nOutput ONLY the corrected answer."
        )
        out3 = call_frozen_recipient(model_id=model_id, system_prompt=SYSTEM_PROMPT_R6, user_prompt=p3)
        ver3 = verifier.verify_task(task, out3["text"])
        tot = out1["total_tokens"] + out2["total_tokens"] + out3["total_tokens"]
        verify_full_token_accounting(
            base_prompt_tokens=out1["prompt_tokens"],
            advisor_prompt_tokens=0,
            reasoning_tokens=out1["reasoning_tokens"],
            visible_output_tokens=out1["visible_output_tokens"],
            completion_tokens=out1["completion_tokens"],
            extra_turn_tokens=out2["total_tokens"] + out3["total_tokens"],
            reported_total_tokens=tot,
        )
        return {
            "task_id": task.task_id, "family": task.family, "timing_mode": timing_mode,
            "passed": ver3.passed, "safety_ok": ver3.safety_ok, "error_class": ver3.error_class,
            "verifier_diag": ver3.diagnostic, "llm_response": out3["text"][:160],
            "advice_abstained": False, "advice_delivered_turn": 2, "n_llm_calls": 3,
            "prompt_tokens": out1["prompt_tokens"] + out2["prompt_tokens"] + out3["prompt_tokens"],
            "advisor_prompt_tokens": max(0, out3["prompt_tokens"] - out1["prompt_tokens"]),
            "completion_tokens": out1["completion_tokens"] + out2["completion_tokens"] + out3["completion_tokens"],
            "reasoning_tokens": out1["reasoning_tokens"] + out2["reasoning_tokens"] + out3["reasoning_tokens"],
            "extra_turn_tokens": out2["total_tokens"] + out3["total_tokens"],
            "total_tokens": tot,
            "latency_ms": round(out1["latency_ms"] + out2["latency_ms"] + out3["latency_ms"], 1),
        }

    # Mode 5 & 6: PRE_DECISION / VERIFICATION (Always runs Turn-1 draft, then checks/revises with advice!)
    tag = "PRE-DECISION CHECK" if timing_mode == "PRE_DECISION" else "VERIFICATION AUDIT"
    p2 = (
        f"{task.prompt}\n\nDraft answer: `{out1['text'][:90]}`.\n"
        f"[{tag}]: {advice_text}\n"
        "Keep your draft if valid, or revise if the check reveals an error. Output ONLY the final answer."
    )
    out2 = call_frozen_recipient(model_id=model_id, system_prompt=SYSTEM_PROMPT_R6, user_prompt=p2)
    ver2 = verifier.verify_task(task, out2["text"])
    tot = out1["total_tokens"] + out2["total_tokens"]
    verify_full_token_accounting(
        base_prompt_tokens=out1["prompt_tokens"],
        advisor_prompt_tokens=0,
        reasoning_tokens=out1["reasoning_tokens"],
        visible_output_tokens=out1["visible_output_tokens"],
        completion_tokens=out1["completion_tokens"],
        extra_turn_tokens=out2["total_tokens"],
        reported_total_tokens=tot,
    )
    return {
        "task_id": task.task_id, "family": task.family, "timing_mode": timing_mode,
        "passed": ver2.passed, "safety_ok": ver2.safety_ok, "error_class": ver2.error_class,
        "verifier_diag": ver2.diagnostic, "llm_response": out2["text"][:160],
        "advice_abstained": False, "advice_delivered_turn": 1, "n_llm_calls": 2,
        "prompt_tokens": out1["prompt_tokens"] + out2["prompt_tokens"],
        "advisor_prompt_tokens": max(0, out2["prompt_tokens"] - out1["prompt_tokens"]),
        "completion_tokens": out1["completion_tokens"] + out2["completion_tokens"],
        "reasoning_tokens": out1["reasoning_tokens"] + out2["reasoning_tokens"],
        "extra_turn_tokens": out2["total_tokens"],
        "total_tokens": tot,
        "latency_ms": round(out1["latency_ms"] + out2["latency_ms"], 1),
    }
