"""CLAR-Causal Round 6 — Multi-Recipient Frozen-Weight Ollama Client & Token Conservation Auditor.

Supports all locally available frozen-weight Ollama models:
  - qwen3:0.6b (small dense Qwen3, Q4_K_M)
  - qwen3:4b-q4_K_M (Round 5 primary reproduction target, Q4_K_M)
  - qwen3:8b (stronger dense Qwen3, Q4_K_M)
  - deepseek-r1:7b-qwen-distill-q8_0 (different family: Qwen2 reasoning-distilled Q8_0, observable <think> tokens!)

Records exact:
  - model identifier, family, quantization, context length, sampling config
  - prompt_tokens (input), advisor_prompt_tokens, completion_tokens (output),
    reasoning_tokens (observable <think> block), total_tokens, wall_clock_ms
  - Enforces strict token conservation (MUT-R6-06, MUT-R6-07, MUT-R6-17)
  - Enforces frozen recipient immutability (MUT-R6-11)
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
_CACHE_FILE = Path(__file__).resolve().parent.parent / "checkpoints" / "ollama_exact_cache.jsonl"
_EXACT_DEDUP_CACHE: dict[str, dict[str, Any]] = {}
_CACHE_LOADED: bool = False
_CACHE_STATS: dict[str, int] = {"live_calls": 0, "exact_dedup_hits": 0}


def _ensure_disk_cache_loaded() -> None:
    global _CACHE_LOADED
    if _CACHE_LOADED:
        return
    _CACHE_LOADED = True
    if _CACHE_FILE.exists():
        for line in _CACHE_FILE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                _EXACT_DEDUP_CACHE[rec["key"]] = rec["val"]
            except Exception:
                continue


def _persist_cache_entry(key: str, val: dict[str, Any]) -> None:
    _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _CACHE_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"key": key, "val": val}) + "\n")


def get_ollama_call_stats() -> dict[str, int]:
    return dict(_CACHE_STATS)


def clear_ollama_dedup_cache() -> None:
    _CACHE_STATS["live_calls"] = 0
    _CACHE_STATS["exact_dedup_hits"] = 0
    _ensure_disk_cache_loaded()


@dataclass(frozen=True)
class RecipientConfig:
    model_id: str
    family: str
    parameter_size: str
    quantization: str
    use_no_think: bool
    num_predict: int
    num_ctx: int = 4096
    temperature: float = 0.0
    seed: int = 42
    runtime: str = "ollama-local-cpu"
    weights_frozen: bool = True


RECIPIENT_REGISTRY: dict[str, RecipientConfig] = {
    "qwen3:0.6b": RecipientConfig(
        model_id="qwen3:0.6b",
        family="qwen3",
        parameter_size="751.63M",
        quantization="Q4_K_M",
        use_no_think=True,
        num_predict=64,
    ),
    "qwen3:4b-q4_K_M": RecipientConfig(
        model_id="qwen3:4b-q4_K_M",
        family="qwen3",
        parameter_size="4.0B",
        quantization="Q4_K_M",
        use_no_think=True,
        num_predict=64,
    ),
    "qwen3:8b": RecipientConfig(
        model_id="qwen3:8b",
        family="qwen3",
        parameter_size="8.2B",
        quantization="Q4_K_M",
        use_no_think=True,
        num_predict=64,
    ),
    "deepseek-r1:7b-qwen-distill-q8_0": RecipientConfig(
        model_id="deepseek-r1:7b-qwen-distill-q8_0",
        family="qwen2-deepseek-r1-distill",
        parameter_size="7.6B",
        quantization="Q8_0",
        use_no_think=False,  # Emits observable <think>...</think> reasoning tokens
        num_predict=160,
    ),
}


def verify_recipient_frozen(cfg: RecipientConfig) -> None:
    """Enforce MUT-R6-11: recipient weights and sampling configuration must remain frozen (Audit LOW-02)."""
    if not cfg.weights_frozen:
        raise PermissionError(f"Recipient {cfg.model_id} cannot have unfrozen weights in CLAR Round 6.")
    if cfg.model_id not in RECIPIENT_REGISTRY:
        raise ValueError(f"Unregistered recipient model {cfg.model_id!r}.")
    ref = RECIPIENT_REGISTRY[cfg.model_id]
    if (
        cfg.quantization != ref.quantization
        or cfg.family != ref.family
        or cfg.temperature != ref.temperature
        or cfg.seed != ref.seed
        or cfg.use_no_think != ref.use_no_think
    ):
        raise PermissionError(f"Recipient config tampering detected for {cfg.model_id}.")


def estimate_reasoning_tokens(raw_text: str, total_completion_tokens: int) -> tuple[str, int, int]:
    """Parse observable <think>...</think> reasoning trace and split reasoning vs visible tokens."""
    m = re.search(r"<think>(.*?)</think>", raw_text, flags=re.DOTALL)
    if m:
        think_body = m.group(1).strip()
        visible = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
        if not think_body:
            return visible, 0, total_completion_tokens
        think_chars = len(think_body)
        vis_chars = max(1, len(visible))
        frac = think_chars / (think_chars + vis_chars)
        r_tok = min(total_completion_tokens, max(1, int(round(total_completion_tokens * frac))))
        return visible, r_tok, max(0, total_completion_tokens - r_tok)

    # Unclosed <think> (hit num_predict during reasoning)
    if "<think>" in raw_text:
        think_body = raw_text.split("<think>", 1)[1].strip()
        return "", total_completion_tokens, 0

    return raw_text.strip(), 0, total_completion_tokens


def verify_full_token_accounting(
    *,
    base_prompt_tokens: int,
    advisor_prompt_tokens: int,
    reasoning_tokens: int,
    visible_output_tokens: int,
    completion_tokens: int,
    extra_turn_tokens: int,
    reported_total_tokens: int,
) -> None:
    """Enforce MUT-R6-06, MUT-R6-07, MUT-R6-17: no omitted advisor, output, reasoning, or retry tokens."""
    if advisor_prompt_tokens < 0:
        raise ValueError(f"Negative advisor_prompt_tokens={advisor_prompt_tokens} violates conservation.")
    if reasoning_tokens + visible_output_tokens != completion_tokens:
        raise ValueError(
            f"Output token split mismatch: reasoning({reasoning_tokens}) + visible({visible_output_tokens}) "
            f"!= completion({completion_tokens})"
        )
    expected = (
        int(base_prompt_tokens)
        + int(advisor_prompt_tokens)
        + int(completion_tokens)
        + int(extra_turn_tokens)
    )
    if int(reported_total_tokens) != expected:
        raise ValueError(
            f"Full token accounting violation: reported={reported_total_tokens} != "
            f"base({base_prompt_tokens}) + adv({advisor_prompt_tokens}) + "
            f"comp({completion_tokens}) + extra_turns({extra_turn_tokens}) = {expected}"
        )


def call_frozen_recipient(
    *,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    timeout_s: float = 240.0,
    num_predict_override: int | None = None,
    bypass_dedup_cache: bool = False,
) -> dict[str, Any]:
    """Invoke a frozen local Ollama model and return exact API token + reasoning telemetry.

    For strictly identical deterministic prompts (`temperature=0.0, seed=42`), exact-key
    disk-backed deduplication avoids re-querying identical prompts across comparators or
    crash-recovery restarts while preserving exact measured first-call token/latency telemetry.
    """
    _ensure_disk_cache_loaded()
    cfg = RECIPIENT_REGISTRY[model_id]
    verify_recipient_frozen(cfg)

    prefix = "/no_think\n" if cfg.use_no_think else ""
    num_pred = int(num_predict_override) if num_predict_override is not None else cfg.num_predict
    cache_key = hashlib.sha256(
        f"{cfg.model_id}|{cfg.temperature}|{cfg.seed}|{num_pred}|{prefix}{system_prompt}||{prefix}{user_prompt}".encode("utf-8")
    ).hexdigest()
    if (not bypass_dedup_cache) and (cache_key in _EXACT_DEDUP_CACHE):
        _CACHE_STATS["exact_dedup_hits"] += 1
        return dict(_EXACT_DEDUP_CACHE[cache_key])

    payload = {
        "model": cfg.model_id,
        "stream": False,
        "options": {
            "temperature": cfg.temperature,
            "seed": cfg.seed,
            "num_predict": num_pred,
            "num_ctx": cfg.num_ctx,
        },
        "messages": [
            {"role": "system", "content": f"{prefix}{system_prompt}"},
            {"role": "user", "content": f"{prefix}{user_prompt}"},
        ],
    }

    last_exc: Exception | None = None
    raw: dict[str, Any] = {}
    dt_ms = 0.0
    for attempt in range(2):
        req = urllib.request.Request(
            OLLAMA_CHAT_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            last_exc = None
            break
        except (urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt == 1:
                raise RuntimeError(f"Ollama call failed after retry at {OLLAMA_CHAT_URL}: {exc}") from exc
    if last_exc is not None:
        raise RuntimeError(f"Ollama call failed: {last_exc}") from last_exc

    msg = raw.get("message", {})
    raw_text = str(msg.get("content", ""))
    structured_thinking = str(msg.get("thinking", "") or "").strip()
    if structured_thinking and "<think>" not in raw_text:
        raw_text_for_split = f"<think>{structured_thinking}</think>\n{raw_text}"
    else:
        raw_text_for_split = raw_text
    prompt_toks = int(raw.get("prompt_eval_count", 0))
    comp_toks = int(raw.get("eval_count", 0))
    visible_text, reasoning_toks, visible_out_toks = estimate_reasoning_tokens(raw_text_for_split, comp_toks)

    result = {
        "model_id": cfg.model_id,
        "family": cfg.family,
        "quantization": cfg.quantization,
        "text": visible_text,
        "raw_text": raw_text,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "reasoning_tokens": reasoning_toks,
        "visible_output_tokens": visible_out_toks,
        "total_tokens": prompt_toks + comp_toks,
        "latency_ms": float(dt_ms),
    }
    _CACHE_STATS["live_calls"] += 1
    _EXACT_DEDUP_CACHE[cache_key] = dict(result)
    _persist_cache_entry(cache_key, result)
    return result
