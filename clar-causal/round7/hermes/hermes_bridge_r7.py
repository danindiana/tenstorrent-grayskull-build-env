"""CLAR-R7-09: Honest Hermes Environment Detector & Native Grayskull e150/e75 Live LLM Bridge.

Enforces:
- MUT-R7-24: Never fabricate external Hermes CLI execution records; explicitly classifies
  as HERMES_COMPATIBLE_LIVE_LLM_HARNESS when external `hermes` binary is absent.
- Post-Round-6 Non-CPU Policy: Uses our standalone native Tenstorrent Grayskull e150
  (`grayskull-e150-qwen3/qwen3_e150_ttnn.py`, device_id=0) in a SINGLE process
  (zero Ollama runtime required, zero UMD multi-process contention!).
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
E150_REPO_DIR = WORKSPACE_ROOT / "grayskull-e150-qwen3"


def detect_hermes_environment_r7() -> dict[str, Any]:
    binary = shutil.which("hermes")
    cfg_dir = Path.home() / ".hermes"
    installed = binary is not None
    return {
        "actual_hermes_cli_installed": installed,
        "hermes_binary_path": binary,
        "hermes_config_dir_exists": cfg_dir.exists(),
        "integration_category": "ACTUAL_HERMES_CLI" if installed else "HERMES_COMPATIBLE_LIVE_LLM_HARNESS",
        "production_config_modified": False,
        "preferred_llm_backend": "native_grayskull_e150_ttnn",
        "ollama_required": False,
    }


@dataclass
class LiveLLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prefill_ms: float
    decode_ms: float
    total_ms: float
    e150_dram_gb: float
    host_ram_kv_gb: float
    kv_offload_mode: str
    backend: str


class NativeGrayskullE150Client:
    """Single-process native Tenstorrent Grayskull e150 LLM client (supports 4K..40K context!)."""

    def __init__(
        self,
        model_name: str = "qwen3:4b-q4_K_M",
        *,
        max_seq_len: int = 8192,
        kv_offload: str = "auto",
        hot_window_tokens: int = 4096,
        cold_page_size: int = 512,
        weight_profile: str = "bfp8",
    ) -> None:
        self.model_name = model_name
        self.max_seq_len = max_seq_len
        self.kv_offload = kv_offload
        self.hot_window_tokens = hot_window_tokens
        self.cold_page_size = cold_page_size
        self.weight_profile = weight_profile
        self._engine: Any = None

    def __enter__(self) -> "NativeGrayskullE150Client":
        if str(E150_REPO_DIR) not in sys.path:
            sys.path.insert(0, str(E150_REPO_DIR))
        from qwen3_e150_ttnn import Qwen3E150Engine  # type: ignore

        cache_dir = E150_REPO_DIR / ".tt_weight_cache_e150"
        self._engine = Qwen3E150Engine(
            self.model_name,
            device_id=0,
            weight_profile=self.weight_profile,
            max_batch_size=1,
            max_seq_len=self.max_seq_len,
            kv_offload=self.kv_offload,
            cold_attn_backend="host_avx512",
            hot_window_tokens=self.hot_window_tokens,
            cold_page_size=self.cold_page_size,
            cache_dir=str(cache_dir),
        )
        self._engine.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._engine is not None:
            self._engine.__exit__(exc_type, exc, tb)
            self._engine = None

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_new_tokens: int = 64,
        enable_thinking: bool = False,
    ) -> LiveLLMResponse:
        assert self._engine is not None, "NativeGrayskullE150Client must be entered as context manager."
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self._engine.tokenizer.format_chat(
            messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        prompt_ids = self._engine.tokenizer.encode(prompt_text)
        # Enforce safe headroom below max_seq_len
        limit = self.max_seq_len - max_new_tokens - 8
        if len(prompt_ids) > limit:
            # Keep head (system + objective) and tail (latest query) cleanly
            head_n = min(256, limit // 4)
            tail_n = limit - head_n
            prompt_ids = prompt_ids[:head_n] + prompt_ids[-tail_n:]

        t0 = time.perf_counter()
        res = self._engine.generate(prompt_ids, max_new_tokens=max_new_tokens, temperature=0.0)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        dram = self._engine.dram_report()
        host_gb = self._engine.cold_kv_store.host_ram_gb() if self._engine.cold_kv_store else 0.0
        mode = getattr(getattr(self._engine, "kv_strategy", None), "active_mode", self.kv_offload)
        return LiveLLMResponse(
            text=res.text.strip(),
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            total_tokens=res.prompt_tokens + res.completion_tokens,
            prefill_ms=round(res.prefill_ms, 2),
            decode_ms=round(res.decode_ms, 2),
            total_ms=round(tot_ms, 2),
            e150_dram_gb=round(float(dram["total_allocated_gb"]), 3),
            host_ram_kv_gb=round(float(host_gb), 3),
            kv_offload_mode=str(mode),
            backend="native_grayskull_e150_ttnn",
        )
