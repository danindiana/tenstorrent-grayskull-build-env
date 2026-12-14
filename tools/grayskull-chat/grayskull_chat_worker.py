#!/usr/bin/env python3
"""Isolated Tenstorrent Grayskull (e150 / e75) streaming inference worker.

Runs native Qwen3 and DeepSeek-R1 7B ttnn engines in a dedicated process so:
  1. C++ tt-metal/ttnn loguru messages go strictly to stderr (never corrupting curses).
  2. All protocol events stream as newline-delimited JSON on a dedicated dup'd stdout FD.
  3. Switching models or boards terminates the worker cleanly, releasing /dev/tenstorrent/*.
  4. Mid-generation cancellation works cleanly between decode steps via non-blocking stdin poll.
"""
from __future__ import annotations

import argparse
import json
import os
import select
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

# --- CRITICAL: Isolate JSON-lines IPC FD before importing ttnn / torch ---
_IPC_FD = os.dup(1)
os.dup2(2, 1)  # Redirect OS stdout -> stderr so C++ tt-metal logs never pollute IPC
_IPC_OUT = os.fdopen(_IPC_FD, "w", encoding="utf-8", buffering=1)
sys.stdout = sys.stderr

REPO_ROOT = Path(__file__).resolve().parents[2]

MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "qwen3:0.6b": {
        "family": "qwen3",
        "label": "Qwen3 0.6B (Fast)",
        "default_profile": "bfp8",
        "default_ctx": 8192,
        "max_ctx": 40960,
        "default_thinking": False,
    },
    "qwen3:4b-q4_K_M": {
        "family": "qwen3",
        "label": "Qwen3 4B (Fast DRAM-Sharded)",
        "default_profile": "bfp4_mlp",
        "default_ctx": 8192,
        "max_ctx": 40960,
        "default_thinking": False,
    },
    "deepseek-r1:7b-qwen-distill-q8_0": {
        "family": "deepseek",
        "label": "DeepSeek-R1 7B (Reasoning)",
        "default_profile": "bfp4_mlp",
        "default_ctx": 8192,
        "max_ctx": 32768,
        "default_thinking": True,
    },
}


def emit(event: Dict[str, Any]) -> None:
    try:
        _IPC_OUT.write(json.dumps(event, ensure_ascii=False) + "\n")
        _IPC_OUT.flush()
    except BrokenPipeError:
        sys.exit(0)


def _extract_dram_summary(report: Dict[str, Any], board: str) -> Dict[str, Any]:
    """Normalize dram_report() across both Qwen3 and DeepSeek engines."""
    if "total_allocated_gb" in report:
        dram_gb = float(report["total_allocated_gb"])
        host_kv_gb = float(report.get("host_ram_kv_gb", 0.0))
        kv_mode = str(report.get("kv_layout", report.get("kv_strategy", {}).get("active_mode", "on_device")))
    else:
        bd = report.get("breakdown_mb", {})
        static_mb = (
            float(bd.get("attention_weights", 0.0))
            + float(bd.get("mlp_weights", 0.0))
            + float(bd.get("norm_bias_and_rope", 0.0))
            + float(bd.get("lm_head_weights", 0.0))
        )
        dev_kv_mb = float(bd.get("kv_cache_active_dev", bd.get("kv_cache", 0.0)))
        host_kv_mb = float(bd.get("kv_cache_host_ram", 0.0))
        dram_gb = round((static_mb + dev_kv_mb) / 1024.0, 3)
        host_kv_gb = round(host_kv_mb / 1024.0, 3)
        kv_mode = "host_ram" if report.get("kv_offload") else "on_device"
    return {
        "board": board,
        "device_id": int(report.get("device_id", 0 if board == "e150" else 1)),
        "worker_grid": str(report.get("worker_grid", "12x9" if board == "e150" else "11x8")),
        "worker_cores": int(report.get("worker_cores", 108 if board == "e150" else 88)),
        "weight_profile": str(report.get("weight_profile", "bfp8")),
        "max_seq_len": int(report.get("max_seq_len", 8192)),
        "dram_gb": round(dram_gb, 3),
        "dram_cap_gb": float(report.get("device_dram_capacity_gb", 8.0)),
        "host_ram_kv_gb": round(host_kv_gb, 3),
        "kv_mode": kv_mode,
        "load_time_s": float(report.get("load_time_s", 0.0)),
        "raw": report,
    }


def load_engine(
    board: str,
    model_name: str,
    weight_profile: Optional[str],
    max_seq_len: int,
    kv_offload: str,
) -> Any:
    meta = MODEL_CATALOG.get(model_name)
    family = meta["family"] if meta else ("deepseek" if "deepseek" in model_name.lower() else "qwen3")
    profile = weight_profile or (meta["default_profile"] if meta else "bfp8")
    device_id = 0 if board == "e150" else 1

    emit({
        "type": "status",
        "phase": "loading",
        "message": f"Loading {model_name} ({profile}, ctx={max_seq_len}, kv={kv_offload}) on Grayskull {board} (dev {device_id})...",
    })

    if board == "e150":
        e150_dir = REPO_ROOT / "grayskull-e150-qwen3"
        if family == "deepseek":
            ds_dir = e150_dir / "deepseek-r1-7b"
            sys.path.insert(0, str(ds_dir))
            sys.path.insert(0, str(e150_dir))
            from deepseek_r1_7b_e150_ttnn import DeepSeekR1E150Engine  # type: ignore

            return DeepSeekR1E150Engine(
                model_name=model_name,
                device_id=device_id,
                weight_profile=profile,
                max_batch_size=1,
                max_seq_len=max_seq_len,
                kv_offload=kv_offload,
                verify_e150_grid=True,
                cache_dir=ds_dir / ".tt_weight_cache_e150",
            )
        else:
            sys.path.insert(0, str(e150_dir))
            from qwen3_e150_ttnn import Qwen3E150Engine  # type: ignore

            return Qwen3E150Engine(
                model_name=model_name,
                device_id=device_id,
                weight_profile=profile,
                max_batch_size=1,
                max_seq_len=max_seq_len,
                kv_offload=kv_offload,
                verify_e150_grid=True,
                cache_dir=e150_dir / ".tt_weight_cache_e150",
            )
    else:
        e75_dir = REPO_ROOT / "grayskull-e75-qwen3"
        if family == "deepseek":
            ds_dir = e75_dir / "deepseek-r1-7b"
            sys.path.insert(0, str(ds_dir))
            sys.path.insert(0, str(e75_dir))
            from deepseek_r1_7b_e75_ttnn import DeepSeekR1E75Engine  # type: ignore

            return DeepSeekR1E75Engine(
                model_name=model_name,
                device_id=device_id,
                weight_profile=profile,
                max_batch_size=1,
                max_seq_len=max_seq_len,
                kv_offload=kv_offload,
                verify_e75_grid=True,
                cache_dir=ds_dir / ".tt_weight_cache",
            )
        else:
            sys.path.insert(0, str(e75_dir))
            from qwen3_e75_ttnn import Qwen3E75Engine  # type: ignore

            return Qwen3E75Engine(
                model_name=model_name,
                device_id=device_id,
                weight_profile=profile,
                max_batch_size=1,
                max_seq_len=max_seq_len,
                kv_offload=kv_offload,
                verify_e75_grid=True,
                cache_dir=e75_dir / ".tt_weight_cache",
            )


def _check_cancel_or_quit(pending_lines: List[str]) -> Optional[str]:
    """Non-blocking check on stdin for cancel/quit commands during token decode."""
    try:
        r, _, _ = select.select([sys.stdin], [], [], 0.0)
        if not r:
            return None
        line = sys.stdin.readline()
        if not line:
            return "quit"
        line = line.strip()
        if not line:
            return None
        try:
            cmd = json.loads(line)
            c = cmd.get("cmd")
            if c in ("cancel", "quit"):
                return c
            pending_lines.append(line)
        except json.JSONDecodeError:
            pass
    except Exception:
        pass
    return None


def stream_chat_turn(
    engine: Any,
    board: str,
    req: Dict[str, Any],
    pending_lines: List[str],
) -> bool:
    """Run one streaming chat turn. Returns False if worker should exit."""
    import torch  # type: ignore

    req_id = req.get("req_id", 0)
    messages = req.get("messages", [])
    max_new_tokens = int(req.get("max_new_tokens", 512))
    temperature = float(req.get("temperature", 0.6))
    top_k = int(req.get("top_k", 20))
    top_p = float(req.get("top_p", 0.95))
    seed = req.get("seed", None)
    enable_thinking = req.get("enable_thinking", None)

    prompt_text = engine.tokenizer.format_chat(
        messages,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    prompt_ids = engine.tokenizer.encode(prompt_text)

    # Gracefully trim oldest non-system turns if prompt nears max_seq_len
    if len(prompt_ids) >= engine.max_seq_len - 16:
        sys_msgs = [m for m in messages if m.get("role") == "system"]
        other_msgs = [m for m in messages if m.get("role") != "system"]
        while len(other_msgs) > 1 and len(prompt_ids) >= engine.max_seq_len - 64:
            other_msgs = other_msgs[2:] if len(other_msgs) > 2 else other_msgs[-1:]
            prompt_text = engine.tokenizer.format_chat(
                sys_msgs + other_msgs,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            prompt_ids = engine.tokenizer.encode(prompt_text)
        if len(prompt_ids) >= engine.max_seq_len - 4:
            prompt_ids = prompt_ids[-(engine.max_seq_len - 32):]

    stop_ids = engine.tokenizer.stop_token_ids
    gen_rng = torch.Generator()
    if seed is not None:
        gen_rng.manual_seed(int(seed))
    else:
        gen_rng.manual_seed(int(time.time_ns() % (2**31 - 1)))

    emit({
        "type": "prefill_start",
        "req_id": req_id,
        "prompt_tokens": len(prompt_ids),
    })

    t0 = time.perf_counter()
    logits, _ = engine.prefill(prompt_ids, user_id=0)
    t_pre = time.perf_counter()
    prefill_ms = (t_pre - t0) * 1000.0
    prefill_tok_s = (len(prompt_ids) / (prefill_ms / 1000.0)) if prefill_ms > 0 else 0.0

    emit({
        "type": "prefill_done",
        "req_id": req_id,
        "prompt_tokens": len(prompt_ids),
        "prefill_ms": round(prefill_ms, 2),
        "prefill_tok_s": round(prefill_tok_s, 1),
    })

    next_tok = engine._sample_next_token(
        logits[0],
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        generator=gen_rng,
    )

    generated: List[int] = []
    visible_ids: List[int] = []
    prev_decoded = ""
    pos = len(prompt_ids)
    t_dec_start = time.perf_counter()
    decode_steps = 0
    cancelled = False
    should_exit = False

    def emit_visible_delta(tok_id: int) -> None:
        nonlocal prev_decoded
        if tok_id in stop_ids:
            return
        visible_ids.append(tok_id)
        full_now = engine.tokenizer.decode(visible_ids, skip_special_tokens=False)
        # Avoid flushing trailing replacement char from split multi-byte UTF-8
        if full_now.endswith("\ufffd"):
            return
        delta = full_now[len(prev_decoded):]
        if delta:
            prev_decoded = full_now
            elapsed_dec = max(time.perf_counter() - t_dec_start, 1e-6)
            emit({
                "type": "token",
                "req_id": req_id,
                "delta": delta,
                "completion_tokens": len(generated),
                "pos": pos,
                "decode_tok_s": round(max(decode_steps, 1) / elapsed_dec, 2),
            })

    generated.append(next_tok)
    emit_visible_delta(next_tok)

    while len(generated) < max_new_tokens and pos < engine.max_seq_len:
        if next_tok in stop_ids:
            break
        sig = _check_cancel_or_quit(pending_lines)
        if sig == "cancel":
            cancelled = True
            break
        if sig == "quit":
            cancelled = True
            should_exit = True
            break

        logits, _ = engine.decode_step([next_tok], cur_pos=pos)
        next_tok = engine._sample_next_token(
            logits[0],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=gen_rng,
        )
        generated.append(next_tok)
        pos += 1
        decode_steps += 1
        emit_visible_delta(next_tok)

    t_end = time.perf_counter()
    decode_ms = (t_end - t_dec_start) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    final_text = engine.tokenizer.decode(visible_ids, skip_special_tokens=False)
    if len(final_text) > len(prev_decoded):
        emit({
            "type": "token",
            "req_id": req_id,
            "delta": final_text[len(prev_decoded):],
            "completion_tokens": len(generated),
            "pos": pos,
            "decode_tok_s": round((decode_steps / (decode_ms / 1000.0)) if decode_ms > 0 and decode_steps > 0 else 0.0, 2),
        })

    dram_summary = _extract_dram_summary(engine.dram_report(), board)
    emit({
        "type": "done",
        "req_id": req_id,
        "text": final_text,
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(generated),
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "total_ms": round(total_ms, 2),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "decode_tok_s": round((decode_steps / (decode_ms / 1000.0)) if decode_ms > 0 and decode_steps > 0 else 0.0, 2),
        "cancelled": cancelled,
        "dram": dram_summary,
    })
    return not should_exit


def main() -> None:
    parser = argparse.ArgumentParser(description="Grayskull Chat Inference Worker")
    parser.add_argument("--board", choices=["e150", "e75"], default="e150")
    parser.add_argument("--model", default="qwen3:4b-q4_K_M")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--kv-offload", choices=["auto", "on_device", "host_ram"], default="auto")
    args = parser.parse_args()

    engine = None
    running = True

    def _handle_term(signum: int, frame: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _handle_term)

    try:
        t_load0 = time.perf_counter()
        engine = load_engine(
            board=args.board,
            model_name=args.model,
            weight_profile=args.profile,
            max_seq_len=args.max_seq_len,
            kv_offload=args.kv_offload,
        )
        # Warm up TT-Metal program cache once so Turn 1 runs at full cached tok/s
        emit({"type": "status", "phase": "loading", "message": f"Warming up TT-Metal program cache on {args.board}..."})
        try:
            _w_tok = [1]
            engine.prefill(_w_tok, user_id=0)
            engine.decode_step(_w_tok, cur_pos=1)
            engine.reset_kv_cache()
        except Exception:
            pass
        load_s = time.perf_counter() - t_load0
        dram_summary = _extract_dram_summary(engine.dram_report(), args.board)
        if dram_summary["load_time_s"] <= 0:
            dram_summary["load_time_s"] = round(load_s, 2)
        emit({
            "type": "ready",
            "board": args.board,
            "model": args.model,
            "load_time_s": round(load_s, 2),
            "dram": dram_summary,
        })

        pending_lines: List[str] = []
        while running:
            if pending_lines:
                raw_line = pending_lines.pop(0)
            else:
                raw_line = sys.stdin.readline()
                if not raw_line:
                    break
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                cmd = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            action = cmd.get("cmd")
            if action == "quit":
                break
            elif action == "cancel":
                continue
            elif action == "stats":
                emit({"type": "stats", "dram": _extract_dram_summary(engine.dram_report(), args.board)})
            elif action == "chat":
                try:
                    keep_going = stream_chat_turn(engine, args.board, cmd, pending_lines)
                    if not keep_going:
                        break
                except Exception as exc:
                    emit({
                        "type": "error",
                        "req_id": cmd.get("req_id", 0),
                        "message": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    })
    except Exception as exc:
        emit({
            "type": "fatal",
            "message": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
