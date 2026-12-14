#!/usr/bin/env python3
"""Interactive CLI TUI for test-driving native Grayskull e150 / e75 Qwen3 & DeepSeek-R1 models.

Features:
  - Zero third-party TUI dependencies (Python stdlib curses + clean --plain fallback).
  - Runs Qwen3 (0.6B, 4B) and DeepSeek-R1 7B natively on Grayskull e150 (dev 0) or e75 (dev 1).
  - Isolated hardware worker process: clean UMD device release on hot-swap, zero C++ stdout garble.
  - Token-by-token streaming with separate styling for <think>...</think> reasoning blocks.
  - Live header telemetry: board, model, weight profile, context budget, DRAM/HostKV GB, W & °C.
  - Slash commands (/model, /board, /ctx, /profile, /think, /temp, /max, /system, /clear, /save, /logs, /stats, /help, /quit).
"""
from __future__ import annotations

import argparse
import collections
import curses
import datetime
import json
import os
import queue
import re
import subprocess
import sys
import textwrap
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
WORKER_SCRIPT = SCRIPT_DIR / "grayskull_chat_worker.py"

MODELS: List[Dict[str, Any]] = [
    {
        "id": "qwen3:0.6b",
        "short": "Qwen3 0.6B",
        "desc": "Fast · ~21 tok/s e150 · 1.5 GB DRAM · up to 40K ctx",
        "default_profile": "bfp8",
        "default_thinking": False,
        "default_temp": 0.6,
    },
    {
        "id": "qwen3:4b-q4_K_M",
        "short": "Qwen3 4B",
        "desc": "Balanced · ~12.4 tok/s e150 [bfp4_mlp] · 3.9 GB DRAM · up to 40K ctx",
        "default_profile": "bfp4_mlp",
        "default_thinking": False,
        "default_temp": 0.6,
    },
    {
        "id": "deepseek-r1:7b-qwen-distill-q8_0",
        "short": "DeepSeek-R1 7B",
        "desc": "Reasoning CoT · ~7.4 tok/s e150 [bfp4_mlp] · up to 32K ctx",
        "default_profile": "bfp4_mlp",
        "default_thinking": True,
        "default_temp": 0.6,
    },
]

BOARDS: Dict[str, Dict[str, Any]] = {
    "e150": {"device_id": 0, "label": "e150 (108c · 1202MHz)"},
    "e75": {"device_id": 1, "label": "e75 (88c · 1000MHz)"},
}


def find_model_meta(name: str) -> Dict[str, Any]:
    for m in MODELS:
        if m["id"] == name or m["short"].lower() == name.lower():
            return m
    return {
        "id": name,
        "short": name,
        "desc": "Custom GGUF / Ollama model tag",
        "default_profile": "bfp4_mlp" if "deepseek" in name.lower() else "bfp8",
        "default_thinking": "deepseek" in name.lower(),
        "default_temp": 0.6,
    }


def split_thinking_and_answer(raw: str, *, prompt_opened_think: bool = False) -> Tuple[str, str, bool]:
    """Split `<think>...</think>` reasoning from visible answer, handling streaming partials."""
    if "<think>" in raw:
        after = raw.split("<think>", 1)[1]
        if "</think>" in after:
            think_part, ans_part = after.split("</think>", 1)
            return think_part.strip(), ans_part.lstrip("\n"), False
        return after.lstrip("\n"), "", True
    if "</think>" in raw:
        think_part, ans_part = raw.split("</think>", 1)
        return think_part.strip(), ans_part.lstrip("\n"), False
    if prompt_opened_think:
        return raw.lstrip("\n"), "", True
    return "", raw, False


# ---------------------------------------------------------------------------
# Background tt-smi Telemetry Poller (safe, non-blocking, zero UMD lock)
# ---------------------------------------------------------------------------

class TelemetryPoller:
    def __init__(self, interval_s: float = 4.0) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._data: Dict[str, Dict[str, float]] = {}
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def get(self, board: str) -> Optional[Dict[str, float]]:
        with self._lock:
            return dict(self._data[board]) if board in self._data else None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                proc = subprocess.run(
                    ["tt-smi", "-s"],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
                if proc.returncode == 0:
                    parsed = json.loads(proc.stdout)
                    out: Dict[str, Dict[str, float]] = {}
                    for dev in parsed.get("device_info", []):
                        btype = str(dev.get("board_info", {}).get("board_type", "")).lower()
                        tel = dev.get("telemetry", {})
                        key = "e150" if "e150" in btype else ("e75" if "e75" in btype else "")
                        if key:
                            out[key] = {
                                "power_w": float(tel.get("power", 0.0)),
                                "temp_c": float(tel.get("asic_temperature", 0.0)),
                                "aiclk_mhz": float(tel.get("aiclk", 0.0)),
                            }
                    with self._lock:
                        self._data = out
            except Exception:
                pass
            self._stop.wait(self.interval_s)


# ---------------------------------------------------------------------------
# Managed Grayskull Worker Process Client
# ---------------------------------------------------------------------------

class GrayskullWorkerClient:
    def __init__(self) -> None:
        self.proc: Optional[subprocess.Popen[str]] = None
        self.events: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self.logs: Deque[str] = collections.deque(maxlen=400)
        self._log_lock = threading.Lock()
        self._req_counter = 0

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(
        self,
        *,
        board: str,
        model: str,
        profile: Optional[str],
        max_seq_len: int,
        kv_offload: str,
    ) -> None:
        self.stop()
        # Drain stale events
        while not self.events.empty():
            try:
                self.events.get_nowait()
            except queue.Empty:
                break

        cmd = [
            sys.executable,
            "-u",
            str(WORKER_SCRIPT),
            "--board",
            board,
            "--model",
            model,
            "--max-seq-len",
            str(max_seq_len),
            "--kv-offload",
            kv_offload,
        ]
        if profile:
            cmd += ["--profile", profile]

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._read_stdout, args=(self.proc,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self.proc,), daemon=True).start()

    def _read_stdout(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
                self.events.put(ev)
            except json.JSONDecodeError:
                self._append_log(f"[ipc-raw] {line}")
        rc = proc.wait()
        self.events.put({"type": "worker_exit", "returncode": rc})

    def _read_stderr(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            self._append_log(line.rstrip("\n"))

    def _append_log(self, line: str) -> None:
        with self._log_lock:
            self.logs.append(line)

    def get_logs(self) -> List[str]:
        with self._log_lock:
            return list(self.logs)

    def send_chat(
        self,
        messages: List[Dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        enable_thinking: Optional[bool],
    ) -> int:
        if not self.is_alive() or self.proc is None or self.proc.stdin is None:
            raise RuntimeError("Grayskull worker is not running")
        self._req_counter += 1
        payload = {
            "cmd": "chat",
            "req_id": self._req_counter,
            "messages": messages,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "enable_thinking": enable_thinking,
        }
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        return self._req_counter

    def cancel(self) -> None:
        if self.is_alive() and self.proc is not None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "cancel"}) + "\n")
                self.proc.stdin.flush()
            except Exception:
                pass

    def stop(self) -> None:
        if self.proc is None:
            return
        proc = self.proc
        self.proc = None
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
        except Exception:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)


# ---------------------------------------------------------------------------
# Chat Session State
# ---------------------------------------------------------------------------

@dataclass
class ChatTurn:
    role: str  # "user" | "assistant" | "system_note"
    content: str
    meta: str = ""
    streaming: bool = False


@dataclass
class ChatSession:
    board: str = "e150"
    model: str = "qwen3:4b-q4_K_M"
    profile: str = "bfp8"
    max_seq_len: int = 8192
    kv_offload: str = "auto"
    temperature: float = 0.6
    top_k: int = 20
    top_p: float = 0.95
    max_new_tokens: int = 512
    enable_thinking: Optional[bool] = False
    show_thinking: bool = True
    system_prompt: str = "You are a helpful, concise, technically accurate AI assistant running natively on Tenstorrent Grayskull hardware."
    turns: List[ChatTurn] = field(default_factory=list)
    dram: Dict[str, Any] = field(default_factory=dict)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    state: str = "loading"  # "loading" | "ready" | "prefill" | "generating" | "error"
    status_text: str = "Starting Grayskull worker..."
    live_tok_s: float = 0.0
    live_tokens: int = 0
    active_req_id: int = 0

    def to_api_messages(self) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        if self.system_prompt.strip():
            msgs.append({"role": "system", "content": self.system_prompt.strip()})
        for t in self.turns:
            if t.role in ("user", "assistant") and not t.streaming:
                msgs.append({"role": t.role, "content": t.content})
        return msgs


HELP_TEXT = """Slash Commands:
  /model [1|2|3|tag]   Switch model (1=qwen3:0.6b, 2=qwen3:4b-q4_K_M, 3=deepseek-r1:7b-qwen-distill-q8_0)
  /board [e150|e75]    Switch physical Grayskull card (e150=dev 0, e75=dev 1)
  /ctx <tokens>        Set context window (2048..40960, Host-RAM KV auto-offloads cleanly)
  /profile <mode>      Set weight profile (bfp8 | bfp4_mlp)
  /think <mode>        on | off | auto | show | hide (controls CoT & <think> display)
  /temp <0.0..1.5>     Set sampling temperature (0.0 = greedy)
  /max <tokens>        Set max new tokens per reply (default 512)
  /system <text>       Set system prompt (or '/system' alone to view)
  /clear               Reset chat history (keeps weights hot in Grayskull DRAM)
  /stats               Show detailed DRAM, Host-RAM KV, and session token stats
  /logs                Toggle live tt-metal / ttnn worker stderr log viewer
  /save [file.md]      Save conversation transcript to a markdown file
  /quit                Cleanly close Grayskull device and exit

Keybindings:
  Enter         Send message / run slash command
  Esc / Ctrl+C  Cancel current generation (or close modal/logs)
  PgUp / PgDn   Scroll chat history (also Ctrl+U / Ctrl+D)
  Up / Down     Recall previous prompts (or scroll when input is empty)
  F2            Quick interactive Model & Board switcher"""


# ---------------------------------------------------------------------------
# Curses Full-Screen TUI
# ---------------------------------------------------------------------------

class GrayskullCursesTUI:
    SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, session: ChatSession) -> None:
        self.session = session
        self.worker = GrayskullWorkerClient()
        self.telemetry = TelemetryPoller(interval_s=4.0)
        self.input_buf: str = ""
        self.cursor_pos: int = 0
        self.input_history: List[str] = []
        self.hist_idx: int = -1
        self.scroll_offset: int = 0  # lines scrolled UP from bottom (0 = pinned to bottom)
        self.show_logs: bool = False
        self.picker_open: bool = False
        self.picker_idx: int = 0
        self.quit_flag: bool = False
        self.tick: int = 0

    def _start_worker(self) -> None:
        self.session.state = "loading"
        self.session.status_text = (
            f"Loading {self.session.model} ({self.session.profile}, ctx={self.session.max_seq_len}) "
            f"on Grayskull {self.session.board}..."
        )
        self.worker.start(
            board=self.session.board,
            model=self.session.model,
            profile=self.session.profile,
            max_seq_len=self.session.max_seq_len,
            kv_offload=self.session.kv_offload,
        )

    def _add_note(self, text: str) -> None:
        self.session.turns.append(ChatTurn(role="system_note", content=text))
        self.scroll_offset = 0

    def _poll_worker_events(self) -> None:
        while True:
            try:
                ev = self.worker.events.get_nowait()
            except queue.Empty:
                break
            etype = ev.get("type")
            if etype == "status":
                self.session.status_text = str(ev.get("message", ""))
            elif etype == "ready":
                self.session.state = "ready"
                self.session.dram = ev.get("dram", {})
                load_s = ev.get("load_time_s", 0.0)
                dram_gb = self.session.dram.get("dram_gb", 0.0)
                kv_mode = self.session.dram.get("kv_mode", "on_device")
                self.session.status_text = (
                    f"Ready on {self.session.board} ({load_s:.1f}s load · {dram_gb:.2f}GB DRAM · KV:{kv_mode})"
                )
                self._add_note(
                    f"Loaded {self.session.model} [{self.session.profile}] on Grayskull {self.session.board} "
                    f"(ctx={self.session.max_seq_len}, {dram_gb:.2f}/8.0 GB DRAM, KV={kv_mode}) in {load_s:.1f}s. "
                    f"Type a message or /help (F2 to switch model/board)."
                )
            elif etype == "prefill_start":
                if ev.get("req_id") == self.session.active_req_id:
                    self.session.state = "prefill"
                    ptok = ev.get("prompt_tokens", 0)
                    self.session.status_text = f"Prefilling {ptok} tokens on Grayskull {self.session.board}..."
            elif etype == "prefill_done":
                if ev.get("req_id") == self.session.active_req_id:
                    self.session.state = "generating"
                    self.session.status_text = (
                        f"Prefill {ev.get('prompt_tokens', 0)} tok in {ev.get('prefill_ms', 0):.0f}ms "
                        f"({ev.get('prefill_tok_s', 0):.0f} tok/s) · Generating..."
                    )
            elif etype == "token":
                if ev.get("req_id") == self.session.active_req_id:
                    delta = str(ev.get("delta", ""))
                    if self.session.turns and self.session.turns[-1].streaming:
                        self.session.turns[-1].content += delta
                    self.session.live_tok_s = float(ev.get("decode_tok_s", 0.0))
                    self.session.live_tokens = int(ev.get("completion_tokens", 0))
                    self.session.status_text = (
                        f"Generating... {self.session.live_tokens} tok @ {self.session.live_tok_s:.2f} tok/s "
                        f"(Esc to cancel)"
                    )
            elif etype == "done":
                if ev.get("req_id") == self.session.active_req_id:
                    self.session.state = "ready"
                    if "dram" in ev:
                        self.session.dram = ev["dram"]
                    ptok = int(ev.get("prompt_tokens", 0))
                    ctok = int(ev.get("completion_tokens", 0))
                    self.session.total_prompt_tokens += ptok
                    self.session.total_completion_tokens += ctok
                    tag = " [cancelled]" if ev.get("cancelled") else ""
                    meta = (
                        f"{self.session.model}@{self.session.board} · "
                        f"prefill {ptok}t ({ev.get('prefill_ms', 0):.0f}ms, {ev.get('prefill_tok_s', 0):.0f}t/s) · "
                        f"decode {ctok}t @ {ev.get('decode_tok_s', 0):.2f}t/s · "
                        f"total {ev.get('total_ms', 0)/1000.0:.2f}s{tag}"
                    )
                    if self.session.turns and self.session.turns[-1].streaming:
                        self.session.turns[-1].content = str(ev.get("text", self.session.turns[-1].content))
                        self.session.turns[-1].streaming = False
                        self.session.turns[-1].meta = meta
                    self.session.status_text = f"Ready · last turn {ev.get('decode_tok_s', 0):.2f} tok/s{tag}"
            elif etype == "error":
                self.session.state = "ready"
                if self.session.turns and self.session.turns[-1].streaming:
                    self.session.turns[-1].streaming = False
                    self.session.turns[-1].content += f"\n[Error: {ev.get('message', 'unknown')}]"
                else:
                    self._add_note(f"Error: {ev.get('message', 'unknown')}")
                self.session.status_text = f"Error: {ev.get('message', '')}"
            elif etype == "fatal":
                self.session.state = "error"
                self._add_note(
                    f"Worker fatal error: {ev.get('message', 'unknown')}\n"
                    f"Press /logs to inspect tt-metal output, or /board /model to retry."
                )
                self.session.status_text = f"Worker failed: {ev.get('message', '')}"
            elif etype == "worker_exit":
                if self.session.state not in ("ready", "error") and not self.quit_flag:
                    self.session.state = "error"
                    self.session.status_text = f"Worker exited (rc={ev.get('returncode')}). Check /logs."

    def _handle_command(self, line: str) -> None:
        parts = line.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/quit", "/exit", "/q"):
            self.quit_flag = True
        elif cmd in ("/help", "/h", "/?"):
            self._add_note(HELP_TEXT)
        elif cmd == "/clear":
            self.session.turns.clear()
            self._add_note("Conversation history cleared (model remains loaded on Grayskull).")
        elif cmd == "/logs":
            self.show_logs = not self.show_logs
        elif cmd == "/model":
            if not arg:
                self.picker_open = True
                return
            if arg in ("1", "2", "3"):
                chosen = MODELS[int(arg) - 1]
            else:
                chosen = find_model_meta(arg)
            self.session.model = chosen["id"]
            self.session.profile = chosen["default_profile"]
            self.session.enable_thinking = chosen["default_thinking"]
            self._start_worker()
        elif cmd == "/board":
            if not arg:
                self.picker_open = True
                return
            b = arg.lower()
            if b not in BOARDS:
                self._add_note(f"Unknown board '{arg}'. Choose: e150 or e75.")
                return
            if b == self.session.board and self.session.state == "ready":
                self._add_note(f"Already running on Grayskull {b}.")
                return
            self.session.board = b
            self._start_worker()
        elif cmd == "/ctx":
            try:
                val = int(arg)
                if val < 512 or val > 40960:
                    raise ValueError
                self.session.max_seq_len = val
                self._start_worker()
            except ValueError:
                self._add_note(f"Current ctx={self.session.max_seq_len}. Usage: /ctx <2048|4096|8192|16384|32768|40960>")
        elif cmd == "/profile":
            if arg in ("bfp8", "bfp4_mlp", "bfp8_hifi4"):
                self.session.profile = arg
                self._start_worker()
            else:
                self._add_note(f"Current profile={self.session.profile}. Usage: /profile <bfp8|bfp4_mlp>")
        elif cmd == "/think":
            a = arg.lower()
            if a == "on":
                self.session.enable_thinking = True
                self.session.show_thinking = True
                self._add_note("Thinking mode ON (model will emit <think> chain-of-thought).")
            elif a == "off":
                self.session.enable_thinking = False
                self._add_note("Thinking mode OFF (skips <think> block for faster direct replies).")
            elif a == "auto":
                self.session.enable_thinking = None
                self._add_note("Thinking mode AUTO (uses model default template behavior).")
            elif a == "show":
                self.session.show_thinking = True
                self._add_note("Showing <think> blocks in chat viewport.")
            elif a == "hide":
                self.session.show_thinking = False
                self._add_note("Hiding <think> blocks in chat viewport (answer only).")
            else:
                self._add_note(
                    f"Thinking={self.session.enable_thinking}, show={self.session.show_thinking}. "
                    f"Usage: /think <on|off|auto|show|hide>"
                )
        elif cmd == "/temp":
            try:
                t = float(arg)
                if not (0.0 <= t <= 2.0):
                    raise ValueError
                self.session.temperature = t
                self._add_note(f"Temperature set to {t:.2f} ({'greedy' if t == 0 else 'sampled'}).")
            except ValueError:
                self._add_note(f"Current temperature={self.session.temperature:.2f}. Usage: /temp <0.0..2.0>")
        elif cmd == "/max":
            try:
                m = int(arg)
                if m < 1 or m > 8192:
                    raise ValueError
                self.session.max_new_tokens = m
                self._add_note(f"Max new tokens per reply set to {m}.")
            except ValueError:
                self._add_note(f"Current max_new_tokens={self.session.max_new_tokens}. Usage: /max <1..8192>")
        elif cmd == "/system":
            if not arg:
                self._add_note(f"System prompt: {self.session.system_prompt}")
            else:
                self.session.system_prompt = arg
                self._add_note(f"Updated system prompt: {arg}")
        elif cmd == "/stats":
            d = self.session.dram
            tel = self.telemetry.get(self.session.board)
            tel_s = f"{tel['power_w']:.0f}W, {tel['temp_c']:.1f}°C, {tel['aiclk_mhz']:.0f}MHz" if tel else "n/a"
            self._add_note(
                f"Board: Grayskull {self.session.board} (dev {d.get('device_id', '?')}, {d.get('worker_grid', '?')}, {tel_s})\n"
                f"Model: {self.session.model} [{self.session.profile}] · ctx={self.session.max_seq_len} (KV={d.get('kv_mode', '?')})\n"
                f"Memory: {d.get('dram_gb', 0.0):.3f} / {d.get('dram_cap_gb', 8.0):.1f} GB DRAM · "
                f"{d.get('host_ram_kv_gb', 0.0):.3f} GB Host-RAM KV\n"
                f"Session totals: {self.session.total_prompt_tokens} prompt tok · "
                f"{self.session.total_completion_tokens} completion tok · "
                f"temp={self.session.temperature:.2f} · max_new={self.session.max_new_tokens} · think={self.session.enable_thinking}"
            )
        elif cmd == "/save":
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = Path(arg) if arg else Path(f"grayskull_chat_{ts}.md")
            lines = [
                f"# Grayskull Chat Transcript ({ts})",
                f"- Board: `{self.session.board}` | Model: `{self.session.model}` (`{self.session.profile}`)",
                "",
            ]
            for t in self.session.turns:
                if t.role == "user":
                    lines += [f"## You\n{t.content}\n"]
                elif t.role == "assistant":
                    lines += [f"## Assistant\n{t.content}\n", f"*{t.meta}*\n" if t.meta else ""]
            out_path.write_text("\n".join(lines), encoding="utf-8")
            self._add_note(f"Saved transcript to {out_path.resolve()}")
        else:
            self._add_note(f"Unknown command '{cmd}'. Type /help for available commands.")

    def _submit_input(self) -> None:
        text = self.input_buf.strip()
        if not text:
            return
        self.input_history.append(text)
        self.hist_idx = -1
        self.input_buf = ""
        self.cursor_pos = 0

        if text.startswith("/"):
            self._handle_command(text)
            return

        if self.session.state != "ready":
            self._add_note(f"Engine is currently '{self.session.state}'. Wait for ready or press Esc to cancel.")
            return

        self.session.turns.append(ChatTurn(role="user", content=text))
        api_msgs = self.session.to_api_messages()
        self.session.turns.append(ChatTurn(role="assistant", content="", streaming=True))
        self.scroll_offset = 0
        self.session.live_tok_s = 0.0
        self.session.live_tokens = 0
        self.session.state = "prefill"
        try:
            self.session.active_req_id = self.worker.send_chat(
                api_msgs,
                max_new_tokens=self.session.max_new_tokens,
                temperature=self.session.temperature,
                top_k=self.session.top_k,
                top_p=self.session.top_p,
                enable_thinking=self.session.enable_thinking,
            )
        except Exception as exc:
            self.session.state = "error"
            self.session.turns[-1].streaming = False
            self.session.turns[-1].content = f"[Dispatch error: {exc}]"

    def _render_chat_lines(self, width: int) -> List[Tuple[str, int]]:
        """Format all chat turns into wrapped (text, curses_attr) display lines."""
        inner_w = max(20, width - 4)
        out: List[Tuple[str, int]] = []
        c_user = curses.color_pair(2) | curses.A_BOLD
        c_asst = curses.color_pair(3) | curses.A_BOLD
        c_think = curses.color_pair(4)
        c_meta = curses.color_pair(5)
        c_note = curses.color_pair(6)
        c_body = curses.color_pair(0)

        def add_wrapped(prefix: str, text: str, attr: int, body_attr: Optional[int] = None) -> None:
            b_attr = attr if body_attr is None else body_attr
            paragraphs = text.split("\n")
            first_para = True
            for p in paragraphs:
                if not p:
                    out.append((prefix if first_para else "  ", attr))
                    first_para = False
                    continue
                wrapped = textwrap.wrap(
                    p,
                    width=inner_w,
                    replace_whitespace=False,
                    drop_whitespace=False,
                ) or [""]
                for idx, wline in enumerate(wrapped):
                    if first_para and idx == 0 and prefix:
                        out.append((prefix + wline, attr))
                    else:
                        out.append(("  " + wline, b_attr))
                first_para = False

        for turn in self.session.turns:
            if turn.role == "system_note":
                for ln in turn.content.splitlines():
                    for wl in (textwrap.wrap(ln, width=inner_w) or [""]):
                        out.append(("  " + wl, c_note))
                out.append(("", c_body))
            elif turn.role == "user":
                out.append(("▸ You", c_user))
                add_wrapped("  ", turn.content, c_body)
                out.append(("", c_body))
            elif turn.role == "assistant":
                hdr = f"◆ {find_model_meta(self.session.model)['short']} ({self.session.board})"
                if turn.streaming:
                    hdr += f"  {self.SPINNER[self.tick % len(self.SPINNER)]}"
                out.append((hdr, c_asst))
                raw = turn.content + (" ▍" if turn.streaming else "")
                prompt_opened_think = ("deepseek" in self.session.model.lower() and self.session.enable_thinking is True)
                think_txt, ans_txt, in_think = split_thinking_and_answer(raw, prompt_opened_think=prompt_opened_think)
                if think_txt:
                    if self.session.show_thinking:
                        out.append(("  ┌─ thinking ─────────────────────────", c_think))
                        for ln in think_txt.splitlines():
                            for wl in (textwrap.wrap(ln, width=max(16, inner_w - 4)) or [""]):
                                out.append(("  │ " + wl, c_think))
                        if not in_think:
                            out.append(("  └────────────────────────────────────", c_think))
                    else:
                        out.append((f"  [thinking hidden: {len(think_txt)} chars · /think show to reveal]", c_meta))
                if ans_txt or not think_txt:
                    add_wrapped("  ", ans_txt if ans_txt else ("…" if turn.streaming else ""), c_body)
                if turn.meta:
                    out.append((f"  [{turn.meta}]", c_meta))
                out.append(("", c_body))
        return out

    def _draw_picker_modal(self, stdscr: Any, h: int, w: int) -> None:
        items = self._picker_items()
        mw = min(74, w - 4)
        mh = min(len(items) + 6, h - 4)
        y0 = max(1, (h - mh) // 2)
        x0 = max(2, (w - mw) // 2)

        win = curses.newwin(mh, mw, y0, x0)
        win.bkgd(" ", curses.color_pair(1))
        win.box()
        title = " Select Grayskull Model & Hardware Target (Enter=Load, Esc=Close) "
        self._safe_addnstr(win, 0, max(1, (mw - len(title)) // 2), title, mw - 2, curses.A_BOLD)

        for idx, item in enumerate(items):
            if 2 + idx >= mh - 2:
                break
            is_cur = item["board"] == self.session.board and item["model"] == self.session.model
            mark = "●" if is_cur else " "
            label = f" {mark} [{item['board'].upper():4s}] {item['short']:16s} — {item['desc']}"
            attr = curses.A_REVERSE | curses.A_BOLD if idx == self.picker_idx else curses.A_NORMAL
            self._safe_addnstr(win, 2 + idx, 1, label.ljust(mw - 2), mw - 2, attr)

        self._safe_addnstr(win, mh - 2, 2, "↑/↓ move · Enter switch · Esc cancel", mw - 4, curses.A_DIM)
        win.noutrefresh()

    def _picker_items(self) -> List[Dict[str, Any]]:
        items = []
        for board in ("e150", "e75"):
            for m in MODELS:
                items.append({
                    "board": board,
                    "model": m["id"],
                    "short": m["short"],
                    "desc": m["desc"],
                    "profile": m["default_profile"],
                    "thinking": m["default_thinking"],
                })
        return items

    @staticmethod
    def _safe_addnstr(win: Any, y: int, x: int, text: str, n: int, attr: int = 0) -> None:
        if n <= 0 or y < 0 or x < 0:
            return
        try:
            win.addnstr(y, x, text, n, attr)
        except curses.error:
            pass

    def _draw(self, stdscr: Any) -> None:
        h, w = stdscr.getmaxyx()
        if h < 10 or w < 40:
            stdscr.erase()
            stdscr.addnstr(0, 0, "Terminal too small (min 40x10)", w - 1)
            stdscr.refresh()
            return

        stdscr.erase()
        # 1. Header Bar (2 rows)
        tel = self.telemetry.get(self.session.board)
        tel_txt = f"{tel['power_w']:.0f}W {tel['temp_c']:.0f}°C" if tel else "smi:--"
        dram_gb = self.session.dram.get("dram_gb", 0.0)
        hkv_gb = self.session.dram.get("host_ram_kv_gb", 0.0)
        hdr1 = (
            f" ⚡ GRAYSKULL CHAT  |  {BOARDS[self.session.board]['label']}  |  "
            f"{self.session.model} [{self.session.profile}]"
        )
        hdr2 = (
            f" ctx={self.session.max_seq_len} · DRAM {dram_gb:.2f}/8.0GB · HostKV {hkv_gb:.2f}GB · "
            f"{tel_txt} · temp={self.session.temperature:.1f} · think={self.session.enable_thinking}  "
            f"[F2:Model /help]"
        )
        self._safe_addnstr(stdscr, 0, 0, hdr1.ljust(w), w, curses.color_pair(1) | curses.A_BOLD)
        self._safe_addnstr(stdscr, 1, 0, hdr2.ljust(w), w, curses.color_pair(1))

        # 2. Middle Viewport (Chat or Logs)
        body_top = 2
        body_bottom = h - 4
        body_h = max(1, body_bottom - body_top)

        if self.show_logs:
            log_lines = self.worker.get_logs()
            title = f"─── tt-metal / ttnn Worker Logs ({len(log_lines)} lines · Esc or /logs to close) "
            self._safe_addnstr(stdscr, body_top, 0, title.ljust(w, "─"), w, curses.color_pair(6) | curses.A_BOLD)
            vis_h = body_h - 1
            max_scroll = max(0, len(log_lines) - vis_h)
            self.scroll_offset = max(0, min(self.scroll_offset, max_scroll))
            start = max(0, len(log_lines) - vis_h - self.scroll_offset)
            for row, ln in enumerate(log_lines[start : start + vis_h]):
                self._safe_addnstr(stdscr, body_top + 1 + row, 0, ln, w - 1, curses.color_pair(5))
        else:
            lines = self._render_chat_lines(w)
            max_scroll = max(0, len(lines) - body_h)
            self.scroll_offset = max(0, min(self.scroll_offset, max_scroll))
            start = max(0, len(lines) - body_h - self.scroll_offset)
            visible = lines[start : start + body_h]
            for row, (txt, attr) in enumerate(visible):
                self._safe_addnstr(stdscr, body_top + row, 0, txt, w - 1, attr)
            if self.scroll_offset > 0:
                badge = f" ↑ scrolled {self.scroll_offset}L (PgDn to bottom) "
                self._safe_addnstr(stdscr, body_top, max(0, w - len(badge) - 1), badge, len(badge), curses.color_pair(6) | curses.A_REVERSE)

        # 3. Status Separator Bar
        spin = self.SPINNER[self.tick % len(self.SPINNER)] + " " if self.session.state in ("loading", "prefill", "generating") else "● "
        st_bar = f" {spin}{self.session.status_text}"
        st_color = curses.color_pair(6) if self.session.state in ("loading", "prefill", "generating") else (
            curses.color_pair(7) if self.session.state == "error" else curses.color_pair(3)
        )
        self._safe_addnstr(stdscr, h - 4, 0, "─" * w, w, curses.color_pair(5))
        self._safe_addnstr(stdscr, h - 3, 0, st_bar.ljust(w), w, st_color | curses.A_BOLD)

        # 4. Input Prompt Area (bottom 2 rows)
        prompt_prefix = "You > " if self.session.state == "ready" else "Cmd > "
        avail = max(10, w - len(prompt_prefix) - 2)
        view_start = max(0, self.cursor_pos - avail + 1)
        shown = self.input_buf[view_start : view_start + avail]
        self._safe_addnstr(stdscr, h - 2, 0, prompt_prefix, len(prompt_prefix), curses.color_pair(2) | curses.A_BOLD)
        self._safe_addnstr(stdscr, h - 2, len(prompt_prefix), shown, avail)
        hint = " Enter:Send  Esc:Cancel  F2:Model/Board  PgUp/PgDn:Scroll  /logs  /clear  /quit"
        self._safe_addnstr(stdscr, h - 1, 0, hint.ljust(max(1, w - 1)), max(1, w - 1), curses.color_pair(5))

        curses.curs_set(0 if self.picker_open else 1)
        if not self.picker_open:
            cx = min(w - 1, len(prompt_prefix) + (self.cursor_pos - view_start))
            stdscr.move(h - 2, cx)

        stdscr.noutrefresh()
        if self.picker_open:
            self._draw_picker_modal(stdscr, h, w)
        curses.doupdate()

    def _handle_key(self, ch: int) -> None:
        if self.picker_open:
            items = self._picker_items()
            if ch in (27, curses.KEY_F2):  # Esc or F2
                self.picker_open = False
            elif ch == curses.KEY_UP:
                self.picker_idx = (self.picker_idx - 1) % len(items)
            elif ch == curses.KEY_DOWN:
                self.picker_idx = (self.picker_idx + 1) % len(items)
            elif ch in (10, 13, curses.KEY_ENTER):
                sel = items[self.picker_idx]
                self.picker_open = False
                self.session.board = sel["board"]
                self.session.model = sel["model"]
                self.session.profile = sel["profile"]
                self.session.enable_thinking = sel["thinking"]
                self._start_worker()
            return

        if ch == curses.KEY_F2:
            self.picker_open = True
            items = self._picker_items()
            for i, it in enumerate(items):
                if it["board"] == self.session.board and it["model"] == self.session.model:
                    self.picker_idx = i
                    break
        elif ch == 27:  # Esc
            if self.show_logs:
                self.show_logs = False
            elif self.session.state in ("prefill", "generating"):
                self.worker.cancel()
                self.session.status_text = "Cancelling generation..."
        elif ch in (10, 13, curses.KEY_ENTER):
            self._submit_input()
        elif ch in (curses.KEY_BACKSPACE, 127, 8):
            if self.cursor_pos > 0:
                self.input_buf = self.input_buf[: self.cursor_pos - 1] + self.input_buf[self.cursor_pos :]
                self.cursor_pos -= 1
        elif ch == curses.KEY_DC:
            if self.cursor_pos < len(self.input_buf):
                self.input_buf = self.input_buf[: self.cursor_pos] + self.input_buf[self.cursor_pos + 1 :]
        elif ch == curses.KEY_LEFT:
            self.cursor_pos = max(0, self.cursor_pos - 1)
        elif ch == curses.KEY_RIGHT:
            self.cursor_pos = min(len(self.input_buf), self.cursor_pos + 1)
        elif ch in (curses.KEY_HOME, 1):  # Home / Ctrl+A
            self.cursor_pos = 0
        elif ch in (curses.KEY_END, 5):  # End / Ctrl+E
            self.cursor_pos = len(self.input_buf)
        elif ch == 21:  # Ctrl+U (scroll up if empty else clear line)
            if not self.input_buf:
                self.scroll_offset += 10
            else:
                self.input_buf = ""
                self.cursor_pos = 0
        elif ch == 4:  # Ctrl+D
            if not self.input_buf:
                self.scroll_offset = max(0, self.scroll_offset - 10)
        elif ch == 11:  # Ctrl+K
            self.input_buf = self.input_buf[: self.cursor_pos]
        elif ch == curses.KEY_PPAGE:
            self.scroll_offset += 12
        elif ch == curses.KEY_NPAGE:
            self.scroll_offset = max(0, self.scroll_offset - 12)
        elif ch == curses.KEY_UP:
            if not self.input_buf and self.hist_idx == -1 and self.session.turns:
                self.scroll_offset += 3
            elif self.input_history:
                if self.hist_idx == -1:
                    self.hist_idx = len(self.input_history) - 1
                else:
                    self.hist_idx = max(0, self.hist_idx - 1)
                self.input_buf = self.input_history[self.hist_idx]
                self.cursor_pos = len(self.input_buf)
        elif ch == curses.KEY_DOWN:
            if self.hist_idx != -1:
                if self.hist_idx < len(self.input_history) - 1:
                    self.hist_idx += 1
                    self.input_buf = self.input_history[self.hist_idx]
                else:
                    self.hist_idx = -1
                    self.input_buf = ""
                self.cursor_pos = len(self.input_buf)
            else:
                self.scroll_offset = max(0, self.scroll_offset - 3)
        elif 32 <= ch <= 126:
            self.input_buf = self.input_buf[: self.cursor_pos] + chr(ch) + self.input_buf[self.cursor_pos :]
            self.cursor_pos += 1

    def run(self, stdscr: Any) -> None:
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_WHITE, curses.COLOR_BLUE)   # header & modal
        curses.init_pair(2, curses.COLOR_CYAN, -1)                   # user label
        curses.init_pair(3, curses.COLOR_GREEN, -1)                  # assistant label / ready
        curses.init_pair(4, curses.COLOR_CYAN, -1)                   # thinking block
        curses.init_pair(5, curses.COLOR_WHITE, -1)                  # meta / logs (dim)
        curses.init_pair(6, curses.COLOR_YELLOW, -1)                 # system notes / busy
        curses.init_pair(7, curses.COLOR_RED, -1)                    # errors

        stdscr.nodelay(True)
        stdscr.keypad(True)
        curses.set_escdelay(25)

        self.telemetry.start()
        self._start_worker()
        try:
            while not self.quit_flag:
                self.tick += 1
                self._poll_worker_events()
                self._draw(stdscr)
                try:
                    ch = stdscr.getch()
                except KeyboardInterrupt:
                    if self.session.state in ("prefill", "generating"):
                        self.worker.cancel()
                        self.session.status_text = "Cancelling generation..."
                    else:
                        self.quit_flag = True
                    continue
                if ch != -1:
                    self._handle_key(ch)
                else:
                    time.sleep(0.03)
        finally:
            self.telemetry.stop()
            self.worker.stop()


# ---------------------------------------------------------------------------
# Plain ANSI Streaming Mode & Non-Interactive Smoke Test
# ---------------------------------------------------------------------------

def run_plain_or_smoke(session: ChatSession, smoke_prompt: Optional[str] = None) -> int:
    worker = GrayskullWorkerClient()
    print(f"[grayskull-chat] Loading {session.model} [{session.profile}] on Grayskull {session.board} (ctx={session.max_seq_len})...")
    worker.start(
        board=session.board,
        model=session.model,
        profile=session.profile,
        max_seq_len=session.max_seq_len,
        kv_offload=session.kv_offload,
    )
    try:
        while True:
            ev = worker.events.get()
            if ev["type"] == "ready":
                d = ev["dram"]
                print(
                    f"[grayskull-chat] Ready in {ev['load_time_s']:.1f}s | "
                    f"{d['board']} ({d['worker_grid']}) | DRAM {d['dram_gb']:.2f}/8.0GB | "
                    f"HostKV {d['host_ram_kv_gb']:.2f}GB | KV={d['kv_mode']}"
                )
                break
            elif ev["type"] in ("fatal", "worker_exit"):
                print(f"[grayskull-chat] FAILED to load: {ev}")
                for ln in worker.get_logs()[-25:]:
                    print("  ", ln)
                return 1

        def ask_once(prompt: str) -> bool:
            session.turns.append(ChatTurn(role="user", content=prompt))
            req_id = worker.send_chat(
                session.to_api_messages(),
                max_new_tokens=session.max_new_tokens,
                temperature=session.temperature,
                top_k=session.top_k,
                top_p=session.top_p,
                enable_thinking=session.enable_thinking,
            )
            print(f"\n\033[1;32m{session.model}@{session.board}>\033[0m ", end="", flush=True)
            full_text = ""
            while True:
                ev = worker.events.get()
                t = ev.get("type")
                if t == "token" and ev.get("req_id") == req_id:
                    print(ev["delta"], end="", flush=True)
                    full_text += ev["delta"]
                elif t == "done" and ev.get("req_id") == req_id:
                    print(
                        f"\n\033[90m[prefill {ev['prompt_tokens']}t in {ev['prefill_ms']:.0f}ms "
                        f"({ev['prefill_tok_s']:.0f} t/s) · decode {ev['completion_tokens']}t @ "
                        f"{ev['decode_tok_s']:.2f} t/s · total {ev['total_ms']/1000:.2f}s]\033[0m"
                    )
                    session.turns.append(ChatTurn(role="assistant", content=ev["text"]))
                    return True
                elif t in ("error", "fatal", "worker_exit"):
                    print(f"\n[Error: {ev}]")
                    return False

        if smoke_prompt is not None:
            ok = ask_once(smoke_prompt)
            return 0 if ok else 1

        print("Type your prompt (or /clear, /quit).")
        while True:
            try:
                user_in = input("\n\033[1;36mYou>\033[0m ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_in:
                continue
            if user_in in ("/quit", "/exit", "/q"):
                break
            if user_in == "/clear":
                session.turns.clear()
                print("[History cleared]")
                continue
            ask_once(user_in)
        return 0
    finally:
        worker.stop()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Interactive Grayskull e150/e75 TUI for Qwen3 & DeepSeek-R1 7B (native ttnn, zero Ollama)."
    )
    p.add_argument("--board", choices=["e150", "e75"], default="e150", help="Physical Grayskull card (default: e150)")
    p.add_argument(
        "--model",
        default="qwen3:4b-q4_K_M",
        help="Model tag: qwen3:0.6b | qwen3:4b-q4_K_M | deepseek-r1:7b-qwen-distill-q8_0",
    )
    p.add_argument("--profile", default=None, choices=["bfp8", "bfp4_mlp", "bfp8_hifi4"], help="Weight quantization profile")
    p.add_argument("--ctx", type=int, default=8192, help="Max context length (default: 8192, up to 40960)")
    p.add_argument("--kv-offload", default="auto", choices=["auto", "on_device", "host_ram"])
    p.add_argument("--temp", type=float, default=0.6, help="Sampling temperature (0.0 = greedy)")
    p.add_argument("--max-tokens", type=int, default=512, help="Max new tokens per reply")
    p.add_argument("--think", choices=["on", "off", "auto"], default=None, help="Chain-of-thought mode")
    p.add_argument("--plain", action="store_true", help="Plain ANSI streaming REPL instead of full-screen curses TUI")
    p.add_argument("--smoke-test", default=None, help="Non-interactive single-prompt verification test")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    meta = find_model_meta(args.model)
    think_map = {"on": True, "off": False, "auto": None}
    enable_thinking = think_map[args.think] if args.think is not None else meta["default_thinking"]

    session = ChatSession(
        board=args.board,
        model=meta["id"],
        profile=args.profile or meta["default_profile"],
        max_seq_len=args.ctx,
        kv_offload=args.kv_offload,
        temperature=args.temp,
        max_new_tokens=args.max_tokens,
        enable_thinking=enable_thinking,
    )

    if args.smoke_test is not None or args.plain or not sys.stdin.isatty() or not sys.stdout.isatty():
        return run_plain_or_smoke(session, smoke_prompt=args.smoke_test)

    tui = GrayskullCursesTUI(session)
    curses.wrapper(tui.run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
