# Grayskull Chat TUI (`./grayskull-chat`)

An interactive, zero-dependency terminal UI (Python `curses` + `--plain` ANSI fallback) for test-driving **Qwen3** (`0.6B`, `4B`) and **DeepSeek-R1 7B** natively on physical Tenstorrent **Grayskull e150** and **Grayskull e75** silicon — **no Ollama runtime required**.

---

## Quick Start

```bash
# Launch interactive full-screen TUI (defaults to Qwen3 4B on Grayskull e150, 8K ctx)
./grayskull-chat

# Launch DeepSeek-R1 7B on Grayskull e150 with chain-of-thought streaming
./grayskull-chat --board e150 --model deepseek-r1:7b-qwen-distill-q8_0 --ctx 8192

# Launch Qwen3 0.6B (snappy ~22 tok/s) on Grayskull e75
./grayskull-chat --board e75 --model qwen3:0.6b --ctx 8192

# Launch with extended 32K/40K Host-RAM KV offload
./grayskull-chat --board e150 --model qwen3:4b-q4_K_M --ctx 32768

# Plain ANSI streaming CLI (no curses)
./grayskull-chat --plain --board e150 --model qwen3:4b-q4_K_M
```

---

## Key Features

- **Process-Isolated Grayskull Worker (`grayskull_chat_worker.py`):** Isolates `tt-metal` C++ logs onto a toggleable `/logs` pane so the `curses` chat UI stays pristine, and guarantees clean `/dev/tenstorrent/{0,1}` UMD release whenever you hot-swap models or boards.
- **Live Token-by-Token Streaming:** Streams tokens in real time with live `prefill tok/s`, `decode tok/s`, and styled `<think>...</think>` reasoning boxes (collapsible with `/think hide`).
- **Live Hardware Telemetry Header:** Displays active board (`e150` / `e75`), model, weight profile (`bfp8` / `bfp4_mlp`), context budget, on-device DRAM GB, Host-RAM KV GB, plus live `tt-smi` power (`W`) and ASIC temperature (`°C`).
- **Instant Hot-Swap (`F2`):** Press `F2` anytime to switch between any `(e150 | e75) × (Qwen3 0.6B | Qwen3 4B | DeepSeek-R1 7B)` combination without leaving the TUI.

---

## Slash Commands & Controls

| Command / Key | Action |
|---|---|
| `F2` or `/model` | Open interactive **Model & Board Picker** (or `/model 1|2|3`) |
| `/board e150\|e75` | Switch physical Grayskull card (`e150` = dev 0, `e75` = dev 1) |
| `/ctx 2048..40960` | Resize context window (Host-RAM KV auto-offloads cleanly) |
| `/profile bfp8\|bfp4_mlp` | Change weight quantization profile |
| `/think on\|off\|auto\|show\|hide` | Control chain-of-thought prompting and `<think>` block visibility |
| `/temp <0.0..2.0>` | Adjust sampling temperature (`0.0` = greedy) |
| `/max <tokens>` | Set max new tokens per reply |
| `/system <prompt>` | View or update the system prompt |
| `/clear` | Clear chat history (keeps weights hot in Grayskull DRAM) |
| `/stats` | Inspect detailed DRAM, Host-RAM KV, and token totals |
| `/logs` | Toggle live `tt-metal` / `ttnn` stderr log viewer |
| `/save [path.md]` | Export chat transcript to Markdown |
| `Esc` / `Ctrl+C` | Cancel generation mid-stream (or close modal/logs) |
| `PgUp` / `PgDn` | Scroll chat viewport |
| `/quit` | Close Grayskull device cleanly and exit |
