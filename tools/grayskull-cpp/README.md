# Grayskull Metal Chat — Native C++20 `tt-metal` Multi-Turn LLM Engine

Standalone native C++20 inference engine and multi-turn streaming chat CLI (`./grayskull-metal-chat`) driving physical Tenstorrent Grayskull **`e150`** (`12×9 = 108` Tensix cores, `108 MiB` L1 SRAM, 8 LPDDR4 banks, `102.4 GB/s`) and **`e75`** (`88` Tensix cores, `88 MiB` L1 SRAM, 8 LPDDR4 banks, `32W`) directly through the `tt-metal` / `ttnn` C++ API — **zero Python runtime execution** (`Py_Initialize` is never invoked; `_ttnn.so` carries a transitive `libpython` SONAME from the `tt-metal` build, while 100% of GGUF loading, BPE tokenization, KV cache management, decode, and streaming execute natively in C++20).

![Architecture Pipeline](diagrams/architecture_pipeline.svg)

## Verified Live Silicon Benchmarks (`ctx=4096`, greedy, warm program cache)

![Live Throughput Benchmarks](diagrams/throughput_benchmarks.svg)

| Model | Board | Weight Profile | Old Python (Interleaved) | Python (DRAM-Sharded) | **Native C++20 `tt-metal`** | Prefill Speed | Speedup vs Old Python |
|---|---|---|---:|---:|---:|---:|---:|
| **`qwen3:0.6b`** | `e150` | `bfp8` | `20.75 tok/s` (`48.2 ms/t`) | `~21.0 tok/s` | **`42.48 tok/s` (`23.5 ms/t`)** | `1,307 tok/s` | **`2.05×`** |
| **`qwen3:4b-q4_K_M`** | `e150` | `bfp4_mlp` | `6.66 tok/s` (`150.2 ms/t`) | `12.41 tok/s` (`80.6 ms/t`) | **`16.16 tok/s` (`61.9 ms/t`)** | `447 tok/s` | **`2.43×`** |
| **`deepseek-r1:7b-qwen-distill-q8_0`** | `e150` | `bfp4_mlp` | `4.66 tok/s` (`214.6 ms/t`) | `7.39 tok/s` (`135.4 ms/t`) | **`8.52 tok/s` (`117.4 ms/t`)** | `195 tok/s` | **`1.83×`** |
| **`qwen3:4b-q4_K_M`** | `e75` | `bfp4_mlp` | `~5.2 tok/s` | — | **`11.42 tok/s` (`87.6 ms/t`)** | `373 tok/s` | **`~2.2×`** |

### Per-Token Latency & Tensix L1 SRAM Architecture

![Decode Latency Waterfall](diagrams/decode_latency_breakdown.svg)

![Tensix L1 SRAM Memory Map](diagrams/tensix_sram_memory_map.svg)

See **[`AUDIT-AND-SRAM.md`](AUDIT-AND-SRAM.md)** for the full adversarial `tt-metal` kernel audit, exact per-core Tensix L1 SRAM budget math, documented Grayskull `v0.55.0` hardware quirks, and 3-turn live verification transcripts across `e150` and `e75`, and **[`GRAYSKULL_PROGRAMMING_HOWTO_AND_LESSONS_LEARNED.md`](../../GRAYSKULL_PROGRAMMING_HOWTO_AND_LESSONS_LEARNED.md)** for the complete Grayskull programming handbook and lessons learned.

### Key Engineering Highlights
1. **8-Bank DRAM `WIDTH_SHARDED` Matmuls (`88.8–96.1 GB/s`, ~94% of LPDDR4 peak):** Uses `MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig` with triple-buffered Tensix L1 SRAM circular buffers (`~350–580 KiB/core` on the 8 DRAM-adjacent worker cores).
2. **Tensix L1 SRAM Utilization:** Pins compact `ROW_MAJOR` (`[1, 1, D/32, 32]`) norm weights directly in L1 SRAM (`3.38 KiB/core` on 4B — `32×` smaller than tile-padded), keeps the entire `8×2 = 16`-core SwiGLU MLP `L1 WIDTH_SHARDED`, runs decode activations & attention in L1 for `kv_pad <= 256` with automatic DRAM handoff at `kv_pad >= 512`.
3. **On-Device Pipelined `untilize` + Single-Row `slice` LM Head:** Async-pipelines all 8 LM-head chunks on Grayskull, cutting PCIe readback **`32×`** (`10 MB → 304 KB`/token) and dropping LM-head latency from `72.3 ms` → `~7.9 ms`.
4. **Qwen2 / DeepSeek-R1 Numerical Stability:** Automatically routes `qwen2` decode attention to `HiFi4` (`math_approx_mode=false`) + numerically stable `mul → add → softmax(numeric_stable=true)` and `32×32` `HiFi4` SDPA prefill to avoid Grayskull overflow on Qwen2's large QKV bias outliers (`±50–100`).
5. **Hardened Multi-Turn REPL:** `flock()` UMD deadlock guard (`/tmp/grayskull_tt_metal_umd.lock`), `sigaction(SA_RESTART)` `Ctrl+C` handling, full `try/catch` turn recovery, automatic oldest-turn context pruning, prior `<think>` stripping, and cross-token `<think>` / `</think>` ANSI rendering.

## Quick Start

Run from the repository root (`/home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10`):

```bash
# Interactive multi-turn chat — Qwen3 4B on Grayskull e150 (~16.2 tok/s)
./grayskull-metal-chat --board e150 --model qwen3:4b-q4_K_M

# Interactive multi-turn chat — DeepSeek-R1 7B on Grayskull e150 (~8.5 tok/s, <think> reasoning)
./grayskull-metal-chat --board e150 --model deepseek-r1:7b-qwen-distill-q8_0

# Interactive multi-turn chat — Qwen3 0.6B on Grayskull e150 (~42.5 tok/s)
./grayskull-metal-chat --board e150 --model qwen3:0.6b

# Interactive multi-turn chat — Qwen3 4B on Grayskull e75 (~11.4 tok/s, 32W card)
./grayskull-metal-chat --board e75 --model qwen3:4b-q4_K_M

# One-shot benchmark / query
./grayskull-metal-chat --board e150 --model qwen3:4b-q4_K_M --temp 0 --once "What is 17 * 23?"
```

### Interactive Multi-Turn Commands
- `/model <tag>` — Hot-swap between `qwen3:0.6b`, `qwen3:4b-q4_K_M`, `deepseek-r1:7b-qwen-distill-q8_0`
- `/board <e150|e75>` — Hot-swap physical Grayskull card
- `/history` — Show current turn count, messages, and context token usage vs `max_seq_len`
- `/sram` — Print live per-core Tensix L1 SRAM budget breakdown for the loaded model & card
- `/think <on|off|auto>` — Toggle chain-of-thought reasoning
- `/temp <0..2>` / `/max <n>` / `/system <prompt>` — Adjust sampling, max tokens, or system prompt
- `/clear` (or `/reset`) — Clear conversation history (weights stay hot in Grayskull DRAM)
- `/logs` — Tail `/tmp/grayskull_metal_chat.log` (`tt-metal` C++ runtime log)
- `Ctrl+C` — Instantly cancel streaming generation without exiting the chat; `/quit` or `Ctrl+D` exits cleanly and releases `/dev/tenstorrent/{0,1}`

## Building from Source

```bash
make -C tools/grayskull-cpp clean && make -C tools/grayskull-cpp
```

Requires `repos/tt-metal/build_Release` libraries and `/usr/bin/clang++-17` with `libc++`. Set `GS_PROFILE=1` to log per-stage millisecond breakdowns (`emb`, `qkv`, `kvupd`, `attn`, `o`, `mlp`, `lm`) to `/tmp/grayskull_metal_chat.log`.

## Files
- [`Makefile`](Makefile) — Native C++20 `clang++-17` build linked against `_ttnn.so`, `libtt_metal.so`, `libdevice.so`
- [`gguf_bpe.hpp`](gguf_bpe.hpp) — Zero-copy `mmap` GGUF v3 parser, dequantizers, Byte-Level BPE tokenizer, multi-turn chat templates
- [`grayskull_engine.hpp`](grayskull_engine.hpp) — Standalone DRAM-sharded + Tensix L1 SRAM Qwen3 & DeepSeek-R1 7B engine
- [`grayskull_metal_chat.cpp`](grayskull_metal_chat.cpp) — Hardened multi-turn streaming CLI with `flock` UMD guard, `/model`, `/board`, `/history`, `/sram`
- [`probe_device.cpp`](probe_device.cpp) — Minimal single-matmul DRAM-sharded silicon bandwidth probe (`0.158 ms`, `88.8 GB/s`)
- [`AUDIT-AND-SRAM.md`](AUDIT-AND-SRAM.md) — Full adversarial `tt-metal` kernel audit, SRAM breakdown, and live multi-turn test report
- [`diagrams/`](diagrams/) — Vector SVG architecture, SRAM memory map, throughput, and latency waterfall diagrams
