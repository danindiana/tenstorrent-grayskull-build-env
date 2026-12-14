# Grayskull Metal Chat — Native C++20 `tt-metal` LLM Engine

Standalone native C++20 inference engine and streaming chat CLI (`./grayskull-metal-chat`) driving physical Tenstorrent Grayskull **`e150`** (`12×9 = 108` Tensix cores, 8 LPDDR4 banks, 102 GB/s) and **`e75`** (`88` Tensix cores, 8 LPDDR4 banks) directly through the `tt-metal` / `ttnn` C++ API — **zero Python runtime execution** (`Py_Initialize` is never invoked; `_ttnn.so` carries a transitive `libpython` SONAME from the `tt-metal` build, while 100% of tokenization, GGUF dequantization, KV management, decode, and streaming run in native C++20).

## Verified Live Silicon Benchmarks (`ctx=4096`, greedy, warm program cache)

| Model | Board | Weight Profile | Old Python (Interleaved) | Python (DRAM-Sharded) | **Native C++20 `tt-metal`** | Prefill Speed | Total Speedup vs Old Python |
|---|---|---|---:|---:|---:|---:|---:|
| **`qwen3:0.6b`** | `e150` | `bfp8` | `20.75 tok/s` (`48.2 ms/t`) | `~21.0 tok/s` | **`42.40 tok/s` (`23.6 ms/t`)** | `1,314 tok/s` | **`2.04×`** |
| **`qwen3:4b-q4_K_M`** | `e150` | `bfp4_mlp` | `6.66 tok/s` (`150.2 ms/t`) | `12.41 tok/s` (`80.6 ms/t`) | **`15.63 tok/s` (`64.0 ms/t`)** | `440 tok/s` | **`2.35×`** |
| **`deepseek-r1:7b-qwen-distill-q8_0`** | `e150` | `bfp4_mlp` | `4.66 tok/s` (`214.6 ms/t`) | `7.39 tok/s` (`135.4 ms/t`) | **`8.53 tok/s` (`117.3 ms/t`)** | `195 tok/s` | **`1.83×`** |
| **`qwen3:4b-q4_K_M`** | `e75` | `bfp4_mlp` | `~5.2 tok/s` | — | **`11.51 tok/s` (`86.9 ms/t`)** | `373 tok/s` | **`~2.2×`** |

### Why It Is Fast
1. **8-Bank DRAM `WIDTH_SHARDED` Matmuls** (`MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig` on an `8×2 = 16`-core L1 multicast grid): reaches **`88.8–96.1 GB/s`** (~94% of `e150`'s 102 GB/s LPDDR4 ceiling) vs ~30–40 GB/s for interleaved matmuls.
2. **L1-Resident Decode Activations & SwiGLU MLP:** Keeps the `[1, 1, 32, D]` decode state, `Q/K/V`, QK-Norm, RoPE, attention scores/probs (`kv_pad ≤ 512`), and the entire `SiLU(gate) * up -> down` SwiGLU MLP in Tensix L1 SRAM — eliminating hundreds of DRAM round-trips per token.
3. **On-Device Pipelined `untilize` + Single-Row `slice` LM Head:** Instead of transferring and CPU-untiling `8 × 32 × 19,456` (`10 MB`) per token, all 8 DRAM-sharded LM-head chunks are pipelined asynchronously on Grayskull, untilized on-device, and sliced to row `0` (`304 KB` total PCIe readback, **32× smaller**; dropped LM head from `72.3 ms` → `~6–8 ms`).
4. **Qwen2 / DeepSeek-R1 Numerical Stability:** Automatically switches `qwen2` architecture to `HiFi4` (`math_approx_mode=false`) attention matmuls and numerically stable `mul -> add -> softmax(numeric_stable=true)` to avoid Grayskull's `scale_mask_softmax_in_place` overflow on Qwen2's large QKV bias outliers (`±50–100`, unnormalized QK scores `>+3,000`).
5. **Pure C++20 GGUF v3 + Byte-Level BPE (`gguf_bpe.hpp`):** Zero-copy `mmap` GGUF reader with on-demand single-row dequantization (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q6_K`) and native Qwen3/DeepSeek chat templates.

## Quick Start

Run from the repository root (`/home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10`):

```bash
# Interactive chat — Qwen3 4B on Grayskull e150 (~15.6 tok/s)
./grayskull-metal-chat --board e150 --model qwen3:4b-q4_K_M

# Interactive chat — DeepSeek-R1 7B on Grayskull e150 (~8.5 tok/s, <think> reasoning)
./grayskull-metal-chat --board e150 --model deepseek-r1:7b-qwen-distill-q8_0

# Interactive chat — Qwen3 0.6B on Grayskull e150 (~42.4 tok/s)
./grayskull-metal-chat --board e150 --model qwen3:0.6b

# Interactive chat — Qwen3 4B on Grayskull e75 (~11.5 tok/s, 32W card)
./grayskull-metal-chat --board e75 --model qwen3:4b-q4_K_M

# One-shot benchmark / query
./grayskull-metal-chat --board e150 --model qwen3:4b-q4_K_M --temp 0 --once "What is 17 * 23?"
```

### Interactive Commands
- `/model <tag>` — Hot-swap between `qwen3:0.6b`, `qwen3:4b-q4_K_M`, `deepseek-r1:7b-qwen-distill-q8_0`
- `/board <e150|e75>` — Hot-swap physical Grayskull card
- `/think <on|off|auto>` — Toggle chain-of-thought reasoning
- `/temp <0..2>` / `/max <n>` / `/system <prompt>` — Adjust sampling, max tokens, or system prompt
- `/clear` — Clear conversation history (weights stay hot in Grayskull DRAM)
- `/logs` — Tail `/tmp/grayskull_metal_chat.log` (`tt-metal` C++ runtime log)
- `Ctrl+C` — Instantly cancel streaming generation; `/quit` or `Ctrl+D` exits cleanly and releases `/dev/tenstorrent/{0,1}`

## Building from Source

```bash
make -C tools/grayskull-cpp clean && make -C tools/grayskull-cpp
```

Requires the workspace's `repos/tt-metal/build_Release` libraries and `/usr/bin/clang++-17` with `libc++`. Set `GS_PROFILE=1` in the environment to log per-stage millisecond breakdowns (`emb`, `qkv`, `kvupd`, `attn`, `o`, `mlp`, `lm`) to `/tmp/grayskull_metal_chat.log`.

## Files
- [`Makefile`](Makefile) — Native C++20 `clang++-17` build linked against `_ttnn.so`, `libtt_metal.so`, `libdevice.so`
- [`gguf_bpe.hpp`](gguf_bpe.hpp) — Zero-copy `mmap` GGUF v3 parser, dequantizers, Byte-Level BPE tokenizer, chat templates
- [`grayskull_engine.hpp`](grayskull_engine.hpp) — Standalone DRAM-sharded Grayskull Qwen3 & DeepSeek-R1 7B inference engine
- [`grayskull_metal_chat.cpp`](grayskull_metal_chat.cpp) — Streaming interactive CLI with `/model` & `/board` hot-swap and clean `tt-metal` log isolation
- [`probe_device.cpp`](probe_device.cpp) — Minimal single-matmul DRAM-sharded silicon bandwidth probe (`0.158 ms`, `88.8 GB/s`)
