# Adversarial Kernel Audit, Tensix L1 SRAM Analysis, and Multi-Turn Verification

This report documents the full adversarial code-and-kernel audit performed on [`tools/grayskull-cpp/`](README.md) directly against `repos/tt-metal` (`v0.55.0` Grayskull kernels) and verified on physical Tenstorrent Grayskull **`e150`** (`12×9 = 108` Tensix cores, `108 MiB` L1 SRAM, `8 GiB` LPDDR4) and **`e75`** (`88` Tensix cores, `88 MiB` L1 SRAM, `8 GiB` LPDDR4).

![Tensix L1 SRAM Memory Map & Kernel Audit](diagrams/tensix_sram_memory_map.svg)

---

## 1. Are We Using Grayskull's On-Chip Tensix L1 SRAM Effectively?

### Hardware Reality Check
| Card | Active Tensix Cores | L1 SRAM / Core | Total On-Chip SRAM | Usable L1 / Core (after FW/stack) | Off-Chip LPDDR4 |
|---|---:|---:|---:|---:|---:|
| **Grayskull `e150`** | `108` (`12×9`) | `1,024 KiB` | **`108 MiB`** | `~850 KiB` | `8 GiB` @ `102.4 GB/s` (8 banks) |
| **Grayskull `e75`** | `88` (`11×8`) | `1,024 KiB` | **`88 MiB`** | `~850 KiB` | `8 GiB` (8 banks) |

- **Why weights must stream from DRAM:** Even `qwen3:0.6b` (`~600 MiB`) is `5.5×` larger than `e150`'s entire `108 MiB` SRAM; `qwen3:4b-q4_K_M [bfp4_mlp]` (`2,820 MiB`) is **`26×` larger**, and `deepseek-r1:7b [bfp4_mlp]` (`4,450 MiB`) is **`41×` larger**. No 0.6B–7B LLM can keep weight matrices resident in Grayskull L1 SRAM.
- **How we use Tensix L1 SRAM actively on every decoded token:**
  1. **Triple-buffered DRAM-sharded matmul Circular Buffers (`~350–580 KiB/core` on the 8 DRAM-adjacent worker cores):** `MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig` streams 8-bank `WIDTH_SHARDED` weight tiles directly into triple-buffered L1 SRAM CBs (`in1_CB_tiles = per_core_N_in1_sender * in0_block_w * 3`), achieving **`88.8–96.1 GB/s`** (~94% of `e150`'s physical LPDDR4 wire ceiling).
  2. **16-Core `L1 WIDTH_SHARDED` SwiGLU MLP (`124 KiB/core` on 4B, `236 KiB/core` on 7B, `40 KiB/core` on 0.6B):** `x_sh`, `gate_sh = SiLU(W_gate · x_sh)`, `up_sh = W_up · x_sh`, and `mid_sh = gate_sh * up_sh` stay 100% inside the `8×2 = 16` worker cores' L1 SRAM with zero off-chip DRAM spills.
  3. **Compact `ROW_MAJOR` (`[1, 1, D/32, 32]`) Norm Weights Pinned in L1 SRAM (`3.38 KiB/core` on 4B, `3.69 KiB/core` on 7B, `1.06 KiB/core` on 0.6B):**
     - *Audit catch:* The pre-tiled `.bin` norm weights (`TILE` `[1, 1, 32, D]`) are `32×` bloated by tile height padding (`160–224 KiB` each; pinning all 73 norms in `TILE` layout would consume `11.5–20.6 MiB`, risking L1 fragmentation and OOM on `e75`).
     - *Implemented fix:* [`load_norm_l1_rm()`](grayskull_engine.hpp) loads `ROW_MAJOR` `[1, 1, D/32, 32]` (`5–7 KiB` each, `64 B` power-of-2 sticks for shift-based RISC-V addressing) directly from the `mmap`'d GGUF into `L1_MEMORY_CONFIG`. That eliminated **73 DRAM norm reads/token** for only **`0.3%` of chip SRAM**, trimming `qwen3:4b` decode latency from **`64.0 ms → 61.9 ms/token`** (**`15.63 → 16.16 tok/s`**).
  4. **L1-Resident Decode Activations & Adaptive L1→DRAM Attention:** `x`, `x_norm`, `qkv`, `q/k/v`, `q_r/k_r`, `attn_cat`, `attn_proj`, `x_res`, `x_final`, LM-head `c_tt`/`c_rm`, and decode attention (`k_sl`, `k_rep`, `scores`, `probs`, `v_sl`, `v_rep`) run in `L1_MEMORY_CONFIG` up to `kv_pad <= 256`, then switch automatically to `DRAM_MEMORY_CONFIG` for `kv_pad >= 512` to guarantee zero L1 OOM on 88-core `e75` and 28-head DeepSeek-R1 7B.
  5. **On-Device L1 `untilize` + Single-Row `slice` LM Head:** Cut PCIe readback **`32×`** (`10 MB → 304 KB`/token) and dropped LM-head latency from **`72.3 ms → ~7.9 ms` (`9.1×`)**.

![Decode Latency Optimization Waterfall](diagrams/decode_latency_breakdown.svg)

---

## 2. Adversarial Audit Findings & Verified Hardware Quirks

| # | Severity | Component | Finding | Verification & Resolution |
|---|---|---|---|---|
| **A1** | Critical | `grayskull_metal_chat.cpp` | `run_turn()` and slash commands had no `try/catch` while `stderr` was redirected to `/tmp/grayskull_metal_chat.log` → any Turn 2 error dropped silently to bash. | Wrapped `run_turn()` and all slash commands in `try/catch`, printing errors to `ui_out` and rolling back failed turns from `history`. |
| **A2** | Critical | `grayskull_metal_chat.cpp` | `std::signal(SIGINT, ...)` lacked `SA_RESTART` and wrote to redirected `STDOUT_FILENO` → `Ctrl+C` caused `std::getline` to hit `EINTR` and exit the REPL. | Replaced with `sigaction(..., SA_RESTART)`, routed signal notices to `g_ui_fd`, and added `EINTR` recovery on `std::cin`. |
| **A3** | Critical | `grayskull_metal_chat.cpp` | No device concurrency lock → opening `/dev/tenstorrent/{0,1}` from two processes deadlocks Tenstorrent UMD at 100% CPU. | Added non-blocking `flock()` guard (`/tmp/grayskull_tt_metal_umd.lock`) reporting the holding PID immediately instead of hanging PCIe. |
| **A4** | High (HW Quirk) | `repos/tt-metal` `layernorm_op_multi_core.cpp:575` | Testing `LayerNormShardedMultiCoreProgramConfig` on `8×2` (`block_ht = 1`) triggered `use_two_stage_reduce = true` with `num_rows_per_all_to_all_worker_last = 0`, deadlocking on a Tensix NOC semaphore. | Verified live on `e150`; recovered cleanly via `tt-smi -r 0`; kept L1-interleaved `rms_norm` with compact `ROW_MAJOR` L1 SRAM norm weights (`3.4 KiB/core`, zero hang, faster). |
| **A5** | High (HW Quirk) | `repos/tt-metal` `sdpa` & `softmax` | On Qwen2 / DeepSeek-R1 (`b_qkv` outliers `±50–100`, unnormalized QK scores `>+3,000`), both `scale_mask_softmax_in_place` and `SDPA` with `q_chunk_size = 64` caused numerical drift/glitches. | Verified via live A/B test on `e150`: routed `qwen2` decode through `HiFi4` + safe `mul/add/softmax(numeric_stable=true)` and kept `32×32` `HiFi4` SDPA prefill for DeepSeek-R1 while using adaptive `32/64/128` chunks for Qwen3. |
| **A6** | High | `grayskull_engine.hpp` (`linear_proj` prefill) | Single-call `ttnn::concat(strips)` on long multi-turn prefills (`>512` tokens = `>16` strips) risks RISC-V kernel runtime-argument overflow. | Implemented 8-way hierarchical `concat_strips_safe()` supporting up to 4,096+ token prefills safely. |
| **A7** | High | `grayskull_engine.hpp` (`attn_mc`) | Keeping decode attention in L1 at `kv_pad = 512` risked L1 pressure on 88-core `e75` and 28-head DeepSeek-R1 7B. | Set `L1_ATTN_MAX_KV_PAD = 256` with automatic DRAM handoff at `kv_pad >= 512`; verified live across a 240-token (`kv_pad 256 → 512`) generation. |
| **A8** | Medium | `gguf_bpe.hpp` & `grayskull_metal_chat.cpp` | Qwen3 multi-turn chat template did not strip prior `<think>...</think>` blocks; split `</think>` tokens across BPE chunks broke ANSI color closing; long sessions lacked auto-pruning. | Added prior `<think>` stripping for both Qwen3 and DeepSeek-R1, cross-token `<think>` / `</think>` buffering, and automatic oldest-turn trimming when approaching `max_seq_len`. |
| **A9** | Info (Verified) | `repos/tt-metal` `group_attn_matmul` | Audited `group_attn_matmul_device_operation.cpp:40`: `TT_FATAL(bshape[0] == 32)`. | Confirmed strictly `B=32`-only; cannot be used for `B=1` single-user decode. |

---

## 3. Live Multi-Turn & Boundary Verification Results

All tests ran on physical Grayskull hardware with `ctx=4096`, `temp=0` (greedy), confirming clean `/dev/tenstorrent/{0,1}` release (`DEVICES_FREE`) after every run.

| Test Case | Board | Multi-Turn Result | Turn 1 Speed | Turn 2 Speed | Turn 3 Speed | Status |
|---|---|---|---:|---:|---:|---|
| **`qwen3:4b-q4_K_M` 3-turn math** | `e150` | `17×23=391` → `391+9=400` → `400/2=200` | **`16.16 tok/s`** (`61.9 ms/t`) | `15.42 tok/s` (`64.9 ms/t`) | `14.89 tok/s` (`67.2 ms/t`) | **PASS** |
| **`qwen3:0.6b` 3-turn technical Q&A** | `e150` | Coherent 3-turn KV-cache Q&A (`243` ctx tok) | **`42.48 tok/s`** (`23.5 ms/t`) | `36.36 tok/s` (`27.5 ms/t`) | `34.83 tok/s` (`28.7 ms/t`) | **PASS** |
| **`deepseek-r1:7b` 3-turn `<think>` math** | `e150` | Retains `391` & `+9=400` across turns (`249` ctx tok) | **`8.51 tok/s`** (`117.5 ms/t`) | `8.08 tok/s` (`123.7 ms/t`) | `5.88 tok/s` (`kv=512` DRAM) | **PASS** |
| **`qwen3:4b-q4_K_M` 3-turn math** | `e75` | `17×23=391` → `391+9=400` → `400/2=200` | **`11.42 tok/s`** (`87.6 ms/t`) | `10.90 tok/s` (`91.8 ms/t`) | `10.58 tok/s` (`94.5 ms/t`) | **PASS** |
| **`qwen3:4b-q4_K_M` 240-tok L1→DRAM boundary** | `e150` | Clean 10-point checklist crossing `kv_pad 256→512` | `11.16 tok/s` avg (incl. `kv=512` compile) | — | — | **PASS** |

*Note on DeepSeek-R1 7B `bfp4_mlp` vs `bfp8`:* On very long greedy `<think>` chains, `bfp4_mlp` introduces mild 4-bit quantization jitter; pass `--profile bfp8` when exact FP8-class reasoning precision is preferred over 1.6× speed.
