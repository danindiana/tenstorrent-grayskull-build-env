# Programming Tenstorrent Grayskull (e150 / e75) with `tt-metal` & C++20: Comprehensive HOWTO & Lessons Learned

> **Target Hardware:** Tenstorrent Grayskull **e150** (`/dev/tenstorrent/0`, `12×9 = 108` Tensix cores, `108 MiB` L1 SRAM, `8 GiB` LPDDR4 @ `102.4 GB/s`, PCIe Gen4×16) and **e75** (`/dev/tenstorrent/1`, `11×8 = 88` Tensix cores, `88 MiB` L1 SRAM, `8 GiB` LPDDR4, `32–56W`, PCIe Gen3×4).  
> **Software Baseline:** `tt-kmd 1.33`, `fw_pack-80.17.0.0.fwbundle` (ARC FW `1.7.0.0`), `tt-metal v0.55.0` (`build_Release`), `/usr/bin/clang++-17` with `libc++` (`-std=c++20`).

This guide captures every practical engineering recipe, hardware constraint, kernel bug, SRAM math formula, and hard-won lesson learned while bringing Qwen3 (`0.6B`, `4B`) and DeepSeek-R1 (`7B`) from `~4.6–6.6 tok/s` interleaved Python to **`42.5 tok/s` (`0.6B`), `16.2 tok/s` (`4B`), and `8.5 tok/s` (`7B`)** in standalone native C++20 on physical Grayskull silicon.

---

## Table of Contents
1. [Hardware Mental Model & Roofline Physics](#1-hardware-mental-model--roofline-physics)
2. [Environment, Firmware, Driver & UMD Safety Rules](#2-environment-firmware-driver--umd-safety-rules)
3. [HOWTO: Compile & Link Native C++20 Directly Against `tt-metal v0.55.0`](#3-howto-compile--link-native-c20-directly-against-tt-metal-v0550)
4. [HOWTO: Unlock 94% of LPDDR4 Bandwidth via 8-Bank DRAM `WIDTH_SHARDED` Matmuls](#4-howto-unlock-94-of-lpddr4-bandwidth-via-8-bank-dram-width_sharded-matmuls)
5. [HOWTO: Use Tensix L1 SRAM Effectively Without OOM or Fragmentation](#5-howto-use-tensix-l1-sram-effectively-without-oom-or-fragmentation)
6. [HOWTO: Profile Properly & Eliminate Hidden Host/PCIe Bottlenecks](#6-howto-profile-properly--eliminate-hidden-hostpcie-bottlenecks)
7. [The Grayskull `v0.55.0` Kernel Minefield (Every Live Silicon Quirk & Workaround)](#7-the-grayskull-v0550-kernel-minefield-every-live-silicon-quirk--workaround)
8. [Precision, Quantization & Numerical Stability (Qwen3 vs Qwen2/DeepSeek-R1)](#8-precision-quantization--numerical-stability-qwen3-vs-qwen2deepseek-r1)
9. [Long-Context KV-Cache Math & Host-RAM Tiering (4K → 40K+ Tokens)](#9-long-context-kv-cache-math--host-ram-tiering-4k--40k-tokens)
10. [Production Multi-Turn CLI & Zero-Dependency GGUF Engineering](#10-production-multi-turn-cli--zero-dependency-gguf-engineering)
11. [Verified End-to-End Silicon Benchmarks](#11-verified-end-to-end-silicon-benchmarks)
12. [Master Engineering Checklist for Future Grayskull Workloads](#12-master-engineering-checklist-for-future-grayskull-workloads)

---

## 1. Hardware Mental Model & Roofline Physics

Before writing a single kernel or `ttnn` call, internalize the physical limits of Grayskull:

| Resource | Grayskull e150 (`device_id=0`) | Grayskull e75 (`device_id=1`) | Engineering Implication |
|---|---:|---:|---|
| **Worker Grid (`ttnn`)** | `12×9` = **108 cores** | `11×8` = **88 cores** | Never hardcode `108`; query `dev->compute_with_storage_grid_size()`. |
| **On-Chip Tensix L1 SRAM** | **108 MiB** (`1 MiB`/core) | **88 MiB** (`1 MiB`/core) | Usable L1 buffer space after firmware + kernel binary + stack is **`~850 KiB/core`**. |
| **Off-Chip DRAM** | **8 GiB** LPDDR4 (8 banks, `3700 MHz`) | **8 GiB** LPDDR4 (8 banks, `3200 MHz`) | Safe allocatable ceiling is **`~7.45 GiB`** (leave headroom for transient buffers & program artifacts). |
| **LPDDR4 Peak Bandwidth** | **`102.4 GB/s`** | **`~85–88 GB/s`** | Single-user (`B=1`) LLM decode is **100% DRAM-bandwidth bound**, not FLOP-bound. |
| **AICLK Fmax** | `1202 MHz` | `1000 MHz` | Lower clock + narrower grid on `e75` yields ~`0.70–0.75×` `e150` speed at ~`32 W`. |
| **PCIe Link (this host)** | Gen4 ×16 | Gen3 ×4 (chipset) | Minimize host↔device traffic per decode step (kilobytes, never megabytes!). |
| **Native Tile Geometry** | `32 × 32` (`TILE_SZ = 32`) | `32 × 32` (`TILE_SZ = 32`) | Every `TILE`-layout tensor pads height and width to multiples of `32` (`2 KiB`/BF16 tile, `1,088 B`/BFP8 tile, `576 B`/BFP4 tile). |

### The Roofline Reality Check for `B=1` LLM Decode
Always calculate the **physical speed-of-light floor** first so you never chase imaginary speedups:
- **`qwen3:4b-q4_K_M [bfp4_mlp]`** reads **`2.82 GB`** of weights per token (`2.40 GB` across 36 layers + `0.42 GB` LM head).
  - Theoretical zero-overhead LPDDR4 floor on `e150`: `2.82 GB / 102.4 GB/s = 27.5 ms/token` (`36.3 tok/s`).
  - Realistic end-to-end target (including 36× RMSNorm, QK-Norm, RoPE, KV update, attention, and 151,936-vocab LM head): **`60–65 ms/token` (`15.4–16.7 tok/s`)** — we achieved **`61.9 ms/token` (`16.16 tok/s`)**.
- **Lesson #1 (Myth Busted):** *Python dispatch overhead was NOT why our initial engines ran at `4–6 tok/s`!* We proved directly on `e150` via `ttnn.begin_trace_capture` vs Python dispatch across 36 layers of Qwen3-4B matmuls that Python dispatch overhead was **`0.02 ms` (`119.38 ms` vs `119.36 ms`, `0.02%`)**. The `2.4×` speedup came from **DRAM width-sharding (`40 → 96 GB/s`), L1 SRAM residency, compact `ROW_MAJOR` L1 norms, and eliminating 10 MB/token host untiling** — and rewriting in C++20 made those optimizations clean, dependency-free, and fast to iterate on.

---

## 2. Environment, Firmware, Driver & UMD Safety Rules

### Pin These Versions — Do NOT Upgrade Grayskull Past Them
- **Kernel Driver (`tt-kmd`):** Pin **`1.33`** (`repos/tt-kmd`, tag `ttkmd-1.33`). **Do NOT upgrade to `tt-kmd >= 2.2.0`** — Grayskull support was dropped in the `2.x` line.
- **Firmware:** Pin **`fw_pack-80.17.0.0.fwbundle`** (ARC FW `1.7.0.0`). **Do NOT flash `v80.18.x` or `v19.x`** onto Grayskull cards.
- **TT-Metal:** Pin **`v0.55.0`** (`repos/tt-metal/build_Release`).

### Mandatory Runtime Environment Variables
Every process touching Grayskull via `tt-metal` MUST export:
```bash
export TT_METAL_HOME="/path/to/repos/tt-metal"
export ARCH_NAME="grayskull"
```
If `TT_METAL_HOME` is wrong or unset, JIT kernel compilation fails immediately when locating `ttnn/cpp/ttnn/operations/.../kernels/`.

### Critical Rule: NEVER Open `/dev/tenstorrent/{0,1}` From Two Processes Concurrently
Tenstorrent's UMD (`SiliconDriver`) enumerates and maps **all** PCI devices (`[0, 1]`) even when a process requests only `device_id=0` or `device_id=1`.
- Opening a second `tt-metal` process while another is active **deadlocks BOTH processes at ~100% CPU** inside UMD/KMD spinlocks.
- **Always check before launching:**
  ```bash
  fuser -v /dev/tenstorrent/0 /dev/tenstorrent/1 || echo DEVICES_FREE
  ```
- **Always guard native tools with a non-blocking `flock()` lock file** (see [`grayskull_metal_chat.cpp`](tools/grayskull-cpp/grayskull_metal_chat.cpp)):
  ```cpp
  int fd = ::open("/tmp/grayskull_tt_metal_umd.lock", O_RDWR | O_CREAT, 0666);
  if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
      // Fail immediately with holder PID instead of hanging PCIe!
  }
  ```

### Recovering a Hung Tensix NOC Without Rebooting
If an experimental kernel hangs a Tensix RISC-V core or NOC semaphore:
1. Terminate the hung host process (`kill -9 <pid>`).
2. Verify `fuser /dev/tenstorrent/0 /dev/tenstorrent/1` is empty.
3. Run a clean board reset via `tt-smi`:
   ```bash
   tools-venv/bin/tt-smi -r 0   # Reset e150 (PCI index 0)
   tools-venv/bin/tt-smi -r 1   # Reset e75  (PCI index 1)
   ```
   This lowers clocks, resets Tensix cores, re-initializes ARC/DRAM, and restores clean operation in ~3 seconds with no host reboot required.

### Isolating `tt-metal` `loguru` Output in Interactive CLIs
`tt-metal` logs noisily to **both `STDOUT_FILENO` and `STDERR_FILENO`**. To keep a terminal UI pristine:
1. Duplicate `STDOUT_FILENO` to a dedicated `FILE* ui_out` (`int saved_out = ::dup(STDOUT_FILENO); ui_out = ::fdopen(saved_out, "w");`).
2. Redirect `STDOUT_FILENO` and `STDERR_FILENO` via `::dup2(log_fd, ...)` to `/tmp/<app>.log`.
3. Save `g_ui_fd = saved_out` so `SIGINT` handlers write to `g_ui_fd`, NOT the redirected `STDOUT_FILENO`!

---

## 3. HOWTO: Compile & Link Native C++20 Directly Against `tt-metal v0.55.0`

You do **not** need to rebuild `tt-metal` or add your app to `tt-metal`'s CMake tree. You can compile a standalone C++20 binary in **~2–4 seconds** directly against `repos/tt-metal/build_Release/lib/`.

### Exact Compiler & ABI Requirements (Critical!)
- **`tt-metal v0.55.0` was built with `/usr/bin/clang++-17` and LLVM `libc++` (`-stdlib=libc++`).**
- Compiling with `g++` or `clang++` using GNU `libstdc++` will fail at link time with hundreds of undefined `std::__1::*` symbols!
- Use:
  ```makefile
  CXX      := /usr/bin/clang++-17
  DEFINES  := -DBOOST_CONTAINER_NO_LIB -DBOOST_CONTAINER_STATIC_LINK -DFMT_HEADER_ONLY=1
  CXXFLAGS := -stdlib=libc++ -std=c++20 -O3 -mavx2 -fPIC $(DEFINES) $(INCLUDES)
  LDFLAGS  := -stdlib=libc++ -lc++ -lc++abi \
      -Wl,-rpath,$(BUILD_DIR)/lib \
      -Wl,-rpath,$(BUILD_DIR)/ttnn \
      -Wl,-rpath,$(BUILD_DIR)/tt_metal \
      -Wl,-rpath,$(BUILD_DIR)/tt_metal/third_party/umd/device \
      $(BUILD_DIR)/lib/_ttnn.so \
      $(BUILD_DIR)/lib/libtt_metal.so \
      $(BUILD_DIR)/lib/libdevice.so \
      -ldl -lpthread -latomic
  ```
- Include paths must point to `ttnn/cpp`, `tt_metal/api`, `tt_metal/hostdevcommon/api`, `umd/device/api`, and the header-only dependencies already fetched in `repos/tt-metal/.cpmcache/` (`flatbuffers`, `magic_enum`, `fmt`, `json`, `boost_*`, `xtensor`, `xtl`, `reflect`, `tracy`). See [`tools/grayskull-cpp/Makefile`](tools/grayskull-cpp/Makefile) for the exact working list.

### Key `ttnn` C++20 API Gotchas (vs Python `ttnn`)
1. **`TensorSpec` requires `ttnn::SimpleShape`, NOT `ttnn::Shape`:**
   ```cpp
   TensorSpec spec(
       ttnn::SimpleShape({1, 1, 32, D}),
       TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
   ```
2. **`ttnn::update_cache` requires 4th argument `batch_offset` (`0u`):**
   ```cpp
   ttnn::update_cache(k_caches_[idx], k_r, cur_pos, 0u);
   ```
3. **`ttnn::interleaved_to_sharded` / `sharded_to_interleaved` require leading `queue_id = 0`:**
   ```cpp
   Tensor x_sh = ttnn::interleaved_to_sharded(0, x, l1_mc, DataType::BFLOAT16);
   ```
4. **`GrayskullComputeKernelConfig` has NO `packer_l1_acc` field** (that field is Wormhole/Blackhole-only):
   ```cpp
   auto cfg = ttnn::GrayskullComputeKernelConfig{
       .math_fidelity = MathFidelity::LoFi,
       .math_approx_mode = true,
   };
   ```
5. **Always call `dev->enable_program_cache()` immediately after `ttnn::open_device(id)`!** Without program caching, every op re-compiles/re-creates kernels on every token (`100×` slower).
6. **Always explicitly call `tensor.deallocate(true)` on every intermediate tensor!** Do not rely solely on RAII destruction in tight 36-layer loops if you want deterministic L1/DRAM reclamation before the next op allocates.

---

## 4. HOWTO: Unlock 94% of LPDDR4 Bandwidth via 8-Bank DRAM `WIDTH_SHARDED` Matmuls

Default `ttnn::matmul` on `DRAM_MEMORY_CONFIG` (interleaved) achieves only **`~30–40 GB/s`** on Grayskull `e150`. Switching to Tenstorrent's **`MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig`** jumps real silicon throughput to **`88.8–96.1 GB/s`** (`~94%` of `102.4 GB/s` peak):

| Operation (`qwen3:4b` on `e150`) | Interleaved DRAM | **8-Bank DRAM `WIDTH_SHARDED`** | Effective BW | Speedup |
|---|---:|---:|---:|---:|
| `w_down` (`9728 → 2560`, `bfp4`) | `0.630 ms` | **`0.158 ms`** | `88.8 GB/s` | **`4.0×`** |
| `w_down` (`9728 → 2560`, `bfp8`) | `~0.95 ms` | **`0.275 ms`** | `96.1 GB/s` | **`3.5×`** |
| `w_gate` (`2560 → 9728`, `bfp8`) | `~0.95 ms` | **`0.281 ms`** | `94.1 GB/s` | **`3.4×`** |
| `lm_head` (`2560 → 151,936`, 8 chunks) | `18.0 ms` | **`4.95 ms`** (matmul only) | `84.6 GB/s` | **`3.6×`** |

### Exact Recipe That Works Every Time
1. **Grid & Alignment Rules:**
   - DRAM weight shard grid: all 8 DRAM banks (`dram_crs_ = CoreRange({0,0}, {7,0})`).
   - L1 activation shard grid: `8×2 = 16` worker cores (`decode_crs_ = CoreRange({0,0}, {7,1})`) — works identically on both `e150` (`12×9`) and `e75` (`11×8`)!
   - Both `K` and `N` **must** be divisible by `align = max(8 × 32, 16 × 32) = 512`.
     - If a matrix width isn't divisible by `512` (e.g., `lm_head` `151,936 / 8 = 18,992` or `152,064 / 8 = 19,008`), **zero-pad columns on host** to the next multiple of `512` (`19,456`) *before* converting to `bfloat8_b` and saving to disk cache (`ExecutePad` fails on `bfloat8_b` on device!).
2. **Uploading Weights Directly Into DRAM `WIDTH_SHARDED`:**
   - `ttnn::interleaved_to_sharded` **ONLY supports `BufferType::L1`** (`TT_FATAL` on DRAM!).
   - Instead, load the pre-tiled tensor to **host** (`load_tensor(path, nullptr)`) and transfer directly to sharded DRAM:
     ```cpp
     MemoryConfig w_mc(
         TensorMemoryLayout::WIDTH_SHARDED,
         BufferType::DRAM,
         ShardSpec(dram_crs_, {K, N / 8}, ShardOrientation::ROW_MAJOR));
     Tensor w_dev = host_t.to(dev_, w_mc);
     ```
3. **Choosing `in0_block_w` Safely for L1 CB Headroom:**
   - Inside `matmul_op_multi_core_reuse_mcast_dram_sharded_program_factory.cpp`, the kernel allocates **triple-buffered** weight CBs on the 8 DRAM-adjacent worker cores:
     $$\text{in1\_CB\_tiles} = 3 \times \frac{N}{8 \times 32} \times \text{in0\_block\_w}.$$
   - Choose the largest divisor `bw` of `K / (16 × 32)` such that `bw * per_core_N <= 105` (`per_core_N = N / (16 × 32)`).
   - **LM Head 8-Chunk Rule:** A 4-chunk `lm_head` (`N = 38,400`, `per_core_N = 75`) overflows Tensix L1 CBs; splitting into **8 chunks** (`N = 19,456`, `per_core_N = 38`) fits comfortably (`~580 KiB/core` total) and runs at full DRAM speed.
4. **Handling Prefill (`M > 32`) Without Keeping Two Copies of Weights:**
   - `MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig` strictly requires **`per_core_M == 1` (`M == 32` rows)**.
   - For prefill (`M = 64, 96, 128, ..., 4096`), slice `x` on-device into 32-row strips (`zero PCIe`), run the exact same DRAM-sharded weight tensor, and merge via **8-way hierarchical `concat_strips_safe()`** (never pass `> 16` strips to a single `ttnn::concat` call or you risk RISC-V runtime-arg overflow!).
5. **Fuse Activations for Free:**
   - Set `.fused_activation = UnaryWithParam(UnaryOpType::SILU)` on `w_gate` so `SiLU(x @ W_gate)` finishes inside the matmul compute kernel with zero extra op launch or memory pass.

---

## 5. HOWTO: Use Tensix L1 SRAM Effectively Without OOM or Fragmentation

Grayskull's `108 MiB` (`e150`) / `88 MiB` (`e75`) on-chip L1 SRAM is distributed as **`1,024 KiB` per Tensix core** (~`850 KiB` usable after firmware/stack). Both persistent `L1_MEMORY_CONFIG` tensors and temporary kernel Circular Buffers (CBs) share this same `~850 KiB/core` pool.

### What Belongs in Tensix L1 SRAM vs Off-Chip DRAM

| Tensor Category | Placement | Size / Core | Why |
|---|---|---:|---|
| **Matmul weights (`w_qkv`, `w_o`, `w_gate`, `w_up`, `w_down`, `lm_head`)** | `DRAM WIDTH_SHARDED` (streamed into triple-buffered L1 CBs) | `~350–580 KiB` transient CBs | `2.82–4.45 GB` is `26–41×` larger than total chip SRAM; streaming into L1 CBs hits `94%` LPDDR4 peak. |
| **SwiGLU decode intermediates (`x_sh`, `gate_sh`, `up_sh`, `mid_sh`)** | `L1 WIDTH_SHARDED` (16 cores) | `40–236 KiB/core` | Keeps the entire `SiLU(gate) * up -> down` MLP on-chip with zero DRAM spills. |
| **Decode RMSNorm weights (`attn_norm`, `ffn_norm`, `final_norm`)** | **`L1_MEMORY_CONFIG` in `ROW_MAJOR` `[1, 1, D/32, 32]`** | **`1.06–3.69 KiB/core`** | **`32×` smaller** than tile-padded `[1, 1, 32, D]` (`5 KiB` vs `160 KiB` each)! Zero DRAM norm reads, saved `2.2 ms/token` on 4B! |
| **Decode residual & QKV/RoPE activations** | `L1_MEMORY_CONFIG` | `~20–50 KiB/core` | Eliminates hundreds of tiny DRAM round-trips per token. |
| **Decode attention (`k_sl`, `k_rep`, `scores`, `probs`, `v_sl`, `v_rep`)** | `L1_MEMORY_CONFIG` for **`kv_pad <= 256`**; `DRAM` for `>= 512` | Safe `< 150 KiB/core` | Huge win for short/medium turns; auto-handoff at `kv_pad >= 512` prevents L1 OOM on 88-core `e75` & 28-head 7B. |
| **KV Cache (`[1, n_kv, max_seq, 128]`) & RoPE tables** | `DRAM_MEMORY_CONFIG` | `0 KiB` | Persistent multi-hundred-MiB state belongs in DRAM (or Host DDR5 for 16K–40K+). |

### The `32×` Norm Compression Lesson (Why Byte Math Matters!)
If you naively move the pre-tiled `TILE`-layout norm weights (`[1, 1, 32, D]`) into persistent L1 SRAM:
- Each norm tensor wastes 31 of 32 tile rows -> `160 KiB` (4B) or `224 KiB` (7B) **per tensor**!
- `28 layers × 2 + 1 = 57` norms on 7B would eat `12.8 MiB` (`148 KiB/core` on `e75`), colliding with `580 KiB/core` LM-head CBs!
- Converting them to **`Layout::ROW_MAJOR`, shape `[1, 1, D/32, 32]`** (`64 B` sticks = power-of-2 shift addressing in `reader_unary_interleaved_ln_rm_gb.cpp`) shrinks ALL 73 norms of Qwen3-4B from **`11.7 MiB` → `365 KiB` (`3.38 KiB/core`)**!

---

## 6. HOWTO: Profile Properly & Eliminate Hidden Host/PCIe Bottlenecks

### Never Guess — Measure Every Stage With Explicit Queue Syncs
Because `tt-metal` dispatches ops asynchronously into the hardware command queue, timing around an op without `tt::tt_metal::Finish(dev_->command_queue())` measures *enqueue* time, not silicon execution time!
- Add an opt-in environment flag (`GS_PROFILE=1`) that calls `Finish()` at stage boundaries (`emb`, `qkv`, `kvupd`, `attn`, `o`, `mlp`, `lm`) ONLY when profiling (zero overhead during normal inference!).

### Case Study: How `GS_PROFILE=1` Exposed a `67 ms` Bug in 5 Seconds
When our first native C++20 build ran `qwen3:4b` at only `5.53 tok/s` (`180.7 ms/t`, *slower* than Python!), `GS_PROFILE=1` printed:
```text
emb=0.24  qkv=22.44  kvupd=1.55  attn=21.12  o=13.43  mlp=24.72  lm=72.27  TOTAL=155.76 ms
```
**Root cause:** `c_tt.to_vector<bfloat16>()` inside `run_lm_head_row()` transferred and single-threadedly CPU-untiled **all 32 rows** (`8 × 32 × 19,456 × 2 B = 10 MB`, 5 million elements) every single token, stalling the command queue 8 times!

**Fix (10 lines of C++):**
1. Async-enqueue all 8 LM-head chunks on Grayskull: `matmul(L1)` → `ttnn::untilize(L1)` → `ttnn::slice(row_idx..row_idx+1, DRAM)`.
2. Read back ONLY the 8 single-row `ROW_MAJOR` slices (`304 KB` total — **`32×` less PCIe**, **zero CPU untiling**, **1 pipeline flush instead of 8**).
- **Result:** `lm` plunged from **`72.3 ms → 7.9 ms` (`9.1×` faster)**, and with L1 activations + `ROW_MAJOR` L1 norms total decode dropped **`155.8 ms → 61.9 ms/token` (`16.16 tok/s`)**!

### Warm Up Common Shapes at Startup
Program-cache compilation for a brand-new tensor shape (like `kv_pad` crossing `64 → 128`) takes **`~367–413 ms`** once. Running a silent 5-op warmup during engine initialization (`prefill={32, 64}`, `decode kv_pad={64, 128, 256}`) takes `< 0.8s` once at load time and eliminates mid-sentence pauses on Turn 1.

---

## 7. The Grayskull `v0.55.0` Kernel Minefield (Every Live Silicon Quirk & Workaround)

Every entry below was **directly observed on physical Grayskull `e150`/`e75` silicon** and verified against `repos/tt-metal` C++ source:

| # | Kernel / Op | Observed Failure on Grayskull `v0.55.0` | Exact Root Cause in `repos/tt-metal` | Verified Workaround |
|---|---|---|---|---|
| **1** | `ttnn::transformer::scaled_dot_product_attention_decode` | JIT compile error on Grayskull | `tt_llk_grayskull/common/inc/ckernel_defs.h:72` defines `#define TILE_HEIGHT (32)`, breaking `tt::constants::TILE_HEIGHT` in `sdpa_decode/device/kernels/rt_args_common.hpp:12`. | Use `slice` + `repeat_interleave` + `matmul` + softmax in L1 (`kv_pad <= 256`) / DRAM (`>= 512`), or patch the macro guard if building custom `tt-metal`. |
| **2** | `ttnn::rms_norm` with `LayerNormShardedMultiCoreProgramConfig` on `8×2` (`block_ht=1`) | **Hard Tensix NOC deadlock** (98% CPU spin, requires `tt-smi -r`) | `layernorm_op_multi_core.cpp:575`: `grid_size.y > 1` sets `use_two_stage_reduce = true`, with `num_rows_per_all_to_all_worker_last == 0` hanging a 2-stage NOC semaphore. | Run decode `rms_norm` in `L1_MEMORY_CONFIG` (interleaved L1) with compact `ROW_MAJOR` `[1,1,D/32,32]` L1 norm weights. |
| **3** | `ttnn::scale_mask_softmax_in_place` on Qwen2 / DeepSeek-R1 | Completely garbled tokens (`"1- The reg unlockseds九年..."`) | Qwen2 `b_qkv` bias outliers (`±50–100`) create unnormalized QK scores `> +3,240`, overflowing Grayskull's fused `scale_mask_softmax_in_place` (`numeric_stable=false`). | Use explicit `ttnn::multiply(scores, scale)` → `ttnn::add(s, mask)` → `ttnn::softmax(s2, -1, mc, nullopt, /*numeric_stable=*/true)` + `HiFi4` attention matmuls. |
| **4** | `ttnn::transformer::scaled_dot_product_attention` with `q_chunk_size=64` on DeepSeek-R1 | Subtle multi-turn token glitches (`<br</br<think>`, `"workkay"`) | Confirmed by live A/B test on `e150`: `64×64` chunking drifts on Qwen2's extreme QK range under Grayskull SDPA. | Keep `program_config = std::nullopt` (default `32×32` chunks) + `HiFi4` for `qwen2`/DeepSeek-R1; use adaptive `32/64/128` chunks (`exp_approx_mode=false`) for Qwen3. |
| **5** | `ttnn::experimental::group_attn_matmul` | `TT_FATAL` on `B=1` decode | `group_attn_matmul_device_operation.cpp:40`: `TT_FATAL(bshape[0] == 32)`. | Strictly `B=32`-only; do not use for `B=1` single-user decode. |
| **6** | `ttnn::pad` on `bfloat8_b` | Runtime failure | `ExecutePad` does not support block-float `bfloat8_b` on device. | Always pad matrices to multiples of `512` (or `32`) on host *before* converting to `bfloat8_b`/`bfloat4_b`. |
| **7** | `ttnn::interleaved_to_sharded` targeting `DRAM` | `TT_FATAL` | Kernel only supports `BufferType::L1`. | Load cached tensor to host (`nullptr` device) and upload directly via `host_t.to(dev, dram_sharded_mc)`. |
| **8** | 4-chunk DRAM-sharded `lm_head` (`per_core_N=75`) | L1 CB out-of-memory | `3 × 150` tiles + output/interm exceeds `~850 KiB/core`. | Split LM head into **8 sub-chunks** (`N = 19,456`, `per_core_N = 38`). |
| **9** | Single-call `ttnn::concat(strips)` on `>16` strips | Risk of RISC-V runtime-arg overflow on long prefills | Kernel passes per-tensor metadata via bounded RISC-V runtime args. | Use 8-way hierarchical `concat_strips_safe()`. |
| **10** | `GrayskullComputeKernelConfig` | Compile error on `.packer_l1_acc` | `packer_l1_acc` exists only on `WormholeComputeKernelConfig`. | Set only `.math_fidelity` and `.math_approx_mode`. |

---

## 8. Precision, Quantization & Numerical Stability (Qwen3 vs Qwen2/DeepSeek-R1)

### Mixed-Precision Sweet Spot (`bfp4_mlp` Profile)
- **Attention projections (`w_qkv`, `w_o`) + `lm_head`:** Keep in **`bfloat8_b`**. Attention logits and final vocabulary selection are sensitive to 4-bit exponent sharing.
- **SwiGLU MLP (`w_gate`, `w_up`, `w_down`):** **`bfloat4_b`** cuts MLP weight traffic in half (`~1.6×` faster overall on 4B/7B, saves `~2.6 GiB` DRAM on 7B so 7B fits comfortably alongside 4K–16K KV cache on 8 GiB cards!).
  - *Honest caveat:* On very long greedy DeepSeek-R1 7B `<think>` chains, `bfp4_mlp` can exhibit mild 4-bit quantization jitter; pass `--profile bfp8` whenever exact 8-bit reasoning precision matters more than speed.
- **Norms, Biases, KV Cache, Activations:** Always **`bfloat16`**.

### Behavioral Numerical Fidelity (Lesson from CLAR-Causal Round 6)
- Do **not** blindly enforce universal FP64 argmax equivalence on approximate accelerator pipelines: Round 5/6 proved strict FP64 reranking triggered `88.3%` reranks and collapsed a `4.80×` Grayskull speedup to `0.35× CPU FP32`!
- Instead, classify workloads into **Class A** (exactness-critical verification/auth → CPU FP64/deterministic, `0/131` disagreements), **Class B** (precision-sensitive estimation → validated tolerance), and **Class C** (approximate candidate generation/retrieval → Grayskull `e150` `2.15–3.82×` / `e75` `2.32×` @ `32 W`, `104.1 mJ/op`, external decision regret `0.012–0.014`).

---

## 9. Long-Context KV-Cache Math & Host-RAM Tiering (4K → 40K+ Tokens)

Exact `bfloat16` KV cache footprint per token across all layers:
$$\text{KV bytes/token} = L \times 2 \times n_{\text{kv}} \times d_{\text{head}} \times 2\text{ B}.$$

| Model | $L$ | $n_{\text{kv}}$ | $d_{\text{head}}$ | KV / Token | 4K Context | 16K Context | 40K Context |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`qwen3:0.6b`** | 28 | 8 | 128 | `112 KiB` | `448 MiB` | `1.75 GiB` | `4.38 GiB` |
| **`qwen3:4b`** | 36 | 8 | 128 | `144 KiB` | `576 MiB` | `2.25 GiB` | `5.63 GiB` |
| **`deepseek-r1:7b`** | 28 | 4 | 128 | **`56 KiB`** | **`224 MiB`** | **`896 MiB`** | **`2.19 GiB`** |

- **Key architectural insight:** Thanks to `GQA` with `n_kv = 4`, DeepSeek-R1 7B's KV cache is **`2.57×` smaller per token** than Qwen3-4B's (`56 KiB` vs `144 KiB`), fitting up to `40K+` tokens in just `2.19 GiB`!
- **Beyond 8 GiB Device DRAM (`grayskull-e150-qwen3` / `grayskull-e75-qwen3`):** Use **paged KV + cold Host-DDR5 offload** with **exact online-softmax Log-Sum-Exp (LSE) merging** (`(m, l, O)` merged across cold host pages and hot on-device pages) to scale seamlessly to `32K–40K+` context without losing mathematical exactness.
- **Host Embedding Table Trick:** Keeping `token_embd.weight` (`0.78–1.09 GiB`) `mmap`'d on host and dequantizing only 1 row per decode step (`160–224 KiB`, `0.24 ms`) frees an entire **~1 GiB of precious Grayskull DRAM** for KV cache!

---

## 10. Production Multi-Turn CLI & Zero-Dependency GGUF Engineering

Hard-won lessons from debugging real interactive terminal sessions in [`tools/grayskull-cpp/`](tools/grayskull-cpp/):
1. **Zero-Copy GGUF v3 `mmap` Reader (`gguf_bpe.hpp`):** Never materialize the full multi-GB `token_embd.weight` in RAM; dequantize only the requested `row_idx` on demand (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q6_K` — verify bit-exact against reference Python!).
2. **Always Strip Prior `<think>...</think>` Blocks on Multi-Turn History:** Both DeepSeek-R1 and Qwen3 expect historical assistant messages in the chat template to contain *only* the final answer, not prior chain-of-thought. Failing to strip `<think>` rapidly balloons prompt length and degrades Turn 2+ coherence.
3. **Buffer Cross-Token Tag Boundaries:** Never check `delta.find("</think>")` on individual BPE tokens — tags frequently split across two tokens (`"</"` + `"think>"`). Maintain a 7-byte rolling lookahead buffer during streaming.
4. **Never Let an Exception or `SIGINT` Silently Kill a Redirected-`stderr` REPL:**
   - Wrap every turn and slash command in `try/catch`, printing errors to the dup'd terminal `FILE* ui_out` and rolling back failed turns from `history`.
   - Use `sigaction(SIGINT, ..., SA_RESTART)` and clear `std::cin` on `EINTR` so `Ctrl+C` cancels generation cleanly without dropping the user back to bash.
   - Auto-prune oldest `(user, assistant)` turn pairs when approaching `max_seq_len - 64`.

---

## 11. Verified End-to-End Silicon Benchmarks

All numbers below were measured directly on physical Grayskull **`e150`** and **`e75`** hardware (`ctx=4096`, greedy, warm TT-Metal program cache, `DEVICES_FREE` verified after every run):

| Model | Board | Profile | Old Python (Interleaved) | Python (DRAM-Sharded) | **Native C++20 `tt-metal`** | Prefill | 3-Turn Multi-Turn |
|---|---|---|---:|---:|---:|---:|---|
| **`qwen3:0.6b`** | `e150` | `bfp8` | `20.75 tok/s` | `~21.0 tok/s` | **`42.48 tok/s` (`23.5 ms/t`)** | `1,307 tok/s` | PASS (`243` ctx tok) |
| **`qwen3:4b-q4_K_M`** | `e150` | `bfp4_mlp` | `6.66 tok/s` | `12.41 tok/s` | **`16.16 tok/s` (`61.9 ms/t`)** | `447 tok/s` | PASS (`391→400→200`) |
| **`deepseek-r1:7b`** | `e150` | `bfp4_mlp` | `4.66 tok/s` | `7.39 tok/s` | **`8.52 tok/s` (`117.4 ms/t`)** | `195 tok/s` | PASS (`249` ctx tok) |
| **`qwen3:4b-q4_K_M`** | `e75` | `bfp4_mlp` | `~5.2 tok/s` | — | **`11.42 tok/s` (`87.6 ms/t`)** | `373 tok/s` | PASS (`391→400→200`) |

---

## 12. Master Engineering Checklist for Future Grayskull Workloads

- [ ] Verify `fuser /dev/tenstorrent/0 /dev/tenstorrent/1` is empty and acquire a `flock()` UMD lock before opening devices.
- [ ] Pin `tt-kmd 1.33`, `fw 80.17.0.0`, `tt-metal v0.55.0`, and `/usr/bin/clang++-17 -stdlib=libc++ -std=c++20`.
- [ ] Enable `dev->enable_program_cache()` immediately and warm up frequent shapes at startup.
- [ ] Shard all large `B=1` matmul weights across all 8 DRAM banks (`WIDTH_SHARDED`, dims divisible by `512`, host-padded before `bfp8`/`bfp4`).
- [ ] Keep SwiGLU MLP `L1 WIDTH_SHARDED` on `8×2 = 16` cores; pin norm weights in L1 SRAM as compact `ROW_MAJOR [1, 1, D/32, 32]`; cap L1 decode attention at `kv_pad <= 256` with auto DRAM fallback.
- [ ] Never download full 32-row tiled tensors for 1-row results — `untilize` + `slice` row `0` on-device first (`32×` less PCIe, zero CPU untiling).
- [ ] For Qwen2 / DeepSeek-R1 (large `b_qkv` bias outliers), always use `HiFi4` attention + numerically stable `mul/add/softmax(numeric_stable=true)` and `32×32` SDPA prefill.
- [ ] Profile with explicit `Finish(dev->command_queue())` stage markers — never guess where milliseconds go.
- [ ] Always call `tensor.deallocate(true)` on intermediates and `ttnn::close_device(*dev)` on exit; verify `DEVICES_FREE`.

---

### Related Repository Guides & Artifacts
- Native C++20 Engine & Diagrams: [`tools/grayskull-cpp/README.md`](tools/grayskull-cpp/README.md) · [`tools/grayskull-cpp/AUDIT-AND-SRAM.md`](tools/grayskull-cpp/AUDIT-AND-SRAM.md) · [`tools/grayskull-cpp/diagrams/`](tools/grayskull-cpp/diagrams/)
- Hardware & Firmware Inventory: [`02_hardware_and_firmware_inventory.md`](02_hardware_and_firmware_inventory.md) · [`03_build_setup_and_versions.md`](03_build_setup_and_versions.md)
- Interactive Python TUI: [`tools/grayskull-chat/README.md`](tools/grayskull-chat/README.md)
