#pragma once
// Standalone Native C++20 Tenstorrent Grayskull (e150 / e75) LLM Engine — ZERO PYTHON!
// Supports Qwen3 (0.6B, 4B) and DeepSeek-R1 7B (Qwen2) with DRAM-width-sharded matmuls
// (96 GB/s effective LPDDR4 on e150), L1-sharded SwiGLU MLP, and 8-chunk DRAM-sharded LM head.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gguf_bpe.hpp"

#include "ttnn/device.hpp"
#include "ttnn/tensor/serialization.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/data_movement/concat/concat.hpp"
#include "ttnn/operations/data_movement/repeat_interleave/repeat_interleave.hpp"
#include "ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp"
#include "ttnn/operations/data_movement/sharded/sharded_to_interleaved/sharded_to_interleaved.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/data_movement/untilize/untilize.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/experimental/transformer/nlp_concat_heads/nlp_concat_heads.hpp"
#include "ttnn/operations/experimental/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads.hpp"
#include "ttnn/operations/experimental/transformer/rotary_embedding/rotary_embedding.hpp"
#include "ttnn/operations/kv_cache/kv_cache.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/normalization/rmsnorm/rmsnorm.hpp"
#include "ttnn/operations/normalization/softmax/softmax.hpp"
#include "ttnn/operations/transformer/sdpa/sdpa.hpp"
#include "ttnn/operations/transformer/sdpa_config.hpp"

namespace gs_cpp {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::DataType;
using tt::tt_metal::IDevice;
using tt::tt_metal::Layout;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::PageConfig;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::Tensor;
using tt::tt_metal::TensorLayout;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;

constexpr uint32_t TILE_SZ = 32;

inline uint32_t round_up_tile(uint32_t n) { return ((n + TILE_SZ - 1) / TILE_SZ) * TILE_SZ; }

struct LayerWeights {
    Tensor attn_norm;
    Tensor attn_norm_l1;  // ROW_MAJOR [1, 1, D/32, 32] in Tensix L1 SRAM (~5-7 KiB)
    Tensor w_qkv;
    std::optional<Tensor> b_qkv;
    std::optional<Tensor> q_norm;
    std::optional<Tensor> k_norm;
    Tensor w_o;
    Tensor ffn_norm;
    Tensor ffn_norm_l1;   // ROW_MAJOR [1, 1, D/32, 32] in Tensix L1 SRAM (~5-7 KiB)
    Tensor w_gate;
    Tensor w_up;
    Tensor w_down;
};

struct GenerationStats {
    std::string text;
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    bool cancelled = false;
};

class GrayskullLLMEngine {
public:
    std::string board;
    std::string model_tag;
    std::string weight_profile;
    uint32_t device_id = 0;
    uint32_t max_seq_len = 8192;
    double load_time_s = 0.0;
    uint32_t compute_cores = 108;
    uint32_t dram_banks = 8;

    std::unique_ptr<GGUFFile> gguf;
    std::unique_ptr<BPETokenizer> tokenizer;

    GrayskullLLMEngine(
        const std::string& board_name,
        const std::string& model_spec,
        const std::string& profile,
        uint32_t max_ctx,
        const std::string& repo_root)
        : board(board_name),
          model_tag(model_spec),
          weight_profile(profile),
          device_id(board_name == "e75" ? 1u : 0u),
          max_seq_len(round_up_tile(max_ctx)) {
        auto t0 = std::chrono::steady_clock::now();
        std::string gguf_path = resolve_ollama_gguf_path(model_spec);
        gguf = std::make_unique<GGUFFile>(gguf_path);
        tokenizer = std::make_unique<BPETokenizer>(*gguf);

        dev_ = &ttnn::open_device(static_cast<int>(device_id));
        dev_->enable_program_cache();

        auto cg = dev_->compute_with_storage_grid_size();
        grid_coord_ = cg;
        core_grid_ = ttnn::CoreGrid(cg.x, cg.y);
        compute_cores = static_cast<uint32_t>(cg.x * cg.y);

        auto dg = dev_->dram_grid_size();
        dram_banks = static_cast<uint32_t>(dg.x * dg.y);
        dram_crs_ = CoreRangeSet({CoreRange({0, 0}, {dg.x - 1, dg.y - 1})});
        decode_crs_ = CoreRangeSet({CoreRange({0, 0}, {7, 1})});  // 8x2 = 16 cores

        attn_compute_cfg_ = ttnn::GrayskullComputeKernelConfig{
            .math_fidelity = MathFidelity::LoFi,
            .math_approx_mode = true,
        };
        attn_hifi4_cfg_ = ttnn::GrayskullComputeKernelConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .math_approx_mode = false,
        };
        mlp_compute_cfg_ = attn_compute_cfg_;
        lm_compute_cfg_ = attn_compute_cfg_;
        sdpa_compute_cfg_ = ttnn::GrayskullComputeKernelConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .math_approx_mode = false,
        };
        profile_stages_ = (std::getenv("GS_PROFILE") != nullptr && std::string(std::getenv("GS_PROFILE")) == "1");

        attn_scale_ = 1.0f / std::sqrt(float(gguf->cfg.head_dim));
        kv_groups_ = gguf->cfg.num_attention_heads / gguf->cfg.num_kv_heads;

        // Precompute L1 WIDTH_SHARDED RMSNorm program config for 8x2=16 Tensix cores
        uint32_t blk_w = gguf->cfg.hidden_size / (TILE_SZ * DECODE_CORES);
        uint32_t sub_w = 1;
        for (uint32_t c = std::min(4u, blk_w); c >= 1; --c) {
            if (blk_w % c == 0) {
                sub_w = c;
                break;
            }
        }
        sharded_ln_cfg_ = ttnn::operations::normalization::LayerNormShardedMultiCoreProgramConfig{
            .compute_with_storage_grid_size = CoreCoord(8, 2),
            .subblock_w = sub_w,
            .block_h = 1,
            .block_w = blk_w,
            .inplace = false,
        };

        // Locate pre-tiled .tt_weight_cache directory
        cache_dir_ = resolve_cache_dir(repo_root);
        is_deepseek_ = (gguf->cfg.architecture == "qwen2");

        // Precompute RoPE cos/sin on device [1, 1, max_seq_len, head_dim]
        upload_rope_tables();

        // Load weights from pre-tiled cache directly into 8-bank DRAM WIDTH_SHARDED memory
        load_all_weights();

        // Allocate persistent contiguous bfloat16 KV caches on device
        allocate_kv_caches();

        // Silent 2-token TT-Metal program-cache warmup so Turn 1 runs at full speed
        warmup_program_cache();

        load_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    ~GrayskullLLMEngine() { close(); }

    void close() {
        if (closed_) return;
        closed_ = true;
        for (auto& [_, m] : mask_cache_) m.deallocate(true);
        mask_cache_.clear();
        for (auto& t : k_caches_) t.deallocate(true);
        for (auto& t : v_caches_) t.deallocate(true);
        k_caches_.clear();
        v_caches_.clear();
        for (auto& t : lm_head_chunks_) t.deallocate(true);
        lm_head_chunks_.clear();
        for (auto& lw : layers_) {
            lw.attn_norm.deallocate(true);
            lw.attn_norm_l1.deallocate(true);
            lw.w_qkv.deallocate(true);
            if (lw.b_qkv) lw.b_qkv->deallocate(true);
            if (lw.q_norm) lw.q_norm->deallocate(true);
            if (lw.k_norm) lw.k_norm->deallocate(true);
            lw.w_o.deallocate(true);
            lw.ffn_norm.deallocate(true);
            lw.ffn_norm_l1.deallocate(true);
            lw.w_gate.deallocate(true);
            lw.w_up.deallocate(true);
            lw.w_down.deallocate(true);
        }
        layers_.clear();
        if (final_norm_w_) final_norm_w_->deallocate(true);
        if (final_norm_l1_) final_norm_l1_->deallocate(true);
        if (cos_tt_) cos_tt_->deallocate(true);
        if (sin_tt_) sin_tt_->deallocate(true);
        if (dev_) {
            ttnn::close_device(*dev_);
            dev_ = nullptr;
        }
    }

    // Streaming generation (prefill + token-by-token decode with instant cancellation)
    GenerationStats generate_stream(
        const std::vector<uint32_t>& prompt_ids,
        uint32_t max_new_tokens,
        float temperature,
        int top_k,
        float top_p,
        const std::function<void(const std::string&, uint32_t, double)>& on_token,
        std::atomic<bool>& cancel_flag) {
        if (prompt_ids.empty()) throw std::runtime_error("Empty prompt_ids");
        if (prompt_ids.size() >= max_seq_len) {
            throw std::runtime_error("Prompt exceeds max_seq_len=" + std::to_string(max_seq_len));
        }

        GenerationStats stats;
        stats.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());

        auto t0 = std::chrono::steady_clock::now();
        std::vector<float> logits = prefill_step(prompt_ids);
        auto t_pre = std::chrono::steady_clock::now();
        stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pre - t0).count();
        stats.prefill_tok_s = stats.prefill_ms > 0 ? (double(prompt_ids.size()) / (stats.prefill_ms / 1000.0)) : 0.0;

        std::mt19937 rng(temperature > 0.0f ? std::random_device{}() : 42u);
        uint32_t next_tok = sample_logits(logits, temperature, top_k, top_p, rng);

        std::vector<uint32_t> generated;
        std::vector<uint32_t> visible;
        std::string prev_decoded;
        uint32_t pos = static_cast<uint32_t>(prompt_ids.size());

        auto t_dec0 = std::chrono::steady_clock::now();
        uint32_t decode_steps = 0;

        auto emit_tok = [&](uint32_t tid) {
            if (tokenizer->stop_ids.count(tid)) return;
            visible.push_back(tid);
            std::string full_now = tokenizer->decode(visible);
            // Hold back incomplete UTF-8 sequences
            if (!full_now.empty() && (static_cast<unsigned char>(full_now.back()) & 0x80) != 0) {
                size_t check = full_now.size();
                while (check > 0 && (static_cast<unsigned char>(full_now[check - 1]) & 0xC0) == 0x80) --check;
                if (check > 0) {
                    unsigned char lead = static_cast<unsigned char>(full_now[check - 1]);
                    size_t need = (lead >= 0xF0) ? 4 : (lead >= 0xE0) ? 3 : (lead >= 0xC0) ? 2 : 1;
                    if (full_now.size() - (check - 1) < need) return;
                }
            }
            if (full_now.size() > prev_decoded.size()) {
                std::string delta = full_now.substr(prev_decoded.size());
                prev_decoded = full_now;
                double dec_s = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count());
                double tps = double(std::max(1u, decode_steps)) / dec_s;
                if (on_token) on_token(delta, static_cast<uint32_t>(generated.size()), tps);
            }
        };

        generated.push_back(next_tok);
        emit_tok(next_tok);

        while (generated.size() < max_new_tokens && pos < max_seq_len) {
            if (tokenizer->stop_ids.count(next_tok)) break;
            if (cancel_flag.load(std::memory_order_relaxed)) {
                stats.cancelled = true;
                break;
            }
            logits = decode_one_token(next_tok, pos);
            next_tok = sample_logits(logits, temperature, top_k, top_p, rng);
            generated.push_back(next_tok);
            ++pos;
            ++decode_steps;
            emit_tok(next_tok);
        }

        auto t_end = std::chrono::steady_clock::now();
        stats.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_dec0).count();
        stats.total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
        stats.completion_tokens = static_cast<uint32_t>(generated.size());
        stats.decode_tok_s = (stats.decode_ms > 0 && decode_steps > 0)
                                 ? (double(decode_steps) / (stats.decode_ms / 1000.0))
                                 : 0.0;
        stats.text = tokenizer->decode(visible);
        if (stats.text.size() > prev_decoded.size() && on_token) {
            on_token(stats.text.substr(prev_decoded.size()), stats.completion_tokens, stats.decode_tok_s);
        }
        return stats;
    }

    std::string sram_budget_report() const {
        const auto& cfg = gguf->cfg;
        double total_sram_mib = double(compute_cores) * 1.0;  // 1 MiB L1 SRAM per Tensix core
        double norm_rm_kib = double(2 * cfg.num_layers + 1) * double(cfg.hidden_size) * 2.0 / 1024.0;
        double residual_kib = double(TILE_SZ) * double(cfg.hidden_size) * 2.0 / 1024.0;
        double swiglu_kib = 3.0 * double(TILE_SZ) * double(cfg.intermediate_size) * 2.0 / 1024.0;
        double peak_decode_l1_kib_per_core =
            (norm_rm_kib / double(compute_cores)) + ((residual_kib + swiglu_kib) / double(DECODE_CORES));
        char buf[512];
        std::snprintf(
            buf, sizeof(buf),
            "Tensix L1 SRAM: %.0f MiB total (%u cores x 1 MiB)\n"
            "  Persistent L1 ROW_MAJOR norms (%u tensors): %.1f KiB total (%.2f KiB/core)\n"
            "  Decode L1 WIDTH_SHARDED residual stream + SwiGLU (16 cores): %.1f KiB/core\n"
            "  DRAM-sharded matmul triple-buffered L1 CBs (8 DRAM workers): ~350-580 KiB/core\n"
            "  Active decode attention in L1 SRAM for kv_pad <= 256 (auto DRAM for >= 512)\n"
            "  Peak decode L1 estimate: ~%.0f KiB/core (safe headroom vs ~850 KiB usable)",
            total_sram_mib, compute_cores, 2 * cfg.num_layers + 1, norm_rm_kib,
            norm_rm_kib / double(compute_cores), (residual_kib + swiglu_kib) / double(DECODE_CORES),
            peak_decode_l1_kib_per_core + 450.0);
        return std::string(buf);
    }

private:
    IDevice* dev_ = nullptr;
    bool closed_ = false;
    bool is_deepseek_ = false;
    CoreCoord grid_coord_{12, 9};
    ttnn::CoreGrid core_grid_{12, 9};
    CoreRangeSet dram_crs_;
    CoreRangeSet decode_crs_;
    static constexpr uint32_t DECODE_CORES = 16;

    ttnn::DeviceComputeKernelConfig attn_compute_cfg_;
    ttnn::DeviceComputeKernelConfig attn_hifi4_cfg_;
    ttnn::DeviceComputeKernelConfig mlp_compute_cfg_;
    ttnn::DeviceComputeKernelConfig lm_compute_cfg_;
    ttnn::DeviceComputeKernelConfig sdpa_compute_cfg_;
    ttnn::operations::normalization::LayerNormShardedMultiCoreProgramConfig sharded_ln_cfg_{};
    bool profile_stages_ = false;
    uint32_t sharded_weights_loaded_ = 0;
    uint32_t interleaved_weights_loaded_ = 0;

    float attn_scale_ = 0.088388f;
    uint32_t kv_groups_ = 4;
    uint32_t lm_valid_chunk_w_ = 0;

    std::filesystem::path cache_dir_;
    std::optional<Tensor> final_norm_w_;
    std::optional<Tensor> final_norm_l1_;
    std::optional<Tensor> cos_tt_;
    std::optional<Tensor> sin_tt_;
    std::vector<LayerWeights> layers_;
    std::vector<Tensor> lm_head_chunks_;
    std::vector<Tensor> k_caches_;
    std::vector<Tensor> v_caches_;
    std::map<uint32_t, MemoryConfig> l1_mc_cache_;
    std::map<std::tuple<uint32_t, uint32_t, bool>,
             ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig>
        prog_cfg_cache_;
    std::map<std::pair<uint32_t, uint32_t>, Tensor> mask_cache_;
    static constexpr uint32_t L1_ATTN_MAX_KV_PAD = 256;

    std::filesystem::path resolve_cache_dir(const std::string& repo_root) const {
        namespace fs = std::filesystem;
        std::string safe = model_tag;
        std::replace(safe.begin(), safe.end(), ':', '_');
        std::replace(safe.begin(), safe.end(), '/', '_');
        bool ds = (gguf->cfg.architecture == "qwen2");
        std::string probe = ds ? "lm_head_s8_c0_bfp8.bin" : "lm_head_s8_c0.bin";
        std::vector<fs::path> candidates;
        if (board == "e75") {
            if (ds) {
                candidates.push_back(fs::path(repo_root) / "grayskull-e75-qwen3/deepseek-r1-7b/.tt_weight_cache" / safe);
                candidates.push_back(fs::path(repo_root) / "grayskull-e150-qwen3/deepseek-r1-7b/.tt_weight_cache_e150" / safe);
            } else {
                candidates.push_back(fs::path(repo_root) / "grayskull-e75-qwen3/.tt_weight_cache" / (safe + "_" + weight_profile));
                candidates.push_back(fs::path(repo_root) / "grayskull-e150-qwen3/.tt_weight_cache_e150" / (safe + "_" + weight_profile));
            }
        } else {
            if (ds) {
                candidates.push_back(fs::path(repo_root) / "grayskull-e150-qwen3/deepseek-r1-7b/.tt_weight_cache_e150" / safe);
            } else {
                candidates.push_back(fs::path(repo_root) / "grayskull-e150-qwen3/.tt_weight_cache_e150" / (safe + "_" + weight_profile));
            }
        }
        for (const auto& c : candidates) {
            if (fs::is_regular_file(c / probe)) return c;
        }
        return candidates.front();
    }

    MemoryConfig get_l1_mc(uint32_t width) {
        auto it = l1_mc_cache_.find(width);
        if (it != l1_mc_cache_.end()) return it->second;
        MemoryConfig mc(
            TensorMemoryLayout::WIDTH_SHARDED,
            BufferType::L1,
            ShardSpec(decode_crs_, {TILE_SZ, width / DECODE_CORES}, ShardOrientation::ROW_MAJOR));
        l1_mc_cache_.emplace(width, mc);
        return mc;
    }

    const ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig& get_prog_cfg(
        uint32_t K, uint32_t N, bool silu) {
        auto key = std::make_tuple(K, N, silu);
        auto it = prog_cfg_cache_.find(key);
        if (it != prog_cfg_cache_.end()) return it->second;
        uint32_t per_core_N = N / (TILE_SZ * DECODE_CORES);
        uint32_t max_bw = std::max(1u, K / (TILE_SZ * DECODE_CORES));
        uint32_t bw = 1;
        for (uint32_t c = max_bw; c >= 1; --c) {
            if (max_bw % c == 0 && (c * per_core_N) <= 105) {
                bw = c;
                break;
            }
        }
        std::optional<ttnn::operations::unary::UnaryWithParam> act = std::nullopt;
        if (silu) act = ttnn::operations::unary::UnaryWithParam(ttnn::operations::unary::UnaryOpType::SILU);
        ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig cfg{
            .in0_block_w = bw,
            .per_core_M = 1,
            .per_core_N = per_core_N,
            .fused_activation = act,
        };
        auto [ins, _] = prog_cfg_cache_.emplace(key, cfg);
        return ins->second;
    }

    Tensor load_bin_tensor(const std::string& filename, bool dram_shard) {
        auto full = cache_dir_ / filename;
        if (!std::filesystem::is_regular_file(full)) {
            throw std::runtime_error("Missing pre-tiled weight cache file: " + full.string());
        }
        if (!dram_shard) {
            return tt::tt_metal::load_tensor(full.string(), dev_);
        }
        Tensor host_t = tt::tt_metal::load_tensor(full.string(), static_cast<IDevice*>(nullptr));
        auto sh = host_t.get_logical_shape();
        uint32_t K = sh[-2], N = sh[-1];
        uint32_t align = std::max(dram_banks * TILE_SZ, DECODE_CORES * TILE_SZ);
        if (K % align == 0 && N % align == 0) {
            MemoryConfig w_mc(
                TensorMemoryLayout::WIDTH_SHARDED,
                BufferType::DRAM,
                ShardSpec(dram_crs_, {K, N / dram_banks}, ShardOrientation::ROW_MAJOR));
            ++sharded_weights_loaded_;
            return host_t.to(dev_, w_mc);
        }
        ++interleaved_weights_loaded_;
        return host_t.to(dev_, ttnn::DRAM_MEMORY_CONFIG);
    }

    void upload_rope_tables() {
        uint32_t hd = gguf->cfg.head_dim;
        uint32_t half = hd / 2;
        std::vector<float> inv_freq(half);
        for (uint32_t i = 0; i < half; ++i) {
            inv_freq[i] = 1.0f / std::pow(gguf->cfg.rope_theta, float(2 * i) / float(hd));
        }
        std::vector<bfloat16> cos_vec(size_t(max_seq_len) * hd);
        std::vector<bfloat16> sin_vec(size_t(max_seq_len) * hd);
        for (uint32_t pos = 0; pos < max_seq_len; ++pos) {
            for (uint32_t i = 0; i < half; ++i) {
                float a = float(pos) * inv_freq[i];
                bfloat16 c(std::cos(a)), s(std::sin(a));
                cos_vec[size_t(pos) * hd + i] = c;
                cos_vec[size_t(pos) * hd + i + half] = c;
                sin_vec[size_t(pos) * hd + i] = s;
                sin_vec[size_t(pos) * hd + i + half] = s;
            }
        }
        TensorSpec spec(
            ttnn::SimpleShape({1, 1, max_seq_len, hd}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
        cos_tt_ = Tensor::from_vector(std::move(cos_vec), spec).to(dev_, ttnn::DRAM_MEMORY_CONFIG);
        sin_tt_ = Tensor::from_vector(std::move(sin_vec), spec).to(dev_, ttnn::DRAM_MEMORY_CONFIG);
    }

    Tensor load_norm_l1_rm(const std::string& gguf_tensor_name) {
        uint32_t D = gguf->cfg.hidden_size;
        std::vector<float> f32(D);
        gguf->dequantize_row_f32(gguf_tensor_name, 0, f32.data());
        std::vector<bfloat16> bf(D);
        for (uint32_t i = 0; i < D; ++i) bf[i] = bfloat16(f32[i]);
        // ROW_MAJOR [1, 1, D/32, 32] is 32x smaller than TILE [1, 1, 32, D] (~5 KiB vs 160 KiB!)
        // and directly accepted by Tensix L1-sharded RMSNorm kernels!
        TensorSpec spec(
            ttnn::SimpleShape({1, 1, D / TILE_SZ, TILE_SZ}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), ttnn::L1_MEMORY_CONFIG));
        return Tensor::from_vector(std::move(bf), spec).to(dev_, ttnn::L1_MEMORY_CONFIG);
    }

    void load_all_weights() {
        const auto& cfg = gguf->cfg;
        std::string attn_tag = is_deepseek_ ? "_bfp8" : "";
        std::string mlp_tag = is_deepseek_ ? (weight_profile == "bfp8" ? "_bfp8" : "_bfp4") : "";
        std::string norm_tag = is_deepseek_ ? "_bf16" : "";
        std::string lm_tag = is_deepseek_ ? "_bfp8" : "";

        final_norm_w_ = load_bin_tensor("output_norm" + norm_tag + ".bin", false);
        final_norm_l1_ = load_norm_l1_rm("output_norm.weight");

        // Load 8 DRAM-sharded LM head sub-chunks (already cached as lm_head_s8_c0..7)
        lm_valid_chunk_w_ = cfg.vocab_size / 8;
        lm_head_chunks_.reserve(8);
        for (uint32_t i = 0; i < 8; ++i) {
            std::string fn = "lm_head_s8_c" + std::to_string(i) + lm_tag + ".bin";
            lm_head_chunks_.push_back(load_bin_tensor(fn, true));
        }

        layers_.reserve(cfg.num_layers);
        for (uint32_t idx = 0; idx < cfg.num_layers; ++idx) {
            std::string p = "L" + std::to_string(idx) + "_";
            std::string gp = "blk." + std::to_string(idx) + ".";
            LayerWeights lw;
            lw.attn_norm = load_bin_tensor(p + "attn_norm" + norm_tag + ".bin", false);
            lw.attn_norm_l1 = load_norm_l1_rm(gp + "attn_norm.weight");
            lw.w_qkv = load_bin_tensor(p + "w_qkv" + attn_tag + ".bin", true);
            if (cfg.has_qkv_bias) {
                lw.b_qkv = load_bin_tensor(p + "b_qkv" + norm_tag + ".bin", false);
            }
            if (cfg.has_qk_norm) {
                lw.q_norm = load_bin_tensor(p + "q_norm" + norm_tag + ".bin", false);
                lw.k_norm = load_bin_tensor(p + "k_norm" + norm_tag + ".bin", false);
            }
            lw.w_o = load_bin_tensor(p + "w_o" + attn_tag + ".bin", true);
            lw.ffn_norm = load_bin_tensor(p + "ffn_norm" + norm_tag + ".bin", false);
            lw.ffn_norm_l1 = load_norm_l1_rm(gp + "ffn_norm.weight");
            lw.w_gate = load_bin_tensor(p + "w_gate" + mlp_tag + ".bin", true);
            lw.w_up = load_bin_tensor(p + "w_up" + mlp_tag + ".bin", true);
            lw.w_down = load_bin_tensor(p + "w_down" + mlp_tag + ".bin", true);
            layers_.push_back(std::move(lw));
        }
    }

    void allocate_kv_caches() {
        const auto& cfg = gguf->cfg;
        TensorSpec kv_spec(
            ttnn::SimpleShape({1, cfg.num_kv_heads, max_seq_len, cfg.head_dim}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
        size_t n_elems = size_t(cfg.num_kv_heads) * max_seq_len * cfg.head_dim;
        k_caches_.reserve(cfg.num_layers);
        v_caches_.reserve(cfg.num_layers);
        for (uint32_t i = 0; i < cfg.num_layers; ++i) {
            std::vector<bfloat16> zk(n_elems, bfloat16(0.0f));
            std::vector<bfloat16> zv(n_elems, bfloat16(0.0f));
            k_caches_.push_back(Tensor::from_vector(std::move(zk), kv_spec).to(dev_, ttnn::DRAM_MEMORY_CONFIG));
            v_caches_.push_back(Tensor::from_vector(std::move(zv), kv_spec).to(dev_, ttnn::DRAM_MEMORY_CONFIG));
        }
    }

    Tensor embed_tokens_to_dev(const std::vector<uint32_t>& ids, uint32_t s_pad, bool l1_sharded = false) {
        uint32_t D = gguf->cfg.hidden_size;
        std::vector<bfloat16> emb(size_t(s_pad) * D, bfloat16(0.0f));
        std::vector<float> row_f32(D);
        for (size_t i = 0; i < ids.size(); ++i) {
            gguf->dequantize_row_f32("token_embd.weight", ids[i], row_f32.data());
            for (uint32_t j = 0; j < D; ++j) emb[i * D + j] = bfloat16(row_f32[j]);
        }
        TensorSpec spec(
            ttnn::SimpleShape({1, 1, s_pad, D}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
        if (l1_sharded && s_pad == TILE_SZ) {
            return Tensor::from_vector(std::move(emb), spec).to(dev_, get_l1_mc(D));
        }
        return Tensor::from_vector(std::move(emb), spec).to(dev_, ttnn::DRAM_MEMORY_CONFIG);
    }

    static Tensor concat_strips_safe(std::vector<Tensor>& strips) {
        // Hierarchical 8-way concat avoids RISC-V runtime-args overflow on long multi-turn prefills (>512 tokens)
        while (strips.size() > 1) {
            std::vector<Tensor> next;
            next.reserve((strips.size() + 7) / 8);
            for (size_t i = 0; i < strips.size(); i += 8) {
                size_t j = std::min(strips.size(), i + 8);
                if (j - i == 1) {
                    next.push_back(std::move(strips[i]));
                } else {
                    std::vector<Tensor> batch;
                    batch.reserve(j - i);
                    for (size_t k = i; k < j; ++k) batch.push_back(std::move(strips[k]));
                    Tensor merged = ttnn::concat(batch, -2, ttnn::DRAM_MEMORY_CONFIG);
                    for (auto& b : batch) b.deallocate(true);
                    next.push_back(std::move(merged));
                }
            }
            strips = std::move(next);
        }
        return std::move(strips[0]);
    }

    Tensor linear_proj(
        const Tensor& x,
        const Tensor& w,
        const ttnn::DeviceComputeKernelConfig& ccfg,
        bool silu = false,
        bool return_l1_sharded = false,
        const MemoryConfig& out_interleaved_mc = ttnn::L1_MEMORY_CONFIG) {
        auto xsh = x.get_logical_shape();
        auto wsh = w.get_logical_shape();
        uint32_t M = xsh[-2], K = xsh[-1], N = wsh[-1];

        if (M == TILE_SZ) {
            bool in_sh = x.memory_config().is_sharded();
            Tensor x_sh = in_sh ? x : ttnn::interleaved_to_sharded(0, x, get_l1_mc(K), DataType::BFLOAT16);
            Tensor y_sh = ttnn::matmul(
                x_sh, w, false, false, get_l1_mc(N), DataType::BFLOAT16, get_prog_cfg(K, N, silu), std::nullopt, ccfg);
            if (!in_sh) x_sh.deallocate(true);
            if (return_l1_sharded) return y_sh;
            Tensor y_int = ttnn::sharded_to_interleaved(0, y_sh, out_interleaved_mc, DataType::BFLOAT16);
            y_sh.deallocate(true);
            return y_int;
        }

        // Prefill M > 32: on-device 32-row DRAM-sharded strips (zero PCIe!)
        std::vector<Tensor> strips;
        strips.reserve(M / TILE_SZ);
        const std::array<uint32_t, 4> step = {1, 1, 1, 1};
        for (uint32_t r0 = 0; r0 < M; r0 += TILE_SZ) {
            std::array<uint32_t, 4> beg = {0, 0, r0, 0};
            std::array<uint32_t, 4> end = {1, 1, r0 + TILE_SZ, K};
            Tensor x_sl = ttnn::slice(x, tt::stl::Span<const uint32_t>(beg), tt::stl::Span<const uint32_t>(end),
                                      tt::stl::Span<const uint32_t>(step), ttnn::DRAM_MEMORY_CONFIG);
            Tensor x_sh = ttnn::interleaved_to_sharded(0, x_sl, get_l1_mc(K), DataType::BFLOAT16);
            x_sl.deallocate(true);
            Tensor y_sh = ttnn::matmul(
                x_sh, w, false, false, get_l1_mc(N), DataType::BFLOAT16, get_prog_cfg(K, N, silu), std::nullopt, ccfg);
            x_sh.deallocate(true);
            Tensor y_sl = ttnn::sharded_to_interleaved(0, y_sh, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16);
            y_sh.deallocate(true);
            strips.push_back(std::move(y_sl));
        }
        return concat_strips_safe(strips);
    }

    Tensor run_mlp(Tensor& x, const LayerWeights& lw) {
        bool is_dec = (x.get_logical_shape()[-2] == TILE_SZ);
        Tensor x_mlp = ttnn::rms_norm(
            x, gguf->cfg.rms_norm_eps, is_dec ? lw.ffn_norm_l1 : lw.ffn_norm, std::nullopt, std::nullopt,
            is_dec ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG);
        if (is_dec) {
            uint32_t D = x_mlp.get_logical_shape()[-1];
            Tensor x_sh = ttnn::interleaved_to_sharded(0, x_mlp, get_l1_mc(D), DataType::BFLOAT16);
            x_mlp.deallocate(true);
            Tensor gate_sh = linear_proj(x_sh, lw.w_gate, mlp_compute_cfg_, true, true);
            Tensor up_sh = linear_proj(x_sh, lw.w_up, mlp_compute_cfg_, false, true);
            x_sh.deallocate(true);
            Tensor mid_sh = ttnn::multiply(gate_sh, up_sh, std::nullopt, gate_sh.memory_config());
            gate_sh.deallocate(true);
            up_sh.deallocate(true);
            Tensor mlp_out = linear_proj(mid_sh, lw.w_down, mlp_compute_cfg_, false, false, ttnn::L1_MEMORY_CONFIG);
            mid_sh.deallocate(true);
            Tensor out = ttnn::add(x, mlp_out, std::nullopt, ttnn::L1_MEMORY_CONFIG);
            mlp_out.deallocate(true);
            x.deallocate(true);
            return out;
        }
        Tensor gate = linear_proj(x_mlp, lw.w_gate, mlp_compute_cfg_, true, false, ttnn::DRAM_MEMORY_CONFIG);
        Tensor up = linear_proj(x_mlp, lw.w_up, mlp_compute_cfg_, false, false, ttnn::DRAM_MEMORY_CONFIG);
        x_mlp.deallocate(true);
        Tensor mid = ttnn::multiply(gate, up, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
        gate.deallocate(true);
        up.deallocate(true);
        Tensor mlp_out = linear_proj(mid, lw.w_down, mlp_compute_cfg_, false, false, ttnn::DRAM_MEMORY_CONFIG);
        mid.deallocate(true);
        Tensor out = ttnn::add(x, mlp_out, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
        mlp_out.deallocate(true);
        x.deallocate(true);
        return out;
    }

    const Tensor& get_decode_mask(uint32_t kv_pad, uint32_t kv_len) {
        auto key = std::make_pair(kv_pad, kv_len);
        auto it = mask_cache_.find(key);
        if (it != mask_cache_.end()) return it->second;
        if (mask_cache_.size() >= 64) {
            mask_cache_.begin()->second.deallocate(true);
            mask_cache_.erase(mask_cache_.begin());
        }
        std::vector<bfloat16> m(size_t(TILE_SZ) * kv_pad, bfloat16(-1e9f));
        for (uint32_t c = 0; c < kv_len; ++c) m[c] = bfloat16(0.0f);
        for (uint32_t r = 1; r < TILE_SZ; ++r) m[size_t(r) * kv_pad] = bfloat16(0.0f);
        TensorSpec spec(
            ttnn::SimpleShape({1, 1, TILE_SZ, kv_pad}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
        auto [ins, _] = mask_cache_.emplace(key, Tensor::from_vector(std::move(m), spec).to(dev_, ttnn::DRAM_MEMORY_CONFIG));
        return ins->second;
    }

    std::vector<float> run_lm_head_row(const Tensor& x_final, uint32_t row_idx) {
        uint32_t D = x_final.get_logical_shape()[-1];
        bool is_dec = (x_final.get_logical_shape()[-2] == TILE_SZ);
        bool already_sh = x_final.memory_config().is_sharded();
        Tensor x_in = (is_dec && !already_sh)
                          ? ttnn::interleaved_to_sharded(0, x_final, get_l1_mc(D), DataType::BFLOAT16)
                          : x_final;
        const std::array<uint32_t, 4> step = {1, 1, 1, 1};
        std::array<uint32_t, 4> rbeg = {0, 0, row_idx, 0};
        std::array<uint32_t, 4> rend = {1, 1, row_idx + 1, lm_valid_chunk_w_};

        // Pipeline all 8 LM-head chunks asynchronously on Grayskull before reading back (1 flush instead of 8!)
        std::vector<Tensor> row_chunks;
        row_chunks.reserve(lm_head_chunks_.size());
        for (const auto& w_c : lm_head_chunks_) {
            Tensor c_tt = linear_proj(x_in, w_c, lm_compute_cfg_, false, false, ttnn::L1_MEMORY_CONFIG);
            Tensor c_rm = ttnn::untilize(c_tt, ttnn::L1_MEMORY_CONFIG, true, true);
            c_tt.deallocate(true);
            Tensor c_row = ttnn::slice(c_rm, tt::stl::Span<const uint32_t>(rbeg), tt::stl::Span<const uint32_t>(rend),
                                       tt::stl::Span<const uint32_t>(step), ttnn::DRAM_MEMORY_CONFIG);
            c_rm.deallocate(true);
            row_chunks.push_back(std::move(c_row));
        }
        if (is_dec && !already_sh) x_in.deallocate(true);

        std::vector<float> logits;
        logits.reserve(gguf->cfg.vocab_size);
        for (auto& c_row : row_chunks) {
            auto vec = c_row.to_vector<bfloat16>();
            c_row.deallocate(true);
            for (uint32_t j = 0; j < lm_valid_chunk_w_; ++j) {
                logits.push_back(vec[j].to_float());
            }
        }
        return logits;
    }

    std::vector<float> prefill_step(const std::vector<uint32_t>& ids) {
        const auto& cfg = gguf->cfg;
        uint32_t seq_len = static_cast<uint32_t>(ids.size());
        uint32_t s_pad = round_up_tile(seq_len);
        Tensor x = embed_tokens_to_dev(ids, s_pad);

        const std::array<uint32_t, 4> step = {1, 1, 1, 1};
        std::array<uint32_t, 4> cbeg = {0, 0, 0, 0};
        std::array<uint32_t, 4> cend = {1, 1, s_pad, cfg.head_dim};
        Tensor cos_sl = ttnn::slice(*cos_tt_, tt::stl::Span<const uint32_t>(cbeg), tt::stl::Span<const uint32_t>(cend),
                                    tt::stl::Span<const uint32_t>(step), ttnn::DRAM_MEMORY_CONFIG);
        Tensor sin_sl = ttnn::slice(*sin_tt_, tt::stl::Span<const uint32_t>(cbeg), tt::stl::Span<const uint32_t>(cend),
                                    tt::stl::Span<const uint32_t>(step), ttnn::DRAM_MEMORY_CONFIG);

        for (uint32_t idx = 0; idx < cfg.num_layers; ++idx) {
            const auto& lw = layers_[idx];
            Tensor x_norm = ttnn::rms_norm(x, cfg.rms_norm_eps, lw.attn_norm, std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            Tensor qkv = linear_proj(x_norm, lw.w_qkv, attn_compute_cfg_, false, false, ttnn::DRAM_MEMORY_CONFIG);
            x_norm.deallocate(true);
            if (lw.b_qkv) {
                Tensor qb = ttnn::add(qkv, *lw.b_qkv, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                qkv.deallocate(true);
                qkv = std::move(qb);
            }
            auto [q, k, v] = ttnn::experimental::nlp_create_qkv_heads(
                qkv, std::nullopt, cfg.num_attention_heads, cfg.num_kv_heads, false, ttnn::DRAM_MEMORY_CONFIG);
            qkv.deallocate(true);

            if (cfg.has_qk_norm) {
                Tensor qn = ttnn::rms_norm(q, cfg.rms_norm_eps, *lw.q_norm, std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                q.deallocate(true);
                q = std::move(qn);
                Tensor kn = ttnn::rms_norm(k, cfg.rms_norm_eps, *lw.k_norm, std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                k.deallocate(true);
                k = std::move(kn);
            }
            Tensor q_r = ttnn::experimental::rotary_embedding(q, cos_sl, sin_sl, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            q.deallocate(true);
            Tensor k_r = ttnn::experimental::rotary_embedding(k, cos_sl, sin_sl, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            k.deallocate(true);

            ttnn::fill_cache(k_caches_[idx], k_r, 0);
            ttnn::fill_cache(v_caches_[idx], v, 0);

            std::optional<ttnn::operations::transformer::SDPAProgramConfig> sdpa_pcfg = std::nullopt;
            if (!is_deepseek_) {
                uint32_t sdpa_chunk = (s_pad % 128 == 0) ? 128u : ((s_pad % 64 == 0) ? 64u : 32u);
                sdpa_pcfg = ttnn::operations::transformer::SDPAProgramConfig{
                    .compute_with_storage_grid_size = grid_coord_,
                    .sub_core_grids = std::nullopt,
                    .q_chunk_size = sdpa_chunk,
                    .k_chunk_size = sdpa_chunk,
                    .exp_approx_mode = false,
                };
            }
            Tensor attn = ttnn::transformer::scaled_dot_product_attention(
                q_r, k_r, v, std::nullopt, true, attn_scale_, ttnn::DRAM_MEMORY_CONFIG, sdpa_pcfg, sdpa_compute_cfg_);
            q_r.deallocate(true);
            k_r.deallocate(true);
            v.deallocate(true);

            Tensor attn_cat = ttnn::experimental::nlp_concat_heads(attn, ttnn::DRAM_MEMORY_CONFIG);
            attn.deallocate(true);
            Tensor attn_proj = linear_proj(attn_cat, lw.w_o, attn_compute_cfg_, false, false, ttnn::DRAM_MEMORY_CONFIG);
            attn_cat.deallocate(true);
            Tensor x_res = ttnn::add(x, attn_proj, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            attn_proj.deallocate(true);
            x.deallocate(true);
            x = run_mlp(x_res, lw);
        }
        cos_sl.deallocate(true);
        sin_sl.deallocate(true);

        Tensor x_final = ttnn::rms_norm(x, cfg.rms_norm_eps, *final_norm_w_, std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
        x.deallocate(true);

        uint32_t last_idx = seq_len - 1;
        uint32_t tile_start = (last_idx / TILE_SZ) * TILE_SZ;
        uint32_t off_in_tile = last_idx - tile_start;
        if (s_pad > TILE_SZ) {
            std::array<uint32_t, 4> lbeg = {0, 0, tile_start, 0};
            std::array<uint32_t, 4> lend = {1, 1, tile_start + TILE_SZ, cfg.hidden_size};
            Tensor x_last = ttnn::slice(x_final, tt::stl::Span<const uint32_t>(lbeg), tt::stl::Span<const uint32_t>(lend),
                                        tt::stl::Span<const uint32_t>(step), ttnn::DRAM_MEMORY_CONFIG);
            x_final.deallocate(true);
            auto logits = run_lm_head_row(x_last, off_in_tile);
            x_last.deallocate(true);
            return logits;
        }
        auto logits = run_lm_head_row(x_final, off_in_tile);
        x_final.deallocate(true);
        return logits;
    }

    Tensor safe_scale_mask_softmax(Tensor& scores, float scale, const Tensor& mask, const MemoryConfig& mc) {
        Tensor s = ttnn::multiply(scores, scale, std::nullopt, mc);
        scores.deallocate(true);
        Tensor s2 = ttnn::add(s, mask, std::nullopt, mc);
        s.deallocate(true);
        Tensor probs = ttnn::softmax(s2, -1, mc, std::nullopt, true);
        s2.deallocate(true);
        return probs;
    }

    static uint32_t kv_bucket(uint32_t kv_len, uint32_t max_seq) {
        uint32_t b = 64;
        while (b < kv_len && b < max_seq) b <<= 1;
        return std::min(b, max_seq);
    }

    std::vector<float> decode_one_token(uint32_t tok_id, uint32_t cur_pos) {
        using clk = std::chrono::steady_clock;
        auto sync_now = [&]() {
            if (profile_stages_) tt::tt_metal::Finish(dev_->command_queue());
            return clk::now();
        };
        auto ms_diff = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

        const auto& cfg = gguf->cfg;
        uint32_t kv_len = cur_pos + 1;
        uint32_t kv_pad = kv_bucket(kv_len, max_seq_len);

        auto t0 = sync_now();
        // Decode activations live in Tensix L1 SRAM (interleaved across all cores + 16-core WIDTH_SHARDED SwiGLU)
        // Note: Grayskull v0.55.0 2D-grid sharded layernorm (use_two_stage_reduce with block_ht=1 on 8x2) hits a NOC
        // semaphore deadlock, so decode RMSNorm runs L1-interleaved with ROW_MAJOR L1-SRAM norm weights (~3.4 KiB/core).
        Tensor x = embed_tokens_to_dev({tok_id}, TILE_SZ, false);
        const Tensor& decode_mask = get_decode_mask(kv_pad, kv_len);
        auto t1 = sync_now();

        double ms_emb = ms_diff(t0, t1);
        double ms_qkv = 0, ms_kvupd = 0, ms_attn = 0, ms_o = 0, ms_mlp = 0;

        const std::array<uint32_t, 4> step = {1, 1, 1, 1};
        std::array<uint32_t, 4> kbeg = {0, 0, 0, 0};
        std::array<uint32_t, 4> kend = {1, cfg.num_kv_heads, kv_pad, cfg.head_dim};
        const auto& qk_cfg = is_deepseek_ ? attn_hifi4_cfg_ : attn_compute_cfg_;
        const MemoryConfig& attn_mc = (kv_pad <= L1_ATTN_MAX_KV_PAD) ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;

        for (uint32_t idx = 0; idx < cfg.num_layers; ++idx) {
            const auto& lw = layers_[idx];
            auto ta = sync_now();
            Tensor x_norm = ttnn::rms_norm(
                x, cfg.rms_norm_eps, lw.attn_norm_l1, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG);
            Tensor qkv = linear_proj(x_norm, lw.w_qkv, attn_compute_cfg_, false, false, ttnn::L1_MEMORY_CONFIG);
            x_norm.deallocate(true);
            if (lw.b_qkv) {
                Tensor qb = ttnn::add(qkv, *lw.b_qkv, std::nullopt, ttnn::L1_MEMORY_CONFIG);
                qkv.deallocate(true);
                qkv = std::move(qb);
            }
            auto [q, k, v] = ttnn::experimental::nlp_create_qkv_heads(
                qkv, std::nullopt, cfg.num_attention_heads, cfg.num_kv_heads, false, ttnn::L1_MEMORY_CONFIG);
            qkv.deallocate(true);

            if (cfg.has_qk_norm) {
                Tensor qn = ttnn::rms_norm(q, cfg.rms_norm_eps, *lw.q_norm, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG);
                q.deallocate(true);
                q = std::move(qn);
                Tensor kn = ttnn::rms_norm(k, cfg.rms_norm_eps, *lw.k_norm, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG);
                k.deallocate(true);
                k = std::move(kn);
            }
            Tensor q_r = ttnn::experimental::rotary_embedding(q, *cos_tt_, *sin_tt_, cur_pos, ttnn::L1_MEMORY_CONFIG);
            q.deallocate(true);
            Tensor k_r = ttnn::experimental::rotary_embedding(k, *cos_tt_, *sin_tt_, cur_pos, ttnn::L1_MEMORY_CONFIG);
            k.deallocate(true);
            auto tb = sync_now();

            ttnn::update_cache(k_caches_[idx], k_r, cur_pos, 0u);
            k_r.deallocate(true);
            ttnn::update_cache(v_caches_[idx], v, cur_pos, 0u);
            v.deallocate(true);
            auto tc = sync_now();

            Tensor k_sl = ttnn::slice(k_caches_[idx], tt::stl::Span<const uint32_t>(kbeg), tt::stl::Span<const uint32_t>(kend),
                                      tt::stl::Span<const uint32_t>(step), attn_mc);
            Tensor k_rep = ttnn::repeat_interleave(k_sl, kv_groups_, 1, attn_mc);
            k_sl.deallocate(true);

            Tensor scores = ttnn::matmul(
                q_r, k_rep, false, true, attn_mc, DataType::BFLOAT16,
                std::nullopt, std::nullopt, qk_cfg);
            q_r.deallocate(true);
            k_rep.deallocate(true);

            Tensor probs = is_deepseek_
                               ? safe_scale_mask_softmax(scores, attn_scale_, decode_mask, attn_mc)
                               : ttnn::scale_mask_softmax_in_place(scores, attn_scale_, decode_mask);

            Tensor v_sl = ttnn::slice(v_caches_[idx], tt::stl::Span<const uint32_t>(kbeg), tt::stl::Span<const uint32_t>(kend),
                                      tt::stl::Span<const uint32_t>(step), attn_mc);
            Tensor v_rep = ttnn::repeat_interleave(v_sl, kv_groups_, 1, attn_mc);
            v_sl.deallocate(true);

            Tensor attn = ttnn::matmul(
                probs, v_rep, false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16,
                std::nullopt, std::nullopt, qk_cfg);
            probs.deallocate(true);
            v_rep.deallocate(true);
            auto td = sync_now();

            Tensor attn_cat = ttnn::experimental::nlp_concat_heads(attn, ttnn::L1_MEMORY_CONFIG);
            attn.deallocate(true);
            Tensor attn_proj = linear_proj(attn_cat, lw.w_o, attn_compute_cfg_, false, false, ttnn::L1_MEMORY_CONFIG);
            attn_cat.deallocate(true);
            Tensor x_res = ttnn::add(x, attn_proj, std::nullopt, ttnn::L1_MEMORY_CONFIG);
            attn_proj.deallocate(true);
            x.deallocate(true);
            auto te = sync_now();
            x = run_mlp(x_res, lw);
            auto tf = sync_now();

            if (profile_stages_) {
                ms_qkv += ms_diff(ta, tb);
                ms_kvupd += ms_diff(tb, tc);
                ms_attn += ms_diff(tc, td);
                ms_o += ms_diff(td, te);
                ms_mlp += ms_diff(te, tf);
            }
        }

        auto t_lm0 = sync_now();
        Tensor x_final = ttnn::rms_norm(
            x, cfg.rms_norm_eps, *final_norm_l1_, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG);
        x.deallocate(true);
        auto logits = run_lm_head_row(x_final, 0);
        x_final.deallocate(true);
        auto t_lm1 = sync_now();
        if (profile_stages_) {
            double ms_lm = ms_diff(t_lm0, t_lm1);
            std::fprintf(stderr,
                         "[GS_PROFILE pos=%u kv_pad=%u sharded=%u inter=%u] emb=%.2f qkv=%.2f kvupd=%.2f attn=%.2f o=%.2f mlp=%.2f lm=%.2f TOTAL=%.2f ms\n",
                         cur_pos, kv_pad, sharded_weights_loaded_, interleaved_weights_loaded_,
                         ms_emb, ms_qkv, ms_kvupd, ms_attn, ms_o, ms_mlp, ms_lm,
                         ms_emb + ms_qkv + ms_kvupd + ms_attn + ms_o + ms_mlp + ms_lm);
        }
        return logits;
    }

    void warmup_program_cache() {
        bool saved_prof = profile_stages_;
        profile_stages_ = false;
        // Pre-compile common prefill (32, 64) and decode KV buckets (64, 128, 256)
        // so Turn 1 streams immediately at full steady-state speed with zero mid-reply stalls!
        (void)prefill_step({1});
        if (max_seq_len >= 64) {
            std::vector<uint32_t> p64(40, 1);
            (void)prefill_step(p64);
        }
        (void)decode_one_token(1, 1);
        if (max_seq_len >= 128) (void)decode_one_token(1, 64);
        if (max_seq_len >= 256) (void)decode_one_token(1, 128);
        profile_stages_ = saved_prof;
    }

    static uint32_t sample_logits(
        std::vector<float>& logits, float temperature, int top_k, float top_p, std::mt19937& rng) {
        if (temperature <= 1e-5f) {
            return static_cast<uint32_t>(
                std::max_element(logits.begin(), logits.end()) - logits.begin());
        }
        const size_t V = logits.size();
        std::vector<uint32_t> idx(V);
        std::iota(idx.begin(), idx.end(), 0u);
        size_t k = (top_k > 0 && static_cast<size_t>(top_k) < V) ? static_cast<size_t>(top_k) : V;
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                         [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        idx.resize(k);
        std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });

        float max_l = logits[idx[0]];
        std::vector<float> probs(k);
        float sum = 0.0f;
        for (size_t i = 0; i < k; ++i) {
            probs[i] = std::exp((logits[idx[i]] - max_l) / temperature);
            sum += probs[i];
        }
        float cum = 0.0f;
        size_t keep = k;
        for (size_t i = 0; i < k; ++i) {
            probs[i] /= sum;
            cum += probs[i];
            if (cum >= top_p && i > 0) {
                keep = i + 1;
                break;
            }
        }
        std::discrete_distribution<size_t> dist(probs.begin(), probs.begin() + keep);
        return idx[dist(rng)];
    }
};

}  // namespace gs_cpp
