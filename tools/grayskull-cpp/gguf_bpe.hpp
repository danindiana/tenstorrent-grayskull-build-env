#pragma once
// Pure C++20 GGUF v3 binary parser, on-demand row dequantizer (F32/F16/BF16/Q8_0/Q4_K/Q6_K),
// and exact Qwen3 / DeepSeek-R1 (Qwen2) Byte-Level BPE tokenizer. Zero Python dependencies.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace gs_cpp {

struct ModelConfig {
    std::string architecture;  // "qwen3" or "qwen2"
    uint32_t num_layers = 0;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_attention_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 128;
    uint32_t vocab_size = 0;
    uint32_t max_position_embeddings = 40960;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    bool has_qk_norm = false;
    bool has_qkv_bias = false;
    uint32_t bos_token_id = 151643;
    uint32_t eos_token_id = 151645;
    bool add_bos_token = false;
};

struct GGUFTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type = 0;
    uint64_t offset = 0;
};

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float out;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline uint16_t fp32_to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    // Round to nearest even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

inline std::string resolve_ollama_gguf_path(
    const std::string& model_spec,
    const std::string& ollama_root = "/usr/share/ollama/.ollama/models") {
    namespace fs = std::filesystem;
    if (fs::is_regular_file(model_spec)) {
        return model_spec;
    }
    std::string repo = model_spec;
    std::string tag = "latest";
    auto colon = model_spec.find(':');
    if (colon != std::string::npos) {
        repo = model_spec.substr(0, colon);
        tag = model_spec.substr(colon + 1);
    }
    fs::path manifest_path = fs::path(ollama_root) / "manifests" / "registry.ollama.ai" / "library" / repo / tag;
    if (!fs::is_regular_file(manifest_path)) {
        throw std::runtime_error("Cannot find Ollama manifest or local GGUF for '" + model_spec +
                                 "' at " + manifest_path.string());
    }
    std::ifstream mf(manifest_path);
    nlohmann::json j = nlohmann::json::parse(mf);
    for (const auto& layer : j.at("layers")) {
        if (layer.value("mediaType", "") == "application/vnd.ollama.image.model") {
            std::string digest = layer.at("digest").get<std::string>();
            std::replace(digest.begin(), digest.end(), ':', '-');
            fs::path blob = fs::path(ollama_root) / "blobs" / digest;
            if (!fs::is_regular_file(blob)) {
                throw std::runtime_error("Missing Ollama GGUF blob: " + blob.string());
            }
            return blob.string();
        }
    }
    throw std::runtime_error("No model weight layer found in manifest " + manifest_path.string());
}

// ---------------------------------------------------------------------------
// Memory-Mapped GGUF v3 Reader + On-Demand Row Dequantizer
// ---------------------------------------------------------------------------
class GGUFFile {
public:
    std::string path;
    ModelConfig cfg;
    std::vector<std::string> vocab_tokens;
    std::vector<std::string> bpe_merges;
    std::vector<int32_t> token_types;
    std::unordered_map<std::string, GGUFTensorInfo> tensors;
    uint64_t data_offset = 0;

    explicit GGUFFile(const std::string& gguf_path) : path(gguf_path) {
        fd_ = ::open(gguf_path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open GGUF file: " + gguf_path);
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            ::close(fd_);
            throw std::runtime_error("fstat failed on: " + gguf_path);
        }
        size_ = static_cast<size_t>(st.st_size);
        base_ = static_cast<const uint8_t*>(::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (base_ == MAP_FAILED) {
            ::close(fd_);
            throw std::runtime_error("mmap failed on: " + gguf_path);
        }
        parse_header();
    }

    ~GGUFFile() {
        if (base_ && base_ != MAP_FAILED) {
            ::munmap(const_cast<uint8_t*>(base_), size_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    // Dequantize a single row `row_idx` of a 2D tensor [gguf_cols, gguf_rows] into float32
    void dequantize_row_f32(const std::string& tensor_name, uint32_t row_idx, float* dst) const {
        const auto& ti = tensors.at(tensor_name);
        const uint32_t cols = static_cast<uint32_t>(ti.dims[0]);
        const uint8_t* base_ptr = base_ + data_offset + ti.offset;
        switch (ti.ggml_type) {
            case 0: {  // F32
                const float* src = reinterpret_cast<const float*>(base_ptr + size_t(row_idx) * cols * 4);
                std::memcpy(dst, src, size_t(cols) * sizeof(float));
                return;
            }
            case 1: {  // F16
                const uint16_t* src = reinterpret_cast<const uint16_t*>(base_ptr + size_t(row_idx) * cols * 2);
                for (uint32_t i = 0; i < cols; ++i) dst[i] = fp16_to_fp32(src[i]);
                return;
            }
            case 30: {  // BF16
                const uint16_t* src = reinterpret_cast<const uint16_t*>(base_ptr + size_t(row_idx) * cols * 2);
                for (uint32_t i = 0; i < cols; ++i) dst[i] = bf16_to_fp32(src[i]);
                return;
            }
            case 8: {  // Q8_0 (block=32, 34 bytes/block: fp16 d + 32 int8)
                const size_t nblk = cols / 32;
                const uint8_t* row_ptr = base_ptr + size_t(row_idx) * nblk * 34;
                for (size_t b = 0; b < nblk; ++b) {
                    const uint8_t* p = row_ptr + b * 34;
                    uint16_t dh;
                    std::memcpy(&dh, p, 2);
                    float d = fp16_to_fp32(dh);
                    const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
                    for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * float(qs[i]);
                }
                return;
            }
            case 12: {  // Q4_K (superblock=256, 144 bytes/block)
                const size_t nblk = cols / 256;
                const uint8_t* row_ptr = base_ptr + size_t(row_idx) * nblk * 144;
                for (size_t b = 0; b < nblk; ++b) {
                    dequant_q4_k_block(row_ptr + b * 144, dst + b * 256);
                }
                return;
            }
            case 14: {  // Q6_K (superblock=256, 210 bytes/block)
                const size_t nblk = cols / 256;
                const uint8_t* row_ptr = base_ptr + size_t(row_idx) * nblk * 210;
                for (size_t b = 0; b < nblk; ++b) {
                    dequant_q6_k_block(row_ptr + b * 210, dst + b * 256);
                }
                return;
            }
            default:
                throw std::runtime_error("Unsupported GGML type " + std::to_string(ti.ggml_type) +
                                         " for tensor " + tensor_name);
        }
    }

private:
    int fd_ = -1;
    size_t size_ = 0;
    const uint8_t* base_ = nullptr;
    size_t pos_ = 0;

    template <typename T>
    T rd() {
        if (pos_ + sizeof(T) > size_) throw std::runtime_error("GGUF EOF");
        T val;
        std::memcpy(&val, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return val;
    }

    std::string rd_str() {
        uint64_t len = rd<uint64_t>();
        if (pos_ + len > size_) throw std::runtime_error("GGUF string EOF");
        std::string s(reinterpret_cast<const char*>(base_ + pos_), static_cast<size_t>(len));
        pos_ += static_cast<size_t>(len);
        return s;
    }

    void skip_val(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: pos_ += 1; break;
            case 2: case 3: pos_ += 2; break;
            case 4: case 5: case 6: pos_ += 4; break;
            case 10: case 11: case 12: pos_ += 8; break;
            case 8: { uint64_t n = rd<uint64_t>(); pos_ += n; break; }
            case 9: {
                uint32_t et = rd<uint32_t>();
                uint64_t cnt = rd<uint64_t>();
                for (uint64_t i = 0; i < cnt; ++i) skip_val(et);
                break;
            }
            default: throw std::runtime_error("Unknown GGUF value type: " + std::to_string(vtype));
        }
    }

    uint64_t rd_uint_any(uint32_t vtype) {
        switch (vtype) {
            case 0: return rd<uint8_t>();
            case 1: return static_cast<uint64_t>(rd<int8_t>());
            case 2: return rd<uint16_t>();
            case 3: return static_cast<uint64_t>(rd<int16_t>());
            case 4: return rd<uint32_t>();
            case 5: return static_cast<uint64_t>(rd<int32_t>());
            case 10: return rd<uint64_t>();
            case 11: return static_cast<uint64_t>(rd<int64_t>());
            default: skip_val(vtype); return 0;
        }
    }

    float rd_float_any(uint32_t vtype) {
        if (vtype == 6) return rd<float>();
        if (vtype == 12) return static_cast<float>(rd<double>());
        return static_cast<float>(rd_uint_any(vtype));
    }

    static void dequant_q4_k_block(const uint8_t* p, float* out) {
        uint16_t dh, dminh;
        std::memcpy(&dh, p, 2);
        std::memcpy(&dminh, p + 2, 2);
        float d = fp16_to_fp32(dh);
        float dmin = fp16_to_fp32(dminh);
        const uint8_t* sc = p + 4;   // 12 bytes
        const uint8_t* qs = p + 16;  // 128 bytes
        auto get_scale_min = [&](int j, uint8_t& s_out, uint8_t& m_out) {
            if (j < 4) {
                s_out = sc[j] & 63;
                m_out = sc[j + 4] & 63;
            } else {
                s_out = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
                m_out = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            }
        };
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s1, m1, s2, m2;
            get_scale_min(is, s1, m1);
            get_scale_min(is + 1, s2, m2);
            float d1 = d * s1, min1 = dmin * m1;
            float d2 = d * s2, min2 = dmin * m2;
            const uint8_t* q = qs + (j / 2);
            for (int l = 0; l < 32; ++l) out[j + l] = d1 * float(q[l] & 0x0F) - min1;
            for (int l = 0; l < 32; ++l) out[j + 32 + l] = d2 * float(q[l] >> 4) - min2;
            is += 2;
        }
    }

    static void dequant_q6_k_block(const uint8_t* p, float* out) {
        const uint8_t* ql = p;          // 128 bytes
        const uint8_t* qh = p + 128;    // 64 bytes
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);  // 16 bytes
        uint16_t dh;
        std::memcpy(&dh, p + 208, 2);
        float d = fp16_to_fp32(dh);
        for (int n = 0; n < 256; n += 128) {
            const uint8_t* qlp = ql + (n / 2);
            const uint8_t* qhp = qh + (n / 4);
            const int8_t* scp = sc + (n / 16);
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = int8_t((qlp[l] & 0x0F) | (((qhp[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = int8_t((qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = int8_t((qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = int8_t((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4)) - 32;
                out[n + l + 0] = d * scp[is + 0] * q1;
                out[n + l + 32] = d * scp[is + 2] * q2;
                out[n + l + 64] = d * scp[is + 4] * q3;
                out[n + l + 96] = d * scp[is + 6] * q4;
            }
        }
    }

    void parse_header() {
        if (size_ < 24 || std::memcmp(base_, "GGUF", 4) != 0) {
            throw std::runtime_error("Invalid GGUF magic in " + path);
        }
        pos_ = 4;
        uint32_t version = rd<uint32_t>();
        if (version < 2 || version > 3) {
            throw std::runtime_error("Unsupported GGUF version: " + std::to_string(version));
        }
        uint64_t n_tensors = rd<uint64_t>();
        uint64_t n_kv = rd<uint64_t>();
        uint64_t alignment = 32;

        std::unordered_map<std::string, uint64_t> uint_kv;
        std::unordered_map<std::string, float> flt_kv;
        std::unordered_map<std::string, bool> bool_kv;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = rd_str();
            uint32_t vtype = rd<uint32_t>();
            if (key == "general.architecture" && vtype == 8) {
                cfg.architecture = rd_str();
            } else if (key == "general.alignment") {
                alignment = rd_uint_any(vtype);
            } else if (key == "tokenizer.ggml.tokens" && vtype == 9) {
                uint32_t et = rd<uint32_t>();
                uint64_t cnt = rd<uint64_t>();
                vocab_tokens.reserve(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) vocab_tokens.push_back(rd_str());
                (void)et;
            } else if (key == "tokenizer.ggml.merges" && vtype == 9) {
                uint32_t et = rd<uint32_t>();
                uint64_t cnt = rd<uint64_t>();
                bpe_merges.reserve(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) bpe_merges.push_back(rd_str());
                (void)et;
            } else if (key == "tokenizer.ggml.token_type" && vtype == 9) {
                uint32_t et = rd<uint32_t>();
                uint64_t cnt = rd<uint64_t>();
                token_types.reserve(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) token_types.push_back(static_cast<int32_t>(rd_uint_any(et)));
            } else if (vtype == 7) {
                bool_kv[key] = (rd<uint8_t>() != 0);
            } else if (vtype == 6 || vtype == 12) {
                flt_kv[key] = rd_float_any(vtype);
            } else if (vtype <= 5 || vtype == 10 || vtype == 11) {
                uint_kv[key] = rd_uint_any(vtype);
            } else {
                skip_val(vtype);
            }
        }

        const std::string& a = cfg.architecture;
        cfg.num_layers = static_cast<uint32_t>(uint_kv[a + ".block_count"]);
        cfg.hidden_size = static_cast<uint32_t>(uint_kv[a + ".embedding_length"]);
        cfg.intermediate_size = static_cast<uint32_t>(uint_kv[a + ".feed_forward_length"]);
        cfg.num_attention_heads = static_cast<uint32_t>(uint_kv[a + ".attention.head_count"]);
        cfg.num_kv_heads = static_cast<uint32_t>(uint_kv[a + ".attention.head_count_kv"]);
        if (uint_kv.count(a + ".attention.key_length")) {
            cfg.head_dim = static_cast<uint32_t>(uint_kv[a + ".attention.key_length"]);
        } else if (cfg.num_attention_heads > 0) {
            cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
        }
        if (uint_kv.count(a + ".context_length")) {
            cfg.max_position_embeddings = static_cast<uint32_t>(uint_kv[a + ".context_length"]);
        }
        if (flt_kv.count(a + ".attention.layer_norm_rms_epsilon")) {
            cfg.rms_norm_eps = flt_kv[a + ".attention.layer_norm_rms_epsilon"];
        }
        if (flt_kv.count(a + ".rope.freq_base")) {
            cfg.rope_theta = flt_kv[a + ".rope.freq_base"];
        }
        if (uint_kv.count("tokenizer.ggml.bos_token_id")) {
            cfg.bos_token_id = static_cast<uint32_t>(uint_kv["tokenizer.ggml.bos_token_id"]);
        }
        if (uint_kv.count("tokenizer.ggml.eos_token_id")) {
            cfg.eos_token_id = static_cast<uint32_t>(uint_kv["tokenizer.ggml.eos_token_id"]);
        }
        if (bool_kv.count("tokenizer.ggml.add_bos_token")) {
            cfg.add_bos_token = bool_kv["tokenizer.ggml.add_bos_token"];
        }
        cfg.vocab_size = static_cast<uint32_t>(vocab_tokens.size());
        cfg.has_qk_norm = (a == "qwen3");

        for (uint64_t i = 0; i < n_tensors; ++i) {
            GGUFTensorInfo ti;
            ti.name = rd_str();
            uint32_t nd = rd<uint32_t>();
            ti.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) ti.dims[d] = rd<uint64_t>();
            ti.ggml_type = rd<uint32_t>();
            ti.offset = rd<uint64_t>();
            if (ti.name == "blk.0.attn_q.bias") cfg.has_qkv_bias = true;
            tensors[ti.name] = std::move(ti);
        }
        data_offset = ((pos_ + alignment - 1) / alignment) * alignment;
    }
};

// ---------------------------------------------------------------------------
// Pure C++20 Byte-Level BPE Tokenizer (Qwen3 ChatML + DeepSeek-R1 Templates)
// ---------------------------------------------------------------------------
struct ChatMessage {
    std::string role;
    std::string content;
};

class BPETokenizer {
public:
    bool is_deepseek = false;
    uint32_t bos_id = 151643;
    uint32_t eos_id = 151645;
    bool add_bos = false;
    std::unordered_set<uint32_t> stop_ids;

    explicit BPETokenizer(const GGUFFile& gguf) {
        is_deepseek = (gguf.cfg.architecture == "qwen2");
        bos_id = gguf.cfg.bos_token_id;
        eos_id = gguf.cfg.eos_token_id;
        add_bos = gguf.cfg.add_bos_token || is_deepseek;

        build_byte_tables();
        id_to_tok_ = gguf.vocab_tokens;
        tok_to_id_.reserve(id_to_tok_.size() * 2);
        for (uint32_t i = 0; i < id_to_tok_.size(); ++i) {
            tok_to_id_[id_to_tok_[i]] = i;
        }
        bpe_ranks_.reserve(gguf.bpe_merges.size() * 2);
        for (uint32_t r = 0; r < gguf.bpe_merges.size(); ++r) {
            bpe_ranks_[gguf.bpe_merges[r]] = r;
        }

        // Collect special tokens for exact-match splitting prior to BPE
        for (uint32_t i = 0; i < id_to_tok_.size(); ++i) {
            bool is_spec = false;
            if (i < gguf.token_types.size() && (gguf.token_types[i] == 3 || gguf.token_types[i] == 4)) {
                is_spec = true;
            }
            const auto& s = id_to_tok_[i];
            if (s == "<|im_start|>" || s == "<|im_end|>" || s == "<|endoftext|>" ||
                s == "<think>" || s == "</think>" ||
                s == "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>" ||
                s == "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>" ||
                s == "<\xEF\xBD\x9CUser\xEF\xBD\x9C>" ||
                s == "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>") {
                is_spec = true;
            }
            if (is_spec && !s.empty()) {
                special_tokens_.push_back({s, i});
            }
        }
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        stop_ids.insert(eos_id);
        for (const char* st : {"<|im_end|>", "<|endoftext|>",
                               "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"}) {
            auto it = tok_to_id_.find(st);
            if (it != tok_to_id_.end()) stop_ids.insert(it->second);
        }
    }

    std::string format_chat(
        const std::vector<ChatMessage>& messages,
        bool add_generation_prompt = true,
        int enable_thinking = -1 /* -1=auto, 0=off, 1=on */) const {
        if (is_deepseek) {
            const std::string ds_bos = "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
            const std::string ds_eos = "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
            const std::string ds_usr = "<\xEF\xBD\x9CUser\xEF\xBD\x9C>";
            const std::string ds_asst = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
            std::string sys_prompt;
            std::vector<ChatMessage> non_sys;
            for (const auto& m : messages) {
                if (m.role == "system") sys_prompt = m.content;
                else non_sys.push_back(m);
            }
            std::string out;
            if (add_bos) out += ds_bos;
            out += sys_prompt;
            for (size_t i = 0; i < non_sys.size(); ++i) {
                bool is_last = (i + 1 == non_sys.size());
                if (non_sys[i].role == "assistant") {
                    std::string c = non_sys[i].content;
                    auto end_pos = c.rfind("</think>");
                    if (end_pos != std::string::npos) c = c.substr(end_pos + 8);
                    out += ds_asst + c;
                    if (!is_last) out += ds_eos;
                } else {
                    out += ds_usr + non_sys[i].content;
                }
            }
            if (add_generation_prompt && (non_sys.empty() || non_sys.back().role != "assistant")) {
                out += ds_asst;
                if (enable_thinking == 1) out += "<think>\n";
                else if (enable_thinking == 0) out += "<think>\n\n</think>\n\n";
            }
            return out;
        }
        // Qwen3 ChatML (strip prior <think>...</think> blocks on historical assistant turns)
        std::string out;
        for (size_t i = 0; i < messages.size(); ++i) {
            std::string content = messages[i].content;
            if (messages[i].role == "assistant") {
                auto end_pos = content.rfind("</think>");
                if (end_pos != std::string::npos) {
                    content = content.substr(end_pos + 8);
                    auto first = content.find_first_not_of(" \t\r\n");
                    if (first != std::string::npos) content = content.substr(first);
                }
            }
            out += "<|im_start|>" + messages[i].role + "\n" + content + "<|im_end|>\n";
        }
        if (add_generation_prompt) {
            out += "<|im_start|>assistant\n";
            if (enable_thinking == 0) out += "<think>\n\n</think>\n\n";
        }
        return out;
    }

    std::vector<uint32_t> encode(const std::string& text) const {
        std::vector<uint32_t> ids;
        size_t pos = 0;
        const size_t n = text.size();
        while (pos < n) {
            // Check special token match at pos
            bool matched_special = false;
            for (const auto& [st, sid] : special_tokens_) {
                if (pos + st.size() <= n && text.compare(pos, st.size(), st) == 0) {
                    ids.push_back(sid);
                    pos += st.size();
                    matched_special = true;
                    break;
                }
            }
            if (matched_special) continue;

            // Find next special token boundary
            size_t next_spec = n;
            for (const auto& [st, _] : special_tokens_) {
                auto found = text.find(st, pos);
                if (found != std::string::npos && found < next_spec) next_spec = found;
            }
            encode_chunk(text.substr(pos, next_spec - pos), ids);
            pos = next_spec;
        }
        return ids;
    }

    std::string decode(const std::vector<uint32_t>& ids) const {
        std::string out;
        for (uint32_t id : ids) {
            if (id >= id_to_tok_.size()) continue;
            const std::string& tok = id_to_tok_[id];
            // Emit known special tokens verbatim
            if (!tok.empty() && tok.front() == '<' && tok.back() == '>') {
                out += tok;
                continue;
            }
            // Decode GPT-2 byte-unicode UTF-8 codepoints back to raw bytes
            size_t i = 0;
            while (i < tok.size()) {
                uint32_t cp = 0;
                size_t len = decode_utf8_cp(tok, i, cp);
                auto it = unicode_to_byte_.find(cp);
                if (it != unicode_to_byte_.end()) {
                    out.push_back(static_cast<char>(it->second));
                } else {
                    out.append(tok, i, len);
                }
                i += len;
            }
        }
        return out;
    }

private:
    std::vector<std::string> id_to_tok_;
    std::unordered_map<std::string, uint32_t> tok_to_id_;
    std::unordered_map<std::string, uint32_t> bpe_ranks_;
    std::vector<std::pair<std::string, uint32_t>> special_tokens_;
    std::array<std::string, 256> byte_to_unicode_;
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;

    static std::string encode_utf8_cp(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back(char(cp));
        } else if (cp < 0x800) {
            s.push_back(char(0xC0 | (cp >> 6)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(char(0xE0 | (cp >> 12)));
            s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    static size_t decode_utf8_cp(const std::string& s, size_t i, uint32_t& cp) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        if (c < 0x80) { cp = c; return 1; }
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
            return 2;
        }
        if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
            return 3;
        }
        cp = c;
        return 1;
    }

    void build_byte_tables() {
        std::vector<bool> keep(256, false);
        for (int b = 33; b <= 126; ++b) keep[b] = true;
        for (int b = 161; b <= 172; ++b) keep[b] = true;
        for (int b = 174; b <= 255; ++b) keep[b] = true;
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = keep[b] ? uint32_t(b) : (256u + n++);
            byte_to_unicode_[b] = encode_utf8_cp(cp);
            unicode_to_byte_[cp] = uint8_t(b);
        }
    }

    static bool is_ascii_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
    static bool is_ascii_digit(unsigned char c) { return c >= '0' && c <= '9'; }

    // Qwen/GPT-2 pre-tokenization splitter (handles contractions, spaces, words, single digits, newlines)
    static std::vector<std::string> pretokenize(const std::string& text) {
        std::vector<std::string> pieces;
        size_t i = 0, n = text.size();
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(text[i]);
            // English contractions
            if (c == '\'' && i + 1 < n) {
                std::string tail3 = (i + 3 <= n) ? text.substr(i, 3) : "";
                std::string tail2 = text.substr(i, 2);
                auto lower = [](std::string s) {
                    for (auto& ch : s) if (ch >= 'A' && ch <= 'Z') ch += 32;
                    return s;
                };
                std::string l3 = lower(tail3), l2 = lower(tail2);
                if (l3 == "'re" || l3 == "'ve" || l3 == "'ll") { pieces.push_back(tail3); i += 3; continue; }
                if (l2 == "'s" || l2 == "'t" || l2 == "'m" || l2 == "'d") { pieces.push_back(tail2); i += 2; continue; }
            }
            if (c == '\r' || c == '\n') {
                size_t j = i;
                while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            if (is_ascii_digit(c)) {
                pieces.push_back(text.substr(i, 1));
                ++i;
                continue;
            }
            // Optional single leading space + letters (or non-ASCII UTF-8 letters)
            if (c == ' ' && i + 1 < n && (is_ascii_letter(static_cast<unsigned char>(text[i + 1])) || static_cast<unsigned char>(text[i + 1]) >= 0x80)) {
                size_t j = i + 1;
                while (j < n && (is_ascii_letter(static_cast<unsigned char>(text[j])) || static_cast<unsigned char>(text[j]) >= 0x80)) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            if (is_ascii_letter(c) || c >= 0x80) {
                size_t j = i;
                while (j < n && (is_ascii_letter(static_cast<unsigned char>(text[j])) || static_cast<unsigned char>(text[j]) >= 0x80)) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            // Whitespace run
            if (c == ' ' || c == '\t') {
                size_t j = i;
                while (j < n && (text[j] == ' ' || text[j] == '\t')) ++j;
                if (j < n && text[j] != '\n' && text[j] != '\r' && j - i > 1) --j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            // Punctuation run (optional single leading space already handled if space followed by punct)
            size_t j = i + 1;
            while (j < n && !is_ascii_letter(static_cast<unsigned char>(text[j])) &&
                   !is_ascii_digit(static_cast<unsigned char>(text[j])) &&
                   text[j] != ' ' && text[j] != '\t' && text[j] != '\n' && text[j] != '\r' &&
                   static_cast<unsigned char>(text[j]) < 0x80 && text[j] != '\'') {
                ++j;
            }
            pieces.push_back(text.substr(i, j - i));
            i = j;
        }
        return pieces;
    }

    void encode_chunk(const std::string& chunk, std::vector<uint32_t>& out) const {
        for (const auto& piece : pretokenize(chunk)) {
            std::vector<std::string> word;
            word.reserve(piece.size());
            for (unsigned char b : piece) word.push_back(byte_to_unicode_[b]);
            while (word.size() > 1) {
                uint32_t best_rank = std::numeric_limits<uint32_t>::max();
                size_t best_idx = 0;
                for (size_t i = 0; i + 1 < word.size(); ++i) {
                    std::string pair = word[i] + " " + word[i + 1];
                    auto it = bpe_ranks_.find(pair);
                    if (it != bpe_ranks_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = i;
                    }
                }
                if (best_rank == std::numeric_limits<uint32_t>::max()) break;
                std::string merged = word[best_idx] + word[best_idx + 1];
                std::string a = word[best_idx], b = word[best_idx + 1];
                std::vector<std::string> next_word;
                next_word.reserve(word.size());
                for (size_t i = 0; i < word.size();) {
                    if (i + 1 < word.size() && word[i] == a && word[i + 1] == b) {
                        next_word.push_back(merged);
                        i += 2;
                    } else {
                        next_word.push_back(word[i]);
                        ++i;
                    }
                }
                word = std::move(next_word);
            }
            for (const auto& sym : word) {
                auto it = tok_to_id_.find(sym);
                if (it != tok_to_id_.end()) out.push_back(it->second);
            }
        }
    }
};

}  // namespace gs_cpp
