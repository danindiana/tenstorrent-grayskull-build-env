// SPDX-License-Identifier: Apache-2.0
// Exp 09: PCIe-Aware Asymmetric Dual-Card Neural Network Pipelines (Stage 1 on e75 -> Stage 2 on e150)
// Exploits two verified silicon asymmetries from Exp 01-08:
//   1. PCIe Direction Asymmetry: e75->Host->e150 is ~1.74x faster than e150->Host->e75
//   2. Heterogeneous Core Asymmetry: e75 (88c @ 1000 MHz, ~83% speed, +30% GF/W) vs e150 (108c @ 1202 MHz)
//
// 5-Part Experimental Series (100% Pure C++20 via CreateDevices({0, 1})):
//   Test 1: Optimal Heterogeneous Layer-Split Sweep (12L ResMLP: 2+10 .. 8+4, both directions, true 2-thread microbatch overlap!)
//   Test 2: Boundary Activation Quantization Across PCIe Cut (BF16 vs BFP8 vs BFP4: Handoff ms, Throughput, & PCC Accuracy Pareto)
//   Test 3: Multi-Architecture Asymmetric Pipeline Shootout (12L Transformer, 8L GRU, 8L LSTM, Hybrid GRU-on-e75 -> Transformer-on-e150)
//   Test 4: Micro-Batch Pipeline Depth Scaling (M = 1, 2, 4, 8, 16, 32 microbatches — bubble amortization vs solo e150)
//   Test 5: Sustained 30-Second Asymmetric Pipeline Burn (10 Hz dual-card telemetry: power, temp, AICLK, samples/Joule, AER=0)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <sys/file.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "ttnn/device.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/data_movement/transpose/transpose.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/normalization/rmsnorm/rmsnorm.hpp"
#include "ttnn/operations/normalization/softmax/softmax.hpp"
#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/tt_metal.hpp>

namespace fs = std::filesystem;
using namespace tt::tt_metal;
using Clock = std::chrono::steady_clock;

namespace {

// ---------------------------------------------------------------------------
// Lock-Free Dual-Card Sysfs / Hwmon / AER Telemetry
// ---------------------------------------------------------------------------
std::string read_str(const fs::path& p) {
    std::ifstream ifs(p);
    std::string s;
    if (ifs) std::getline(ifs, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}
long long read_ll(const fs::path& p, long long fb = 0) {
    auto s = read_str(p);
    if (s.empty()) return fb;
    try { return std::stoll(s); } catch (...) { return fb; }
}
long long read_aer(const fs::path& p) {
    std::ifstream ifs(p);
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("TOTAL_ERR_", 0) == 0) {
            auto pos = line.find(' ');
            if (pos != std::string::npos) {
                try { return std::stoll(line.substr(pos + 1)); } catch (...) { return 0; }
            }
        }
    }
    return 0;
}

struct DevMon {
    int id;
    fs::path sysfs, pci, hwmon;
    explicit DevMon(int dev_id) : id(dev_id) {
        sysfs = fs::path("/sys/class/tenstorrent") / ("tenstorrent!" + std::to_string(dev_id));
        pci = fs::canonical(sysfs / "device");
        if (fs::exists(pci / "hwmon")) {
            for (auto& e : fs::directory_iterator(pci / "hwmon")) {
                if (e.path().filename().string().rfind("hwmon", 0) == 0) { hwmon = e.path(); break; }
            }
        }
    }
    double temp() const { return read_ll(hwmon / "temp1_input") / 1000.0; }
    double power() const { return read_ll(hwmon / "power1_input") / 1e6; }
    double curr() const { return read_ll(hwmon / "curr1_input") / 1000.0; }
    double aiclk() const { return static_cast<double>(read_ll(sysfs / "tt_aiclk")); }
    long long aer() const {
        return read_aer(pci / "aer_dev_correctable") + read_aer(pci / "aer_dev_nonfatal") + read_aer(pci / "aer_dev_fatal");
    }
};

class DualSampler {
public:
    DualSampler(const fs::path& csv_path) : m0_(0), m1_(1), t0_(Clock::now()) {
        csv_.open(csv_path);
        csv_ << "elapsed_s,phase,e150_temp_c,e150_power_w,e150_aiclk,e150_aer,"
                "e75_temp_c,e75_power_w,e75_aiclk,e75_aer,total_power_w\n";
    }
    ~DualSampler() { stop(); }
    void start() {
        run_.store(true);
        th_ = std::thread([this]() {
            while (run_.load()) {
                double el = std::chrono::duration<double>(Clock::now() - t0_).count();
                double t0 = m0_.temp(), p0 = m0_.power(), c0 = m0_.aiclk(); long long a0 = m0_.aer();
                double t1 = m1_.temp(), p1 = m1_.power(), c1 = m1_.aiclk(); long long a1 = m1_.aer();
                if (t0 >= 73.0 || t1 >= 73.0) trip_.store(true);
                std::string ph;
                { std::lock_guard<std::mutex> lk(mu_); ph = phase_; }
                csv_ << std::fixed << std::setprecision(3) << el << "," << ph << ","
                     << std::setprecision(2) << t0 << "," << p0 << "," << std::setprecision(1) << c0 << "," << a0 << ","
                     << std::setprecision(2) << t1 << "," << p1 << "," << std::setprecision(1) << c1 << "," << a1 << ","
                     << std::setprecision(2) << (p0 + p1) << "\n";
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            csv_.flush();
        });
    }
    void stop() {
        if (run_.exchange(false)) { if (th_.joinable()) th_.join(); }
        if (csv_.is_open()) csv_.close();
    }
    void set_phase(const std::string& p) { std::lock_guard<std::mutex> lk(mu_); phase_ = p; }
    bool tripped() const { return trip_.load(); }
    const DevMon& m0() const { return m0_; }
    const DevMon& m1() const { return m1_; }

private:
    DevMon m0_, m1_;
    Clock::time_point t0_;
    std::atomic<bool> run_{false}, trip_{false};
    std::mutex mu_;
    std::string phase_ = "init";
    std::ofstream csv_;
    std::thread th_;
};

// ---------------------------------------------------------------------------
// Tensor Utilities & Concurrent Handoff Queue
// ---------------------------------------------------------------------------
std::vector<float> make_xavier(size_t n, uint32_t fan_in, uint32_t seed) {
    std::mt19937 rng(seed);
    float sd = 1.0f / std::sqrt(static_cast<float>(fan_in));
    std::normal_distribution<float> dist(0.0f, sd);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = std::clamp(dist(rng), -2.5f * sd, 2.5f * sd);
    return v;
}

Tensor to_dev_tile(IDevice* dev, const std::vector<float>& vals, const ttnn::SimpleShape& shape, DataType dt) {
    auto host = Tensor::from_vector(
        vals, TensorSpec(shape, TensorLayout(dt, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)));
    return host.to(dev, ttnn::DRAM_MEMORY_CONFIG);
}

Tensor to_dev_norm(IDevice* dev, uint32_t D) {
    std::vector<bfloat16> ones(D, bfloat16(1.0f));
    auto host = Tensor::from_vector(
        ones, TensorSpec(ttnn::SimpleShape({1, 1, D / 32, 32}),
                         TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG)));
    return host.to(dev, ttnn::DRAM_MEMORY_CONFIG);
}

double bytes_per_elem(DataType dt) {
    if (dt == DataType::BFLOAT4_B) return 0.5625;
    if (dt == DataType::BFLOAT8_B) return 1.0625;
    return 2.0;
}

std::string dt_name(DataType dt) {
    if (dt == DataType::BFLOAT4_B) return "BFP4";
    if (dt == DataType::BFLOAT8_B) return "BFP8";
    return "BF16";
}

double compute_pcc(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = std::min(a.size(), b.size());
    double ma = 0, mb = 0;
    for (size_t i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    double num = 0, da = 0, db = 0;
    for (size_t i = 0; i < n; ++i) {
        double xa = a[i] - ma, xb = b[i] - mb;
        num += xa * xb; da += xa * xa; db += xb * xb;
    }
    return num / (std::sqrt(da * db) + 1e-12);
}

std::vector<float> tensor_to_fp32(const Tensor& t) {
    Tensor cpu = t.cpu();
    auto bf = cpu.to_vector<bfloat16>();
    std::vector<float> out(bf.size());
    for (size_t i = 0; i < bf.size(); ++i) out[i] = bf[i].to_float();
    return out;
}

ttnn::DeviceComputeKernelConfig gs_cfg(MathFidelity fid = MathFidelity::LoFi, bool approx = true) {
    return ttnn::GrayskullComputeKernelConfig{.math_fidelity = fid, .math_approx_mode = approx};
}

// Thread-safe bounded queue for true concurrent 2-stage micro-batch pipelining
template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(size_t cap) : cap_(cap) {}
    void push(T item) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_not_full_.wait(lk, [&]() { return q_.size() < cap_; });
        q_.push_back(std::move(item));
        cv_not_empty_.notify_one();
    }
    T pop() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_not_empty_.wait(lk, [&]() { return !q_.empty(); });
        T item = std::move(q_.front());
        q_.pop_front();
        cv_not_full_.notify_one();
        return item;
    }
private:
    size_t cap_;
    std::deque<T> q_;
    std::mutex mu_;
    std::condition_variable cv_not_empty_, cv_not_full_;
};

// ---------------------------------------------------------------------------
// Reusable NN Block Builders (ResMLP, Transformer, GRU, LSTM)
// ---------------------------------------------------------------------------
struct ResMlpWeights {
    std::vector<Tensor> w1, w2;
    void init(IDevice* d, uint32_t L, uint32_t D, DataType wdt, uint32_t seed_base) {
        for (uint32_t l = 0; l < L; ++l) {
            w1.push_back(to_dev_tile(d, make_xavier(D * D, D, seed_base + l * 2), ttnn::SimpleShape({1, 1, D, D}), wdt));
            w2.push_back(to_dev_tile(d, make_xavier(D * D, D, seed_base + l * 2 + 1), ttnn::SimpleShape({1, 1, D, D}), wdt));
        }
    }
    void dealloc() {
        for (auto& t : w1) t.deallocate(true);
        for (auto& t : w2) t.deallocate(true);
        w1.clear(); w2.clear();
    }
};

// Run [l_start, l_end) ResMLP layers; final layer packs directly to `out_dt` (BF16/BFP8/BFP4) for free!
Tensor run_resmlp_stage(const Tensor& x_in, const ResMlpWeights& w, uint32_t l_start, uint32_t l_end,
                        DataType out_dt, const ttnn::DeviceComputeKernelConfig& ccfg, bool consume_in) {
    Tensor cur = x_in;
    bool owned = consume_in;
    for (uint32_t l = l_start; l < l_end; ++l) {
        DataType layer_out = (l + 1 == l_end) ? out_dt : DataType::BFLOAT16;
        auto h1 = ttnn::matmul(cur, w.w1[l], false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
        auto ha = ttnn::gelu(h1, true, ttnn::DRAM_MEMORY_CONFIG); h1.deallocate(true);
        auto h2 = ttnn::matmul(ha, w.w2[l], false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
        ha.deallocate(true);
        // If input `cur` arrived as BFP8/BFP4 on first layer of stage 2, cast via residual add into BF16
        auto xn = ttnn::add(cur, h2, layer_out, ttnn::DRAM_MEMORY_CONFIG); h2.deallocate(true);
        if (owned) cur.deallocate(true);
        cur = std::move(xn);
        owned = true;
    }
    return cur;
}

struct TxLayerW { Tensor n1, wq, wk, wv, wo, n2, wg, wu, wd; };
struct TxWeights {
    std::vector<TxLayerW> layers;
    Tensor scale;
    void init(IDevice* d, uint32_t L, uint32_t D, uint32_t FFN, uint32_t S, DataType wdt, uint32_t seed_base) {
        for (uint32_t l = 0; l < L; ++l) {
            layers.push_back({
                to_dev_norm(d, D),
                to_dev_tile(d, make_xavier(D * D, D, seed_base + l * 7 + 0), ttnn::SimpleShape({1, 1, D, D}), wdt),
                to_dev_tile(d, make_xavier(D * D, D, seed_base + l * 7 + 1), ttnn::SimpleShape({1, 1, D, D}), wdt),
                to_dev_tile(d, make_xavier(D * D, D, seed_base + l * 7 + 2), ttnn::SimpleShape({1, 1, D, D}), wdt),
                to_dev_tile(d, make_xavier(D * D, D, seed_base + l * 7 + 3), ttnn::SimpleShape({1, 1, D, D}), wdt),
                to_dev_norm(d, D),
                to_dev_tile(d, make_xavier(D * FFN, D, seed_base + l * 7 + 4), ttnn::SimpleShape({1, 1, D, FFN}), wdt),
                to_dev_tile(d, make_xavier(D * FFN, D, seed_base + l * 7 + 5), ttnn::SimpleShape({1, 1, D, FFN}), wdt),
                to_dev_tile(d, make_xavier(FFN * D, FFN, seed_base + l * 7 + 6), ttnn::SimpleShape({1, 1, FFN, D}), wdt),
            });
        }
        scale = to_dev_tile(d, std::vector<float>(S * S, 1.0f / std::sqrt(static_cast<float>(D))),
                            ttnn::SimpleShape({1, 1, S, S}), DataType::BFLOAT16);
    }
    void dealloc() {
        for (auto& lw : layers) {
            lw.n1.deallocate(true); lw.wq.deallocate(true); lw.wk.deallocate(true); lw.wv.deallocate(true);
            lw.wo.deallocate(true); lw.n2.deallocate(true); lw.wg.deallocate(true); lw.wu.deallocate(true); lw.wd.deallocate(true);
        }
        scale.deallocate(true);
        layers.clear();
    }
};

Tensor run_tx_stage(const Tensor& x_in, const TxWeights& w, uint32_t l_start, uint32_t l_end,
                    DataType out_dt, const ttnn::DeviceComputeKernelConfig& ccfg_attn,
                    const ttnn::DeviceComputeKernelConfig& ccfg_ffn, bool consume_in) {
    Tensor cur = x_in;
    bool owned = consume_in;
    for (uint32_t l = l_start; l < l_end; ++l) {
        const auto& lw = w.layers[l];
        DataType layer_out = (l + 1 == l_end) ? out_dt : DataType::BFLOAT16;
        // RMSNorm expects BF16; if Stage 2 received BFP8, first layer runs QKV directly or normalizes BF16
        Tensor xn = (cur.get_dtype() == DataType::BFLOAT16)
                        ? ttnn::rms_norm(cur, 1e-6f, lw.n1, std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG)
                        : cur;
        bool xn_owned = (cur.get_dtype() == DataType::BFLOAT16);
        auto q = ttnn::matmul(xn, lw.wq, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_attn);
        auto k = ttnn::matmul(xn, lw.wk, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_attn);
        auto v = ttnn::matmul(xn, lw.wv, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_attn);
        if (xn_owned) xn.deallocate(true);

        auto kt = ttnn::transpose(k, -2, -1, ttnn::DRAM_MEMORY_CONFIG); k.deallocate(true);
        auto scores = ttnn::matmul(q, kt, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_attn);
        q.deallocate(true); kt.deallocate(true);
        auto sc = ttnn::multiply(scores, w.scale, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); scores.deallocate(true);
        auto probs = ttnn::softmax(sc, -1, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, true); sc.deallocate(true);
        auto ctx = ttnn::matmul(probs, v, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_attn);
        probs.deallocate(true); v.deallocate(true);
        auto ao = ttnn::matmul(ctx, lw.wo, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_attn);
        ctx.deallocate(true);
        auto x1 = ttnn::add(cur, ao, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG); ao.deallocate(true);
        if (owned) cur.deallocate(true);

        auto xn2 = ttnn::rms_norm(x1, 1e-6f, lw.n2, std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
        auto gr = ttnn::matmul(xn2, lw.wg, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_ffn);
        auto ga = ttnn::silu(gr, ttnn::DRAM_MEMORY_CONFIG); gr.deallocate(true);
        auto up = ttnn::matmul(xn2, lw.wu, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_ffn);
        xn2.deallocate(true);
        auto mid = ttnn::multiply(ga, up, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); ga.deallocate(true); up.deallocate(true);
        auto dn = ttnn::matmul(mid, lw.wd, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_ffn);
        mid.deallocate(true);
        auto x2 = ttnn::add(x1, dn, layer_out, ttnn::DRAM_MEMORY_CONFIG); x1.deallocate(true); dn.deallocate(true);
        cur = std::move(x2);
        owned = true;
    }
    return cur;
}

struct GruLayerW { Tensor wir, whr, wiz, whz, win, whn; };
struct GruWeights {
    std::vector<GruLayerW> layers;
    void init(IDevice* d, uint32_t L, uint32_t H, DataType wdt, uint32_t seed_base) {
        for (uint32_t l = 0; l < L; ++l) {
            layers.push_back({
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 6 + 0), ttnn::SimpleShape({1, 1, H, H}), wdt),
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 6 + 1), ttnn::SimpleShape({1, 1, H, H}), wdt),
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 6 + 2), ttnn::SimpleShape({1, 1, H, H}), wdt),
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 6 + 3), ttnn::SimpleShape({1, 1, H, H}), wdt),
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 6 + 4), ttnn::SimpleShape({1, 1, H, H}), wdt),
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 6 + 5), ttnn::SimpleShape({1, 1, H, H}), wdt),
            });
        }
    }
    void dealloc() {
        for (auto& lw : layers) {
            lw.wir.deallocate(true); lw.whr.deallocate(true); lw.wiz.deallocate(true);
            lw.whz.deallocate(true); lw.win.deallocate(true); lw.whn.deallocate(true);
        }
        layers.clear();
    }
};

// Run [l_start, l_end) GRU layers across T steps on-device; returns final layer hidden state packed as `out_dt`
Tensor run_gru_stage(IDevice* d, const Tensor& x_in, const GruWeights& w, uint32_t l_start, uint32_t l_end,
                     uint32_t T, uint32_t B, uint32_t H, DataType out_dt, const ttnn::DeviceComputeKernelConfig& ccfg) {
    uint32_t nL = l_end - l_start;
    std::vector<Tensor> hs;
    for (uint32_t i = 0; i < nL; ++i) {
        hs.push_back(to_dev_tile(d, std::vector<float>(B * H, 0.0f), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16));
    }
    for (uint32_t t = 0; t < T; ++t) {
        const Tensor* cur = &x_in;
        for (uint32_t i = 0; i < nL; ++i) {
            const auto& lw = w.layers[l_start + i];
            bool is_final_out = (t + 1 == T && i + 1 == nL);
            DataType dst_dt = is_final_out ? out_dt : DataType::BFLOAT16;

            auto xr = ttnn::matmul(*cur, lw.wir, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            auto hr = ttnn::matmul(hs[i], lw.whr, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            auto rp = ttnn::add(xr, hr, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG); xr.deallocate(true); hr.deallocate(true);
            auto r = ttnn::sigmoid(rp, ttnn::DRAM_MEMORY_CONFIG); rp.deallocate(true);

            auto xz = ttnn::matmul(*cur, lw.wiz, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            auto hz = ttnn::matmul(hs[i], lw.whz, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            auto zp = ttnn::add(xz, hz, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG); xz.deallocate(true); hz.deallocate(true);
            auto z = ttnn::sigmoid(zp, ttnn::DRAM_MEMORY_CONFIG); zp.deallocate(true);

            auto rh = ttnn::multiply(r, hs[i], std::nullopt, ttnn::DRAM_MEMORY_CONFIG); r.deallocate(true);
            auto xn = ttnn::matmul(*cur, lw.win, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            auto hn = ttnn::matmul(rh, lw.whn, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            rh.deallocate(true);
            auto np = ttnn::add(xn, hn, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG); xn.deallocate(true); hn.deallocate(true);
            auto n = ttnn::tanh(np, ttnn::DRAM_MEMORY_CONFIG); np.deallocate(true);

            auto df = ttnn::subtract(hs[i], n, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            auto zd = ttnn::multiply(z, df, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); z.deallocate(true); df.deallocate(true);
            auto h_next = ttnn::add(n, zd, dst_dt, ttnn::DRAM_MEMORY_CONFIG); n.deallocate(true); zd.deallocate(true);

            hs[i].deallocate(true);
            hs[i] = std::move(h_next);
            cur = &hs[i];
        }
    }
    Tensor out = std::move(hs.back());
    for (uint32_t i = 0; i + 1 < nL; ++i) hs[i].deallocate(true);
    return out;
}

struct LstmLayerW { Tensor wii, whi, wif, whf, wig, whg, wio, who; };
struct LstmWeights {
    std::vector<LstmLayerW> layers;
    void init(IDevice* d, uint32_t L, uint32_t H, DataType wdt, uint32_t seed_base) {
        for (uint32_t l = 0; l < L; ++l) {
            layers.push_back({
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 8 + 0), ttnn::SimpleShape({1, 1, H, H}), wdt),
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 8 + 1), ttnn::SimpleShape({1, 1, H, H}), wdt),
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 8 + 2), ttnn::SimpleShape({1, 1, H, H}), wdt),
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 8 + 3), ttnn::SimpleShape({1, 1, H, H}), wdt),
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 8 + 4), ttnn::SimpleShape({1, 1, H, H}), wdt),
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 8 + 5), ttnn::SimpleShape({1, 1, H, H}), wdt),
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 8 + 6), ttnn::SimpleShape({1, 1, H, H}), wdt),
                to_dev_tile(d, make_xavier(H * H, H, seed_base + l * 8 + 7), ttnn::SimpleShape({1, 1, H, H}), wdt),
            });
        }
    }
    void dealloc() {
        for (auto& lw : layers) {
            lw.wii.deallocate(true); lw.whi.deallocate(true); lw.wif.deallocate(true); lw.whf.deallocate(true);
            lw.wig.deallocate(true); lw.whg.deallocate(true); lw.wio.deallocate(true); lw.who.deallocate(true);
        }
        layers.clear();
    }
};

Tensor run_lstm_stage(IDevice* d, const Tensor& x_in, const LstmWeights& w, uint32_t l_start, uint32_t l_end,
                      uint32_t T, uint32_t B, uint32_t H, DataType out_dt, const ttnn::DeviceComputeKernelConfig& ccfg) {
    uint32_t nL = l_end - l_start;
    std::vector<Tensor> hs, cs;
    for (uint32_t i = 0; i < nL; ++i) {
        hs.push_back(to_dev_tile(d, std::vector<float>(B * H, 0.0f), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16));
        cs.push_back(to_dev_tile(d, std::vector<float>(B * H, 0.0f), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16));
    }
    for (uint32_t t = 0; t < T; ++t) {
        const Tensor* cur = &x_in;
        for (uint32_t i = 0; i < nL; ++i) {
            const auto& lw = w.layers[l_start + i];
            bool is_final_out = (t + 1 == T && i + 1 == nL);
            DataType dst_dt = is_final_out ? out_dt : DataType::BFLOAT16;

            auto sig_gate = [&](const Tensor& wi, const Tensor& wh) {
                auto a = ttnn::matmul(*cur, wi, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
                auto b = ttnn::matmul(hs[i], wh, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
                auto s = ttnn::add(a, b, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG); a.deallocate(true); b.deallocate(true);
                auto g = ttnn::sigmoid(s, ttnn::DRAM_MEMORY_CONFIG); s.deallocate(true);
                return g;
            };
            auto gi = sig_gate(lw.wii, lw.whi);
            auto gf = sig_gate(lw.wif, lw.whf);
            auto ag = ttnn::matmul(*cur, lw.wig, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            auto bg = ttnn::matmul(hs[i], lw.whg, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            auto sg = ttnn::add(ag, bg, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG); ag.deallocate(true); bg.deallocate(true);
            auto gg = ttnn::tanh(sg, ttnn::DRAM_MEMORY_CONFIG); sg.deallocate(true);
            auto go = sig_gate(lw.wio, lw.who);

            auto fc = ttnn::multiply(gf, cs[i], std::nullopt, ttnn::DRAM_MEMORY_CONFIG); gf.deallocate(true);
            auto ig = ttnn::multiply(gi, gg, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); gi.deallocate(true); gg.deallocate(true);
            auto cn = ttnn::add(fc, ig, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG); fc.deallocate(true); ig.deallocate(true);
            auto tc = ttnn::tanh(cn, ttnn::DRAM_MEMORY_CONFIG);
            auto hn = ttnn::multiply(go, tc, dst_dt, ttnn::DRAM_MEMORY_CONFIG); go.deallocate(true); tc.deallocate(true);

            cs[i].deallocate(true); cs[i] = std::move(cn);
            hs[i].deallocate(true); hs[i] = std::move(hn);
            cur = &hs[i];
        }
    }
    Tensor out = std::move(hs.back());
    for (uint32_t i = 0; i + 1 < nL; ++i) hs[i].deallocate(true);
    for (auto& c : cs) c.deallocate(true);
    return out;
}

// ---------------------------------------------------------------------------
// Generic True 2-Thread Concurrent Micro-Batch Streaming Pipeline Runner
// Stage 1 thread: executes stage1_fn(k) on src_dev -> Synchronize(src_dev) -> .cpu() -> push(cpu_tensor)
// Stage 2 thread: pop(cpu_tensor) -> .to(dst_dev) -> executes stage2_fn(dev_tensor) -> Synchronize(dst_dev)
// Overlapping Stage 1 compute of microbatch k+1 concurrently with Stage 2 compute of microbatch k!
// ---------------------------------------------------------------------------
struct PipelineResult {
    double wall_total_ms = 0;
    double ms_per_mb = 0;
    double avg_s1_ms = 0;
    double avg_d2h_ms = 0;
    double avg_h2d_ms = 0;
    double avg_s2_ms = 0;
    double avg_handoff_ms = 0;
    double samples_per_sec = 0;
    double eff_tflops = 0;
};

template <typename Stage1Fn, typename Stage2Fn>
PipelineResult run_overlapped_pipeline(
    IDevice* src_dev, IDevice* dst_dev, int num_mb, double flops_per_mb, uint32_t samples_per_mb,
    Stage1Fn&& stage1_fn, Stage2Fn&& stage2_fn) {
    struct Packet { Tensor cpu_act; double d2h_ms; };
    BoundedQueue<Packet> q(2);

    std::atomic<double> sum_s1{0.0}, sum_d2h{0.0}, sum_h2d{0.0}, sum_s2{0.0};

    auto t_wall0 = Clock::now();
    std::thread prod([&]() {
        double ls1 = 0, ld2h = 0;
        for (int m = 0; m < num_mb; ++m) {
            auto a0 = Clock::now();
            Tensor dev_out = stage1_fn(m);
            Synchronize(src_dev);
            auto a1 = Clock::now();
            Tensor cpu_out = dev_out.cpu();
            dev_out.deallocate(true);
            auto a2 = Clock::now();
            ls1 += std::chrono::duration<double, std::milli>(a1 - a0).count();
            double d2h = std::chrono::duration<double, std::milli>(a2 - a1).count();
            ld2h += d2h;
            q.push(Packet{std::move(cpu_out), d2h});
        }
        sum_s1.store(ls1);
        sum_d2h.store(ld2h);
    });

    std::thread cons([&]() {
        double lh2d = 0, ls2 = 0;
        for (int m = 0; m < num_mb; ++m) {
            Packet pkt = q.pop();
            auto b0 = Clock::now();
            Tensor dst_in = pkt.cpu_act.to(dst_dev, ttnn::DRAM_MEMORY_CONFIG);
            Synchronize(dst_dev);
            auto b1 = Clock::now();
            Tensor dst_out = stage2_fn(dst_in, m);
            Synchronize(dst_dev);
            dst_out.deallocate(true);
            auto b2 = Clock::now();
            lh2d += std::chrono::duration<double, std::milli>(b1 - b0).count();
            ls2 += std::chrono::duration<double, std::milli>(b2 - b1).count();
        }
        sum_h2d.store(lh2d);
        sum_s2.store(ls2);
    });

    prod.join();
    cons.join();
    double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_wall0).count();

    PipelineResult res;
    res.wall_total_ms = wall_ms;
    res.ms_per_mb = wall_ms / num_mb;
    res.avg_s1_ms = sum_s1.load() / num_mb;
    res.avg_d2h_ms = sum_d2h.load() / num_mb;
    res.avg_h2d_ms = sum_h2d.load() / num_mb;
    res.avg_s2_ms = sum_s2.load() / num_mb;
    res.avg_handoff_ms = res.avg_d2h_ms + res.avg_h2d_ms;
    res.samples_per_sec = (static_cast<double>(samples_per_mb) * num_mb) / (wall_ms / 1e3);
    res.eff_tflops = (flops_per_mb * num_mb / 1e12) / (wall_ms / 1e3);
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    fs::path out_dir = "data";
    int sustained_sec = 30;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--sustained-sec" && i + 1 < argc) sustained_sec = std::stoi(argv[++i]);
    }

    int lock_fd = ::open("/tmp/grayskull_tt_metal_umd.lock", O_RDWR | O_CREAT, 0666);
    if (lock_fd < 0 || ::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
        std::fprintf(stderr, "ERROR: UMD lock busy!\n");
        return 1;
    }
    fs::create_directories(out_dir);

    std::printf("===========================================================================\n");
    std::printf(" EXP 09: PCIe-Aware Asymmetric Dual-Card NN Pipelines (e75 -> e150 Series)\n");
    std::printf("===========================================================================\n");
    std::fflush(stdout);

    auto devs = tt::tt_metal::detail::CreateDevices({0, 1});
    IDevice* e150 = devs.at(0);  // 108c, Gen4 x16
    IDevice* e75  = devs.at(1);  // 88c,  Gen3 x4
    e150->enable_program_cache();
    e75->enable_program_cache();

    DualSampler sampler(out_dir / "dual_telemetry.csv");
    sampler.start();

    auto ccfg_lofi = gs_cfg(MathFidelity::LoFi, true);
    auto ccfg_hifi2 = gs_cfg(MathFidelity::HiFi2, false);

    // =========================================================================
    // TEST 1: Optimal Heterogeneous Layer-Split Sweep (12-Layer ResMLP)
    //         True 2-Thread Overlapped Micro-Batch Streaming (M=16)
    // =========================================================================
    std::printf("\n[TEST 1] Optimal Heterogeneous Layer-Split Sweep (12L ResMLP, D=2048, B=1024, M=16 microbatches)...\n");
    std::fflush(stdout);
    {
        constexpr uint32_t L_TOT = 12, D = 2048, B = 1024;
        constexpr int M_MB = 16;
        const double flops_mb = static_cast<double>(L_TOT) * 4.0 * B * D * D;

        ResMlpWeights w150, w75;
        w150.init(e150, L_TOT, D, DataType::BFLOAT8_B, 7000);
        w75.init(e75, L_TOT, D, DataType::BFLOAT8_B, 7000);  // identical weights for fair comparison & PCC!
        auto x150 = to_dev_tile(e150, make_xavier(B * D, D, 7999), ttnn::SimpleShape({1, 1, B, D}), DataType::BFLOAT16);
        auto x75  = to_dev_tile(e75,  make_xavier(B * D, D, 7999), ttnn::SimpleShape({1, 1, B, D}), DataType::BFLOAT16);

        // Solo baselines (12 layers on 1 card, M=16 batches)
        sampler.set_phase("test1_solo_e150");
        run_resmlp_stage(x150, w150, 0, L_TOT, DataType::BFLOAT16, ccfg_lofi, false).deallocate(true);
        Synchronize(e150);
        auto t0 = Clock::now();
        for (int m = 0; m < M_MB; ++m) {
            auto y = run_resmlp_stage(x150, w150, 0, L_TOT, DataType::BFLOAT16, ccfg_lofi, false);
            y.deallocate(true);
        }
        Synchronize(e150);
        double solo150_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / M_MB;
        double solo150_tf = (flops_mb / 1e12) / (solo150_ms / 1e3);
        double solo150_smp = B / (solo150_ms / 1e3);

        sampler.set_phase("test1_solo_e75");
        run_resmlp_stage(x75, w75, 0, L_TOT, DataType::BFLOAT16, ccfg_lofi, false).deallocate(true);
        Synchronize(e75);
        t0 = Clock::now();
        for (int m = 0; m < M_MB; ++m) {
            auto y = run_resmlp_stage(x75, w75, 0, L_TOT, DataType::BFLOAT16, ccfg_lofi, false);
            y.deallocate(true);
        }
        Synchronize(e75);
        double solo75_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / M_MB;
        double solo75_tf = (flops_mb / 1e12) / (solo75_ms / 1e3);
        double solo75_smp = B / (solo75_ms / 1e3);

        std::printf("  [Solo Baseline] e150 (12L): %.2f ms/mb (%.2f TF, %.0f smp/s) | e75 (12L): %.2f ms/mb (%.2f TF, %.0f smp/s)\n",
                    solo150_ms, solo150_tf, solo150_smp, solo75_ms, solo75_tf, solo75_smp);

        std::ofstream csv(out_dir / "test1_layer_split_sweep.csv");
        csv << "direction,s1_layers,s2_layers,ms_per_mb,s1_ms,d2h_ms,h2d_ms,handoff_ms,s2_ms,"
               "eff_tflops,samples_per_sec,speedup_vs_solo_e150\n";
        csv << "solo_e150,12,0," << std::fixed << std::setprecision(3) << solo150_ms << "," << solo150_ms
            << ",0,0,0,0," << solo150_tf << "," << std::setprecision(1) << solo150_smp << ",1.000\n";
        csv << "solo_e75,12,0," << std::setprecision(3) << solo75_ms << "," << solo75_ms
            << ",0,0,0,0," << solo75_tf << "," << std::setprecision(1) << solo75_smp << ","
            << std::setprecision(3) << (solo150_ms / solo75_ms) << "\n";

        std::vector<uint32_t> s1_splits = {2, 3, 4, 5, 6, 7, 8};
        for (int dir = 0; dir < 2; ++dir) {
            const std::string dname = (dir == 0) ? "e75_to_e150" : "e150_to_e75";
            IDevice* sd = (dir == 0) ? e75 : e150;
            IDevice* dd = (dir == 0) ? e150 : e75;
            const ResMlpWeights& sw = (dir == 0) ? w75 : w150;
            const ResMlpWeights& dw = (dir == 0) ? w150 : w75;
            const Tensor& sx = (dir == 0) ? x75 : x150;

            for (uint32_t l1 : s1_splits) {
                uint32_t l2 = L_TOT - l1;
                sampler.set_phase("t1_" + dname + "_" + std::to_string(l1) + "p" + std::to_string(l2));
                // Warmup 2 mb
                run_overlapped_pipeline(sd, dd, 2, flops_mb, B,
                    [&](int) { return run_resmlp_stage(sx, sw, 0, l1, DataType::BFLOAT16, ccfg_lofi, false); },
                    [&](const Tensor& in, int) { return run_resmlp_stage(in, dw, l1, L_TOT, DataType::BFLOAT16, ccfg_lofi, true); });

                auto r = run_overlapped_pipeline(sd, dd, M_MB, flops_mb, B,
                    [&](int) { return run_resmlp_stage(sx, sw, 0, l1, DataType::BFLOAT16, ccfg_lofi, false); },
                    [&](const Tensor& in, int) { return run_resmlp_stage(in, dw, l1, L_TOT, DataType::BFLOAT16, ccfg_lofi, true); });
                double spd = solo150_ms / r.ms_per_mb;
                std::printf("  [%-11s %2u+%2uL] %5.2f ms/mb (S1=%4.2f D2H=%4.2f H2D=%4.2f S2=%4.2f) | %5.2f TF | %7.0f smp/s | %.2fx vs e150\n",
                            dname.c_str(), l1, l2, r.ms_per_mb, r.avg_s1_ms, r.avg_d2h_ms, r.avg_h2d_ms, r.avg_s2_ms,
                            r.eff_tflops, r.samples_per_sec, spd);
                std::fflush(stdout);
                csv << dname << "," << l1 << "," << l2 << "," << std::fixed << std::setprecision(3)
                    << r.ms_per_mb << "," << r.avg_s1_ms << "," << r.avg_d2h_ms << "," << r.avg_h2d_ms << ","
                    << r.avg_handoff_ms << "," << r.avg_s2_ms << "," << r.eff_tflops << ","
                    << std::setprecision(1) << r.samples_per_sec << "," << std::setprecision(3) << spd << "\n";
            }
        }
        csv.close();

        // =====================================================================
        // TEST 2: Boundary Activation Quantization (BF16 vs BFP8 vs BFP4)
        //         on Optimal 5+7L (e75->e150) & Reversed 7+5L (e150->e75) + PCC!
        // =====================================================================
        std::printf("\n[TEST 2] Boundary Activation Quantization Across PCIe Cut (BF16 vs BFP8 vs BFP4 + PCC)...\n");
        std::fflush(stdout);
        std::ofstream qcsv(out_dir / "test2_boundary_quantization.csv");
        qcsv << "direction,split,boundary_dtype,payload_mb,d2h_ms,h2d_ms,handoff_ms,eff_handoff_gbs,"
                "ms_per_mb,eff_tflops,samples_per_sec,speedup_vs_solo_e150,output_pcc_vs_bf16\n";

        // Golden single-card BF16 output for PCC comparison
        auto ref_dev = run_resmlp_stage(x150, w150, 0, L_TOT, DataType::BFLOAT16, ccfg_lofi, false);
        Synchronize(e150);
        auto ref_fp32 = tensor_to_fp32(ref_dev);
        ref_dev.deallocate(true);

        for (int dir = 0; dir < 2; ++dir) {
            const std::string dname = (dir == 0) ? "e75_to_e150" : "e150_to_e75";
            uint32_t l1 = (dir == 0) ? 5 : 7;
            uint32_t l2 = L_TOT - l1;
            IDevice* sd = (dir == 0) ? e75 : e150;
            IDevice* dd = (dir == 0) ? e150 : e75;
            const ResMlpWeights& sw = (dir == 0) ? w75 : w150;
            const ResMlpWeights& dw = (dir == 0) ? w150 : w75;
            const Tensor& sx = (dir == 0) ? x75 : x150;

            for (auto hdt : {DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT4_B}) {
                sampler.set_phase("t2_" + dname + "_" + dt_name(hdt));
                // Accuracy check (1 pass)
                auto s1_t = run_resmlp_stage(sx, sw, 0, l1, hdt, ccfg_lofi, false);
                Synchronize(sd);
                auto cpu_t = s1_t.cpu(); s1_t.deallocate(true);
                auto s2_in = cpu_t.to(dd, ttnn::DRAM_MEMORY_CONFIG);
                auto s2_out = run_resmlp_stage(s2_in, dw, l1, L_TOT, DataType::BFLOAT16, ccfg_lofi, true);
                Synchronize(dd);
                double pcc = compute_pcc(ref_fp32, tensor_to_fp32(s2_out));
                s2_out.deallocate(true);

                // Overlapped M=16 timing
                auto r = run_overlapped_pipeline(sd, dd, M_MB, flops_mb, B,
                    [&](int) { return run_resmlp_stage(sx, sw, 0, l1, hdt, ccfg_lofi, false); },
                    [&](const Tensor& in, int) { return run_resmlp_stage(in, dw, l1, L_TOT, DataType::BFLOAT16, ccfg_lofi, true); });

                double payload_mb = static_cast<double>(B) * D * bytes_per_elem(hdt) / (1024.0 * 1024.0);
                double ho_gbs = (static_cast<double>(B) * D * bytes_per_elem(hdt) / 1e9) / (r.avg_handoff_ms / 1e3);
                double spd = solo150_ms / r.ms_per_mb;
                std::printf("  [%-11s %u+%uL | %-4s (%.2fMiB)] ho=%4.2fms (D2H=%.2f H2D=%.2f) | %5.2f ms/mb | %5.2f TF | %.2fx | PCC=%.6f\n",
                            dname.c_str(), l1, l2, dt_name(hdt).c_str(), payload_mb, r.avg_handoff_ms, r.avg_d2h_ms, r.avg_h2d_ms,
                            r.ms_per_mb, r.eff_tflops, spd, pcc);
                std::fflush(stdout);

                qcsv << dname << "," << l1 << "+" << l2 << "," << dt_name(hdt) << ","
                     << std::fixed << std::setprecision(3) << payload_mb << ","
                     << r.avg_d2h_ms << "," << r.avg_h2d_ms << "," << r.avg_handoff_ms << ","
                     << std::setprecision(3) << ho_gbs << "," << r.ms_per_mb << "," << r.eff_tflops << ","
                     << std::setprecision(1) << r.samples_per_sec << "," << std::setprecision(3) << spd << ","
                     << std::setprecision(6) << pcc << "\n";
            }
        }
        qcsv.close();

        // =====================================================================
        // TEST 4: Micro-Batch Depth Scaling (M = 1, 2, 4, 8, 16, 32)
        //         Quantifying Bubble Amortization on Optimal 5+7L e75->e150 (BFP8)
        // =====================================================================
        std::printf("\n[TEST 4] Micro-Batch Depth Scaling (M = 1..32, Bubble Amortization)...\n");
        std::fflush(stdout);
        std::ofstream dcsv(out_dir / "test4_microbatch_depth.csv");
        dcsv << "config,microbatches,wall_total_ms,ms_per_mb,eff_tflops,samples_per_sec,speedup_vs_solo_e150\n";

        for (int mcnt : {1, 2, 4, 8, 16, 32}) {
            sampler.set_phase("t4_depth_M" + std::to_string(mcnt));
            // Optimal: 5+7L e75->e150 with BFP8 boundary
            auto r_opt = run_overlapped_pipeline(e75, e150, mcnt, flops_mb, B,
                [&](int) { return run_resmlp_stage(x75, w75, 0, 5, DataType::BFLOAT8_B, ccfg_lofi, false); },
                [&](const Tensor& in, int) { return run_resmlp_stage(in, w150, 5, L_TOT, DataType::BFLOAT16, ccfg_lofi, true); });
            // Reversed naive: 6+6L e150->e75 with BF16 boundary
            auto r_rev = run_overlapped_pipeline(e150, e75, mcnt, flops_mb, B,
                [&](int) { return run_resmlp_stage(x150, w150, 0, 6, DataType::BFLOAT16, ccfg_lofi, false); },
                [&](const Tensor& in, int) { return run_resmlp_stage(in, w75, 6, L_TOT, DataType::BFLOAT16, ccfg_lofi, true); });

            std::printf("  [M=%2d] Optimal(5+7L e75->e150 BFP8): %5.2f ms/mb (%.2f TF, %.2fx) | Naive(6+6L e150->e75 BF16): %5.2f ms/mb (%.2f TF, %.2fx)\n",
                        mcnt, r_opt.ms_per_mb, r_opt.eff_tflops, solo150_ms / r_opt.ms_per_mb,
                        r_rev.ms_per_mb, r_rev.eff_tflops, solo150_ms / r_rev.ms_per_mb);
            std::fflush(stdout);

            dcsv << "optimal_5p7_e75_to_e150_BFP8," << mcnt << "," << std::fixed << std::setprecision(3)
                 << r_opt.wall_total_ms << "," << r_opt.ms_per_mb << "," << r_opt.eff_tflops << ","
                 << std::setprecision(1) << r_opt.samples_per_sec << "," << std::setprecision(3) << (solo150_ms / r_opt.ms_per_mb) << "\n";
            dcsv << "naive_6p6_e150_to_e75_BF16," << mcnt << "," << std::fixed << std::setprecision(3)
                 << r_rev.wall_total_ms << "," << r_rev.ms_per_mb << "," << r_rev.eff_tflops << ","
                 << std::setprecision(1) << r_rev.samples_per_sec << "," << std::setprecision(3) << (solo150_ms / r_rev.ms_per_mb) << "\n";
        }
        dcsv.close();

        // =====================================================================
        // TEST 5: Sustained 30-Second Dual-Card Asymmetric Pipeline Burn
        //         (Optimal 5+7L e75->e150 BFP8 Overlapped Streaming)
        // =====================================================================
        std::printf("\n[TEST 5] Sustained %d-Second Asymmetric Pipeline Burn (5+7L e75->e150 BFP8)...\n", sustained_sec);
        std::fflush(stdout);
        sampler.set_phase("test5_sustained_30s_pipeline");
        std::ofstream scsv(out_dir / "test5_sustained_pipeline.csv");
        scsv << "sec,eff_tflops,samples_per_sec,e150_power_w,e75_power_w,total_power_w,"
                "samples_per_joule,gflops_per_watt,e150_temp_c,e75_temp_c,e150_aiclk,e75_aiclk,aer_total\n";

        auto burn0 = Clock::now();
        int win = 0;
        while (!sampler.tripped()) {
            double el = std::chrono::duration<double>(Clock::now() - burn0).count();
            if (el >= static_cast<double>(sustained_sec)) break;
            auto r = run_overlapped_pipeline(e75, e150, 12, flops_mb, B,
                [&](int) { return run_resmlp_stage(x75, w75, 0, 5, DataType::BFLOAT8_B, ccfg_lofi, false); },
                [&](const Tensor& in, int) { return run_resmlp_stage(in, w150, 5, L_TOT, DataType::BFLOAT16, ccfg_lofi, true); });
            double tnow = std::chrono::duration<double>(Clock::now() - burn0).count();
            double p0 = sampler.m0().power(), p1 = sampler.m1().power(), ptot = p0 + p1;
            double spj = r.samples_per_sec / std::max(ptot, 1.0);
            double gfw = (r.eff_tflops * 1000.0) / std::max(ptot, 1.0);
            double t0c = sampler.m0().temp(), t1c = sampler.m1().temp();
            double c0 = sampler.m0().aiclk(), c1 = sampler.m1().aiclk();
            long long aer = sampler.m0().aer() + sampler.m1().aer();

            scsv << std::fixed << std::setprecision(2) << tnow << "," << r.eff_tflops << ","
                 << std::setprecision(1) << r.samples_per_sec << "," << p0 << "," << p1 << "," << ptot << ","
                 << spj << "," << gfw << "," << std::setprecision(2) << t0c << "," << t1c << ","
                 << std::setprecision(1) << c0 << "," << c1 << "," << aer << "\n";
            if (win % 10 == 0 || tnow >= sustained_sec - 1.0) {
                std::printf("  [t=%4.1fs] %.2f TF | %.0f smp/s | %.0fW (%.0f smp/J, %.1f GF/W) | e150=%.1fC e75=%.1fC | AER=%lld\n",
                            tnow, r.eff_tflops, r.samples_per_sec, ptot, spj, gfw, t0c, t1c, aer);
                std::fflush(stdout);
            }
            ++win;
        }
        scsv.close();

        x150.deallocate(true); x75.deallocate(true);
        w150.dealloc(); w75.dealloc();
    }

    // =========================================================================
    // TEST 3: Multi-Architecture Asymmetric Pipeline Shootout
    //         (12L Transformer, 8L Stacked GRU, 8L Stacked LSTM, Hybrid GRU->Tx)
    // =========================================================================
    std::printf("\n[TEST 3] Multi-Architecture Asymmetric Pipeline Shootout (e75->e150 vs e150->e75)...\n");
    std::fflush(stdout);
    std::ofstream acsv(out_dir / "test3_multi_arch_pipelines.csv");
    acsv << "architecture,config,direction,handoff_dtype,ms_per_mb,s1_ms,d2h_ms,h2d_ms,handoff_ms,s2_ms,"
            "eff_tflops,throughput_val,unit,speedup_vs_solo_e150\n";

    // --- Arch A: 12-Layer SwiGLU Transformer (D=1024, FFN=2816, S=512 & S=1024) ---
    for (uint32_t S : {512u, 1024u}) {
        constexpr uint32_t L = 12, D = 1024, FFN = 2816;
        constexpr int M_MB = 10;
        const double flops_mb = static_cast<double>(L) * (8.0 * S * D * D + 4.0 * S * S * D + 6.0 * S * D * FFN);
        TxWeights tw150, tw75;
        tw150.init(e150, L, D, FFN, S, DataType::BFLOAT8_B, 8000);
        tw75.init(e75, L, D, FFN, S, DataType::BFLOAT8_B, 8000);
        auto tx150 = to_dev_tile(e150, make_xavier(S * D, D, 8900 + S), ttnn::SimpleShape({1, 1, S, D}), DataType::BFLOAT16);
        auto tx75  = to_dev_tile(e75,  make_xavier(S * D, D, 8900 + S), ttnn::SimpleShape({1, 1, S, D}), DataType::BFLOAT16);

        // Solo e150 12L baseline
        sampler.set_phase("t3_tx_solo_S" + std::to_string(S));
        run_tx_stage(tx150, tw150, 0, L, DataType::BFLOAT16, ccfg_hifi2, ccfg_lofi, false).deallocate(true);
        Synchronize(e150);
        auto t0 = Clock::now();
        for (int m = 0; m < M_MB; ++m) run_tx_stage(tx150, tw150, 0, L, DataType::BFLOAT16, ccfg_hifi2, ccfg_lofi, false).deallocate(true);
        Synchronize(e150);
        double solo_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / M_MB;

        for (int dir = 0; dir < 2; ++dir) {
            std::string dname = (dir == 0) ? "e75_to_e150" : "e150_to_e75";
            uint32_t l1 = (dir == 0) ? 5 : 7;
            IDevice* sd = (dir == 0) ? e75 : e150;
            IDevice* dd = (dir == 0) ? e150 : e75;
            const TxWeights& sw = (dir == 0) ? tw75 : tw150;
            const TxWeights& dw = (dir == 0) ? tw150 : tw75;
            const Tensor& sx = (dir == 0) ? tx75 : tx150;

            sampler.set_phase("t3_tx_" + dname + "_S" + std::to_string(S));
            // Warmup
            run_overlapped_pipeline(sd, dd, 2, flops_mb, S,
                [&](int) { return run_tx_stage(sx, sw, 0, l1, DataType::BFLOAT8_B, ccfg_hifi2, ccfg_lofi, false); },
                [&](const Tensor& in, int) { return run_tx_stage(in, dw, l1, L, DataType::BFLOAT16, ccfg_hifi2, ccfg_lofi, true); });

            auto r = run_overlapped_pipeline(sd, dd, M_MB, flops_mb, S,
                [&](int) { return run_tx_stage(sx, sw, 0, l1, DataType::BFLOAT8_B, ccfg_hifi2, ccfg_lofi, false); },
                [&](const Tensor& in, int) { return run_tx_stage(in, dw, l1, L, DataType::BFLOAT16, ccfg_hifi2, ccfg_lofi, true); });
            double spd = solo_ms / r.ms_per_mb;
            std::printf("  [Transformer12L S=%4u | %-11s %u+%uL] %5.2f ms/mb (ho=%.2fms) | %5.2f TF | %7.0f tok/s | %.2fx vs solo e150\n",
                        S, dname.c_str(), l1, L - l1, r.ms_per_mb, r.avg_handoff_ms, r.eff_tflops, r.samples_per_sec, spd);
            std::fflush(stdout);
            acsv << "Transformer12L,S" << S << "_" << l1 << "p" << (L - l1) << "," << dname << ",BFP8,"
                 << std::fixed << std::setprecision(3) << r.ms_per_mb << "," << r.avg_s1_ms << ","
                 << r.avg_d2h_ms << "," << r.avg_h2d_ms << "," << r.avg_handoff_ms << "," << r.avg_s2_ms << ","
                 << r.eff_tflops << "," << std::setprecision(1) << r.samples_per_sec << ",tok/s,"
                 << std::setprecision(3) << spd << "\n";
        }
        tx150.deallocate(true); tx75.deallocate(true);
        tw150.dealloc(); tw75.dealloc();
    }

    // --- Arch B: 8-Layer Stacked GRU (H=1024, B=512, T=12) ---
    {
        constexpr uint32_t L = 8, H = 1024, B = 512, T = 12;
        constexpr int M_MB = 8;
        const double flops_mb = static_cast<double>(T) * L * 12.0 * B * H * H;
        GruWeights gw150, gw75;
        gw150.init(e150, L, H, DataType::BFLOAT8_B, 8200);
        gw75.init(e75, L, H, DataType::BFLOAT8_B, 8200);
        auto gx150 = to_dev_tile(e150, make_xavier(B * H, H, 8299), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16);
        auto gx75  = to_dev_tile(e75,  make_xavier(B * H, H, 8299), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16);

        sampler.set_phase("t3_gru_solo");
        run_gru_stage(e150, gx150, gw150, 0, L, T, B, H, DataType::BFLOAT16, ccfg_lofi).deallocate(true);
        Synchronize(e150);
        auto t0 = Clock::now();
        for (int m = 0; m < M_MB; ++m) run_gru_stage(e150, gx150, gw150, 0, L, T, B, H, DataType::BFLOAT16, ccfg_lofi).deallocate(true);
        Synchronize(e150);
        double solo_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / M_MB;

        for (int dir = 0; dir < 2; ++dir) {
            std::string dname = (dir == 0) ? "e75_to_e150" : "e150_to_e75";
            uint32_t l1 = (dir == 0) ? 3 : 5;
            IDevice* sd = (dir == 0) ? e75 : e150;
            IDevice* dd = (dir == 0) ? e150 : e75;
            const GruWeights& sw = (dir == 0) ? gw75 : gw150;
            const GruWeights& dw = (dir == 0) ? gw150 : gw75;
            const Tensor& sx = (dir == 0) ? gx75 : gx150;

            sampler.set_phase("t3_gru_" + dname);
            run_overlapped_pipeline(sd, dd, 2, flops_mb, B * T,
                [&](int) { return run_gru_stage(sd, sx, sw, 0, l1, T, B, H, DataType::BFLOAT8_B, ccfg_lofi); },
                [&](const Tensor& in, int) { return run_gru_stage(dd, in, dw, l1, L, T, B, H, DataType::BFLOAT16, ccfg_lofi); });
            auto r = run_overlapped_pipeline(sd, dd, M_MB, flops_mb, B * T,
                [&](int) { return run_gru_stage(sd, sx, sw, 0, l1, T, B, H, DataType::BFLOAT8_B, ccfg_lofi); },
                [&](const Tensor& in, int) { return run_gru_stage(dd, in, dw, l1, L, T, B, H, DataType::BFLOAT16, ccfg_lofi); });
            double spd = solo_ms / r.ms_per_mb;
            std::printf("  [StackedGRU8L   B= 512 | %-11s %u+%uL] %5.2f ms/mb (ho=%.2fms) | %5.2f TF | %7.0f tok/s | %.2fx vs solo e150\n",
                        dname.c_str(), l1, L - l1, r.ms_per_mb, r.avg_handoff_ms, r.eff_tflops, r.samples_per_sec, spd);
            std::fflush(stdout);
            acsv << "StackedGRU8L,B512_T12_" << l1 << "p" << (L - l1) << "," << dname << ",BFP8,"
                 << std::fixed << std::setprecision(3) << r.ms_per_mb << "," << r.avg_s1_ms << ","
                 << r.avg_d2h_ms << "," << r.avg_h2d_ms << "," << r.avg_handoff_ms << "," << r.avg_s2_ms << ","
                 << r.eff_tflops << "," << std::setprecision(1) << r.samples_per_sec << ",tok/s,"
                 << std::setprecision(3) << spd << "\n";
        }
        gx150.deallocate(true); gx75.deallocate(true);
        gw150.dealloc(); gw75.dealloc();
    }

    // --- Arch C: 8-Layer Stacked LSTM (H=1024, B=512, T=8) ---
    {
        constexpr uint32_t L = 8, H = 1024, B = 512, T = 8;
        constexpr int M_MB = 8;
        const double flops_mb = static_cast<double>(T) * L * 16.0 * B * H * H;
        LstmWeights lw150, lw75;
        lw150.init(e150, L, H, DataType::BFLOAT8_B, 8400);
        lw75.init(e75, L, H, DataType::BFLOAT8_B, 8400);
        auto lx150 = to_dev_tile(e150, make_xavier(B * H, H, 8499), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16);
        auto lx75  = to_dev_tile(e75,  make_xavier(B * H, H, 8499), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16);

        sampler.set_phase("t3_lstm_solo");
        run_lstm_stage(e150, lx150, lw150, 0, L, T, B, H, DataType::BFLOAT16, ccfg_lofi).deallocate(true);
        Synchronize(e150);
        auto t0 = Clock::now();
        for (int m = 0; m < M_MB; ++m) run_lstm_stage(e150, lx150, lw150, 0, L, T, B, H, DataType::BFLOAT16, ccfg_lofi).deallocate(true);
        Synchronize(e150);
        double solo_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / M_MB;

        for (int dir = 0; dir < 2; ++dir) {
            std::string dname = (dir == 0) ? "e75_to_e150" : "e150_to_e75";
            uint32_t l1 = (dir == 0) ? 3 : 5;
            IDevice* sd = (dir == 0) ? e75 : e150;
            IDevice* dd = (dir == 0) ? e150 : e75;
            const LstmWeights& sw = (dir == 0) ? lw75 : lw150;
            const LstmWeights& dw = (dir == 0) ? lw150 : lw75;
            const Tensor& sx = (dir == 0) ? lx75 : lx150;

            sampler.set_phase("t3_lstm_" + dname);
            run_overlapped_pipeline(sd, dd, 2, flops_mb, B * T,
                [&](int) { return run_lstm_stage(sd, sx, sw, 0, l1, T, B, H, DataType::BFLOAT8_B, ccfg_lofi); },
                [&](const Tensor& in, int) { return run_lstm_stage(dd, in, dw, l1, L, T, B, H, DataType::BFLOAT16, ccfg_lofi); });
            auto r = run_overlapped_pipeline(sd, dd, M_MB, flops_mb, B * T,
                [&](int) { return run_lstm_stage(sd, sx, sw, 0, l1, T, B, H, DataType::BFLOAT8_B, ccfg_lofi); },
                [&](const Tensor& in, int) { return run_lstm_stage(dd, in, dw, l1, L, T, B, H, DataType::BFLOAT16, ccfg_lofi); });
            double spd = solo_ms / r.ms_per_mb;
            std::printf("  [StackedLSTM8L  B= 512 | %-11s %u+%uL] %5.2f ms/mb (ho=%.2fms) | %5.2f TF | %7.0f tok/s | %.2fx vs solo e150\n",
                        dname.c_str(), l1, L - l1, r.ms_per_mb, r.avg_handoff_ms, r.eff_tflops, r.samples_per_sec, spd);
            std::fflush(stdout);
            acsv << "StackedLSTM8L,B512_T8_" << l1 << "p" << (L - l1) << "," << dname << ",BFP8,"
                 << std::fixed << std::setprecision(3) << r.ms_per_mb << "," << r.avg_s1_ms << ","
                 << r.avg_d2h_ms << "," << r.avg_h2d_ms << "," << r.avg_handoff_ms << "," << r.avg_s2_ms << ","
                 << r.eff_tflops << "," << std::setprecision(1) << r.samples_per_sec << ",tok/s,"
                 << std::setprecision(3) << spd << "\n";
        }
        lx150.deallocate(true); lx75.deallocate(true);
        lw150.dealloc(); lw75.dealloc();
    }

    // --- Arch D: Hybrid Heterogeneous Encoder-Decoder (3L GRU Encoder -> 6L SwiGLU Transformer Refiner) ---
    {
        constexpr uint32_t LG = 3, LT = 6, D = 1024, FFN = 2816, S = 512, T = 6;
        constexpr int M_MB = 10;
        const double flops_gru = static_cast<double>(T) * LG * 12.0 * S * D * D;
        const double flops_tx  = static_cast<double>(LT) * (8.0 * S * D * D + 4.0 * S * S * D + 6.0 * S * D * FFN);
        const double flops_mb  = flops_gru + flops_tx;

        GruWeights gw150, gw75;
        TxWeights tw150, tw75;
        gw150.init(e150, LG, D, DataType::BFLOAT8_B, 8600);
        gw75.init(e75, LG, D, DataType::BFLOAT8_B, 8600);
        tw150.init(e150, LT, D, FFN, S, DataType::BFLOAT8_B, 8700);
        tw75.init(e75, LT, D, FFN, S, DataType::BFLOAT8_B, 8700);
        auto hx150 = to_dev_tile(e150, make_xavier(S * D, D, 8801), ttnn::SimpleShape({1, 1, S, D}), DataType::BFLOAT16);
        auto hx75  = to_dev_tile(e75,  make_xavier(S * D, D, 8801), ttnn::SimpleShape({1, 1, S, D}), DataType::BFLOAT16);

        // Solo e150 baseline (3L GRU + 6L Tx on e150)
        sampler.set_phase("t3_hybrid_solo");
        {
            auto mid = run_gru_stage(e150, hx150, gw150, 0, LG, T, S, D, DataType::BFLOAT16, ccfg_lofi);
            run_tx_stage(mid, tw150, 0, LT, DataType::BFLOAT16, ccfg_hifi2, ccfg_lofi, true).deallocate(true);
            Synchronize(e150);
        }
        auto t0 = Clock::now();
        for (int m = 0; m < M_MB; ++m) {
            auto mid = run_gru_stage(e150, hx150, gw150, 0, LG, T, S, D, DataType::BFLOAT16, ccfg_lofi);
            run_tx_stage(mid, tw150, 0, LT, DataType::BFLOAT16, ccfg_hifi2, ccfg_lofi, true).deallocate(true);
        }
        Synchronize(e150);
        double solo_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / M_MB;

        // Recommended: GRU Encoder on e75 -> BFP8 Handoff -> Transformer Refiner on e150
        sampler.set_phase("t3_hybrid_e75_to_e150");
        run_overlapped_pipeline(e75, e150, 2, flops_mb, S,
            [&](int) { return run_gru_stage(e75, hx75, gw75, 0, LG, T, S, D, DataType::BFLOAT8_B, ccfg_lofi); },
            [&](const Tensor& in, int) { return run_tx_stage(in, tw150, 0, LT, DataType::BFLOAT16, ccfg_hifi2, ccfg_lofi, true); });
        auto r_opt = run_overlapped_pipeline(e75, e150, M_MB, flops_mb, S,
            [&](int) { return run_gru_stage(e75, hx75, gw75, 0, LG, T, S, D, DataType::BFLOAT8_B, ccfg_lofi); },
            [&](const Tensor& in, int) { return run_tx_stage(in, tw150, 0, LT, DataType::BFLOAT16, ccfg_hifi2, ccfg_lofi, true); });

        // Reversed: GRU Encoder on e150 -> BFP8 Handoff -> Transformer Refiner on e75
        sampler.set_phase("t3_hybrid_e150_to_e75");
        run_overlapped_pipeline(e150, e75, 2, flops_mb, S,
            [&](int) { return run_gru_stage(e150, hx150, gw150, 0, LG, T, S, D, DataType::BFLOAT8_B, ccfg_lofi); },
            [&](const Tensor& in, int) { return run_tx_stage(in, tw75, 0, LT, DataType::BFLOAT16, ccfg_hifi2, ccfg_lofi, true); });
        auto r_rev = run_overlapped_pipeline(e150, e75, M_MB, flops_mb, S,
            [&](int) { return run_gru_stage(e150, hx150, gw150, 0, LG, T, S, D, DataType::BFLOAT8_B, ccfg_lofi); },
            [&](const Tensor& in, int) { return run_tx_stage(in, tw75, 0, LT, DataType::BFLOAT16, ccfg_hifi2, ccfg_lofi, true); });

        std::printf("  [Hybrid GRU+Tx  S= 512 | e75_to_e150 3G+6T] %5.2f ms/mb (ho=%.2fms) | %5.2f TF | %7.0f tok/s | %.2fx vs solo e150\n",
                    r_opt.ms_per_mb, r_opt.avg_handoff_ms, r_opt.eff_tflops, r_opt.samples_per_sec, solo_ms / r_opt.ms_per_mb);
        std::printf("  [Hybrid GRU+Tx  S= 512 | e150_to_e75 3G+6T] %5.2f ms/mb (ho=%.2fms) | %5.2f TF | %7.0f tok/s | %.2fx vs solo e150\n",
                    r_rev.ms_per_mb, r_rev.avg_handoff_ms, r_rev.eff_tflops, r_rev.samples_per_sec, solo_ms / r_rev.ms_per_mb);
        std::fflush(stdout);

        acsv << "Hybrid_GRU_Tx,3L_GRU_6L_Tx_S512,e75_to_e150,BFP8," << std::fixed << std::setprecision(3)
             << r_opt.ms_per_mb << "," << r_opt.avg_s1_ms << "," << r_opt.avg_d2h_ms << "," << r_opt.avg_h2d_ms << ","
             << r_opt.avg_handoff_ms << "," << r_opt.avg_s2_ms << "," << r_opt.eff_tflops << ","
             << std::setprecision(1) << r_opt.samples_per_sec << ",tok/s," << std::setprecision(3) << (solo_ms / r_opt.ms_per_mb) << "\n";
        acsv << "Hybrid_GRU_Tx,3L_GRU_6L_Tx_S512,e150_to_e75,BFP8," << std::fixed << std::setprecision(3)
             << r_rev.ms_per_mb << "," << r_rev.avg_s1_ms << "," << r_rev.avg_d2h_ms << "," << r_rev.avg_h2d_ms << ","
             << r_rev.avg_handoff_ms << "," << r_rev.avg_s2_ms << "," << r_rev.eff_tflops << ","
             << std::setprecision(1) << r_rev.samples_per_sec << ",tok/s," << std::setprecision(3) << (solo_ms / r_rev.ms_per_mb) << "\n";

        hx150.deallocate(true); hx75.deallocate(true);
        gw150.dealloc(); gw75.dealloc(); tw150.dealloc(); tw75.dealloc();
    }
    acsv.close();

    sampler.stop();
    tt::tt_metal::detail::CloseDevices(devs);
    ::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    std::printf("\n=== EXP 09 COMPLETE ===\n");
    return 0;
}
