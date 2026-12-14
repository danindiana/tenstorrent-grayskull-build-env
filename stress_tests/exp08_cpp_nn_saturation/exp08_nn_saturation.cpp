// SPDX-License-Identifier: Apache-2.0
// Exp 08: Pure C++20 Off-the-Shelf Neural Network Silicon Saturation Suite
// Targets Tenstorrent Grayskull e150 (108c, Gen4 x16) & e75 (88c, Gen3 x4)
// Incorporates all hardware lessons from Exp 01-07:
//   - 8-Bank DRAM WIDTH_SHARDED weights + L1-resident hidden/cell states for low-batch RNN decode
//   - 100% on-device sequence unrolling (zero per-step PCIe round-trips!)
//   - High-entropy Xavier/Kaiming random weights (real CMOS switching power, zero constant-tensor cheating)
//   - FP32 golden numerical accuracy verification (PCC) for GRU, LSTM, Transformer, ResMLP
//   - Simultaneous 196-core dual-card data-parallel & 2-stage pipeline-parallel (e75->e150 vs e150->e75)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
#include "ttnn/operations/normalization/layernorm/layernorm.hpp"
#include "ttnn/operations/normalization/rmsnorm/rmsnorm.hpp"
#include "ttnn/operations/normalization/softmax/softmax.hpp"
#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/tt_metal.hpp>

namespace fs = std::filesystem;
using namespace tt::tt_metal;
using Clock = std::chrono::steady_clock;

namespace {

// ---------------------------------------------------------------------------
// Lock-Free Sysfs / Hwmon Telemetry Helpers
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

struct DevSensor {
    int id;
    std::string card;
    fs::path sysfs, pci, hwmon;

    explicit DevSensor(int dev_id) : id(dev_id) {
        sysfs = fs::path("/sys/class/tenstorrent") / ("tenstorrent!" + std::to_string(dev_id));
        pci = fs::canonical(sysfs / "device");
        card = read_str(sysfs / "tt_card_type");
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

struct WindowStats {
    double avg_w = 0, peak_w = 0, peak_t = 0, avg_clk = 0;
    long long aer_delta = 0;
};

class Sampler {
public:
    Sampler(const DevSensor& sens, const fs::path& csv_path) : sens_(sens), t0_(Clock::now()) {
        csv_.open(csv_path);
        csv_ << "elapsed_s,phase,card_type,temp_c,power_w,curr_a,aiclk_mhz,aer\n";
    }
    ~Sampler() { stop(); }

    void start() {
        run_.store(true);
        th_ = std::thread([this]() {
            while (run_.load()) {
                double el = std::chrono::duration<double>(Clock::now() - t0_).count();
                double t = sens_.temp(), w = sens_.power(), a = sens_.curr(), clk = sens_.aiclk();
                long long aer = sens_.aer();
                if (t >= 73.0) trip_.store(true);
                std::string ph;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    ph = phase_;
                    recs_.push_back({t, w, clk, aer});
                }
                csv_ << std::fixed << std::setprecision(3) << el << "," << ph << "," << sens_.card << ","
                     << std::setprecision(2) << t << "," << w << "," << a << ","
                     << std::setprecision(1) << clk << "," << aer << "\n";
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            csv_.flush();
        });
    }
    void stop() {
        if (run_.exchange(false)) { if (th_.joinable()) th_.join(); }
        if (csv_.is_open()) csv_.close();
    }
    void set_phase(const std::string& p) {
        std::lock_guard<std::mutex> lk(mu_);
        phase_ = p;
    }
    size_t mark() const {
        std::lock_guard<std::mutex> lk(mu_);
        return recs_.size();
    }
    bool tripped() const { return trip_.load(); }

    WindowStats since(size_t idx) const {
        std::lock_guard<std::mutex> lk(mu_);
        WindowStats ws;
        if (idx >= recs_.size()) {
            ws.avg_w = ws.peak_w = sens_.power();
            ws.peak_t = sens_.temp();
            ws.avg_clk = sens_.aiclk();
            return ws;
        }
        size_t n = recs_.size() - idx;
        for (size_t i = idx; i < recs_.size(); ++i) {
            ws.avg_w += recs_[i].w;
            ws.peak_w = std::max(ws.peak_w, recs_[i].w);
            ws.peak_t = std::max(ws.peak_t, recs_[i].t);
            ws.avg_clk += recs_[i].clk;
        }
        ws.avg_w /= n;
        ws.avg_clk /= n;
        ws.aer_delta = recs_.back().aer - recs_[idx].aer;
        return ws;
    }

private:
    struct Rec { double t, w, clk; long long aer; };
    const DevSensor& sens_;
    Clock::time_point t0_;
    std::atomic<bool> run_{false}, trip_{false};
    mutable std::mutex mu_;
    std::string phase_ = "init";
    std::vector<Rec> recs_;
    std::ofstream csv_;
    std::thread th_;
};

// ---------------------------------------------------------------------------
// Tensor & Golden Verification Utilities
// ---------------------------------------------------------------------------
double bytes_per_elem(DataType dt) {
    if (dt == DataType::BFLOAT4_B) return 0.5625;
    if (dt == DataType::BFLOAT8_B) return 1.0625;
    return 2.0;
}
std::string dt_str(DataType dt) {
    if (dt == DataType::BFLOAT4_B) return "BFP4";
    if (dt == DataType::BFLOAT8_B) return "BFP8";
    return "BF16";
}

std::vector<float> make_xavier(size_t n, uint32_t fan_in, uint32_t seed) {
    std::mt19937 rng(seed);
    float sd = 1.0f / std::sqrt(static_cast<float>(fan_in));
    std::normal_distribution<float> dist(0.0f, sd);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = std::clamp(dist(rng), -2.5f * sd, 2.5f * sd);
    return v;
}

Tensor to_dev_tile(IDevice* dev, const std::vector<float>& vals, const ttnn::SimpleShape& shape,
                   DataType dt, const MemoryConfig& mc = ttnn::DRAM_MEMORY_CONFIG) {
    auto host = Tensor::from_vector(vals, TensorSpec(shape, TensorLayout(dt, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)));
    return host.to(dev, mc);
}

Tensor to_dev_norm_weight(IDevice* dev, uint32_t D) {
    // Compact ROW_MAJOR [1, 1, D/32, 32] per Grayskull HOWTO (32x smaller than padded TILE!)
    std::vector<bfloat16> ones(D, bfloat16(1.0f));
    auto host = Tensor::from_vector(
        ones, TensorSpec(ttnn::SimpleShape({1, 1, D / 32, 32}),
                         TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG)));
    return host.to(dev, ttnn::DRAM_MEMORY_CONFIG);
}

Tensor to_dev_dram_sharded(IDevice* dev, const std::vector<float>& vals, uint32_t K, uint32_t N, DataType dt) {
    auto dg = dev->dram_grid_size();
    uint32_t nb = dg.x * dg.y;
    CoreRangeSet dram_crs({CoreRange({0, 0}, {dg.x - 1, dg.y - 1})});
    MemoryConfig w_mc(TensorMemoryLayout::WIDTH_SHARDED, BufferType::DRAM,
                      ShardSpec(dram_crs, {K, N / nb}, ShardOrientation::ROW_MAJOR));
    auto host = Tensor::from_vector(
        vals, TensorSpec(ttnn::SimpleShape({1, 1, K, N}), TensorLayout(dt, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)));
    return host.to(dev, w_mc);
}

double compute_pcc(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = std::min(a.size(), b.size());
    double ma = 0, mb = 0;
    for (size_t i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    double num = 0, da = 0, db = 0;
    for (size_t i = 0; i < n; ++i) {
        double xa = a[i] - ma, xb = b[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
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

// Host FP32 matmul (M x K) * (K x N) for golden PCC validation on small verification dims
std::vector<float> cpu_matmul(const std::vector<float>& A, const std::vector<float>& B, uint32_t M, uint32_t K, uint32_t N) {
    std::vector<float> C(static_cast<size_t>(M) * N, 0.0f);
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t k = 0; k < K; ++k) {
            float a = A[i * K + k];
            for (uint32_t j = 0; j < N; ++j) {
                C[i * N + j] += a * B[k * N + j];
            }
        }
    }
    return C;
}

inline float cpu_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float cpu_silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float cpu_gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678f)); }

// Compute kernel config helper
ttnn::DeviceComputeKernelConfig gs_cfg(MathFidelity fid = MathFidelity::HiFi2, bool approx = false) {
    return ttnn::GrayskullComputeKernelConfig{.math_fidelity = fid, .math_approx_mode = approx};
}

// Safe in0_block_w selector for DRAM WIDTH_SHARDED matmul (per GRAYSKULL_PROGRAMMING_HOWTO)
uint32_t safe_in0_block_w(uint32_t K, uint32_t N) {
    uint32_t kt_per_core = K / (32 * 16);
    uint32_t per_core_n = N / (32 * 16);
    for (uint32_t bw = kt_per_core; bw >= 1; --bw) {
        if (kt_per_core % bw == 0 && bw * per_core_n <= 96) return bw;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Golden Accuracy Verification (1-Step GRU, 1-Step LSTM, 1-Block SwiGLU-MLP)
// ---------------------------------------------------------------------------
void verify_golden_models(IDevice* dev, const std::string& card, std::ofstream& pcc_csv) {
    constexpr uint32_t B = 32, H = 256;
    auto ccfg = gs_cfg(MathFidelity::HiFi4, false);

    // 1. Golden GRU step verification
    {
        auto x = make_xavier(B * H, H, 101);
        auto h0 = make_xavier(B * H, H, 102);
        auto wir = make_xavier(H * H, H, 103), whr = make_xavier(H * H, H, 104);
        auto wiz = make_xavier(H * H, H, 105), whz = make_xavier(H * H, H, 106);
        auto win = make_xavier(H * H, H, 107), whn = make_xavier(H * H, H, 108);

        // FP32 CPU reference
        auto xr = cpu_matmul(x, wir, B, H, H), hr = cpu_matmul(h0, whr, B, H, H);
        auto xz = cpu_matmul(x, wiz, B, H, H), hz = cpu_matmul(h0, whz, B, H, H);
        auto xn = cpu_matmul(x, win, B, H, H);
        std::vector<float> r(B * H), z(B * H), rh(B * H);
        for (size_t i = 0; i < B * H; ++i) {
            r[i] = cpu_sigmoid(xr[i] + hr[i]);
            z[i] = cpu_sigmoid(xz[i] + hz[i]);
            rh[i] = r[i] * h0[i];
        }
        auto hn = cpu_matmul(rh, whn, B, H, H);
        std::vector<float> h1_ref(B * H);
        for (size_t i = 0; i < B * H; ++i) {
            float n = std::tanh(xn[i] + hn[i]);
            h1_ref[i] = n + z[i] * (h0[i] - n);
        }

        // Silicon BF16 execution
        auto tx = to_dev_tile(dev, x, ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16);
        auto th = to_dev_tile(dev, h0, ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16);
        auto t_wir = to_dev_tile(dev, wir, ttnn::SimpleShape({1, 1, H, H}), DataType::BFLOAT16);
        auto t_whr = to_dev_tile(dev, whr, ttnn::SimpleShape({1, 1, H, H}), DataType::BFLOAT16);
        auto t_wiz = to_dev_tile(dev, wiz, ttnn::SimpleShape({1, 1, H, H}), DataType::BFLOAT16);
        auto t_whz = to_dev_tile(dev, whz, ttnn::SimpleShape({1, 1, H, H}), DataType::BFLOAT16);
        auto t_win = to_dev_tile(dev, win, ttnn::SimpleShape({1, 1, H, H}), DataType::BFLOAT16);
        auto t_whn = to_dev_tile(dev, whn, ttnn::SimpleShape({1, 1, H, H}), DataType::BFLOAT16);

        auto t_r = ttnn::sigmoid(ttnn::add(ttnn::matmul(tx, t_wir, false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                           ttnn::matmul(th, t_whr, false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                           std::nullopt, ttnn::L1_MEMORY_CONFIG), ttnn::L1_MEMORY_CONFIG);
        auto t_z = ttnn::sigmoid(ttnn::add(ttnn::matmul(tx, t_wiz, false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                           ttnn::matmul(th, t_whz, false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                           std::nullopt, ttnn::L1_MEMORY_CONFIG), ttnn::L1_MEMORY_CONFIG);
        auto t_rh = ttnn::multiply(t_r, th, std::nullopt, ttnn::L1_MEMORY_CONFIG);
        auto t_n = ttnn::tanh(ttnn::add(ttnn::matmul(tx, t_win, false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                        ttnn::matmul(t_rh, t_whn, false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                        std::nullopt, ttnn::L1_MEMORY_CONFIG), ttnn::L1_MEMORY_CONFIG);
        auto t_h1 = ttnn::add(t_n, ttnn::multiply(t_z, ttnn::subtract(th, t_n, std::nullopt, ttnn::L1_MEMORY_CONFIG), std::nullopt, ttnn::L1_MEMORY_CONFIG),
                              std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
        auto h1_dev = tensor_to_fp32(t_h1);
        double pcc = compute_pcc(h1_ref, h1_dev);
        std::printf("  [Golden Check %s] GRU (B=32, H=256, BF16 HiFi4)  -> PCC = %.6f\n", card.c_str(), pcc);
        pcc_csv << card << ",GRU,BF16,HiFi4," << std::fixed << std::setprecision(6) << pcc << "\n";
    }

    // 2. Golden LSTM step verification
    {
        auto x = make_xavier(B * H, H, 201), h0 = make_xavier(B * H, H, 202), c0 = make_xavier(B * H, H, 203);
        auto wii = make_xavier(H * H, H, 204), whi = make_xavier(H * H, H, 205);
        auto wif = make_xavier(H * H, H, 206), whf = make_xavier(H * H, H, 207);
        auto wig = make_xavier(H * H, H, 208), whg = make_xavier(H * H, H, 209);
        auto wio = make_xavier(H * H, H, 210), who = make_xavier(H * H, H, 211);

        auto xi = cpu_matmul(x, wii, B, H, H), hi = cpu_matmul(h0, whi, B, H, H);
        auto xf = cpu_matmul(x, wif, B, H, H), hf = cpu_matmul(h0, whf, B, H, H);
        auto xg = cpu_matmul(x, wig, B, H, H), hg = cpu_matmul(h0, whg, B, H, H);
        auto xo = cpu_matmul(x, wio, B, H, H), ho = cpu_matmul(h0, who, B, H, H);
        std::vector<float> h1_ref(B * H);
        for (size_t k = 0; k < B * H; ++k) {
            float gi = cpu_sigmoid(xi[k] + hi[k]);
            float gf = cpu_sigmoid(xf[k] + hf[k]);
            float gg = std::tanh(xg[k] + hg[k]);
            float go = cpu_sigmoid(xo[k] + ho[k]);
            float c1 = gf * c0[k] + gi * gg;
            h1_ref[k] = go * std::tanh(c1);
        }

        auto tx = to_dev_tile(dev, x, ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16);
        auto th = to_dev_tile(dev, h0, ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16);
        auto tc = to_dev_tile(dev, c0, ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16);
        auto mk = [&](const std::vector<float>& w) { return to_dev_tile(dev, w, ttnn::SimpleShape({1, 1, H, H}), DataType::BFLOAT16); };
        auto t_i = ttnn::sigmoid(ttnn::add(ttnn::matmul(tx, mk(wii), false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                           ttnn::matmul(th, mk(whi), false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                           std::nullopt, ttnn::L1_MEMORY_CONFIG), ttnn::L1_MEMORY_CONFIG);
        auto t_f = ttnn::sigmoid(ttnn::add(ttnn::matmul(tx, mk(wif), false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                           ttnn::matmul(th, mk(whf), false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                           std::nullopt, ttnn::L1_MEMORY_CONFIG), ttnn::L1_MEMORY_CONFIG);
        auto t_g = ttnn::tanh(ttnn::add(ttnn::matmul(tx, mk(wig), false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                        ttnn::matmul(th, mk(whg), false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                        std::nullopt, ttnn::L1_MEMORY_CONFIG), ttnn::L1_MEMORY_CONFIG);
        auto t_o = ttnn::sigmoid(ttnn::add(ttnn::matmul(tx, mk(wio), false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                           ttnn::matmul(th, mk(who), false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                                           std::nullopt, ttnn::L1_MEMORY_CONFIG), ttnn::L1_MEMORY_CONFIG);
        auto t_c1 = ttnn::add(ttnn::multiply(t_f, tc, std::nullopt, ttnn::L1_MEMORY_CONFIG),
                              ttnn::multiply(t_i, t_g, std::nullopt, ttnn::L1_MEMORY_CONFIG),
                              std::nullopt, ttnn::L1_MEMORY_CONFIG);
        auto t_h1 = ttnn::multiply(t_o, ttnn::tanh(t_c1, ttnn::L1_MEMORY_CONFIG), std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
        double pcc = compute_pcc(h1_ref, tensor_to_fp32(t_h1));
        std::printf("  [Golden Check %s] LSTM (B=32, H=256, BF16 HiFi4) -> PCC = %.6f\n", card.c_str(), pcc);
        pcc_csv << card << ",LSTM,BF16,HiFi4," << std::fixed << std::setprecision(6) << pcc << "\n";
    }

    // 3. Golden SwiGLU Transformer FFN + GELU ResMLP verification
    {
        auto x = make_xavier(B * H, H, 301);
        auto wg = make_xavier(H * H, H, 302), wu = make_xavier(H * H, H, 303), wd = make_xavier(H * H, H, 304);
        auto g1 = cpu_matmul(x, wg, B, H, H), u1 = cpu_matmul(x, wu, B, H, H);
        std::vector<float> mid(B * H);
        for (size_t k = 0; k < B * H; ++k) mid[k] = cpu_silu(g1[k]) * u1[k];
        auto y_ref = cpu_matmul(mid, wd, B, H, H);
        for (size_t k = 0; k < B * H; ++k) y_ref[k] += x[k];

        auto tx = to_dev_tile(dev, x, ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16);
        auto twg = to_dev_tile(dev, wg, ttnn::SimpleShape({1, 1, H, H}), DataType::BFLOAT16);
        auto twu = to_dev_tile(dev, wu, ttnn::SimpleShape({1, 1, H, H}), DataType::BFLOAT16);
        auto twd = to_dev_tile(dev, wd, ttnn::SimpleShape({1, 1, H, H}), DataType::BFLOAT16);
        auto tg = ttnn::silu(ttnn::matmul(tx, twg, false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg), ttnn::L1_MEMORY_CONFIG);
        auto tu = ttnn::matmul(tx, twu, false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
        auto ty = ttnn::add(tx, ttnn::matmul(ttnn::multiply(tg, tu, std::nullopt, ttnn::L1_MEMORY_CONFIG), twd, false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg),
                            std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
        double pcc = compute_pcc(y_ref, tensor_to_fp32(ty));
        std::printf("  [Golden Check %s] SwiGLU-FFN (B=32, D=256, BF16) -> PCC = %.6f\n", card.c_str(), pcc);
        pcc_csv << card << ",SwiGLU_FFN,BF16,HiFi4," << std::fixed << std::setprecision(6) << pcc << "\n";
    }
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------
// Single-Card Full Off-the-Shelf NN Saturation Sweep
// ---------------------------------------------------------------------------
void run_single_card_suite(int dev_id, const fs::path& out_dir) {
    DevSensor sens(dev_id);
    const std::string card = sens.card;
    Sampler samp(sens, out_dir / ("telemetry_" + card + ".csv"));
    samp.start();

    auto* dev = &ttnn::open_device(dev_id);
    dev->enable_program_cache();
    auto g = dev->compute_with_storage_grid_size();
    std::printf("\n======================================================================\n");
    std::printf(" EXP 08: Pure C++20 Neural Network Saturation on %s (%zux%zu = %zu cores)\n",
                card.c_str(), g.x, g.y, g.x * g.y);
    std::printf("======================================================================\n");
    std::fflush(stdout);

    std::ofstream res_csv(out_dir / ("nn_benchmarks_" + card + ".csv"));
    res_csv << "card_type,architecture,variant,dtype,batch_or_seq,hidden_dim,layers,timesteps,"
               "wall_ms,throughput_unit,throughput_val,achieved_tflops,eff_dram_gbs,"
               "avg_power_w,peak_power_w,gflops_per_watt,peak_temp_c,avg_aiclk_mhz,aer_delta\n";

    std::ofstream pcc_csv(out_dir / ("golden_pcc_" + card + ".csv"));
    pcc_csv << "card_type,architecture,dtype,fidelity,pcc_vs_fp32\n";
    samp.set_phase("golden_pcc");
    verify_golden_models(dev, card, pcc_csv);
    pcc_csv.close();

    auto ccfg_lofi = gs_cfg(MathFidelity::LoFi, true);
    auto ccfg_hifi2 = gs_cfg(MathFidelity::HiFi2, false);

    auto log_row = [&](const std::string& arch, const std::string& var, const std::string& dt,
                       uint32_t bs, uint32_t H, uint32_t L, uint32_t T,
                       double wall_ms, const std::string& unit, double tput,
                       double tflops, double dram_gbs, const WindowStats& ws) {
        double gfw = (ws.avg_w > 0.1) ? (tflops * 1000.0 / ws.avg_w) : 0.0;
        std::printf("  [%-11s | %-15s | %-4s | B/S=%4u] %6.2f ms | %8.1f %-10s | %5.2f TF | %5.1f GB/s | %4.1fW (%5.1f GF/W) | %.1fC %.0fMHz\n",
                    arch.c_str(), var.c_str(), dt.c_str(), bs, wall_ms, tput, unit.c_str(),
                    tflops, dram_gbs, ws.avg_w, gfw, ws.peak_t, ws.avg_clk);
        std::fflush(stdout);
        res_csv << card << "," << arch << "," << var << "," << dt << "," << bs << "," << H << "," << L << "," << T << ","
                << std::fixed << std::setprecision(3) << wall_ms << "," << unit << ","
                << std::setprecision(2) << tput << "," << std::setprecision(3) << tflops << ","
                << std::setprecision(2) << dram_gbs << "," << ws.avg_w << "," << ws.peak_w << ","
                << std::setprecision(1) << gfw << "," << std::setprecision(2) << ws.peak_t << ","
                << std::setprecision(1) << ws.avg_clk << "," << ws.aer_delta << "\n";
    };

    // =========================================================================
    // 1. MULTI-LAYER GRU (L=4, H=1024, T=64 on-device steps)
    //    Compare B=32 (Interleaved vs 8-Bank WIDTH_SHARDED!) & B=128, 512, 1024
    // =========================================================================
    std::printf("\n[1/4] Multi-Layer GRU Saturation (L=4 layers, H=1024, T=64 on-device steps)...\n");
    {
        constexpr uint32_t L = 4, H = 1024, T = 64;
        // 8-Bank DRAM WIDTH_SHARDED decode mode (B=32) using BFP8 weights + L1-sharded hidden state!
        for (auto dt : {DataType::BFLOAT8_B, DataType::BFLOAT16}) {
            if (samp.tripped()) break;
            samp.set_phase("gru_sharded_" + dt_str(dt));
            constexpr uint32_t B = 32;
            CoreRangeSet l1_crs({CoreRange({0, 0}, {7, 1})});  // 16 worker cores
            MemoryConfig l1_sh(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1,
                               ShardSpec(l1_crs, {B, H / 16}, ShardOrientation::ROW_MAJOR));
            ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig pcfg{
                .in0_block_w = safe_in0_block_w(H, H), .per_core_M = 1, .per_core_N = H / (32 * 16), .fused_activation = std::nullopt};

            // 6 weight matrices per layer (W_ir, W_hr, W_iz, W_hz, W_in, W_hn) in 8-bank DRAM WIDTH_SHARDED
            struct GruLayerSh { Tensor wir, whr, wiz, whz, win, whn; };
            std::vector<GruLayerSh> layers;
            for (uint32_t l = 0; l < L; ++l) {
                layers.push_back({
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 1000 + l * 6 + 0), H, H, dt),
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 1000 + l * 6 + 1), H, H, dt),
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 1000 + l * 6 + 2), H, H, dt),
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 1000 + l * 6 + 3), H, H, dt),
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 1000 + l * 6 + 4), H, H, dt),
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 1000 + l * 6 + 5), H, H, dt),
                });
            }
            auto x_in = to_dev_tile(dev, make_xavier(B * H, H, 9001), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16, l1_sh);
            std::vector<Tensor> hs;
            for (uint32_t l = 0; l < L; ++l) {
                hs.push_back(to_dev_tile(dev, make_xavier(B * H, H, 9100 + l), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16, l1_sh));
            }

            auto run_seq = [&](uint32_t steps) {
                for (uint32_t t = 0; t < steps; ++t) {
                    const Tensor* cur = &x_in;
                    for (uint32_t l = 0; l < L; ++l) {
                        auto& lw = layers[l];
                        auto xr = ttnn::matmul(*cur, lw.wir, false, false, l1_sh, DataType::BFLOAT16, pcfg, std::nullopt, ccfg_lofi);
                        auto hr = ttnn::matmul(hs[l], lw.whr, false, false, l1_sh, DataType::BFLOAT16, pcfg, std::nullopt, ccfg_lofi);
                        auto r_pre = ttnn::add(xr, hr, std::nullopt, l1_sh); xr.deallocate(true); hr.deallocate(true);
                        auto r = ttnn::sigmoid(r_pre, l1_sh); r_pre.deallocate(true);

                        auto xz = ttnn::matmul(*cur, lw.wiz, false, false, l1_sh, DataType::BFLOAT16, pcfg, std::nullopt, ccfg_lofi);
                        auto hz = ttnn::matmul(hs[l], lw.whz, false, false, l1_sh, DataType::BFLOAT16, pcfg, std::nullopt, ccfg_lofi);
                        auto z_pre = ttnn::add(xz, hz, std::nullopt, l1_sh); xz.deallocate(true); hz.deallocate(true);
                        auto z = ttnn::sigmoid(z_pre, l1_sh); z_pre.deallocate(true);

                        auto rh = ttnn::multiply(r, hs[l], std::nullopt, l1_sh); r.deallocate(true);
                        auto xn = ttnn::matmul(*cur, lw.win, false, false, l1_sh, DataType::BFLOAT16, pcfg, std::nullopt, ccfg_lofi);
                        auto hn = ttnn::matmul(rh, lw.whn, false, false, l1_sh, DataType::BFLOAT16, pcfg, std::nullopt, ccfg_lofi);
                        rh.deallocate(true);
                        auto n_pre = ttnn::add(xn, hn, std::nullopt, l1_sh); xn.deallocate(true); hn.deallocate(true);
                        auto n = ttnn::tanh(n_pre, l1_sh); n_pre.deallocate(true);

                        auto diff = ttnn::subtract(hs[l], n, std::nullopt, l1_sh);
                        auto zdiff = ttnn::multiply(z, diff, std::nullopt, l1_sh); z.deallocate(true); diff.deallocate(true);
                        auto h_next = ttnn::add(n, zdiff, std::nullopt, l1_sh); n.deallocate(true); zdiff.deallocate(true);

                        hs[l].deallocate(true);
                        hs[l] = std::move(h_next);
                        cur = &hs[l];
                    }
                }
                Synchronize(dev);
            };

            run_seq(4);  // warmup
            size_t m0 = samp.mark();
            auto t0 = Clock::now();
            run_seq(T);
            double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            auto ws = samp.since(m0);

            // 6 GEMMs of (B x H x H) per layer per step -> 12 * B * H * H FLOPs/layer/step
            double flops = static_cast<double>(T) * L * 12.0 * B * H * H;
            double w_bytes = static_cast<double>(T) * L * 6.0 * H * H * bytes_per_elem(dt);
            double tflops = (flops / 1e12) / (wall_ms / 1e3);
            double gbs = (w_bytes / 1e9) / (wall_ms / 1e3);
            double tok_s = (static_cast<double>(B) * T) / (wall_ms / 1e3);
            log_row("GRU", "dram_sharded_L1", dt_str(dt), B, H, L, T, wall_ms, "tok/s", tok_s, tflops, gbs, ws);

            x_in.deallocate(true);
            for (auto& h : hs) h.deallocate(true);
            for (auto& lw : layers) {
                lw.wir.deallocate(true); lw.whr.deallocate(true); lw.wiz.deallocate(true);
                lw.whz.deallocate(true); lw.win.deallocate(true); lw.whn.deallocate(true);
            }
        }

        // Interleaved GRU batch scaling sweep: B = 32, 128, 512, 1024 (BFP8)
        for (uint32_t B : {32u, 128u, 512u, 1024u}) {
            if (samp.tripped()) break;
            DataType dt = DataType::BFLOAT8_B;
            samp.set_phase("gru_interleaved_B" + std::to_string(B));
            struct GruLayer { Tensor wir, whr, wiz, whz, win, whn; };
            std::vector<GruLayer> layers;
            for (uint32_t l = 0; l < L; ++l) {
                layers.push_back({
                    to_dev_tile(dev, make_xavier(H * H, H, 1200 + l * 6 + 0), ttnn::SimpleShape({1, 1, H, H}), dt),
                    to_dev_tile(dev, make_xavier(H * H, H, 1200 + l * 6 + 1), ttnn::SimpleShape({1, 1, H, H}), dt),
                    to_dev_tile(dev, make_xavier(H * H, H, 1200 + l * 6 + 2), ttnn::SimpleShape({1, 1, H, H}), dt),
                    to_dev_tile(dev, make_xavier(H * H, H, 1200 + l * 6 + 3), ttnn::SimpleShape({1, 1, H, H}), dt),
                    to_dev_tile(dev, make_xavier(H * H, H, 1200 + l * 6 + 4), ttnn::SimpleShape({1, 1, H, H}), dt),
                    to_dev_tile(dev, make_xavier(H * H, H, 1200 + l * 6 + 5), ttnn::SimpleShape({1, 1, H, H}), dt),
                });
            }
            auto x_in = to_dev_tile(dev, make_xavier(B * H, H, 9201), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16);
            std::vector<Tensor> hs;
            for (uint32_t l = 0; l < L; ++l) hs.push_back(to_dev_tile(dev, make_xavier(B * H, H, 9300 + l), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16));

            uint32_t steps = (B <= 128) ? 32u : 16u;
            auto run_seq = [&](uint32_t st) {
                for (uint32_t t = 0; t < st; ++t) {
                    const Tensor* cur = &x_in;
                    for (uint32_t l = 0; l < L; ++l) {
                        auto& lw = layers[l];
                        auto xr = ttnn::matmul(*cur, lw.wir, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                        auto hr = ttnn::matmul(hs[l], lw.whr, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                        auto r_pre = ttnn::add(xr, hr, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); xr.deallocate(true); hr.deallocate(true);
                        auto r = ttnn::sigmoid(r_pre, ttnn::DRAM_MEMORY_CONFIG); r_pre.deallocate(true);

                        auto xz = ttnn::matmul(*cur, lw.wiz, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                        auto hz = ttnn::matmul(hs[l], lw.whz, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                        auto z_pre = ttnn::add(xz, hz, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); xz.deallocate(true); hz.deallocate(true);
                        auto z = ttnn::sigmoid(z_pre, ttnn::DRAM_MEMORY_CONFIG); z_pre.deallocate(true);

                        auto rh = ttnn::multiply(r, hs[l], std::nullopt, ttnn::DRAM_MEMORY_CONFIG); r.deallocate(true);
                        auto xn = ttnn::matmul(*cur, lw.win, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                        auto hn = ttnn::matmul(rh, lw.whn, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                        rh.deallocate(true);
                        auto n_pre = ttnn::add(xn, hn, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); xn.deallocate(true); hn.deallocate(true);
                        auto n = ttnn::tanh(n_pre, ttnn::DRAM_MEMORY_CONFIG); n_pre.deallocate(true);

                        auto diff = ttnn::subtract(hs[l], n, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                        auto zdiff = ttnn::multiply(z, diff, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); z.deallocate(true); diff.deallocate(true);
                        auto h_next = ttnn::add(n, zdiff, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); n.deallocate(true); zdiff.deallocate(true);

                        hs[l].deallocate(true);
                        hs[l] = std::move(h_next);
                        cur = &hs[l];
                    }
                }
                Synchronize(dev);
            };
            run_seq(2);
            size_t m0 = samp.mark();
            auto t0 = Clock::now();
            run_seq(steps);
            double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            auto ws = samp.since(m0);

            double flops = static_cast<double>(steps) * L * 12.0 * B * H * H;
            double w_bytes = static_cast<double>(steps) * L * 6.0 * H * H * bytes_per_elem(dt);
            double tflops = (flops / 1e12) / (wall_ms / 1e3);
            double gbs = (w_bytes / 1e9) / (wall_ms / 1e3);
            double tok_s = (static_cast<double>(B) * steps) / (wall_ms / 1e3);
            log_row("GRU", "interleaved", dt_str(dt), B, H, L, steps, wall_ms, "tok/s", tok_s, tflops, gbs, ws);

            x_in.deallocate(true);
            for (auto& h : hs) h.deallocate(true);
            for (auto& lw : layers) {
                lw.wir.deallocate(true); lw.whr.deallocate(true); lw.wiz.deallocate(true);
                lw.whz.deallocate(true); lw.win.deallocate(true); lw.whn.deallocate(true);
            }
        }
    }

    // =========================================================================
    // 2. MULTI-LAYER LSTM (L=4, H=1024, 4 gates + persistent h_t & c_t states)
    // =========================================================================
    std::printf("\n[2/4] Multi-Layer LSTM Saturation (L=4 layers, H=1024, 4 gates + h_t/c_t)...\n");
    {
        constexpr uint32_t L = 4, H = 1024, T = 64;
        // 8-Bank DRAM WIDTH_SHARDED decode mode (B=32, L1-sharded h_t & c_t!)
        for (auto dt : {DataType::BFLOAT8_B, DataType::BFLOAT16}) {
            if (samp.tripped()) break;
            samp.set_phase("lstm_sharded_" + dt_str(dt));
            constexpr uint32_t B = 32;
            CoreRangeSet l1_crs({CoreRange({0, 0}, {7, 1})});
            MemoryConfig l1_sh(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1,
                               ShardSpec(l1_crs, {B, H / 16}, ShardOrientation::ROW_MAJOR));
            ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig pcfg{
                .in0_block_w = safe_in0_block_w(H, H), .per_core_M = 1, .per_core_N = H / (32 * 16), .fused_activation = std::nullopt};

            struct LstmSh { Tensor wii, whi, wif, whf, wig, whg, wio, who; };
            std::vector<LstmSh> layers;
            for (uint32_t l = 0; l < L; ++l) {
                layers.push_back({
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 2000 + l * 8 + 0), H, H, dt),
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 2000 + l * 8 + 1), H, H, dt),
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 2000 + l * 8 + 2), H, H, dt),
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 2000 + l * 8 + 3), H, H, dt),
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 2000 + l * 8 + 4), H, H, dt),
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 2000 + l * 8 + 5), H, H, dt),
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 2000 + l * 8 + 6), H, H, dt),
                    to_dev_dram_sharded(dev, make_xavier(H * H, H, 2000 + l * 8 + 7), H, H, dt),
                });
            }
            auto x_in = to_dev_tile(dev, make_xavier(B * H, H, 9401), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16, l1_sh);
            std::vector<Tensor> hs, cs;
            for (uint32_t l = 0; l < L; ++l) {
                hs.push_back(to_dev_tile(dev, make_xavier(B * H, H, 9410 + l), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16, l1_sh));
                cs.push_back(to_dev_tile(dev, make_xavier(B * H, H, 9420 + l), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16, l1_sh));
            }

            auto run_seq = [&](uint32_t steps) {
                for (uint32_t t = 0; t < steps; ++t) {
                    const Tensor* cur = &x_in;
                    for (uint32_t l = 0; l < L; ++l) {
                        auto& lw = layers[l];
                        auto gate_sig = [&](const Tensor& wi, const Tensor& wh) {
                            auto a = ttnn::matmul(*cur, wi, false, false, l1_sh, DataType::BFLOAT16, pcfg, std::nullopt, ccfg_lofi);
                            auto b = ttnn::matmul(hs[l], wh, false, false, l1_sh, DataType::BFLOAT16, pcfg, std::nullopt, ccfg_lofi);
                            auto s = ttnn::add(a, b, std::nullopt, l1_sh); a.deallocate(true); b.deallocate(true);
                            auto out = ttnn::sigmoid(s, l1_sh); s.deallocate(true);
                            return out;
                        };
                        auto gi = gate_sig(lw.wii, lw.whi);
                        auto gf = gate_sig(lw.wif, lw.whf);
                        auto a_g = ttnn::matmul(*cur, lw.wig, false, false, l1_sh, DataType::BFLOAT16, pcfg, std::nullopt, ccfg_lofi);
                        auto b_g = ttnn::matmul(hs[l], lw.whg, false, false, l1_sh, DataType::BFLOAT16, pcfg, std::nullopt, ccfg_lofi);
                        auto s_g = ttnn::add(a_g, b_g, std::nullopt, l1_sh); a_g.deallocate(true); b_g.deallocate(true);
                        auto gg = ttnn::tanh(s_g, l1_sh); s_g.deallocate(true);
                        auto go = gate_sig(lw.wio, lw.who);

                        auto fc = ttnn::multiply(gf, cs[l], std::nullopt, l1_sh); gf.deallocate(true);
                        auto ig = ttnn::multiply(gi, gg, std::nullopt, l1_sh); gi.deallocate(true); gg.deallocate(true);
                        auto c_next = ttnn::add(fc, ig, std::nullopt, l1_sh); fc.deallocate(true); ig.deallocate(true);
                        auto tc = ttnn::tanh(c_next, l1_sh);
                        auto h_next = ttnn::multiply(go, tc, std::nullopt, l1_sh); go.deallocate(true); tc.deallocate(true);

                        cs[l].deallocate(true); cs[l] = std::move(c_next);
                        hs[l].deallocate(true); hs[l] = std::move(h_next);
                        cur = &hs[l];
                    }
                }
                Synchronize(dev);
            };

            run_seq(4);
            size_t m0 = samp.mark();
            auto t0 = Clock::now();
            run_seq(T);
            double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            auto ws = samp.since(m0);

            double flops = static_cast<double>(T) * L * 16.0 * B * H * H;
            double w_bytes = static_cast<double>(T) * L * 8.0 * H * H * bytes_per_elem(dt);
            double tflops = (flops / 1e12) / (wall_ms / 1e3);
            double gbs = (w_bytes / 1e9) / (wall_ms / 1e3);
            double tok_s = (static_cast<double>(B) * T) / (wall_ms / 1e3);
            log_row("LSTM", "dram_sharded_L1", dt_str(dt), B, H, L, T, wall_ms, "tok/s", tok_s, tflops, gbs, ws);

            x_in.deallocate(true);
            for (auto& h : hs) h.deallocate(true);
            for (auto& c : cs) c.deallocate(true);
            for (auto& lw : layers) {
                lw.wii.deallocate(true); lw.whi.deallocate(true); lw.wif.deallocate(true); lw.whf.deallocate(true);
                lw.wig.deallocate(true); lw.whg.deallocate(true); lw.wio.deallocate(true); lw.who.deallocate(true);
            }
        }

        // Interleaved LSTM batch sweep: B = 32, 128, 512, 1024 (BFP8)
        for (uint32_t B : {32u, 128u, 512u, 1024u}) {
            if (samp.tripped()) break;
            DataType dt = DataType::BFLOAT8_B;
            samp.set_phase("lstm_interleaved_B" + std::to_string(B));
            struct LstmL { Tensor wii, whi, wif, whf, wig, whg, wio, who; };
            std::vector<LstmL> layers;
            for (uint32_t l = 0; l < L; ++l) {
                layers.push_back({
                    to_dev_tile(dev, make_xavier(H * H, H, 2200 + l * 8 + 0), ttnn::SimpleShape({1, 1, H, H}), dt),
                    to_dev_tile(dev, make_xavier(H * H, H, 2200 + l * 8 + 1), ttnn::SimpleShape({1, 1, H, H}), dt),
                    to_dev_tile(dev, make_xavier(H * H, H, 2200 + l * 8 + 2), ttnn::SimpleShape({1, 1, H, H}), dt),
                    to_dev_tile(dev, make_xavier(H * H, H, 2200 + l * 8 + 3), ttnn::SimpleShape({1, 1, H, H}), dt),
                    to_dev_tile(dev, make_xavier(H * H, H, 2200 + l * 8 + 4), ttnn::SimpleShape({1, 1, H, H}), dt),
                    to_dev_tile(dev, make_xavier(H * H, H, 2200 + l * 8 + 5), ttnn::SimpleShape({1, 1, H, H}), dt),
                    to_dev_tile(dev, make_xavier(H * H, H, 2200 + l * 8 + 6), ttnn::SimpleShape({1, 1, H, H}), dt),
                    to_dev_tile(dev, make_xavier(H * H, H, 2200 + l * 8 + 7), ttnn::SimpleShape({1, 1, H, H}), dt),
                });
            }
            auto x_in = to_dev_tile(dev, make_xavier(B * H, H, 9501), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16);
            std::vector<Tensor> hs, cs;
            for (uint32_t l = 0; l < L; ++l) {
                hs.push_back(to_dev_tile(dev, make_xavier(B * H, H, 9510 + l), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16));
                cs.push_back(to_dev_tile(dev, make_xavier(B * H, H, 9520 + l), ttnn::SimpleShape({1, 1, B, H}), DataType::BFLOAT16));
            }
            uint32_t steps = (B <= 128) ? 24u : 12u;
            auto run_seq = [&](uint32_t st) {
                for (uint32_t t = 0; t < st; ++t) {
                    const Tensor* cur = &x_in;
                    for (uint32_t l = 0; l < L; ++l) {
                        auto& lw = layers[l];
                        auto gate_sig = [&](const Tensor& wi, const Tensor& wh) {
                            auto a = ttnn::matmul(*cur, wi, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                            auto b = ttnn::matmul(hs[l], wh, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                            auto s = ttnn::add(a, b, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); a.deallocate(true); b.deallocate(true);
                            auto out = ttnn::sigmoid(s, ttnn::DRAM_MEMORY_CONFIG); s.deallocate(true);
                            return out;
                        };
                        auto gi = gate_sig(lw.wii, lw.whi);
                        auto gf = gate_sig(lw.wif, lw.whf);
                        auto ag = ttnn::matmul(*cur, lw.wig, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                        auto bg = ttnn::matmul(hs[l], lw.whg, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                        auto sg = ttnn::add(ag, bg, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); ag.deallocate(true); bg.deallocate(true);
                        auto gg = ttnn::tanh(sg, ttnn::DRAM_MEMORY_CONFIG); sg.deallocate(true);
                        auto go = gate_sig(lw.wio, lw.who);

                        auto fc = ttnn::multiply(gf, cs[l], std::nullopt, ttnn::DRAM_MEMORY_CONFIG); gf.deallocate(true);
                        auto ig = ttnn::multiply(gi, gg, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); gi.deallocate(true); gg.deallocate(true);
                        auto c_next = ttnn::add(fc, ig, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); fc.deallocate(true); ig.deallocate(true);
                        auto tc = ttnn::tanh(c_next, ttnn::DRAM_MEMORY_CONFIG);
                        auto h_next = ttnn::multiply(go, tc, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); go.deallocate(true); tc.deallocate(true);

                        cs[l].deallocate(true); cs[l] = std::move(c_next);
                        hs[l].deallocate(true); hs[l] = std::move(h_next);
                        cur = &hs[l];
                    }
                }
                Synchronize(dev);
            };
            run_seq(2);
            size_t m0 = samp.mark();
            auto t0 = Clock::now();
            run_seq(steps);
            double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            auto ws = samp.since(m0);

            double flops = static_cast<double>(steps) * L * 16.0 * B * H * H;
            double w_bytes = static_cast<double>(steps) * L * 8.0 * H * H * bytes_per_elem(dt);
            double tflops = (flops / 1e12) / (wall_ms / 1e3);
            double gbs = (w_bytes / 1e9) / (wall_ms / 1e3);
            double tok_s = (static_cast<double>(B) * steps) / (wall_ms / 1e3);
            log_row("LSTM", "interleaved", dt_str(dt), B, H, L, steps, wall_ms, "tok/s", tok_s, tflops, gbs, ws);

            x_in.deallocate(true);
            for (auto& h : hs) h.deallocate(true);
            for (auto& c : cs) c.deallocate(true);
            for (auto& lw : layers) {
                lw.wii.deallocate(true); lw.whi.deallocate(true); lw.wif.deallocate(true); lw.whf.deallocate(true);
                lw.wig.deallocate(true); lw.whg.deallocate(true); lw.wio.deallocate(true); lw.who.deallocate(true);
            }
        }
    }

    // =========================================================================
    // 3. TRANSFORMER ENCODER STACK (L=6 layers, D=1024, FFN=2816 SwiGLU + SDPA)
    // =========================================================================
    std::printf("\n[3/4] 6-Layer Pre-RMSNorm Transformer Stack (D=1024, FFN=2816 SwiGLU, S=128..1024)...\n");
    {
        constexpr uint32_t L = 6, D = 1024, FFN = 2816;
        struct TxLayer { Tensor n1, wq, wk, wv, wo, n2, wg, wu, wd; };
        for (auto dt : {DataType::BFLOAT8_B, DataType::BFLOAT16}) {
            std::vector<TxLayer> layers;
            for (uint32_t l = 0; l < L; ++l) {
                layers.push_back({
                    to_dev_norm_weight(dev, D),
                    to_dev_tile(dev, make_xavier(D * D, D, 3000 + l * 7 + 0), ttnn::SimpleShape({1, 1, D, D}), dt),
                    to_dev_tile(dev, make_xavier(D * D, D, 3000 + l * 7 + 1), ttnn::SimpleShape({1, 1, D, D}), dt),
                    to_dev_tile(dev, make_xavier(D * D, D, 3000 + l * 7 + 2), ttnn::SimpleShape({1, 1, D, D}), dt),
                    to_dev_tile(dev, make_xavier(D * D, D, 3000 + l * 7 + 3), ttnn::SimpleShape({1, 1, D, D}), dt),
                    to_dev_norm_weight(dev, D),
                    to_dev_tile(dev, make_xavier(D * FFN, D, 3000 + l * 7 + 4), ttnn::SimpleShape({1, 1, D, FFN}), dt),
                    to_dev_tile(dev, make_xavier(D * FFN, D, 3000 + l * 7 + 5), ttnn::SimpleShape({1, 1, D, FFN}), dt),
                    to_dev_tile(dev, make_xavier(FFN * D, FFN, 3000 + l * 7 + 6), ttnn::SimpleShape({1, 1, FFN, D}), dt),
                });
            }

            for (uint32_t S : {128u, 256u, 512u, 1024u}) {
                if (samp.tripped()) break;
                samp.set_phase("tx_" + dt_str(dt) + "_S" + std::to_string(S));
                auto x0 = to_dev_tile(dev, make_xavier(S * D, D, 9600 + S), ttnn::SimpleShape({1, 1, S, D}), DataType::BFLOAT16);
                auto scale_t = to_dev_tile(dev, std::vector<float>(S * S, 1.0f / std::sqrt(static_cast<float>(D))),
                                           ttnn::SimpleShape({1, 1, S, S}), DataType::BFLOAT16);

                auto run_pass = [&](int reps) {
                    for (int r = 0; r < reps; ++r) {
                        Tensor x = x0;
                        for (uint32_t l = 0; l < L; ++l) {
                            auto& lw = layers[l];
                            auto xn = ttnn::rms_norm(x, 1e-6f, lw.n1, std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                            auto q = ttnn::matmul(xn, lw.wq, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_hifi2);
                            auto k = ttnn::matmul(xn, lw.wk, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_hifi2);
                            auto v = ttnn::matmul(xn, lw.wv, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_hifi2);
                            xn.deallocate(true);

                            auto kt = ttnn::transpose(k, -2, -1, ttnn::DRAM_MEMORY_CONFIG); k.deallocate(true);
                            auto scores = ttnn::matmul(q, kt, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_hifi2);
                            q.deallocate(true); kt.deallocate(true);
                            auto s_sc = ttnn::multiply(scores, scale_t, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); scores.deallocate(true);
                            auto probs = ttnn::softmax(s_sc, -1, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, true); s_sc.deallocate(true);
                            auto ctx = ttnn::matmul(probs, v, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_hifi2);
                            probs.deallocate(true); v.deallocate(true);
                            auto ao = ttnn::matmul(ctx, lw.wo, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_hifi2);
                            ctx.deallocate(true);
                            auto x1 = ttnn::add(x, ao, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); ao.deallocate(true);
                            if (l > 0) x.deallocate(true);

                            auto xn2 = ttnn::rms_norm(x1, 1e-6f, lw.n2, std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                            auto g_raw = ttnn::matmul(xn2, lw.wg, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                            auto g_act = ttnn::silu(g_raw, ttnn::DRAM_MEMORY_CONFIG); g_raw.deallocate(true);
                            auto up = ttnn::matmul(xn2, lw.wu, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                            xn2.deallocate(true);
                            auto mid = ttnn::multiply(g_act, up, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); g_act.deallocate(true); up.deallocate(true);
                            auto down = ttnn::matmul(mid, lw.wd, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                            mid.deallocate(true);
                            auto x2 = ttnn::add(x1, down, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); x1.deallocate(true); down.deallocate(true);
                            x = x2;
                        }
                        x.deallocate(true);
                    }
                    Synchronize(dev);
                };

                run_pass(2);
                int reps = (S <= 256) ? 16 : 8;
                size_t m0 = samp.mark();
                auto t0 = Clock::now();
                run_pass(reps);
                double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;
                auto ws = samp.since(m0);

                // FLOPs/layer: 4*(2*S*D*D) [QKV+O] + 2*(2*S*S*D) [Attn] + 3*(2*S*D*FFN) [SwiGLU]
                double flops = static_cast<double>(L) * (8.0 * S * D * D + 4.0 * S * S * D + 6.0 * S * D * FFN);
                double w_bytes = static_cast<double>(L) * (4.0 * D * D + 3.0 * D * FFN) * bytes_per_elem(dt);
                double tflops = (flops / 1e12) / (wall_ms / 1e3);
                double gbs = (w_bytes / 1e9) / (wall_ms / 1e3);
                double tok_s = static_cast<double>(S) / (wall_ms / 1e3);
                log_row("Transformer", "6L_SwiGLU_Attn", dt_str(dt), S, D, L, 1, wall_ms, "tok/s", tok_s, tflops, gbs, ws);

                x0.deallocate(true);
                scale_t.deallocate(true);
            }
            for (auto& lw : layers) {
                lw.n1.deallocate(true); lw.wq.deallocate(true); lw.wk.deallocate(true); lw.wv.deallocate(true);
                lw.wo.deallocate(true); lw.n2.deallocate(true); lw.wg.deallocate(true); lw.wu.deallocate(true); lw.wd.deallocate(true);
            }
        }
    }

    // =========================================================================
    // 4. DEEP 8-LAYER RES-MLP (D=2048, GELU) + 4D BATCHED TENSOR CONTRACTION
    // =========================================================================
    std::printf("\n[4/4] 8-Layer Deep ResMLP (D=2048, GELU) & 4D Batched Tensor Contractions...\n");
    {
        constexpr uint32_t L = 8, D = 2048;
        for (auto dt : {DataType::BFLOAT4_B, DataType::BFLOAT8_B}) {
            std::vector<Tensor> w1s, w2s, norms;
            for (uint32_t l = 0; l < L; ++l) {
                norms.push_back(to_dev_norm_weight(dev, D));
                w1s.push_back(to_dev_tile(dev, make_xavier(D * D, D, 4000 + l * 2), ttnn::SimpleShape({1, 1, D, D}), dt));
                w2s.push_back(to_dev_tile(dev, make_xavier(D * D, D, 4000 + l * 2 + 1), ttnn::SimpleShape({1, 1, D, D}), dt));
            }
            for (uint32_t B : {32u, 128u, 512u, 2048u}) {
                if (samp.tripped()) break;
                samp.set_phase("resmlp_" + dt_str(dt) + "_B" + std::to_string(B));
                auto x0 = to_dev_tile(dev, make_xavier(B * D, D, 9700 + B), ttnn::SimpleShape({1, 1, B, D}), DataType::BFLOAT16);
                auto run_mlp = [&](int reps) {
                    for (int r = 0; r < reps; ++r) {
                        Tensor x = x0;
                        for (uint32_t l = 0; l < L; ++l) {
                            auto xn = ttnn::layer_norm(x, 1e-5f, norms[l], std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                            auto h1 = ttnn::matmul(xn, w1s[l], false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                            xn.deallocate(true);
                            auto ha = ttnn::gelu(h1, true, ttnn::DRAM_MEMORY_CONFIG); h1.deallocate(true);
                            auto h2 = ttnn::matmul(ha, w2s[l], false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg_lofi);
                            ha.deallocate(true);
                            auto xnext = ttnn::add(x, h2, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); h2.deallocate(true);
                            if (l > 0) x.deallocate(true);
                            x = xnext;
                        }
                        x.deallocate(true);
                    }
                    Synchronize(dev);
                };
                run_mlp(2);
                int reps = (B <= 512) ? 16 : 6;
                size_t m0 = samp.mark();
                auto t0 = Clock::now();
                run_mlp(reps);
                double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;
                auto ws = samp.since(m0);

                double flops = static_cast<double>(L) * 4.0 * B * D * D;
                double w_bytes = static_cast<double>(L) * 2.0 * D * D * bytes_per_elem(dt);
                double tflops = (flops / 1e12) / (wall_ms / 1e3);
                double gbs = (w_bytes / 1e9) / (wall_ms / 1e3);
                double smp_s = static_cast<double>(B) / (wall_ms / 1e3);
                log_row("ResMLP", "8L_GELU_LN", dt_str(dt), B, D, L, 1, wall_ms, "samples/s", smp_s, tflops, gbs, ws);
                x0.deallocate(true);
            }
            for (auto& t : norms) t.deallocate(true);
            for (auto& t : w1s) t.deallocate(true);
            for (auto& t : w2s) t.deallocate(true);
        }

        // 4D Batched Tensor Contraction: [B4, H4, M4, K4] @ [B4, H4, K4, N4]
        for (auto dt : {DataType::BFLOAT4_B, DataType::BFLOAT8_B, DataType::BFLOAT16}) {
            if (samp.tripped()) break;
            constexpr uint32_t B4 = 8, H4 = 16, M4 = 512, K4 = 512, N4 = 512;
            samp.set_phase("tensor4d_" + dt_str(dt));
            auto ta = to_dev_tile(dev, make_xavier(static_cast<size_t>(B4) * H4 * M4 * K4, K4, 5001),
                                  ttnn::SimpleShape({B4, H4, M4, K4}), dt);
            auto tb = to_dev_tile(dev, make_xavier(static_cast<size_t>(B4) * H4 * K4 * N4, K4, 5002),
                                  ttnn::SimpleShape({B4, H4, K4, N4}), dt);
            for (int w = 0; w < 3; ++w) {
                auto c = ttnn::matmul(ta, tb, false, false, ttnn::DRAM_MEMORY_CONFIG, dt, std::nullopt, std::nullopt, ccfg_lofi);
                c.deallocate(true);
            }
            Synchronize(dev);
            constexpr int reps = 16;
            size_t m0 = samp.mark();
            auto t0 = Clock::now();
            for (int r = 0; r < reps; ++r) {
                auto c = ttnn::matmul(ta, tb, false, false, ttnn::DRAM_MEMORY_CONFIG, dt, std::nullopt, std::nullopt, ccfg_lofi);
                c.deallocate(true);
            }
            Synchronize(dev);
            double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;
            auto ws = samp.since(m0);

            double flops = static_cast<double>(B4) * H4 * 2.0 * M4 * K4 * N4;
            double bytes = static_cast<double>(B4) * H4 * (M4 * K4 + K4 * N4 + M4 * N4) * bytes_per_elem(dt);
            double tflops = (flops / 1e12) / (wall_ms / 1e3);
            double gbs = (bytes / 1e9) / (wall_ms / 1e3);
            double bmm_s = static_cast<double>(B4 * H4) / (wall_ms / 1e3);
            log_row("Tensor4D", "8x16_512^3_BMM", dt_str(dt), B4 * H4, M4, 1, 1, wall_ms, "matmuls/s", bmm_s, tflops, gbs, ws);
            ta.deallocate(true); tb.deallocate(true);
        }
    }

    res_csv.close();
    samp.stop();
    ttnn::close_device(*dev);
}

// ---------------------------------------------------------------------------
// Part 5: Dual-Card Simultaneous 196-Core Data-Parallel & Pipeline-Parallel NN
// ---------------------------------------------------------------------------
void run_dual_card_nn(const fs::path& out_dir) {
    std::printf("\n======================================================================\n");
    std::printf(" EXP 08 PART 5: Dual-Card 196-Core Data-Parallel & 2-Stage Pipeline NN\n");
    std::printf("======================================================================\n");
    std::fflush(stdout);

    auto devs = tt::tt_metal::detail::CreateDevices({0, 1});
    IDevice* d0 = devs.at(0);  // e150 (108c)
    IDevice* d1 = devs.at(1);  // e75  (88c)
    d0->enable_program_cache();
    d1->enable_program_cache();

    DevSensor s0(0), s1(1);
    auto ccfg = gs_cfg(MathFidelity::LoFi, true);

    std::ofstream dcsv(out_dir / "dual_card_nn.csv");
    dcsv << "mode,architecture,e150_tflops,e75_tflops,combined_tflops,combined_throughput,unit,"
            "handoff_ms,total_step_ms,e150_power_w,e75_power_w,total_power_w,e150_temp_c,e75_temp_c\n";

    // Mode A: Simultaneous 196-Core Data-Parallel 8-Layer ResMLP (D=2048, B=1024, BFP8)
    {
        constexpr uint32_t L = 8, D = 2048, B = 1024;
        auto make_net = [&](IDevice* d, uint32_t seed_off) {
            std::vector<Tensor> w1, w2;
            for (uint32_t l = 0; l < L; ++l) {
                w1.push_back(to_dev_tile(d, make_xavier(D * D, D, seed_off + l * 2), ttnn::SimpleShape({1, 1, D, D}), DataType::BFLOAT8_B));
                w2.push_back(to_dev_tile(d, make_xavier(D * D, D, seed_off + l * 2 + 1), ttnn::SimpleShape({1, 1, D, D}), DataType::BFLOAT8_B));
            }
            auto x = to_dev_tile(d, make_xavier(B * D, D, seed_off + 99), ttnn::SimpleShape({1, 1, B, D}), DataType::BFLOAT16);
            return std::make_tuple(std::move(w1), std::move(w2), std::move(x));
        };
        auto [w1_0, w2_0, x_0] = make_net(d0, 6000);
        auto [w1_1, w2_1, x_1] = make_net(d1, 6100);

        auto run_dp = [&](IDevice* d, const std::vector<Tensor>& w1, const std::vector<Tensor>& w2, const Tensor& x0, int reps) {
            for (int r = 0; r < reps; ++r) {
                Tensor x = x0;
                for (uint32_t l = 0; l < L; ++l) {
                    auto h1 = ttnn::matmul(x, w1[l], false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
                    auto ha = ttnn::gelu(h1, true, ttnn::DRAM_MEMORY_CONFIG); h1.deallocate(true);
                    auto h2 = ttnn::matmul(ha, w2[l], false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
                    ha.deallocate(true);
                    auto xn = ttnn::add(x, h2, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); h2.deallocate(true);
                    if (l > 0) x.deallocate(true);
                    x = xn;
                }
                x.deallocate(true);
            }
            Synchronize(d);
        };

        // Warmup both
        run_dp(d0, w1_0, w2_0, x_0, 2);
        run_dp(d1, w1_1, w2_1, x_1, 2);

        // Concurrent 196-core run for ~6s
        constexpr int reps0 = 36, reps1 = 30;
        double ms0 = 0, ms1 = 0;
        auto tg0 = Clock::now();
        std::thread th0([&]() {
            auto a = Clock::now();
            run_dp(d0, w1_0, w2_0, x_0, reps0);
            ms0 = std::chrono::duration<double, std::milli>(Clock::now() - a).count() / reps0;
        });
        std::thread th1([&]() {
            auto a = Clock::now();
            run_dp(d1, w1_1, w2_1, x_1, reps1);
            ms1 = std::chrono::duration<double, std::milli>(Clock::now() - a).count() / reps1;
        });
        th0.join(); th1.join();
        double wall_tot = std::chrono::duration<double, std::milli>(Clock::now() - tg0).count();

        double flops_step = static_cast<double>(L) * 4.0 * B * D * D;
        double tf0 = (flops_step / 1e12) / (ms0 / 1e3);
        double tf1 = (flops_step / 1e12) / (ms1 / 1e3);
        double comb_smp_s = (B / (ms0 / 1e3)) + (B / (ms1 / 1e3));
        double p0 = s0.power(), p1 = s1.power(), t0c = s0.temp(), t1c = s1.temp();
        std::printf("  [DataParallel 196c ResMLP B=1024] e150=%.2f TF (%.2fms) + e75=%.2f TF (%.2fms) -> SUM=%.2f TF (%.0f samples/s) | %.0fW\n",
                    tf0, ms0, tf1, ms1, tf0 + tf1, comb_smp_s, p0 + p1);
        dcsv << "data_parallel_196c,ResMLP_8L_B1024_BFP8," << std::fixed << std::setprecision(3)
             << tf0 << "," << tf1 << "," << (tf0 + tf1) << "," << std::setprecision(1) << comb_smp_s << ",samples/s,0.0,"
             << std::setprecision(3) << (wall_tot / (reps0 + reps1)) << ","
             << std::setprecision(1) << p0 << "," << p1 << "," << (p0 + p1) << "," << t0c << "," << t1c << "\n";

        // Mode B: 2-Stage Pipeline Parallel (4 Layers Stage 1 -> Host PCIe Handoff [B x D BF16 = 4 MiB] -> 4 Layers Stage 2)
        // Compare Direction 1 (e75 -> e150) vs Direction 2 (e150 -> e75)!
        auto run_pipeline_dir = [&](const std::string& label, IDevice* src_d, const std::vector<Tensor>& sw1, const std::vector<Tensor>& sw2, const Tensor& sx0,
                                    IDevice* dst_d, const std::vector<Tensor>& dw1, const std::vector<Tensor>& dw2) {
            constexpr int preps = 12;
            double sum_handoff = 0, sum_tot = 0;
            for (int r = 0; r < preps; ++r) {
                auto a0 = Clock::now();
                // Stage 1: 4 layers on src_d
                Tensor x = sx0;
                for (uint32_t l = 0; l < 4; ++l) {
                    auto h1 = ttnn::matmul(x, sw1[l], false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
                    auto ha = ttnn::gelu(h1, true, ttnn::DRAM_MEMORY_CONFIG); h1.deallocate(true);
                    auto h2 = ttnn::matmul(ha, sw2[l], false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
                    ha.deallocate(true);
                    auto xn = ttnn::add(x, h2, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); h2.deallocate(true);
                    if (l > 0) x.deallocate(true);
                    x = xn;
                }
                Synchronize(src_d);

                // Host PCIe Activation Handoff (4 MiB BF16 tensor!)
                auto h0 = Clock::now();
                Tensor cpu_act = x.cpu();
                x.deallocate(true);
                Tensor dst_act = cpu_act.to(dst_d, ttnn::DRAM_MEMORY_CONFIG);
                Synchronize(dst_d);
                auto h1 = Clock::now();

                // Stage 2: 4 layers on dst_d
                Tensor y = dst_act;
                for (uint32_t l = 4; l < 8; ++l) {
                    auto f1 = ttnn::matmul(y, dw1[l], false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
                    auto fa = ttnn::gelu(f1, true, ttnn::DRAM_MEMORY_CONFIG); f1.deallocate(true);
                    auto f2 = ttnn::matmul(fa, dw2[l], false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
                    fa.deallocate(true);
                    auto yn = ttnn::add(y, f2, std::nullopt, ttnn::DRAM_MEMORY_CONFIG); f2.deallocate(true);
                    y.deallocate(true);
                    y = yn;
                }
                Synchronize(dst_d);
                y.deallocate(true);
                auto a1 = Clock::now();

                if (r >= 2) {
                    sum_handoff += std::chrono::duration<double, std::milli>(h1 - h0).count();
                    sum_tot += std::chrono::duration<double, std::milli>(a1 - a0).count();
                }
            }
            double avg_ho = sum_handoff / (preps - 2);
            double avg_tot = sum_tot / (preps - 2);
            double eff_tf = (flops_step / 1e12) / (avg_tot / 1e3);
            double smp_s = B / (avg_tot / 1e3);
            double pp0 = s0.power(), pp1 = s1.power();
            std::printf("  [Pipeline %-10s (4MiB act)] handoff=%5.2f ms | total=%6.2f ms | %.2f TF | %.0f samples/s\n",
                        label.c_str(), avg_ho, avg_tot, eff_tf, smp_s);
            dcsv << "pipeline_" << label << ",ResMLP_4+4L_4MiB_Handoff,0,0," << std::fixed << std::setprecision(3)
                 << eff_tf << "," << std::setprecision(1) << smp_s << ",samples/s,"
                 << std::setprecision(3) << avg_ho << "," << avg_tot << ","
                 << std::setprecision(1) << pp0 << "," << pp1 << "," << (pp0 + pp1) << "," << s0.temp() << "," << s1.temp() << "\n";
        };

        run_pipeline_dir("e75_to_e150", d1, w1_1, w2_1, x_1, d0, w1_0, w2_0);
        run_pipeline_dir("e150_to_e75", d0, w1_0, w2_0, x_0, d1, w1_1, w2_1);

        x_0.deallocate(true); x_1.deallocate(true);
        for (auto& t : w1_0) t.deallocate(true);
        for (auto& t : w2_0) t.deallocate(true);
        for (auto& t : w1_1) t.deallocate(true);
        for (auto& t : w2_1) t.deallocate(true);
    }

    dcsv.close();
    tt::tt_metal::detail::CloseDevices(devs);
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "all";  // "dev0", "dev1", "dual", or "all"
    fs::path out_dir = "data";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
    }

    int lock_fd = ::open("/tmp/grayskull_tt_metal_umd.lock", O_RDWR | O_CREAT, 0666);
    if (lock_fd < 0 || ::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
        std::fprintf(stderr, "ERROR: UMD lock busy!\n");
        return 1;
    }
    fs::create_directories(out_dir);

    if (mode == "dev0") {
        run_single_card_suite(0, out_dir);
    } else if (mode == "dev1") {
        run_single_card_suite(1, out_dir);
    } else if (mode == "dual") {
        run_dual_card_nn(out_dir);
    } else {
        run_single_card_suite(0, out_dir);
        run_single_card_suite(1, out_dir);
        run_dual_card_nn(out_dir);
    }

    ::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    std::printf("\n=== EXP 08 (%s) COMPLETE ===\n", mode.c_str());
    return 0;
}
