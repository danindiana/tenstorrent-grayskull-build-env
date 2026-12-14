// SPDX-License-Identifier: Apache-2.0
// Bare-metal TT-Metalium C++20 Per-Core Saturation & PCIe Telemetry Stress Harness
// Targets Tenstorrent Grayskull e150 (12x9 = 108 cores) and e75 (11x8 = 88 cores).
//
// Phases:
//   1. Per-Core Individual Die Probe (all 108 / 88 Tensix cores verified individually)
//   2. Core-Count Scaling Sweep (1 -> N_max cores, LoFi & HiFi4)
//   3. Sustained All-Core 100% Saturation Burn (LoFi & HiFi4)
//   4. All-Core DRAM + NoC Streaming Saturation Sweep (1 -> N_max cores)
//   5. PCIe Bandwidth & Round-Trip Latency (RTT) Sweep: Baseline vs Full-Core Co-Stress
//
// Runs lock-free 10 Hz Linux sysfs/hwmon + PCIe link/AER background telemetry thread
// with automatic thermal protection (soft guard 72 C, hard stop 75 C).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/file.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/command_queue.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/device_impl.hpp>
#include <tt-metalium/host_api.hpp>

namespace fs = std::filesystem;
using namespace tt;
using namespace tt::tt_metal;
using Clock = std::chrono::steady_clock;

namespace {

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------
std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p);
    if (!ifs) return "";
    std::string s;
    std::getline(ifs, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
        s.pop_back();
    }
    return s;
}

long long read_ll_file(const fs::path& p, long long fallback = -1) {
    std::string s = read_text_file(p);
    if (s.empty()) return fallback;
    try {
        return std::stoll(s);
    } catch (...) {
        return fallback;
    }
}

long long read_aer_total(const fs::path& p) {
    std::ifstream ifs(p);
    if (!ifs) return -1;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("TOTAL_ERR_", 0) == 0) {
            auto pos = line.find(' ');
            if (pos != std::string::npos) {
                try {
                    return std::stoll(line.substr(pos + 1));
                } catch (...) {
                    return -1;
                }
            }
        }
    }
    return -1;
}

double percentile_sorted(const std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    double idx = (p / 100.0) * static_cast<double>(v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(lo + 1, v.size() - 1);
    double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

// ---------------------------------------------------------------------------
// Lock-free 10 Hz Sysfs / Hwmon / PCIe Telemetry Monitor
// ---------------------------------------------------------------------------
struct TelemetrySample {
    double elapsed_s = 0.0;
    std::string phase;
    double temp_c = 0.0;
    double power_w = 0.0;
    double current_a = 0.0;
    double vcore_v = 0.0;
    double aiclk_mhz = 0.0;
    std::string pcie_speed;
    int pcie_width = 0;
    long long aer_cor = 0;
    long long aer_nonfatal = 0;
    long long aer_fatal = 0;
};

struct TelemetrySummary {
    int samples = 0;
    double avg_temp_c = 0.0, peak_temp_c = 0.0;
    double avg_power_w = 0.0, peak_power_w = 0.0;
    double avg_current_a = 0.0, peak_current_a = 0.0;
    double avg_vcore_v = 0.0;
    double avg_aiclk_mhz = 0.0, min_aiclk_mhz = 0.0, max_aiclk_mhz = 0.0;
    std::string pcie_speed;
    int pcie_width = 0;
    long long aer_cor_delta = 0, aer_nonfatal_delta = 0, aer_fatal_delta = 0;
};

class TelemetryMonitor {
public:
    TelemetryMonitor(int device_id, const fs::path& csv_path, double soft_limit_c = 72.0, double hard_limit_c = 75.0)
        : dev_id_(device_id),
          csv_path_(csv_path),
          soft_limit_c_(soft_limit_c),
          hard_limit_c_(hard_limit_c),
          t0_(Clock::now()) {
        sysfs_dir_ = fs::path("/sys/class/tenstorrent") / ("tenstorrent!" + std::to_string(device_id));
        pci_dir_ = fs::canonical(sysfs_dir_ / "device");
        card_type_ = read_text_file(sysfs_dir_ / "tt_card_type");
        pci_bdf_ = pci_dir_.filename().string();

        fs::path hwmon_root = pci_dir_ / "hwmon";
        if (fs::exists(hwmon_root)) {
            for (const auto& entry : fs::directory_iterator(hwmon_root)) {
                if (entry.path().filename().string().rfind("hwmon", 0) == 0) {
                    hwmon_dir_ = entry.path();
                    break;
                }
            }
        }
        csv_.open(csv_path_);
        csv_ << "elapsed_s,phase,device_id,card_type,pci_bdf,temp_c,power_w,current_a,vcore_v,"
                "aiclk_mhz,pcie_speed,pcie_width,aer_cor,aer_nonfatal,aer_fatal\n";
    }

    ~TelemetryMonitor() { stop(); }

    const std::string& card_type() const { return card_type_; }
    const std::string& pci_bdf() const { return pci_bdf_; }

    TelemetrySample read_now(const std::string& phase_override = "") const {
        TelemetrySample s;
        s.elapsed_s = std::chrono::duration<double>(Clock::now() - t0_).count();
        if (phase_override.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            s.phase = phase_;
        } else {
            s.phase = phase_override;
        }
        long long t_mc = read_ll_file(hwmon_dir_ / "temp1_input", 0);
        long long p_uw = read_ll_file(hwmon_dir_ / "power1_input", 0);
        long long c_ma = read_ll_file(hwmon_dir_ / "curr1_input", 0);
        long long v_mv = read_ll_file(hwmon_dir_ / "in0_input", 0);
        long long clk  = read_ll_file(sysfs_dir_ / "tt_aiclk", 0);
        s.temp_c = static_cast<double>(t_mc) / 1000.0;
        s.power_w = static_cast<double>(p_uw) / 1'000'000.0;
        s.current_a = static_cast<double>(c_ma) / 1000.0;
        s.vcore_v = static_cast<double>(v_mv) / 1000.0;
        s.aiclk_mhz = static_cast<double>(clk);
        s.pcie_speed = read_text_file(pci_dir_ / "current_link_speed");
        s.pcie_width = static_cast<int>(read_ll_file(pci_dir_ / "current_link_width", 0));
        s.aer_cor = read_aer_total(pci_dir_ / "aer_dev_correctable");
        s.aer_nonfatal = read_aer_total(pci_dir_ / "aer_dev_nonfatal");
        s.aer_fatal = read_aer_total(pci_dir_ / "aer_dev_fatal");
        return s;
    }

    void start() {
        running_.store(true);
        worker_ = std::thread([this]() {
            while (running_.load()) {
                TelemetrySample s = read_now();
                if (s.temp_c >= soft_limit_c_) {
                    thermal_tripped_.store(true);
                }
                if (s.temp_c >= hard_limit_c_) {
                    std::fprintf(stderr,
                                 "[THERMAL HARD STOP] device=%d (%s) reached %.2f C >= %.2f C! Aborting!\n",
                                 dev_id_, card_type_.c_str(), s.temp_c, hard_limit_c_);
                    std::fflush(stderr);
                    thermal_tripped_.store(true);
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    samples_.push_back(s);
                    csv_ << std::fixed << std::setprecision(3) << s.elapsed_s << ","
                         << s.phase << "," << dev_id_ << "," << card_type_ << "," << pci_bdf_ << ","
                         << std::setprecision(2) << s.temp_c << ","
                         << std::setprecision(2) << s.power_w << ","
                         << std::setprecision(2) << s.current_a << ","
                         << std::setprecision(4) << s.vcore_v << ","
                         << std::setprecision(1) << s.aiclk_mhz << ","
                         << "\"" << s.pcie_speed << "\"," << s.pcie_width << ","
                         << s.aer_cor << "," << s.aer_nonfatal << "," << s.aer_fatal << "\n";
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            csv_.flush();
        });
    }

    void stop() {
        if (running_.exchange(false)) {
            if (worker_.joinable()) worker_.join();
        }
        if (csv_.is_open()) csv_.close();
    }

    void set_phase(const std::string& p) {
        std::lock_guard<std::mutex> lk(mu_);
        phase_ = p;
    }

    size_t mark() const {
        std::lock_guard<std::mutex> lk(mu_);
        return samples_.size();
    }

    bool thermal_tripped() const { return thermal_tripped_.load(); }

    TelemetrySummary summarize_since(size_t start_idx) const {
        std::lock_guard<std::mutex> lk(mu_);
        TelemetrySummary out;
        if (start_idx >= samples_.size()) {
            // Take a synchronous snapshot if window was shorter than 100ms
            auto s = read_now("instant");
            out.samples = 1;
            out.avg_temp_c = out.peak_temp_c = s.temp_c;
            out.avg_power_w = out.peak_power_w = s.power_w;
            out.avg_current_a = out.peak_current_a = s.current_a;
            out.avg_vcore_v = s.vcore_v;
            out.avg_aiclk_mhz = out.min_aiclk_mhz = out.max_aiclk_mhz = s.aiclk_mhz;
            out.pcie_speed = s.pcie_speed;
            out.pcie_width = s.pcie_width;
            return out;
        }
        out.samples = static_cast<int>(samples_.size() - start_idx);
        out.min_aiclk_mhz = 1e9;
        for (size_t i = start_idx; i < samples_.size(); ++i) {
            const auto& s = samples_[i];
            out.avg_temp_c += s.temp_c;
            out.peak_temp_c = std::max(out.peak_temp_c, s.temp_c);
            out.avg_power_w += s.power_w;
            out.peak_power_w = std::max(out.peak_power_w, s.power_w);
            out.avg_current_a += s.current_a;
            out.peak_current_a = std::max(out.peak_current_a, s.current_a);
            out.avg_vcore_v += s.vcore_v;
            out.avg_aiclk_mhz += s.aiclk_mhz;
            out.min_aiclk_mhz = std::min(out.min_aiclk_mhz, s.aiclk_mhz);
            out.max_aiclk_mhz = std::max(out.max_aiclk_mhz, s.aiclk_mhz);
            out.pcie_speed = s.pcie_speed;
            out.pcie_width = s.pcie_width;
        }
        double n = static_cast<double>(out.samples);
        out.avg_temp_c /= n;
        out.avg_power_w /= n;
        out.avg_current_a /= n;
        out.avg_vcore_v /= n;
        out.avg_aiclk_mhz /= n;
        const auto& first = samples_[start_idx];
        const auto& last = samples_.back();
        out.aer_cor_delta = last.aer_cor - first.aer_cor;
        out.aer_nonfatal_delta = last.aer_nonfatal - first.aer_nonfatal;
        out.aer_fatal_delta = last.aer_fatal - first.aer_fatal;
        return out;
    }

private:
    int dev_id_;
    fs::path csv_path_;
    fs::path sysfs_dir_;
    fs::path pci_dir_;
    fs::path hwmon_dir_;
    std::string card_type_;
    std::string pci_bdf_;
    double soft_limit_c_;
    double hard_limit_c_;
    Clock::time_point t0_;
    std::atomic<bool> running_{false};
    std::atomic<bool> thermal_tripped_{false};
    mutable std::mutex mu_;
    std::string phase_ = "init";
    std::vector<TelemetrySample> samples_;
    std::ofstream csv_;
    std::thread worker_;
};

// ---------------------------------------------------------------------------
// FPU Saturation Program Wrapper (Single JIT compile for entire Tensix grid)
// ---------------------------------------------------------------------------
struct FpuSatProgram {
    Program program;
    KernelHandle reader_id{};
    KernelHandle compute_id{};
    KernelHandle writer_id{};
    std::shared_ptr<Buffer> src0_buf;
    std::shared_ptr<Buffer> src1_buf;
    std::shared_ptr<Buffer> dst_buf;
    std::vector<CoreCoord> all_cores;
    CoreCoord grid;
    MathFidelity fidelity;

    FpuSatProgram(IDevice* dev, const fs::path& kernel_dir, MathFidelity fid)
        : grid(dev->compute_with_storage_grid_size()), fidelity(fid) {
        constexpr uint32_t tile_bytes = 2 * 32 * 32;  // BF16 32x32 tile = 2048 B
        uint32_t total_cores = grid.x * grid.y;
        CoreRange full_range({0, 0}, {grid.x - 1, grid.y - 1});

        for (uint32_t y = 0; y < grid.y; ++y) {
            for (uint32_t x = 0; x < grid.x; ++x) {
                all_cores.push_back(CoreCoord{x, y});
            }
        }

        InterleavedBufferConfig cfg_in{
            .device = dev, .size = tile_bytes, .page_size = tile_bytes, .buffer_type = BufferType::DRAM};
        InterleavedBufferConfig cfg_out{
            .device = dev,
            .size = tile_bytes * total_cores,
            .page_size = tile_bytes,
            .buffer_type = BufferType::DRAM};
        src0_buf = CreateBuffer(cfg_in);
        src1_buf = CreateBuffer(cfg_in);
        dst_buf = CreateBuffer(cfg_out);

        // Fill input tiles with small non-zero BF16 values (0.02f) so matmul output is deterministic & finite
        std::vector<bfloat16> init_a(32 * 32, bfloat16(0.02f));
        std::vector<bfloat16> init_b(32 * 32, bfloat16(0.02f));
        EnqueueWriteBuffer(dev->command_queue(), src0_buf, init_a.data(), false);
        EnqueueWriteBuffer(dev->command_queue(), src1_buf, init_b.data(), true);

        // Configure CB0, CB1, CB16 on ALL Tensix cores
        auto make_cb = [&](CBIndex idx, uint32_t tiles) {
            CircularBufferConfig cb_cfg =
                CircularBufferConfig(tiles * tile_bytes, {{idx, tt::DataFormat::Float16_b}})
                    .set_page_size(idx, tile_bytes);
            CreateCircularBuffer(program, full_range, cb_cfg);
        };
        make_cb(CBIndex::c_0, 2);
        make_cb(CBIndex::c_1, 2);
        make_cb(CBIndex::c_16, 2);

        reader_id = CreateKernel(
            program,
            (kernel_dir / "reader_l1_preload.cpp").string(),
            full_range,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});

        writer_id = CreateKernel(
            program,
            (kernel_dir / "writer_single_tile.cpp").string(),
            full_range,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

        compute_id = CreateKernel(
            program,
            (kernel_dir / "compute_fpu_saturate.cpp").string(),
            full_range,
            ComputeConfig{.math_fidelity = fid, .fp32_dest_acc_en = false, .math_approx_mode = false});
    }

    void configure_mask(const std::vector<bool>& active_mask, uint32_t outer_iters, uint32_t inner_k) {
        uint32_t src0_addr = src0_buf->address();
        uint32_t src1_addr = src1_buf->address();
        uint32_t dst_addr  = dst_buf->address();
        for (size_t i = 0; i < all_cores.size(); ++i) {
            uint32_t act = active_mask[i] ? 1u : 0u;
            SetRuntimeArgs(program, reader_id, all_cores[i], {src0_addr, src1_addr, act});
            SetRuntimeArgs(program, compute_id, all_cores[i], {act ? outer_iters : 0u, inner_k});
            SetRuntimeArgs(program, writer_id, all_cores[i], {dst_addr, static_cast<uint32_t>(i), act});
        }
    }

    void launch_and_wait(IDevice* dev, int repeats = 1) {
        CommandQueue& cq = dev->command_queue();
        for (int r = 0; r < repeats; ++r) {
            EnqueueProgram(cq, program, false);
        }
        Finish(cq);
    }

    bool verify_core_slot(IDevice* dev, size_t slot_idx, float& sample_val) {
        std::vector<bfloat16> out(all_cores.size() * 32 * 32, bfloat16(0.0f));
        EnqueueReadBuffer(dev->command_queue(), dst_buf, out.data(), true);
        float v = out[slot_idx * 1024].to_float();
        sample_val = v;
        return std::isfinite(v) && std::fabs(v) > 1e-6f;
    }

    int verify_all_active_slots(IDevice* dev, const std::vector<bool>& active_mask) {
        std::vector<bfloat16> out(all_cores.size() * 32 * 32, bfloat16(0.0f));
        EnqueueReadBuffer(dev->command_queue(), dst_buf, out.data(), true);
        int ok = 0;
        for (size_t i = 0; i < all_cores.size(); ++i) {
            if (!active_mask[i]) continue;
            float v = out[i * 1024].to_float();
            if (std::isfinite(v) && std::fabs(v) > 1e-6f) ++ok;
        }
        return ok;
    }
};

// ---------------------------------------------------------------------------
// DRAM + NoC Streaming Program Wrapper
// ---------------------------------------------------------------------------
struct DramStreamProgram {
    Program program;
    KernelHandle reader_id{};
    KernelHandle compute_id{};
    KernelHandle writer_id{};
    std::shared_ptr<Buffer> src0_buf;
    std::shared_ptr<Buffer> src1_buf;
    std::shared_ptr<Buffer> dst_buf;
    std::vector<CoreCoord> all_cores;
    CoreCoord grid;
    uint32_t buf_tiles;

    DramStreamProgram(IDevice* dev, const fs::path& kernel_dir, uint32_t total_buf_tiles = 16384)
        : grid(dev->compute_with_storage_grid_size()), buf_tiles(total_buf_tiles) {
        constexpr uint32_t tile_bytes = 2 * 32 * 32;  // 2048 B -> 16384 tiles = 32 MiB per buffer
        CoreRange full_range({0, 0}, {grid.x - 1, grid.y - 1});
        for (uint32_t y = 0; y < grid.y; ++y) {
            for (uint32_t x = 0; x < grid.x; ++x) {
                all_cores.push_back(CoreCoord{x, y});
            }
        }

        InterleavedBufferConfig cfg{
            .device = dev,
            .size = tile_bytes * buf_tiles,
            .page_size = tile_bytes,
            .buffer_type = BufferType::DRAM};
        src0_buf = CreateBuffer(cfg);
        src1_buf = CreateBuffer(cfg);
        dst_buf  = CreateBuffer(cfg);

        // Initialize DRAM buffers once
        std::vector<bfloat16> data(static_cast<size_t>(buf_tiles) * 1024, bfloat16(0.05f));
        EnqueueWriteBuffer(dev->command_queue(), src0_buf, data.data(), false);
        EnqueueWriteBuffer(dev->command_queue(), src1_buf, data.data(), true);

        auto make_cb = [&](CBIndex idx, uint32_t tiles) {
            CircularBufferConfig cb_cfg =
                CircularBufferConfig(tiles * tile_bytes, {{idx, tt::DataFormat::Float16_b}})
                    .set_page_size(idx, tile_bytes);
            CreateCircularBuffer(program, full_range, cb_cfg);
        };
        make_cb(CBIndex::c_0, 4);
        make_cb(CBIndex::c_1, 4);
        make_cb(CBIndex::c_16, 4);

        reader_id = CreateKernel(
            program,
            (kernel_dir / "reader_dram_stream.cpp").string(),
            full_range,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});

        writer_id = CreateKernel(
            program,
            (kernel_dir / "writer_dram_stream.cpp").string(),
            full_range,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

        compute_id = CreateKernel(
            program,
            (kernel_dir / "compute_dram_stream.cpp").string(),
            full_range,
            ComputeConfig{.math_fidelity = MathFidelity::LoFi, .fp32_dest_acc_en = false, .math_approx_mode = true});
    }

    void configure_active(uint32_t active_cores, uint32_t tiles_per_core) {
        uint32_t s0 = src0_buf->address();
        uint32_t s1 = src1_buf->address();
        uint32_t d0 = dst_buf->address();
        uint32_t stride = buf_tiles / std::max(1u, active_cores);
        for (size_t i = 0; i < all_cores.size(); ++i) {
            uint32_t nt = (i < active_cores) ? tiles_per_core : 0u;
            uint32_t start = static_cast<uint32_t>((i * stride) % buf_tiles);
            SetRuntimeArgs(program, reader_id, all_cores[i], {s0, s1, nt, start, buf_tiles});
            SetRuntimeArgs(program, compute_id, all_cores[i], {nt});
            SetRuntimeArgs(program, writer_id, all_cores[i], {d0, nt, start, buf_tiles});
        }
    }

    void launch_and_wait(IDevice* dev, int repeats = 1) {
        CommandQueue& cq = dev->command_queue();
        for (int r = 0; r < repeats; ++r) {
            EnqueueProgram(cq, program, false);
        }
        Finish(cq);
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Main Driver
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    int device_id = 0;
    fs::path out_dir = "data";
    fs::path kernel_dir = fs::current_path() / "kernels";
    int sustained_sec = 20;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--device" && i + 1 < argc) {
            device_id = std::stoi(argv[++i]);
        } else if (arg == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--kernels" && i + 1 < argc) {
            kernel_dir = argv[++i];
        } else if (arg == "--sustained-sec" && i + 1 < argc) {
            sustained_sec = std::stoi(argv[++i]);
        }
    }

    // Exclusive UMD process lock to prevent multi-process deadlock on /dev/tenstorrent/{0,1}
    int lock_fd = ::open("/tmp/grayskull_tt_metal_umd.lock", O_RDWR | O_CREAT, 0666);
    if (lock_fd < 0 || ::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
        std::fprintf(stderr, "ERROR: Another process holds /tmp/grayskull_tt_metal_umd.lock!\n");
        return 1;
    }

    fs::create_directories(out_dir);

    // Open silicon device
    IDevice* dev = CreateDevice(device_id);
    CoreCoord grid = dev->compute_with_storage_grid_size();
    CoreCoord dram_grid = dev->dram_grid_size();
    uint32_t total_cores = grid.x * grid.y;

    // Start 10 Hz telemetry monitor
    fs::path tel_csv_tmp = out_dir / ("telemetry_dev" + std::to_string(device_id) + ".csv");
    TelemetryMonitor telem(device_id, tel_csv_tmp);
    const std::string card = telem.card_type();
    telem.start();

    auto init_s = telem.read_now("init");
    std::printf("======================================================================\n");
    std::printf(" Grayskull Per-Core Saturation & PCIe Telemetry Stress Suite\n");
    std::printf(" Device %d (%s) | PCI %s | Link: %s x%d\n",
                device_id, card.c_str(), telem.pci_bdf().c_str(),
                init_s.pcie_speed.c_str(), init_s.pcie_width);
    std::printf(" Compute Grid: %zux%zu (%u Tensix cores) | DRAM Grid: %zux%zu\n",
                grid.x, grid.y, total_cores, dram_grid.x, dram_grid.y);
    std::printf(" Initial Telemetry: %.2f C | %.2f W | %.1f MHz | AER=%lld/%lld/%lld\n",
                init_s.temp_c, init_s.power_w, init_s.aiclk_mhz,
                init_s.aer_cor, init_s.aer_nonfatal, init_s.aer_fatal);
    std::printf("======================================================================\n");
    std::fflush(stdout);

    // Build custom bare-metal programs ONCE for the entire grid (LoFi & HiFi4)
    std::printf("[BUILD] Compiling custom TT-Metalium Tensix kernels (LoFi, HiFi4, DRAM-Stream)...\n");
    std::fflush(stdout);
    FpuSatProgram fpu_lofi(dev, kernel_dir, MathFidelity::LoFi);
    FpuSatProgram fpu_hifi4(dev, kernel_dir, MathFidelity::HiFi4);
    DramStreamProgram dram_prog(dev, kernel_dir, 16384);

    // =========================================================================
    // PHASE 1: Per-Core Individual Die Probe (All 108 / 88 Cores)
    // =========================================================================
    std::printf("\n[PHASE 1] Per-Core Individual Die Probe (%u Tensix cores)...\n", total_cores);
    std::fflush(stdout);
    telem.set_phase("phase1_per_core_probe");

    std::ofstream pc_csv(out_dir / ("per_core_" + card + ".csv"));
    pc_csv << "device_id,card_type,core_idx,x,y,wall_ms,gflops,verified,sample_val,temp_c,power_w,aiclk_mhz\n";

    constexpr uint32_t probe_outer = 24;
    constexpr uint32_t probe_inner = 64;
    // FLOPs per core per launch: outer * inner * 4 * (2 * 32 * 32 * 32)
    constexpr double flops_per_matmul = 2.0 * 32.0 * 32.0 * 32.0;  // 65,536
    const double probe_flops = static_cast<double>(probe_outer) * probe_inner * 4.0 * flops_per_matmul;

    // Warmup core (0,0) once to wake AICLK & JIT cache
    {
        std::vector<bool> mask(total_cores, false);
        mask[0] = true;
        fpu_lofi.configure_mask(mask, probe_outer, probe_inner);
        fpu_lofi.launch_and_wait(dev, 3);
    }

    int verified_cores = 0;
    double min_core_gf = 1e9, max_core_gf = 0.0, sum_core_gf = 0.0;
    for (uint32_t idx = 0; idx < total_cores; ++idx) {
        if (telem.thermal_tripped()) break;
        std::vector<bool> mask(total_cores, false);
        mask[idx] = true;
        fpu_lofi.configure_mask(mask, probe_outer, probe_inner);

        constexpr int probe_reps = 3;
        auto t_start = Clock::now();
        fpu_lofi.launch_and_wait(dev, probe_reps);
        double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count() / probe_reps;
        double gflops = (probe_flops / 1e9) / (elapsed_ms / 1e3);

        float sval = 0.0f;
        bool ok = fpu_lofi.verify_core_slot(dev, idx, sval);
        if (ok) ++verified_cores;
        min_core_gf = std::min(min_core_gf, gflops);
        max_core_gf = std::max(max_core_gf, gflops);
        sum_core_gf += gflops;

        auto s = telem.read_now("phase1_per_core_probe");
        const auto& c = fpu_lofi.all_cores[idx];
        pc_csv << device_id << "," << card << "," << idx << "," << c.x << "," << c.y << ","
               << std::fixed << std::setprecision(4) << elapsed_ms << ","
               << std::setprecision(2) << gflops << "," << (ok ? 1 : 0) << ","
               << std::setprecision(6) << sval << ","
               << std::setprecision(2) << s.temp_c << "," << s.power_w << "," << s.aiclk_mhz << "\n";
    }
    pc_csv.close();
    std::printf("  -> Verified %d/%u cores | Per-core LoFi GFLOPS: min=%.1f, mean=%.1f, max=%.1f\n",
                verified_cores, total_cores, min_core_gf, sum_core_gf / std::max(1u, total_cores), max_core_gf);
    std::fflush(stdout);

    // =========================================================================
    // PHASE 2: Core-Count Scaling Sweep (1 -> N_max, LoFi & HiFi4)
    // =========================================================================
    std::printf("\n[PHASE 2] Core-Count Scaling Sweep (1 -> %u cores, LoFi & HiFi4)...\n", total_cores);
    std::fflush(stdout);

    std::vector<uint32_t> core_steps;
    if (total_cores == 108) {
        core_steps = {1, 2, 4, 8, 12, 16, 24, 36, 48, 60, 72, 84, 96, 108};
    } else if (total_cores == 88) {
        core_steps = {1, 2, 4, 8, 11, 16, 22, 33, 44, 55, 66, 77, 88};
    } else {
        for (uint32_t k = 1; k < total_cores; k *= 2) core_steps.push_back(k);
        core_steps.push_back(total_cores);
    }

    std::ofstream scale_csv(out_dir / ("core_scaling_" + card + ".csv"));
    scale_csv << "device_id,card_type,fidelity,active_cores,verified_cores,wall_ms,agg_tflops,"
                 "per_core_gflops,scaling_eff_pct,avg_power_w,peak_power_w,gflops_per_watt,"
                 "avg_temp_c,peak_temp_c,avg_aiclk_mhz,pcie_speed,pcie_width,aer_cor_delta,"
                 "aer_nonfatal_delta,aer_fatal_delta\n";

    for (int f_idx = 0; f_idx < 2; ++f_idx) {
        FpuSatProgram& prog = (f_idx == 0) ? fpu_lofi : fpu_hifi4;
        const std::string fname = (f_idx == 0) ? "LoFi" : "HiFi4";
        const uint32_t outer = (f_idx == 0) ? 48 : 16;
        const uint32_t inner = 64;
        const int reps = 12;
        const double flops_per_core = static_cast<double>(outer) * inner * 4.0 * flops_per_matmul;
        double base_1core_gflops = 0.0;

        for (uint32_t nc : core_steps) {
            if (telem.thermal_tripped()) break;
            std::string ptag = "phase2_scale_" + fname + "_" + std::to_string(nc) + "c";
            telem.set_phase(ptag);

            std::vector<bool> mask(total_cores, false);
            for (uint32_t i = 0; i < nc; ++i) mask[i] = true;
            prog.configure_mask(mask, outer, inner);

            // Warmup launch so clocks & power rail ramp
            prog.launch_and_wait(dev, 3);

            size_t m0 = telem.mark();
            auto t0 = Clock::now();
            prog.launch_and_wait(dev, reps);
            double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;
            auto ts = telem.summarize_since(m0);

            int ok_cnt = prog.verify_all_active_slots(dev, mask);
            double agg_tflops = (flops_per_core * nc / 1e12) / (wall_ms / 1e3);
            double pc_gflops = (agg_tflops * 1000.0) / nc;
            if (nc == 1) base_1core_gflops = pc_gflops;
            double eff_pct = (base_1core_gflops > 0.0) ? (100.0 * pc_gflops / base_1core_gflops) : 100.0;
            double gf_per_w = (ts.avg_power_w > 0.1) ? ((agg_tflops * 1000.0) / ts.avg_power_w) : 0.0;

            std::printf("  [%s %3u/%u cores] wall=%.2f ms | %.2f TFLOPS (%.1f GF/core, %.1f%% eff) | "
                        "%.1f W (%.1f GF/W) | %.1f C | %.0f MHz | %s x%d\n",
                        fname.c_str(), nc, total_cores, wall_ms, agg_tflops, pc_gflops, eff_pct,
                        ts.avg_power_w, gf_per_w, ts.peak_temp_c, ts.avg_aiclk_mhz,
                        ts.pcie_speed.c_str(), ts.pcie_width);
            std::fflush(stdout);

            scale_csv << device_id << "," << card << "," << fname << "," << nc << "," << ok_cnt << ","
                      << std::fixed << std::setprecision(4) << wall_ms << ","
                      << std::setprecision(4) << agg_tflops << ","
                      << std::setprecision(2) << pc_gflops << ","
                      << std::setprecision(2) << eff_pct << ","
                      << std::setprecision(2) << ts.avg_power_w << ","
                      << std::setprecision(2) << ts.peak_power_w << ","
                      << std::setprecision(2) << gf_per_w << ","
                      << std::setprecision(2) << ts.avg_temp_c << ","
                      << std::setprecision(2) << ts.peak_temp_c << ","
                      << std::setprecision(1) << ts.avg_aiclk_mhz << ","
                      << "\"" << ts.pcie_speed << "\"," << ts.pcie_width << ","
                      << ts.aer_cor_delta << "," << ts.aer_nonfatal_delta << "," << ts.aer_fatal_delta << "\n";
        }
    }
    scale_csv.close();

    // =========================================================================
    // PHASE 3: Sustained All-Core 100% Saturation Burn (LoFi & HiFi4)
    // =========================================================================
    std::printf("\n[PHASE 3] Sustained All-Core 100%% Saturation Burn (%d s each, LoFi & HiFi4)...\n",
                sustained_sec);
    std::fflush(stdout);

    std::ofstream sust_csv(out_dir / ("sustained_" + card + ".csv"));
    sust_csv << "device_id,card_type,fidelity,window_idx,elapsed_s,agg_tflops,temp_c,power_w,"
                "current_a,vcore_v,aiclk_mhz,pcie_speed,pcie_width,aer_cor,aer_nonfatal,aer_fatal\n";

    std::vector<bool> all_mask(total_cores, true);
    for (int f_idx = 0; f_idx < 2; ++f_idx) {
        if (telem.thermal_tripped()) break;
        FpuSatProgram& prog = (f_idx == 0) ? fpu_lofi : fpu_hifi4;
        const std::string fname = (f_idx == 0) ? "LoFi" : "HiFi4";
        const uint32_t outer = (f_idx == 0) ? 80 : 28;
        const uint32_t inner = 64;
        const double launch_tflops_num = static_cast<double>(outer) * inner * 4.0 * flops_per_matmul * total_cores / 1e12;
        prog.configure_mask(all_mask, outer, inner);
        telem.set_phase("phase3_sustained_" + fname);

        auto burn_t0 = Clock::now();
        int win = 0;
        while (!telem.thermal_tripped()) {
            double total_e = std::chrono::duration<double>(Clock::now() - burn_t0).count();
            if (total_e >= static_cast<double>(sustained_sec)) break;

            // Run ~1 second window of continuous all-core saturation
            auto w0 = Clock::now();
            int launches = 0;
            while (std::chrono::duration<double>(Clock::now() - w0).count() < 1.0 && !telem.thermal_tripped()) {
                prog.launch_and_wait(dev, 4);
                launches += 4;
            }
            double w_sec = std::chrono::duration<double>(Clock::now() - w0).count();
            double tflops = (launch_tflops_num * launches) / std::max(w_sec, 1e-6);
            auto s = telem.read_now("phase3_sustained_" + fname);
            double rel_s = std::chrono::duration<double>(Clock::now() - burn_t0).count();

            sust_csv << device_id << "," << card << "," << fname << "," << win << ","
                     << std::fixed << std::setprecision(2) << rel_s << ","
                     << std::setprecision(3) << tflops << ","
                     << std::setprecision(2) << s.temp_c << "," << s.power_w << ","
                     << s.current_a << "," << std::setprecision(4) << s.vcore_v << ","
                     << std::setprecision(1) << s.aiclk_mhz << ","
                     << "\"" << s.pcie_speed << "\"," << s.pcie_width << ","
                     << s.aer_cor << "," << s.aer_nonfatal << "," << s.aer_fatal << "\n";
            if (win % 5 == 0 || rel_s >= sustained_sec - 1.0) {
                std::printf("  [Sustained %s t=%4.1fs] %.2f TFLOPS | %.1f C | %.1f W | %.1f A | %.3f V | %.0f MHz | %s x%d\n",
                            fname.c_str(), rel_s, tflops, s.temp_c, s.power_w, s.current_a, s.vcore_v,
                            s.aiclk_mhz, s.pcie_speed.c_str(), s.pcie_width);
                std::fflush(stdout);
            }
            ++win;
        }
    }
    sust_csv.close();

    // =========================================================================
    // PHASE 4: All-Core DRAM + NoC Streaming Saturation Sweep
    // =========================================================================
    std::printf("\n[PHASE 4] All-Core DRAM + NoC Streaming Saturation Sweep...\n");
    std::fflush(stdout);

    std::ofstream dram_csv(out_dir / ("dram_stream_" + card + ".csv"));
    dram_csv << "device_id,card_type,active_cores,tiles_per_core,total_dram_mb,wall_ms,"
                "dram_bw_gbs,agg_tflops,avg_power_w,peak_temp_c,avg_aiclk_mhz\n";

    std::vector<uint32_t> dram_steps = {1, 4, 8, 16, 32, 48, 64, total_cores};
    constexpr uint32_t tiles_per_core = 1024;  // 2 read + 1 write = 3 tiles (6 KiB) per iter -> 6 MiB DRAM/core
    for (uint32_t nc : dram_steps) {
        if (telem.thermal_tripped() || nc > total_cores) continue;
        telem.set_phase("phase4_dram_" + std::to_string(nc) + "c");
        dram_prog.configure_active(nc, tiles_per_core);
        dram_prog.launch_and_wait(dev, 2);  // warmup

        constexpr int reps = 5;
        size_t m0 = telem.mark();
        auto t0 = Clock::now();
        dram_prog.launch_and_wait(dev, reps);
        double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;
        auto ts = telem.summarize_since(m0);

        // Each core reads 2 tiles (4096 B) and writes 1 tile (2048 B) = 6144 B per tile iter
        double total_bytes = static_cast<double>(nc) * tiles_per_core * 3.0 * 2048.0;
        double dram_bw_gbs = (total_bytes / 1e9) / (wall_ms / 1e3);
        double agg_tflops = (static_cast<double>(nc) * tiles_per_core * flops_per_matmul / 1e12) / (wall_ms / 1e3);

        std::printf("  [DRAM+NoC %3u cores] %.1f MB in %.2f ms -> %.2f GB/s | %.2f TFLOPS | %.1f W | %.1f C\n",
                    nc, total_bytes / 1e6, wall_ms, dram_bw_gbs, agg_tflops, ts.avg_power_w, ts.peak_temp_c);
        std::fflush(stdout);

        dram_csv << device_id << "," << card << "," << nc << "," << tiles_per_core << ","
                 << std::fixed << std::setprecision(2) << (total_bytes / 1e6) << ","
                 << std::setprecision(4) << wall_ms << ","
                 << std::setprecision(3) << dram_bw_gbs << ","
                 << std::setprecision(4) << agg_tflops << ","
                 << std::setprecision(2) << ts.avg_power_w << ","
                 << std::setprecision(2) << ts.peak_temp_c << ","
                 << std::setprecision(1) << ts.avg_aiclk_mhz << "\n";
    }
    dram_csv.close();

    // =========================================================================
    // PHASE 5: PCIe Bandwidth & Round-Trip Latency (RTT) Sweep:
    //          Idle Baseline vs Full-Core Compute Co-Stress
    // =========================================================================
    std::printf("\n[PHASE 5] PCIe Link Bandwidth & Round-Trip Latency Sweep (Baseline vs Co-Stress)...\n");
    std::fflush(stdout);

    std::ofstream pcie_csv(out_dir / ("pcie_sweep_" + card + ".csv"));
    pcie_csv << "device_id,card_type,mode,payload_bytes,payload_kib,iters,"
                "h2d_median_us,h2d_bw_gbs,d2h_median_us,d2h_bw_gbs,"
                "rtt_min_us,rtt_p50_us,rtt_p95_us,rtt_p99_us,rtt_max_us,rtt_bidir_bw_gbs,"
                "avg_power_w,peak_temp_c,avg_aiclk_mhz,pcie_speed,pcie_width,"
                "aer_cor_delta,aer_nonfatal_delta,aer_fatal_delta\n";

    // Payload sizes from 2 KiB (1 tile) up to 64 MiB (32,768 tiles)
    const std::vector<size_t> payload_sizes = {
        2ULL * 1024,
        8ULL * 1024,
        32ULL * 1024,
        128ULL * 1024,
        512ULL * 1024,
        2ULL * 1024 * 1024,
        8ULL * 1024 * 1024,
        32ULL * 1024 * 1024,
        64ULL * 1024 * 1024
    };

    // Configure full-grid FPU kernel for Co-Stress bursts
    fpu_lofi.configure_mask(all_mask, 16, 64);

    CommandQueue& cq = dev->command_queue();
    constexpr uint32_t tile_bytes = 2048;

    for (int mode_idx = 0; mode_idx < 2; ++mode_idx) {
        const std::string mode = (mode_idx == 0) ? "baseline_idle" : "costress_allcore_fpu";
        for (size_t sz : payload_sizes) {
            if (telem.thermal_tripped()) break;
            telem.set_phase("phase5_pcie_" + mode + "_" + std::to_string(sz / 1024) + "KiB");

            int iters = (sz <= 128 * 1024) ? 60 : (sz <= 8 * 1024 * 1024 ? 25 : 10);

            InterleavedBufferConfig bcfg{
                .device = dev,
                .size = sz,
                .page_size = tile_bytes,
                .buffer_type = BufferType::DRAM};
            auto pcie_buf = CreateBuffer(bcfg);
            std::vector<uint8_t> host_tx(sz, 0xA5);
            std::vector<uint8_t> host_rx(sz, 0x00);

            // Warmup transfer
            EnqueueWriteBuffer(cq, pcie_buf, host_tx.data(), true);
            EnqueueReadBuffer(cq, pcie_buf, host_rx.data(), true);
            if (mode_idx == 1) {
                fpu_lofi.launch_and_wait(dev, 4);  // Heat cores & ramp AICLK/power
            }

            std::vector<double> h2d_us, d2h_us, rtt_us;
            h2d_us.reserve(iters);
            d2h_us.reserve(iters);
            rtt_us.reserve(iters);

            size_t m0 = telem.mark();
            for (int it = 0; it < iters; ++it) {
                if (mode_idx == 1) {
                    // Fire all-core FPU saturation burst right before measuring PCIe DMA
                    // so the ASIC rail, clocks, and thermals are actively loaded.
                    EnqueueProgram(cq, fpu_lofi.program, false);
                    Finish(cq);
                }

                auto t_rtt0 = Clock::now();
                EnqueueWriteBuffer(cq, pcie_buf, host_tx.data(), true);
                auto t_mid = Clock::now();
                EnqueueReadBuffer(cq, pcie_buf, host_rx.data(), true);
                auto t_rtt1 = Clock::now();

                double h_us = std::chrono::duration<double, std::micro>(t_mid - t_rtt0).count();
                double d_us = std::chrono::duration<double, std::micro>(t_rtt1 - t_mid).count();
                double r_us = std::chrono::duration<double, std::micro>(t_rtt1 - t_rtt0).count();
                h2d_us.push_back(h_us);
                d2h_us.push_back(d_us);
                rtt_us.push_back(r_us);
            }
            auto ts = telem.summarize_since(m0);

            // Sanity verify round-trip payload integrity
            if (host_rx[0] != 0xA5 || host_rx[sz - 1] != 0xA5) {
                std::fprintf(stderr, "ERROR: PCIe data corruption on size=%zu!\n", sz);
            }

            std::sort(h2d_us.begin(), h2d_us.end());
            std::sort(d2h_us.begin(), d2h_us.end());
            std::sort(rtt_us.begin(), rtt_us.end());

            double h_med = percentile_sorted(h2d_us, 50.0);
            double d_med = percentile_sorted(d2h_us, 50.0);
            double r_min = rtt_us.front();
            double r_p50 = percentile_sorted(rtt_us, 50.0);
            double r_p95 = percentile_sorted(rtt_us, 95.0);
            double r_p99 = percentile_sorted(rtt_us, 99.0);
            double r_max = rtt_us.back();

            double h_gbs = (static_cast<double>(sz) / 1e9) / (h_med / 1e6);
            double d_gbs = (static_cast<double>(sz) / 1e9) / (d_med / 1e6);
            double r_gbs = (2.0 * static_cast<double>(sz) / 1e9) / (r_p50 / 1e6);

            std::printf("  [%s | %7zu KiB] H2D=%.3f GB/s (%.0f us) | D2H=%.3f GB/s (%.0f us) | "
                        "RTT p50=%.0f us p99=%.0f us | %.1f W | %s x%d | AER=%lld/%lld/%lld\n",
                        mode.c_str(), sz / 1024, h_gbs, h_med, d_gbs, d_med, r_p50, r_p99,
                        ts.avg_power_w, ts.pcie_speed.c_str(), ts.pcie_width,
                        ts.aer_cor_delta, ts.aer_nonfatal_delta, ts.aer_fatal_delta);
            std::fflush(stdout);

            pcie_csv << device_id << "," << card << "," << mode << "," << sz << "," << (sz / 1024) << ","
                     << iters << ","
                     << std::fixed << std::setprecision(2) << h_med << ","
                     << std::setprecision(4) << h_gbs << ","
                     << std::setprecision(2) << d_med << ","
                     << std::setprecision(4) << d_gbs << ","
                     << std::setprecision(2) << r_min << "," << r_p50 << "," << r_p95 << ","
                     << r_p99 << "," << r_max << ","
                     << std::setprecision(4) << r_gbs << ","
                     << std::setprecision(2) << ts.avg_power_w << "," << ts.peak_temp_c << ","
                     << std::setprecision(1) << ts.avg_aiclk_mhz << ","
                     << "\"" << ts.pcie_speed << "\"," << ts.pcie_width << ","
                     << ts.aer_cor_delta << "," << ts.aer_nonfatal_delta << "," << ts.aer_fatal_delta << "\n";
        }
    }
    pcie_csv.close();

    // Clean shutdown
    telem.set_phase("shutdown");
    auto end_s = telem.read_now("shutdown");
    telem.stop();

    // Rename telemetry CSV with card name
    fs::path tel_final = out_dir / ("telemetry_" + card + ".csv");
    std::error_code ec;
    fs::rename(tel_csv_tmp, tel_final, ec);

    CloseDevice(dev);
    ::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);

    std::printf("\n======================================================================\n");
    std::printf(" COMPLETED FULL SWEEP ON %s (device %d)\n", card.c_str(), device_id);
    std::printf(" End State: %.2f C | %.2f W | %.1f MHz | Link: %s x%d | AER=%lld/%lld/%lld\n",
                end_s.temp_c, end_s.power_w, end_s.aiclk_mhz,
                end_s.pcie_speed.c_str(), end_s.pcie_width,
                end_s.aer_cor, end_s.aer_nonfatal, end_s.aer_fatal);
    std::printf("======================================================================\n");
    return 0;
}
