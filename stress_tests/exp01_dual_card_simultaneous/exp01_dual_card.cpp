// SPDX-License-Identifier: Apache-2.0
// Exp 01: Simultaneous Dual-Card 196-Core Saturation (CreateDevices({0, 1})),
// Chassis Thermal Cross-Coupling, and Asymmetric Host-Routed P2P Transfer Sweep.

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
#include <tt-metalium/tt_metal.hpp>

namespace fs = std::filesystem;
using namespace tt;
using namespace tt::tt_metal;
using Clock = std::chrono::steady_clock;

namespace {

std::string read_str(const fs::path& p) {
    std::ifstream ifs(p);
    std::string s;
    if (ifs) std::getline(ifs, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

long long read_ll(const fs::path& p, long long fb = 0) {
    std::string s = read_str(p);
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
                try { return std::stoll(line.substr(pos + 1)); } catch (...) { return -1; }
            }
        }
    }
    return -1;
}

double pct_sorted(const std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    double idx = (p / 100.0) * (v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(lo + 1, v.size() - 1);
    double f = idx - lo;
    return v[lo] * (1.0 - f) + v[hi] * f;
}

struct DevPaths {
    int id;
    std::string card;
    fs::path sysfs, pci, hwmon;
};

struct Sample {
    double temp_c = 0, power_w = 0, curr_a = 0, vcore_v = 0, aiclk = 0;
    std::string pcie_spd;
    int pcie_wid = 0;
    long long aer_c = 0, aer_nf = 0, aer_f = 0;
};

DevPaths discover(int id) {
    DevPaths d;
    d.id = id;
    d.sysfs = fs::path("/sys/class/tenstorrent") / ("tenstorrent!" + std::to_string(id));
    d.pci = fs::canonical(d.sysfs / "device");
    d.card = read_str(d.sysfs / "tt_card_type");
    if (fs::exists(d.pci / "hwmon")) {
        for (auto& e : fs::directory_iterator(d.pci / "hwmon")) {
            if (e.path().filename().string().rfind("hwmon", 0) == 0) {
                d.hwmon = e.path();
                break;
            }
        }
    }
    return d;
}

Sample read_sample(const DevPaths& d) {
    Sample s;
    s.temp_c = read_ll(d.hwmon / "temp1_input") / 1000.0;
    s.power_w = read_ll(d.hwmon / "power1_input") / 1e6;
    s.curr_a = read_ll(d.hwmon / "curr1_input") / 1000.0;
    s.vcore_v = read_ll(d.hwmon / "in0_input") / 1000.0;
    s.aiclk = static_cast<double>(read_ll(d.sysfs / "tt_aiclk"));
    s.pcie_spd = read_str(d.pci / "current_link_speed");
    s.pcie_wid = static_cast<int>(read_ll(d.pci / "current_link_width"));
    s.aer_c = read_aer(d.pci / "aer_dev_correctable");
    s.aer_nf = read_aer(d.pci / "aer_dev_nonfatal");
    s.aer_f = read_aer(d.pci / "aer_dev_fatal");
    return s;
}

class DualTelemetry {
public:
    DualTelemetry(const fs::path& csv_path) : d0_(discover(0)), d1_(discover(1)), t0_(Clock::now()) {
        csv_.open(csv_path);
        csv_ << "elapsed_s,phase,"
                "e150_temp_c,e150_power_w,e150_curr_a,e150_vcore_v,e150_aiclk,e150_aer,"
                "e75_temp_c,e75_power_w,e75_curr_a,e75_vcore_v,e75_aiclk,e75_aer,"
                "total_power_w\n";
    }
    ~DualTelemetry() { stop(); }

    void start() {
        running_.store(true);
        th_ = std::thread([this]() {
            while (running_.load()) {
                double el = std::chrono::duration<double>(Clock::now() - t0_).count();
                auto s0 = read_sample(d0_);
                auto s1 = read_sample(d1_);
                if (s0.temp_c >= 73.0 || s1.temp_c >= 73.0) {
                    tripped_.store(true);
                }
                std::string p;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    p = phase_;
                }
                csv_ << std::fixed << std::setprecision(3) << el << "," << p << ","
                     << std::setprecision(2) << s0.temp_c << "," << s0.power_w << "," << s0.curr_a << ","
                     << std::setprecision(4) << s0.vcore_v << "," << std::setprecision(1) << s0.aiclk << ","
                     << (s0.aer_c + s0.aer_nf + s0.aer_f) << ","
                     << std::setprecision(2) << s1.temp_c << "," << s1.power_w << "," << s1.curr_a << ","
                     << std::setprecision(4) << s1.vcore_v << "," << std::setprecision(1) << s1.aiclk << ","
                     << (s1.aer_c + s1.aer_nf + s1.aer_f) << ","
                     << std::setprecision(2) << (s0.power_w + s1.power_w) << "\n";
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            csv_.flush();
        });
    }

    void stop() {
        if (running_.exchange(false)) {
            if (th_.joinable()) th_.join();
        }
        if (csv_.is_open()) csv_.close();
    }

    void set_phase(const std::string& p) {
        std::lock_guard<std::mutex> lk(mu_);
        phase_ = p;
    }

    bool tripped() const { return tripped_.load(); }
    Sample now0() const { return read_sample(d0_); }
    Sample now1() const { return read_sample(d1_); }

private:
    DevPaths d0_, d1_;
    Clock::time_point t0_;
    std::atomic<bool> running_{false}, tripped_{false};
    std::mutex mu_;
    std::string phase_ = "init";
    std::ofstream csv_;
    std::thread th_;
};

struct CardFpuKernel {
    Program program;
    std::shared_ptr<Buffer> s0, s1, dst;
    uint32_t cores;
    double launch_tflops;

    CardFpuKernel(IDevice* dev, const fs::path& kdir, MathFidelity fid, uint32_t outer, uint32_t inner) {
        auto g = dev->compute_with_storage_grid_size();
        cores = g.x * g.y;
        CoreRange full({0, 0}, {g.x - 1, g.y - 1});
        constexpr uint32_t tb = 2048;

        InterleavedBufferConfig cin{.device = dev, .size = tb, .page_size = tb, .buffer_type = BufferType::DRAM};
        InterleavedBufferConfig cout{.device = dev, .size = tb * cores, .page_size = tb, .buffer_type = BufferType::DRAM};
        s0 = CreateBuffer(cin);
        s1 = CreateBuffer(cin);
        dst = CreateBuffer(cout);

        std::vector<bfloat16> a(1024, bfloat16(0.02f));
        EnqueueWriteBuffer(dev->command_queue(), s0, a.data(), false);
        EnqueueWriteBuffer(dev->command_queue(), s1, a.data(), true);

        for (auto idx : {CBIndex::c_0, CBIndex::c_1, CBIndex::c_16}) {
            CircularBufferConfig cfg =
                CircularBufferConfig(2 * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb);
            CreateCircularBuffer(program, full, cfg);
        }

        auto rid = CreateKernel(program, (kdir / "reader_l1_preload.cpp").string(), full,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        auto wid = CreateKernel(program, (kdir / "writer_single_tile.cpp").string(), full,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto cid = CreateKernel(program, (kdir / "compute_fpu_saturate.cpp").string(), full,
            ComputeConfig{.math_fidelity = fid, .fp32_dest_acc_en = false, .math_approx_mode = false});

        uint32_t idx = 0;
        for (uint32_t y = 0; y < g.y; ++y) {
            for (uint32_t x = 0; x < g.x; ++x) {
                CoreCoord c{x, y};
                SetRuntimeArgs(program, rid, c, {s0->address(), s1->address(), 1u});
                SetRuntimeArgs(program, cid, c, {outer, inner});
                SetRuntimeArgs(program, wid, c, {dst->address(), idx++, 1u});
            }
        }
        launch_tflops = static_cast<double>(outer) * inner * 4.0 * 65536.0 * cores / 1e12;
    }

    double run_window_1s(IDevice* dev, const std::atomic<bool>& stop_flag) {
        CommandQueue& cq = dev->command_queue();
        auto t0 = Clock::now();
        int n = 0;
        while (std::chrono::duration<double>(Clock::now() - t0).count() < 1.0 && !stop_flag.load()) {
            for (int r = 0; r < 4; ++r) EnqueueProgram(cq, program, false);
            Finish(cq);
            n += 4;
        }
        double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        return (launch_tflops * n) / std::max(sec, 1e-6);
    }
};

}  // namespace

int main(int argc, char** argv) {
    fs::path out_dir = "data";
    fs::path kdir = fs::path("../per_core_saturation/kernels");
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--kernels" && i + 1 < argc) kdir = argv[++i];
    }

    int lock_fd = ::open("/tmp/grayskull_tt_metal_umd.lock", O_RDWR | O_CREAT, 0666);
    if (lock_fd < 0 || ::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
        std::fprintf(stderr, "ERROR: UMD lock busy!\n");
        return 1;
    }
    fs::create_directories(out_dir);

    std::printf("=== EXP 01: Simultaneous 196-Core Saturation + Thermal Cross-Coupling + Dual-Card P2P ===\n");
    auto devs = tt::tt_metal::detail::CreateDevices({0, 1});
    IDevice* d0 = devs.at(0);  // e150 (108 cores)
    IDevice* d1 = devs.at(1);  // e75  (88 cores)

    DualTelemetry telem(out_dir / "dual_telemetry.csv");
    telem.start();

    CardFpuKernel e150_lofi(d0, kdir, MathFidelity::LoFi, 80, 64);
    CardFpuKernel e75_lofi(d1, kdir, MathFidelity::LoFi, 80, 64);
    CardFpuKernel e150_hifi(d0, kdir, MathFidelity::HiFi4, 28, 64);
    CardFpuKernel e75_hifi(d1, kdir, MathFidelity::HiFi4, 28, 64);

    std::ofstream burn_csv(out_dir / "burn_windows.csv");
    burn_csv << "phase,sec,e150_tflops,e75_tflops,combined_tflops,"
                "e150_temp_c,e150_power_w,e150_aiclk,"
                "e75_temp_c,e75_power_w,e75_aiclk,total_power_w\n";

    std::atomic<bool> dummy_stop{false};

    auto record_row = [&](const std::string& ph, int sec, double tf0, double tf1) {
        auto s0 = telem.now0();
        auto s1 = telem.now1();
        burn_csv << ph << "," << sec << "," << std::fixed << std::setprecision(2)
                 << tf0 << "," << tf1 << "," << (tf0 + tf1) << ","
                 << s0.temp_c << "," << s0.power_w << "," << s0.aiclk << ","
                 << s1.temp_c << "," << s1.power_w << "," << s1.aiclk << ","
                 << (s0.power_w + s1.power_w) << "\n";
        if (sec % 5 == 0 || sec == 1) {
            std::printf("  [%s t=%2ds] e150=%6.2f TF (%.1fC %.0fW %.0fMHz) | "
                        "e75=%5.2f TF (%.1fC %.0fW %.0fMHz) | SUM=%6.2f TF %.0fW\n",
                        ph.c_str(), sec, tf0, s0.temp_c, s0.power_w, s0.aiclk,
                        tf1, s1.temp_c, s1.power_w, s1.aiclk, tf0 + tf1, s0.power_w + s1.power_w);
            std::fflush(stdout);
        }
    };

    // Phase A: Solo e150 (15 s)
    std::printf("\n[Phase A] Solo e150 LoFi Baseline (15 s, e75 idle)...\n");
    telem.set_phase("solo_e150_lofi");
    for (int s = 1; s <= 15 && !telem.tripped(); ++s) {
        double tf0 = e150_lofi.run_window_1s(d0, dummy_stop);
        record_row("solo_e150_lofi", s, tf0, 0.0);
    }

    // Brief 5 s cooldown
    telem.set_phase("cooldown_1");
    std::this_thread::sleep_for(std::chrono::seconds(5));

    // Phase B: Solo e75 (15 s)
    std::printf("\n[Phase B] Solo e75 LoFi Baseline (15 s, e150 idle)...\n");
    telem.set_phase("solo_e75_lofi");
    for (int s = 1; s <= 15 && !telem.tripped(); ++s) {
        double tf1 = e75_lofi.run_window_1s(d1, dummy_stop);
        record_row("solo_e75_lofi", s, 0.0, tf1);
    }

    // Brief 5 s cooldown
    telem.set_phase("cooldown_2");
    std::this_thread::sleep_for(std::chrono::seconds(5));

    // Phase C1: Simultaneous 196-Core Dual Burn — LoFi (30 s)
    std::printf("\n[Phase C1] SIMULTANEOUS 196-Core Dual Burn — LoFi (30 s)...\n");
    telem.set_phase("dual_196c_lofi");
    for (int s = 1; s <= 30 && !telem.tripped(); ++s) {
        double tf0 = 0.0, tf1 = 0.0;
        std::thread t0([&]() { tf0 = e150_lofi.run_window_1s(d0, dummy_stop); });
        std::thread t1([&]() { tf1 = e75_lofi.run_window_1s(d1, dummy_stop); });
        t0.join();
        t1.join();
        record_row("dual_196c_lofi", s, tf0, tf1);
    }

    // Phase C2: Simultaneous 196-Core Dual Burn — HiFi4 (20 s)
    std::printf("\n[Phase C2] SIMULTANEOUS 196-Core Dual Burn — HiFi4 (20 s)...\n");
    telem.set_phase("dual_196c_hifi4");
    for (int s = 1; s <= 20 && !telem.tripped(); ++s) {
        double tf0 = 0.0, tf1 = 0.0;
        std::thread t0([&]() { tf0 = e150_hifi.run_window_1s(d0, dummy_stop); });
        std::thread t1([&]() { tf1 = e75_hifi.run_window_1s(d1, dummy_stop); });
        t0.join();
        t1.join();
        record_row("dual_196c_hifi4", s, tf0, tf1);
    }
    burn_csv.close();

    // Phase D: Host-Routed Card-to-Card P2P Transfer Sweep (e150 <-> Host <-> e75)
    std::printf("\n[Phase D] Host-Routed Card-to-Card P2P Sweep (e150 <-> Host <-> e75)...\n");
    std::ofstream p2p_csv(out_dir / "p2p_sweep.csv");
    p2p_csv << "payload_kib,iters,"
               "e150_to_e75_p50_us,e150_to_e75_p99_us,e150_to_e75_bw_gbs,"
               "e75_to_e150_p50_us,e75_to_e150_p99_us,e75_to_e150_bw_gbs,"
               "roundtrip_p50_us,roundtrip_p99_us,roundtrip_bidir_gbs,dir_ratio_e75to150_over_150to75\n";

    std::vector<size_t> sizes = {2048, 8192, 32768, 131072, 524288, 2097152, 8388608, 33554432};
    CommandQueue& cq0 = d0->command_queue();
    CommandQueue& cq1 = d1->command_queue();

    for (size_t sz : sizes) {
        telem.set_phase("p2p_" + std::to_string(sz / 1024) + "KiB");
        int iters = (sz <= 131072) ? 50 : (sz <= 8388608 ? 20 : 10);

        auto b0 = CreateBuffer(InterleavedBufferConfig{.device = d0, .size = sz, .page_size = 2048, .buffer_type = BufferType::DRAM});
        auto b1 = CreateBuffer(InterleavedBufferConfig{.device = d1, .size = sz, .page_size = 2048, .buffer_type = BufferType::DRAM});
        std::vector<uint8_t> staging(sz, 0x5A);
        EnqueueWriteBuffer(cq0, b0, staging.data(), true);
        EnqueueWriteBuffer(cq1, b1, staging.data(), true);

        std::vector<double> t_01, t_10, t_rt;
        for (int it = 0; it < iters; ++it) {
            auto a0 = Clock::now();
            // e150 -> Host -> e75
            EnqueueReadBuffer(cq0, b0, staging.data(), true);
            EnqueueWriteBuffer(cq1, b1, staging.data(), true);
            auto a1 = Clock::now();
            // e75 -> Host -> e150
            EnqueueReadBuffer(cq1, b1, staging.data(), true);
            EnqueueWriteBuffer(cq0, b0, staging.data(), true);
            auto a2 = Clock::now();

            t_01.push_back(std::chrono::duration<double, std::micro>(a1 - a0).count());
            t_10.push_back(std::chrono::duration<double, std::micro>(a2 - a1).count());
            t_rt.push_back(std::chrono::duration<double, std::micro>(a2 - a0).count());
        }
        std::sort(t_01.begin(), t_01.end());
        std::sort(t_10.begin(), t_10.end());
        std::sort(t_rt.begin(), t_rt.end());

        double p50_01 = pct_sorted(t_01, 50), p99_01 = pct_sorted(t_01, 99);
        double p50_10 = pct_sorted(t_10, 50), p99_10 = pct_sorted(t_10, 99);
        double p50_rt = pct_sorted(t_rt, 50), p99_rt = pct_sorted(t_rt, 99);
        double bw_01 = (sz / 1e9) / (p50_01 / 1e6);
        double bw_10 = (sz / 1e9) / (p50_10 / 1e6);
        double bw_rt = (2.0 * sz / 1e9) / (p50_rt / 1e6);
        double ratio = bw_10 / std::max(bw_01, 1e-9);

        std::printf("  [P2P %6zu KiB] e150->e75: %.3f GB/s (%.0f us) | e75->e150: %.3f GB/s (%.0f us) [%.2fx faster!] | RT=%.0f us\n",
                    sz / 1024, bw_01, p50_01, bw_10, p50_10, ratio, p50_rt);
        std::fflush(stdout);

        p2p_csv << (sz / 1024) << "," << iters << "," << std::fixed << std::setprecision(2)
                << p50_01 << "," << p99_01 << "," << std::setprecision(4) << bw_01 << ","
                << std::setprecision(2) << p50_10 << "," << p99_10 << "," << std::setprecision(4) << bw_10 << ","
                << std::setprecision(2) << p50_rt << "," << p99_rt << "," << std::setprecision(4) << bw_rt << ","
                << std::setprecision(3) << ratio << "\n";
    }
    p2p_csv.close();

    telem.stop();
    tt::tt_metal::detail::CloseDevices(devs);
    ::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    std::printf("=== EXP 01 COMPLETE ===\n");
    return 0;
}
