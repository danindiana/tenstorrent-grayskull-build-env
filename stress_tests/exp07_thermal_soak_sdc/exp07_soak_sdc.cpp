// SPDX-License-Identifier: Apache-2.0
// Exp 07: Extended 3-Minute Dual-Card (196-Core) Thermal Equilibrium Soak &
// Bit-Exact Silent Data Corruption (SDC) Determinism Verification.

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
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

uint64_t fnv1a_64(const void* data, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct DevMon {
    fs::path sysfs, pci, hwmon;
    DevMon(int id) {
        sysfs = fs::path("/sys/class/tenstorrent") / ("tenstorrent!" + std::to_string(id));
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
    double vcore() const { return read_ll(hwmon / "in0_input") / 1000.0; }
    double aiclk() const { return static_cast<double>(read_ll(sysfs / "tt_aiclk")); }
    long long aer() const {
        return read_aer(pci / "aer_dev_correctable") + read_aer(pci / "aer_dev_nonfatal") + read_aer(pci / "aer_dev_fatal");
    }
};

struct SoakCard {
    IDevice* dev;
    uint32_t cores;
    Program prog;
    std::shared_ptr<Buffer> s0, s1, dst;
    std::vector<uint16_t> baseline_bits;
    uint64_t baseline_hash = 0;
    double launch_tflops = 0.0;
    uint64_t total_tile_checks = 0;
    uint64_t total_bit_mismatches = 0;
    uint64_t total_launches = 0;

    SoakCard(IDevice* d, const fs::path& kdir, const std::vector<bfloat16>& a_tile, const std::vector<bfloat16>& b_tile,
             uint32_t outer = 28, uint32_t inner = 64) : dev(d) {
        auto g = d->compute_with_storage_grid_size();
        cores = g.x * g.y;
        CoreRange full({0, 0}, {g.x - 1, g.y - 1});
        constexpr uint32_t tb = 2048;

        s0 = CreateBuffer(InterleavedBufferConfig{.device = d, .size = tb, .page_size = tb, .buffer_type = BufferType::DRAM});
        s1 = CreateBuffer(InterleavedBufferConfig{.device = d, .size = tb, .page_size = tb, .buffer_type = BufferType::DRAM});
        dst = CreateBuffer(InterleavedBufferConfig{.device = d, .size = tb * cores, .page_size = tb, .buffer_type = BufferType::DRAM});

        EnqueueWriteBuffer(d->command_queue(), s0, a_tile.data(), false);
        EnqueueWriteBuffer(d->command_queue(), s1, b_tile.data(), true);

        for (auto idx : {CBIndex::c_0, CBIndex::c_1, CBIndex::c_16}) {
            CircularBufferConfig cfg =
                CircularBufferConfig(2 * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb);
            CreateCircularBuffer(prog, full, cfg);
        }
        auto rid = CreateKernel(prog, (kdir / "reader_l1_preload.cpp").string(), full,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        auto wid = CreateKernel(prog, (kdir / "writer_single_tile.cpp").string(), full,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto cid = CreateKernel(prog, (kdir / "compute_fpu_saturate.cpp").string(), full,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});

        uint32_t idx = 0;
        for (uint32_t y = 0; y < g.y; ++y) {
            for (uint32_t x = 0; x < g.x; ++x) {
                CoreCoord c{x, y};
                SetRuntimeArgs(prog, rid, c, {s0->address(), s1->address(), 1u});
                SetRuntimeArgs(prog, cid, c, {outer, inner});
                SetRuntimeArgs(prog, wid, c, {dst->address(), idx++, 1u});
            }
        }
        launch_tflops = static_cast<double>(outer) * inner * 4.0 * 65536.0 * cores / 1e12;

        // Capture cold-silicon deterministic reference across all cores
        EnqueueProgram(d->command_queue(), prog, false);
        Finish(d->command_queue());
        baseline_bits.resize(static_cast<size_t>(cores) * 1024);
        EnqueueReadBuffer(d->command_queue(), dst, baseline_bits.data(), true);
        baseline_hash = fnv1a_64(baseline_bits.data(), baseline_bits.size() * sizeof(uint16_t));
    }

    // Check cross-core uniformity on cold baseline: all cores receive identical inputs, so all cores must match core 0!
    uint64_t check_cross_core_baseline() const {
        uint64_t diffs = 0;
        for (uint32_t c = 1; c < cores; ++c) {
            for (size_t j = 0; j < 1024; ++j) {
                if (baseline_bits[c * 1024 + j] != baseline_bits[j]) ++diffs;
            }
        }
        return diffs;
    }

    // Run ~1s HiFi4 saturation window and verify every single bit of every core's output tile!
    double run_1s_and_verify(uint64_t& window_mismatches, const std::atomic<bool>& stop_flag) {
        CommandQueue& cq = dev->command_queue();
        auto t0 = Clock::now();
        int n = 0;
        while (std::chrono::duration<double>(Clock::now() - t0).count() < 1.0 && !stop_flag.load()) {
            for (int r = 0; r < 6; ++r) EnqueueProgram(cq, prog, false);
            Finish(cq);
            n += 6;
        }
        double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        total_launches += n;

        std::vector<uint16_t> cur(static_cast<size_t>(cores) * 1024);
        EnqueueReadBuffer(cq, dst, cur.data(), true);
        uint64_t h = fnv1a_64(cur.data(), cur.size() * sizeof(uint16_t));
        window_mismatches = 0;
        if (h != baseline_hash) {
            for (size_t i = 0; i < cur.size(); ++i) {
                if (cur[i] != baseline_bits[i]) ++window_mismatches;
            }
        }
        total_tile_checks += cores;
        total_bit_mismatches += window_mismatches;
        return (launch_tflops * n) / std::max(sec, 1e-6);
    }
};

}  // namespace

int main(int argc, char** argv) {
    int soak_sec = 180;
    fs::path out_dir = "data";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--sec" && i + 1 < argc) soak_sec = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
    }

    int lock_fd = ::open("/tmp/grayskull_tt_metal_umd.lock", O_RDWR | O_CREAT, 0666);
    if (lock_fd < 0 || ::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
        std::fprintf(stderr, "ERROR: UMD lock busy!\n");
        return 1;
    }
    fs::create_directories(out_dir);

    std::printf("=== EXP 07: %d-Second Dual-Card (196-Core) Thermal Equilibrium Soak & Bit-Exact SDC Check ===\n",
                soak_sec);

    // Deterministic seeded non-trivial BF16 input tiles (bounded in [-0.08, +0.08] so 64x matmul sum stays well-conditioned)
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.08f, 0.08f);
    std::vector<bfloat16> a_tile(1024), b_tile(1024);
    for (int i = 0; i < 1024; ++i) {
        a_tile[i] = bfloat16(dist(rng));
        b_tile[i] = bfloat16(dist(rng));
    }

    auto devs = tt::tt_metal::detail::CreateDevices({0, 1});
    DevMon m0(0), m1(1);
    fs::path kdir = fs::path("../per_core_saturation/kernels");

    SoakCard c0(devs.at(0), kdir, a_tile, b_tile, 28, 64);
    SoakCard c1(devs.at(1), kdir, a_tile, b_tile, 28, 64);

    uint64_t xcore0 = c0.check_cross_core_baseline();
    uint64_t xcore1 = c1.check_cross_core_baseline();
    // Cross-card bit-exact check: compare e150 core 0 tile vs e75 core 0 tile!
    uint64_t xcard_diffs = 0;
    for (size_t j = 0; j < 1024; ++j) {
        if (c0.baseline_bits[j] != c1.baseline_bits[j]) ++xcard_diffs;
    }
    std::printf("  Cold Baseline Determinism:\n");
    std::printf("    e150 (108 cores) hash=0x%016llx | cross-core bit diffs = %llu\n",
                static_cast<unsigned long long>(c0.baseline_hash), static_cast<unsigned long long>(xcore0));
    std::printf("    e75  ( 88 cores) hash=0x%016llx | cross-core bit diffs = %llu\n",
                static_cast<unsigned long long>(c1.baseline_hash), static_cast<unsigned long long>(xcore1));
    std::printf("    Cross-card (e150 core0 vs e75 core0) bit diffs = %llu / 1024 elements\n",
                static_cast<unsigned long long>(xcard_diffs));
    std::fflush(stdout);

    std::ofstream csv(out_dir / "soak_sdc_timeline.csv");
    csv << "sec,e150_tflops,e150_temp_c,e150_power_w,e150_curr_a,e150_vcore_v,e150_aiclk,e150_sdc_mismatches,e150_aer,"
           "e75_tflops,e75_temp_c,e75_power_w,e75_curr_a,e75_vcore_v,e75_aiclk,e75_sdc_mismatches,e75_aer,"
           "combined_tflops,total_power_w\n";

    std::atomic<bool> stop_flag{false};
    auto t_start = Clock::now();
    int step = 0;

    while (true) {
        double el = std::chrono::duration<double>(Clock::now() - t_start).count();
        if (el >= static_cast<double>(soak_sec)) break;
        if (m0.temp() >= 73.0 || m1.temp() >= 73.0) {
            std::printf("[THERMAL GUARD] Stopping soak at %.1fs: e150=%.1fC e75=%.1fC\n", el, m0.temp(), m1.temp());
            break;
        }
        ++step;
        double tf0 = 0.0, tf1 = 0.0;
        uint64_t mis0 = 0, mis1 = 0;
        std::thread th0([&]() { tf0 = c0.run_1s_and_verify(mis0, stop_flag); });
        std::thread th1([&]() { tf1 = c1.run_1s_and_verify(mis1, stop_flag); });
        th0.join();
        th1.join();

        double t0c = m0.temp(), p0w = m0.power(), a0 = m0.curr(), v0 = m0.vcore(), clk0 = m0.aiclk();
        long long aer0 = m0.aer();
        double t1c = m1.temp(), p1w = m1.power(), a1 = m1.curr(), v1 = m1.vcore(), clk1 = m1.aiclk();
        long long aer1 = m1.aer();

        double el_now = std::chrono::duration<double>(Clock::now() - t_start).count();
        csv << std::fixed << std::setprecision(1) << el_now << ","
            << std::setprecision(2) << tf0 << "," << t0c << "," << p0w << "," << a0 << ","
            << std::setprecision(4) << v0 << "," << std::setprecision(1) << clk0 << "," << mis0 << "," << aer0 << ","
            << std::setprecision(2) << tf1 << "," << t1c << "," << p1w << "," << a1 << ","
            << std::setprecision(4) << v1 << "," << std::setprecision(1) << clk1 << "," << mis1 << "," << aer1 << ","
            << std::setprecision(2) << (tf0 + tf1) << "," << (p0w + p1w) << "\n";

        if (step == 1 || step % 15 == 0 || el_now >= soak_sec - 2.0 || mis0 > 0 || mis1 > 0) {
            std::printf("  [t=%5.1fs] e150: %5.2f TF %.1fC %.0fW %.0fMHz SDC=%llu | "
                        "e75: %5.2f TF %.1fC %.0fW %.0fMHz SDC=%llu | SUM=%.2f TF %.0fW\n",
                        el_now, tf0, t0c, p0w, clk0, static_cast<unsigned long long>(mis0),
                        tf1, t1c, p1w, clk1, static_cast<unsigned long long>(mis1),
                        tf0 + tf1, p0w + p1w);
            std::fflush(stdout);
        }
    }
    csv.close();

    std::ofstream sum(out_dir / "sdc_summary.txt");
    sum << "soak_duration_s=" << std::chrono::duration<double>(Clock::now() - t_start).count() << "\n"
        << "e150_cores=" << c0.cores << "\n"
        << "e150_total_launches=" << c0.total_launches << "\n"
        << "e150_tile_verifications=" << c0.total_tile_checks << "\n"
        << "e150_sdc_bit_mismatches=" << c0.total_bit_mismatches << "\n"
        << "e150_cross_core_diffs=" << xcore0 << "\n"
        << "e75_cores=" << c1.cores << "\n"
        << "e75_total_launches=" << c1.total_launches << "\n"
        << "e75_tile_verifications=" << c1.total_tile_checks << "\n"
        << "e75_sdc_bit_mismatches=" << c1.total_bit_mismatches << "\n"
        << "e75_cross_core_diffs=" << xcore1 << "\n"
        << "cross_card_bit_diffs=" << xcard_diffs << "\n";
    sum.close();

    std::printf("\n=== EXP 07 SUMMARY ===\n");
    std::printf("  e150: %llu tile checks (%llu launches) -> %llu SDC bit mismatches\n",
                static_cast<unsigned long long>(c0.total_tile_checks),
                static_cast<unsigned long long>(c0.total_launches),
                static_cast<unsigned long long>(c0.total_bit_mismatches));
    std::printf("  e75 : %llu tile checks (%llu launches) -> %llu SDC bit mismatches\n",
                static_cast<unsigned long long>(c1.total_tile_checks),
                static_cast<unsigned long long>(c1.total_launches),
                static_cast<unsigned long long>(c1.total_bit_mismatches));

    tt::tt_metal::detail::CloseDevices(devs);
    ::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    return 0;
}
