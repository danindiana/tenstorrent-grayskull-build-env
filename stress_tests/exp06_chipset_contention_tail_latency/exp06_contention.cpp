// SPDX-License-Identifier: Apache-2.0
// Exp 06: Chipset Contention & Tail-Latency Isolation (e150 CPU Direct vs e75 Prom21-B)
// Isolates sources of PCIe RTT tail spikes (p99/p99.9/max) across 4 regimes:
//   1. quiet_baseline       (system idle)
//   2. host_ddr5_stress     (8 threads saturating 256 MiB host DDR5 + L3)
//   3. chipset_io_stress    (heavy Prom21-B config/sysfs + NVMe read traffic)
//   4. allcore_fpu_costress (interleaved all-core Tensix FPU bursts)

#include <algorithm>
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
std::string read_str(const fs::path& p) {
    std::ifstream ifs(p);
    std::string s;
    if (ifs) std::getline(ifs, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

double pct_sorted(const std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    double idx = (p / 100.0) * (v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(lo + 1, v.size() - 1);
    double f = idx - lo;
    return v[lo] * (1.0 - f) + v[hi] * f;
}
}  // namespace

int main(int argc, char** argv) {
    int dev_id = 0;
    fs::path out_dir = "data";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) dev_id = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
    }

    int lock_fd = ::open("/tmp/grayskull_tt_metal_umd.lock", O_RDWR | O_CREAT, 0666);
    if (lock_fd < 0 || ::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
        std::fprintf(stderr, "ERROR: UMD lock busy!\n");
        return 1;
    }
    fs::create_directories(out_dir);

    std::string card = read_str(fs::path("/sys/class/tenstorrent") / ("tenstorrent!" + std::to_string(dev_id)) / "tt_card_type");
    IDevice* dev = CreateDevice(dev_id);
    auto g = dev->compute_with_storage_grid_size();
    uint32_t cores = g.x * g.y;
    CoreRange full({0, 0}, {g.x - 1, g.y - 1});
    CommandQueue& cq = dev->command_queue();

    std::printf("=== EXP 06: Chipset Contention & Tail-Latency Isolation on %s ===\n", card.c_str());

    // Build all-core FPU co-stress kernel
    constexpr uint32_t tb = 2048;
    auto ks0 = CreateBuffer(InterleavedBufferConfig{.device = dev, .size = tb, .page_size = tb, .buffer_type = BufferType::DRAM});
    auto ks1 = CreateBuffer(InterleavedBufferConfig{.device = dev, .size = tb, .page_size = tb, .buffer_type = BufferType::DRAM});
    auto kdst = CreateBuffer(InterleavedBufferConfig{.device = dev, .size = tb * cores, .page_size = tb, .buffer_type = BufferType::DRAM});
    std::vector<bfloat16> itile(1024, bfloat16(0.02f));
    EnqueueWriteBuffer(cq, ks0, itile.data(), false);
    EnqueueWriteBuffer(cq, ks1, itile.data(), true);

    Program prog;
    for (auto idx : {CBIndex::c_0, CBIndex::c_1, CBIndex::c_16}) {
        CircularBufferConfig cfg =
            CircularBufferConfig(2 * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb);
        CreateCircularBuffer(prog, full, cfg);
    }
    fs::path kdir = fs::path("../per_core_saturation/kernels");
    auto rid = CreateKernel(prog, (kdir / "reader_l1_preload.cpp").string(), full,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    auto wid = CreateKernel(prog, (kdir / "writer_single_tile.cpp").string(), full,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    auto cid = CreateKernel(prog, (kdir / "compute_fpu_saturate.cpp").string(), full,
        ComputeConfig{.math_fidelity = MathFidelity::LoFi, .fp32_dest_acc_en = false, .math_approx_mode = false});
    uint32_t cidx = 0;
    for (uint32_t y = 0; y < g.y; ++y) {
        for (uint32_t x = 0; x < g.x; ++x) {
            CoreCoord c{x, y};
            SetRuntimeArgs(prog, rid, c, {ks0->address(), ks1->address(), 1u});
            SetRuntimeArgs(prog, cid, c, {16u, 64u});
            SetRuntimeArgs(prog, wid, c, {kdst->address(), cidx++, 1u});
        }
    }
    EnqueueProgram(cq, prog, false); Finish(cq);

    std::ofstream sum_csv(out_dir / ("tail_latency_" + card + ".csv"));
    sum_csv << "card_type,regime,payload_kib,iters,min_us,p50_us,p90_us,p95_us,p99_us,p999_us,max_us,"
               "jitter_p99_over_p50,bidir_bw_gbs\n";

    std::ofstream raw_csv(out_dir / ("raw_rtt_128k_" + card + ".csv"));
    raw_csv << "card_type,regime,iter,rtt_us\n";

    std::vector<std::string> regimes = {"quiet_baseline", "host_ddr5_stress", "chipset_io_stress", "allcore_fpu_costress"};
    std::vector<size_t> sizes = {2048, 32768, 131072, 1048576, 8388608};

    for (const auto& reg : regimes) {
        std::atomic<bool> stop_bg{false};
        std::vector<std::thread> bg_threads;

        if (reg == "host_ddr5_stress") {
            // 6 threads streaming 64 MiB each -> saturates Ryzen 7 7700 DDR5 + L3
            for (int t = 0; t < 6; ++t) {
                bg_threads.emplace_back([&stop_bg]() {
                    constexpr size_t N = 64 * 1024 * 1024;
                    std::vector<uint8_t> a(N, 0x11), b(N, 0x22);
                    while (!stop_bg.load(std::memory_order_relaxed)) {
                        std::memcpy(b.data(), a.data(), N);
                        a[0] = b[N - 1] + 1;
                    }
                });
            }
        } else if (reg == "chipset_io_stress") {
            // Hammer Prom21-B PCIe config space reads (Intel X540-AT2 0c:00.0, Realtek 0f:00.0, 0e:00.0, 0b:04.0)
            // + NVMe file reads to trigger chipset PCIe arbitration & host IRQ activity
            for (int t = 0; t < 4; ++t) {
                bg_threads.emplace_back([&stop_bg, t]() {
                    const std::vector<std::string> paths = {
                        "/sys/bus/pci/devices/0000:0c:00.0/config",
                        "/sys/bus/pci/devices/0000:0f:00.0/config",
                        "/sys/bus/pci/devices/0000:0e:00.0/config",
                        "/sys/bus/pci/devices/0000:0b:04.0/config"
                    };
                    char buf[256];
                    while (!stop_bg.load(std::memory_order_relaxed)) {
                        int fd = ::open(paths[t % paths.size()].c_str(), O_RDONLY);
                        if (fd >= 0) {
                            ssize_t r = ::read(fd, buf, sizeof(buf));
                            (void)r;
                            ::close(fd);
                        }
                    }
                });
            }
        }

        if (!bg_threads.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
        }

        for (size_t sz : sizes) {
            int iters = (sz <= 131072) ? 300 : (sz <= 1048576 ? 80 : 25);
            auto buf = CreateBuffer(InterleavedBufferConfig{.device = dev, .size = sz, .page_size = tb, .buffer_type = BufferType::DRAM});
            std::vector<uint8_t> tx(sz, 0x7E), rx(sz, 0x00);
            EnqueueWriteBuffer(cq, buf, tx.data(), true);
            EnqueueReadBuffer(cq, buf, rx.data(), true);

            std::vector<double> rtts;
            rtts.reserve(iters);
            for (int it = 0; it < iters; ++it) {
                if (reg == "allcore_fpu_costress") {
                    EnqueueProgram(cq, prog, false);
                    Finish(cq);
                }
                auto t0 = Clock::now();
                EnqueueWriteBuffer(cq, buf, tx.data(), true);
                EnqueueReadBuffer(cq, buf, rx.data(), true);
                double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                rtts.push_back(us);
                if (sz == 131072) {
                    raw_csv << card << "," << reg << "," << it << "," << std::fixed << std::setprecision(2) << us << "\n";
                }
            }

            std::sort(rtts.begin(), rtts.end());
            double mn = rtts.front(), p50 = pct_sorted(rtts, 50), p90 = pct_sorted(rtts, 90),
                   p95 = pct_sorted(rtts, 95), p99 = pct_sorted(rtts, 99), p999 = pct_sorted(rtts, 99.9),
                   mx = rtts.back();
            double jrat = p99 / std::max(p50, 1e-6);
            double bw = (2.0 * sz / 1e9) / (p50 / 1e6);

            std::printf("  [%-20s | %5zu KiB] p50=%7.1fus | p99=%7.1fus | p99.9=%7.1fus | max=%7.1fus (p99/p50=%.2fx) | %.3f GB/s\n",
                        reg.c_str(), sz / 1024, p50, p99, p999, mx, jrat, bw);
            std::fflush(stdout);

            sum_csv << card << "," << reg << "," << (sz / 1024) << "," << iters << ","
                    << std::fixed << std::setprecision(2)
                    << mn << "," << p50 << "," << p90 << "," << p95 << "," << p99 << "," << p999 << "," << mx << ","
                    << std::setprecision(3) << jrat << "," << std::setprecision(4) << bw << "\n";
        }

        stop_bg.store(true);
        for (auto& th : bg_threads) th.join();
    }

    raw_csv.close();
    sum_csv.close();
    CloseDevice(dev);
    ::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    std::printf("=== EXP 06 (%s) COMPLETE ===\n", card.c_str());
    return 0;
}
