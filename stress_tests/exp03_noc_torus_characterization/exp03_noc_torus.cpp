// SPDX-License-Identifier: Apache-2.0
// Exp 03: On-Chip 2D Torus NoC Characterization (NOC0 + NOC1)
// Measures:
//   A. Point-to-point L1-to-L1 hop latency across EVERY core (x, y) from (0, 0) (torus wrap-around map!)
//   B. All-core Ring & Half-Grid Bisection Bandwidth: NOC0-only, NOC1-only, and Dual-NoC (NOC0 + NOC1)
//   C. Hardware Multicast (noc_async_write_multicast) fan-out bandwidth scaling (1 -> N-1 cores)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>
#include <sys/file.h>
#include <unistd.h>
#include <vector>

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

    fs::path sysfs = fs::path("/sys/class/tenstorrent") / ("tenstorrent!" + std::to_string(dev_id));
    std::string card = read_str(sysfs / "tt_card_type");

    IDevice* dev = CreateDevice(dev_id);
    auto g = dev->compute_with_storage_grid_size();
    uint32_t nx = g.x, ny = g.y, total_cores = nx * ny;
    CoreRange full({0, 0}, {nx - 1, ny - 1});
    CommandQueue& cq = dev->command_queue();

    std::printf("=== EXP 03: 2D Torus NoC Characterization on %s (%ux%u = %u cores) ===\n",
                card.c_str(), nx, ny, total_cores);

    // Build single Program with 16 KiB CB0 & CB1 on every core, BRISC on NOC0, NCRISC on NOC1
    Program prog;
    constexpr uint32_t cb_bytes = 16384;
    for (auto idx : {CBIndex::c_0, CBIndex::c_1}) {
        CircularBufferConfig cfg =
            CircularBufferConfig(cb_bytes, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, 2048);
        CreateCircularBuffer(prog, full, cfg);
    }

    fs::path ksrc = fs::current_path() / "kernels/noc_torus_bench.cpp";
    auto k_noc0 = CreateKernel(prog, ksrc.string(), full,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0});
    auto k_noc1 = CreateKernel(prog, ksrc.string(), full,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1});

    std::vector<CoreCoord> logical_cores, phys_cores;
    for (uint32_t y = 0; y < ny; ++y) {
        for (uint32_t x = 0; x < nx; ++x) {
            CoreCoord lc{x, y};
            logical_cores.push_back(lc);
            phys_cores.push_back(dev->worker_core_from_logical_core(lc));
        }
    }

    auto clear_all_args = [&]() {
        for (auto& lc : logical_cores) {
            SetRuntimeArgs(prog, k_noc0, lc, {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});
            SetRuntimeArgs(prog, k_noc1, lc, {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});
        }
    };

    // Warmup JIT
    clear_all_args();
    SetRuntimeArgs(prog, k_noc0, CoreCoord{0, 0}, {0u, 1u, 100u, 64u, static_cast<uint32_t>(phys_cores[1].x), static_cast<uint32_t>(phys_cores[1].y), 0u, 0u, 1u});
    EnqueueProgram(cq, prog, false);
    Finish(cq);

    // =========================================================================
    // Phase A: Hop-Distance Latency & BW Map from (0,0) to EVERY (x,y) on Die
    // =========================================================================
    std::printf("\n[Phase A] L1-to-L1 Unicast Hop Latency & Bandwidth Map from (0,0) to all %u cores...\n", total_cores);
    std::ofstream hop_csv(out_dir / ("noc_hop_map_" + card + ".csv"));
    hop_csv << "card_type,dst_x,dst_y,phys_x,phys_y,noc0_read_lat_ns,noc1_read_lat_ns,noc0_stream_bw_gbs\n";

    constexpr uint32_t lat_iters = 4000;
    constexpr uint32_t bw_iters = 2000;
    constexpr uint32_t bw_bytes = 8192;

    // Measure empty-kernel dispatch baseline overhead (iters=1) so we get clean per-hop ns!
    clear_all_args();
    SetRuntimeArgs(prog, k_noc0, CoreCoord{0, 0}, {0u, 1u, 1u, 64u, static_cast<uint32_t>(phys_cores[0].x), static_cast<uint32_t>(phys_cores[0].y), 0u, 0u, 1u});
    auto tb0 = Clock::now();
    for (int r = 0; r < 10; ++r) { EnqueueProgram(cq, prog, false); Finish(cq); }
    double base_us = std::chrono::duration<double, std::micro>(Clock::now() - tb0).count() / 10.0;

    for (size_t i = 0; i < logical_cores.size(); ++i) {
        const auto& lc = logical_cores[i];
        const auto& pc = phys_cores[i];

        // NOC0 64-byte read latency
        clear_all_args();
        SetRuntimeArgs(prog, k_noc0, CoreCoord{0, 0}, {0u, 1u, lat_iters, 64u, static_cast<uint32_t>(pc.x), static_cast<uint32_t>(pc.y), 0u, 0u, 1u});
        auto t0 = Clock::now();
        EnqueueProgram(cq, prog, false);
        Finish(cq);
        double n0_ns = std::max(1.0, (std::chrono::duration<double, std::micro>(Clock::now() - t0).count() - base_us) * 1000.0 / lat_iters);

        // NOC1 64-byte read latency
        clear_all_args();
        SetRuntimeArgs(prog, k_noc1, CoreCoord{0, 0}, {0u, 1u, lat_iters, 64u, static_cast<uint32_t>(pc.x), static_cast<uint32_t>(pc.y), 0u, 0u, 1u});
        t0 = Clock::now();
        EnqueueProgram(cq, prog, false);
        Finish(cq);
        double n1_ns = std::max(1.0, (std::chrono::duration<double, std::micro>(Clock::now() - t0).count() - base_us) * 1000.0 / lat_iters);

        // NOC0 8 KiB streaming write BW
        clear_all_args();
        SetRuntimeArgs(prog, k_noc0, CoreCoord{0, 0}, {1u, 1u, bw_iters, bw_bytes, static_cast<uint32_t>(pc.x), static_cast<uint32_t>(pc.y), 0u, 0u, 1u});
        t0 = Clock::now();
        EnqueueProgram(cq, prog, false);
        Finish(cq);
        double bw_s = std::max(1e-6, (std::chrono::duration<double, std::micro>(Clock::now() - t0).count() - base_us) / 1e6);
        double stream_gbs = (static_cast<double>(bw_iters) * bw_bytes / 1e9) / bw_s;

        hop_csv << card << "," << lc.x << "," << lc.y << "," << pc.x << "," << pc.y << ","
                << std::fixed << std::setprecision(1) << n0_ns << "," << n1_ns << ","
                << std::setprecision(2) << stream_gbs << "\n";
    }
    hop_csv.close();
    std::printf("  -> Saved %u-core torus hop latency & BW map (base dispatch overhead=%.1f us)\n", total_cores, base_us);

    // =========================================================================
    // Phase B: All-Core Ring & Bisection Aggregate Fabric Bandwidth (TB/s!)
    // =========================================================================
    std::printf("\n[Phase B] All-Core Fabric Saturation (Ring & Bisection: NOC0, NOC1, Dual NOC0+NOC1)...\n");
    std::ofstream fab_csv(out_dir / ("noc_fabric_" + card + ".csv"));
    fab_csv << "card_type,pattern,noc_mode,active_cores,xfer_bytes,iters_per_core,wall_ms,agg_bw_gbs,per_core_bw_gbs\n";

    constexpr uint32_t fab_iters = 4000;
    constexpr uint32_t fab_bytes = 8192;

    auto run_fabric = [&](const std::string& pattern, const std::string& noc_mode, bool use_n0, bool use_n1, bool bisection) {
        clear_all_args();
        for (uint32_t y = 0; y < ny; ++y) {
            for (uint32_t x = 0; x < nx; ++x) {
                CoreCoord lc{x, y};
                // Target for NOC0 (+X neighbor or opposite X half)
                uint32_t tx0 = bisection ? ((x + nx / 2) % nx) : ((x + 1) % nx);
                uint32_t ty0 = y;
                auto p0 = dev->worker_core_from_logical_core(CoreCoord{tx0, ty0});
                // Target for NOC1 (-X neighbor or opposite Y half)
                uint32_t tx1 = bisection ? x : ((x + nx - 1) % nx);
                uint32_t ty1 = bisection ? ((y + ny / 2) % ny) : y;
                auto p1 = dev->worker_core_from_logical_core(CoreCoord{tx1, ty1});

                if (use_n0) SetRuntimeArgs(prog, k_noc0, lc, {1u, 1u, fab_iters, fab_bytes, static_cast<uint32_t>(p0.x), static_cast<uint32_t>(p0.y), 0u, 0u, 1u});
                if (use_n1) SetRuntimeArgs(prog, k_noc1, lc, {1u, 1u, fab_iters, fab_bytes, static_cast<uint32_t>(p1.x), static_cast<uint32_t>(p1.y), 0u, 0u, 1u});
            }
        }
        // Warmup
        EnqueueProgram(cq, prog, false); Finish(cq);

        constexpr int reps = 5;
        auto t0 = Clock::now();
        for (int r = 0; r < reps; ++r) EnqueueProgram(cq, prog, false);
        Finish(cq);
        double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;
        double n_nocs = (use_n0 ? 1.0 : 0.0) + (use_n1 ? 1.0 : 0.0);
        double total_bytes = n_nocs * total_cores * static_cast<double>(fab_iters) * fab_bytes;
        double agg_gbs = (total_bytes / 1e9) / (wall_ms / 1e3);
        double pc_gbs = agg_gbs / total_cores;

        std::printf("  [%-10s | %-11s] wall=%6.2f ms | Aggregate = %7.1f GB/s (%.2f TB/s) | %.2f GB/s/core\n",
                    pattern.c_str(), noc_mode.c_str(), wall_ms, agg_gbs, agg_gbs / 1000.0, pc_gbs);
        std::fflush(stdout);

        fab_csv << card << "," << pattern << "," << noc_mode << "," << total_cores << ","
                << fab_bytes << "," << fab_iters << "," << std::fixed << std::setprecision(3) << wall_ms << ","
                << std::setprecision(2) << agg_gbs << "," << pc_gbs << "\n";
    };

    run_fabric("ring_1hop", "NOC0_only", true, false, false);
    run_fabric("ring_1hop", "NOC1_only", false, true, false);
    run_fabric("ring_1hop", "Dual_NOC0+1", true, true, false);
    run_fabric("bisection", "NOC0_only", true, false, true);
    run_fabric("bisection", "NOC1_only", false, true, true);
    run_fabric("bisection", "Dual_NOC0+1", true, true, true);
    fab_csv.close();

    // =========================================================================
    // Phase C: Hardware Multicast Fan-Out Scaling (Sender (0,0) -> Rect Box)
    // =========================================================================
    std::printf("\n[Phase C] Hardware Multicast Fan-Out Scaling (Sender (0,0) -> (1..W, 0..H))...\n");
    std::ofstream mc_csv(out_dir / ("noc_multicast_" + card + ".csv"));
    mc_csv << "card_type,rect_w,rect_h,num_dests,xfer_bytes,iters,wall_ms,sender_bw_gbs,effective_fanout_bw_gbs,amplification_x\n";

    // Rectangular fan-out boxes strictly disjoint from sender (0,0): x in [1..w], y in [0..h-1]
    std::vector<std::pair<uint32_t, uint32_t>> boxes;
    boxes.push_back({1, 1});
    boxes.push_back({2, 1});
    boxes.push_back({4, 1});
    boxes.push_back({nx - 1, 1});
    boxes.push_back({nx - 1, 2});
    boxes.push_back({nx - 1, 4});
    boxes.push_back({nx - 1, ny / 2});
    boxes.push_back({nx - 1, ny});

    constexpr uint32_t mc_iters = 3000;
    constexpr uint32_t mc_bytes = 8192;
    double single_dest_bw = 0.0;

    for (auto [w, h] : boxes) {
        if (w > nx - 1) w = nx - 1;
        if (h > ny) h = ny;
        uint32_t ndests = w * h;
        auto p_start = dev->worker_core_from_logical_core(CoreCoord{1, 0});
        auto p_end   = dev->worker_core_from_logical_core(CoreCoord{w, h - 1});

        clear_all_args();
        SetRuntimeArgs(prog, k_noc0, CoreCoord{0, 0},
            {2u, 1u, mc_iters, mc_bytes,
             static_cast<uint32_t>(p_start.x), static_cast<uint32_t>(p_start.y),
             static_cast<uint32_t>(p_end.x), static_cast<uint32_t>(p_end.y),
             ndests});
        EnqueueProgram(cq, prog, false); Finish(cq);

        constexpr int reps = 5;
        auto t0 = Clock::now();
        for (int r = 0; r < reps; ++r) EnqueueProgram(cq, prog, false);
        Finish(cq);
        double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;
        double sender_gbs = (static_cast<double>(mc_iters) * mc_bytes / 1e9) / (wall_ms / 1e3);
        double eff_gbs = sender_gbs * ndests;
        if (ndests == 1) single_dest_bw = sender_gbs;
        double amp = (single_dest_bw > 0) ? (eff_gbs / single_dest_bw) : static_cast<double>(ndests);

        std::printf("  [Mcast %2ux%-1u = %2u dests] wall=%5.2f ms | Sender=%5.2f GB/s | Effective Fan-Out=%7.1f GB/s (%.1fx)\n",
                    w, h, ndests, wall_ms, sender_gbs, eff_gbs, amp);
        std::fflush(stdout);

        mc_csv << card << "," << w << "," << h << "," << ndests << "," << mc_bytes << "," << mc_iters << ","
               << std::fixed << std::setprecision(3) << wall_ms << ","
               << std::setprecision(2) << sender_gbs << "," << eff_gbs << "," << amp << "\n";
    }
    mc_csv.close();

    CloseDevice(dev);
    ::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    std::printf("=== EXP 03 (%s) COMPLETE ===\n", card.c_str());
    return 0;
}
