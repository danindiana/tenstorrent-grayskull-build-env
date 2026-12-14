// SPDX-License-Identifier: Apache-2.0
// Exp 05: Asynchronous Pipelined PCIe Overlap (H2D || Compute || D2H) & Hugepage Audit
// Measures how well non-blocking CommandQueue pipelining hides e75's Gen3 x4 bottleneck
// vs e150's Gen4 x16 link across payload sizes and compute-to-transfer ratios.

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

    std::printf("=== EXP 05: Async Pipelined PCIe Overlap on %s (%u cores) ===\n", card.c_str(), cores);

    // Build reusable all-core FPU compute program
    constexpr uint32_t tb = 2048;
    auto k_s0 = CreateBuffer(InterleavedBufferConfig{.device = dev, .size = tb, .page_size = tb, .buffer_type = BufferType::DRAM});
    auto k_s1 = CreateBuffer(InterleavedBufferConfig{.device = dev, .size = tb, .page_size = tb, .buffer_type = BufferType::DRAM});
    auto k_dst = CreateBuffer(InterleavedBufferConfig{.device = dev, .size = tb * cores, .page_size = tb, .buffer_type = BufferType::DRAM});
    std::vector<bfloat16> init_tile(1024, bfloat16(0.02f));
    EnqueueWriteBuffer(cq, k_s0, init_tile.data(), false);
    EnqueueWriteBuffer(cq, k_s1, init_tile.data(), true);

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

    auto set_compute_outer = [&](uint32_t outer) {
        uint32_t idx = 0;
        for (uint32_t y = 0; y < g.y; ++y) {
            for (uint32_t x = 0; x < g.x; ++x) {
                CoreCoord c{x, y};
                SetRuntimeArgs(prog, rid, c, {k_s0->address(), k_s1->address(), 1u});
                SetRuntimeArgs(prog, cid, c, {outer, 64u});
                SetRuntimeArgs(prog, wid, c, {k_dst->address(), idx++, 1u});
            }
        }
    };

    // Warmup JIT
    set_compute_outer(16);
    EnqueueProgram(cq, prog, false);
    Finish(cq);

    std::ofstream csv(out_dir / ("async_overlap_" + card + ".csv"));
    csv << "card_type,payload_kib,outer_iters,comp_only_ms,pcie_only_ms,serial_step_ms,"
           "async_step_ms,ideal_overlap_ms,speedup_x,overlap_efficiency_pct,eff_pcie_bw_gbs\n";

    std::vector<size_t> payloads = {256ULL * 1024, 1024ULL * 1024, 4ULL * 1024 * 1024, 16ULL * 1024 * 1024};
    std::vector<uint32_t> outers = {16, 48, 128, 320, 640};
    constexpr int n_slots = 4;
    constexpr int n_steps = 16;

    for (size_t sz : payloads) {
        // Allocate 4 rotating device buffers & host buffers to allow deep non-blocking overlap
        std::vector<std::shared_ptr<Buffer>> dbufs;
        std::vector<std::vector<uint8_t>> h_tx(n_slots, std::vector<uint8_t>(sz, 0x3C));
        std::vector<std::vector<uint8_t>> h_rx(n_slots, std::vector<uint8_t>(sz, 0x00));
        for (int s = 0; s < n_slots; ++s) {
            dbufs.push_back(CreateBuffer(InterleavedBufferConfig{
                .device = dev, .size = sz, .page_size = tb, .buffer_type = BufferType::DRAM}));
        }

        // Measure pure PCIe (H2D + D2H) per step
        EnqueueWriteBuffer(cq, dbufs[0], h_tx[0].data(), true);
        EnqueueReadBuffer(cq, dbufs[0], h_rx[0].data(), true);
        auto tp0 = Clock::now();
        for (int k = 0; k < 8; ++k) {
            EnqueueWriteBuffer(cq, dbufs[k % n_slots], h_tx[k % n_slots].data(), true);
            EnqueueReadBuffer(cq, dbufs[k % n_slots], h_rx[k % n_slots].data(), true);
        }
        double pcie_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count() / 8.0;

        for (uint32_t outer : outers) {
            set_compute_outer(outer);
            EnqueueProgram(cq, prog, false); Finish(cq);

            // 1. Measure compute-only time per step
            auto tc0 = Clock::now();
            for (int k = 0; k < 8; ++k) EnqueueProgram(cq, prog, false);
            Finish(cq);
            double comp_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count() / 8.0;

            // 2. Measure strictly synchronous serial pipeline (blocking H2D -> Finish compute -> blocking D2H)
            auto ts0 = Clock::now();
            for (int k = 0; k < n_steps; ++k) {
                int sl = k % n_slots;
                EnqueueWriteBuffer(cq, dbufs[sl], h_tx[sl].data(), true);
                EnqueueProgram(cq, prog, false);
                Finish(cq);
                EnqueueReadBuffer(cq, dbufs[sl], h_rx[sl].data(), true);
            }
            double serial_ms = std::chrono::duration<double, std::milli>(Clock::now() - ts0).count() / n_steps;

            // 3. Measure asynchronous non-blocking deep pipeline on CommandQueue
            auto ta0 = Clock::now();
            for (int k = 0; k < n_steps; ++k) {
                int sl = k % n_slots;
                EnqueueWriteBuffer(cq, dbufs[sl], h_tx[sl].data(), false);
                EnqueueProgram(cq, prog, false);
                EnqueueReadBuffer(cq, dbufs[sl], h_rx[sl].data(), false);
            }
            Finish(cq);
            double async_ms = std::chrono::duration<double, std::milli>(Clock::now() - ta0).count() / n_steps;

            double ideal_ms = std::max(comp_ms, pcie_ms);
            double speedup = serial_ms / std::max(async_ms, 1e-6);
            double max_possible_saved = std::max(1e-6, (comp_ms + pcie_ms) - ideal_ms);
            double actual_saved = std::max(0.0, serial_ms - async_ms);
            double overlap_eff = std::min(100.0, 100.0 * actual_saved / max_possible_saved);
            double eff_bw = (2.0 * sz / 1e9) / (async_ms / 1e3);

            std::printf("  [%5zu KiB | outer=%3u] comp=%5.2fms pcie=%5.2fms | serial=%6.2fms -> async=%6.2fms | "
                        "speedup=%.2fx | overlap=%.1f%%\n",
                        sz / 1024, outer, comp_ms, pcie_ms, serial_ms, async_ms, speedup, overlap_eff);
            std::fflush(stdout);

            csv << card << "," << (sz / 1024) << "," << outer << ","
                << std::fixed << std::setprecision(3) << comp_ms << "," << pcie_ms << ","
                << serial_ms << "," << async_ms << "," << ideal_ms << ","
                << std::setprecision(3) << speedup << "," << std::setprecision(1) << overlap_eff << ","
                << std::setprecision(3) << eff_bw << "\n";
        }
    }
    csv.close();

    CloseDevice(dev);
    ::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    std::printf("=== EXP 05 (%s) COMPLETE ===\n", card.c_str());
    return 0;
}
