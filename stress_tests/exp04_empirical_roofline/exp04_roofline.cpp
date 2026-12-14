// SPDX-License-Identifier: Apache-2.0
// Exp 04: Full Empirical Roofline & Data-Format Sweep (BFP4 / BFP8 / BF16 x LoFi..HiFi4)
// Compares Interleaved DRAM matmul across M = 32..4096 + 8-Bank DRAM WIDTH_SHARDED decode matmul.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <string>
#include <sys/file.h>
#include <unistd.h>
#include <vector>

#include "ttnn/device.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace fs = std::filesystem;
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

double bytes_per_elem(DataType dt) {
    switch (dt) {
        case DataType::BFLOAT4_B: return 576.0 / 1024.0;   // 0.5625 B/elem
        case DataType::BFLOAT8_B: return 1088.0 / 1024.0;  // 1.0625 B/elem
        default:                  return 2.0;              // BF16 = 2.0 B/elem
    }
}

std::string dt_name(DataType dt) {
    switch (dt) {
        case DataType::BFLOAT4_B: return "BFP4";
        case DataType::BFLOAT8_B: return "BFP8";
        default:                  return "BF16";
    }
}

std::string fid_name(MathFidelity f) {
    switch (f) {
        case MathFidelity::LoFi:  return "LoFi";
        case MathFidelity::HiFi2: return "HiFi2";
        case MathFidelity::HiFi3: return "HiFi3";
        default:                  return "HiFi4";
    }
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
    auto* dev = &ttnn::open_device(dev_id);
    dev->enable_program_cache();
    auto g = dev->compute_with_storage_grid_size();
    auto dg = dev->dram_grid_size();
    std::printf("=== EXP 04: Empirical Roofline Sweep on %s (%zux%zu cores, %zux%zu DRAM banks) ===\n",
                card.c_str(), g.x, g.y, dg.x, dg.y);

    std::ofstream csv(out_dir / ("roofline_" + card + ".csv"));
    csv << "card_type,layout_mode,dtype,fidelity,M,K,N,arith_intensity_fpb,wall_ms,achieved_tflops,achieved_dram_gbs\n";

    // Part A: Interleaved DRAM Matmul Roofline across M = 32..4096, K = 2048, N = 2048
    constexpr uint32_t K = 2048, N = 2048;
    std::vector<uint32_t> M_list = {32, 64, 128, 256, 512, 1024, 2048, 4096};
    std::vector<DataType> dtypes = {DataType::BFLOAT4_B, DataType::BFLOAT8_B, DataType::BFLOAT16};
    std::vector<MathFidelity> fids = {MathFidelity::LoFi, MathFidelity::HiFi2, MathFidelity::HiFi3, MathFidelity::HiFi4};

    for (auto dt : dtypes) {
        std::vector<float> b_vals(static_cast<size_t>(K) * N, 0.01f);
        auto b_host = Tensor::from_vector(
            b_vals,
            TensorSpec(ttnn::SimpleShape({1, 1, K, N}),
                       TensorLayout(dt, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)));
        auto b_dev = b_host.to(dev, ttnn::DRAM_MEMORY_CONFIG);

        for (uint32_t M : M_list) {
            std::vector<float> a_vals(static_cast<size_t>(M) * K, 0.01f);
            auto a_host = Tensor::from_vector(
                a_vals,
                TensorSpec(ttnn::SimpleShape({1, 1, M, K}),
                           TensorLayout(dt, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)));
            auto a_dev = a_host.to(dev, ttnn::DRAM_MEMORY_CONFIG);

            for (auto fid : fids) {
                // Only sweep all 4 fidelities at M=32, 256, 1024, 4096; LoFi+HiFi4 at every M to keep runtime crisp
                if ((fid == MathFidelity::HiFi2 || fid == MathFidelity::HiFi3) &&
                    M != 32 && M != 256 && M != 1024 && M != 4096) {
                    continue;
                }
                ttnn::DeviceComputeKernelConfig ccfg = ttnn::GrayskullComputeKernelConfig{
                    .math_fidelity = fid,
                    .math_approx_mode = (fid == MathFidelity::LoFi),
                };

                // Warmup
                for (int w = 0; w < 3; ++w) {
                    auto y = ttnn::matmul(a_dev, b_dev, false, false, ttnn::DRAM_MEMORY_CONFIG, dt, std::nullopt, std::nullopt, ccfg);
                    y.deallocate(true);
                }
                Synchronize(dev);

                int reps = (M <= 256) ? 30 : (M <= 1024 ? 15 : 8);
                auto t0 = Clock::now();
                for (int r = 0; r < reps; ++r) {
                    auto y = ttnn::matmul(a_dev, b_dev, false, false, ttnn::DRAM_MEMORY_CONFIG, dt, std::nullopt, std::nullopt, ccfg);
                    y.deallocate(true);
                }
                Synchronize(dev);
                double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;

                double flops = 2.0 * M * K * N;
                double bpe = bytes_per_elem(dt);
                double bytes = (static_cast<double>(M) * K + static_cast<double>(K) * N + static_cast<double>(M) * N) * bpe;
                double oi = flops / bytes;
                double tflops = (flops / 1e12) / (wall_ms / 1e3);
                double gbs = (bytes / 1e9) / (wall_ms / 1e3);

                std::printf("  [Interleaved | %-4s | %-5s | M=%4u] OI=%6.1f F/B | %6.3f ms | %6.2f TFLOPS | %5.1f GB/s\n",
                            dt_name(dt).c_str(), fid_name(fid).c_str(), M, oi, wall_ms, tflops, gbs);
                std::fflush(stdout);

                csv << card << ",interleaved_dram," << dt_name(dt) << "," << fid_name(fid) << ","
                    << M << "," << K << "," << N << "," << std::fixed << std::setprecision(2) << oi << ","
                    << std::setprecision(4) << wall_ms << ","
                    << std::setprecision(3) << tflops << "," << std::setprecision(2) << gbs << "\n";
            }
            a_dev.deallocate(true);
        }
        b_dev.deallocate(true);
    }

    // Part B: 8-Bank DRAM WIDTH_SHARDED Matmul (M=32, K=4096, N=4096) — Peak LPDDR4 Bandwidth Ceiling!
    std::printf("\n  [8-Bank DRAM WIDTH_SHARDED Peak-BW Probe (M=32, K=4096, N=4096)]\n");
    constexpr uint32_t sM = 32, sK = 4096, sN = 4096;
    uint32_t nbanks = dg.x * dg.y;
    CoreRangeSet dram_crs({CoreRange({0, 0}, {dg.x - 1, dg.y - 1})});
    CoreRangeSet l1_crs({CoreRange({0, 0}, {7, 1})});  // 16 worker cores (works on both e150 & e75)

    MemoryConfig in_mc(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1,
                       ShardSpec(l1_crs, {sM, sK / 16}, ShardOrientation::ROW_MAJOR));
    MemoryConfig out_mc(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1,
                        ShardSpec(l1_crs, {sM, sN / 16}, ShardOrientation::ROW_MAJOR));

    std::vector<bfloat16> x_vec(sM * sK, bfloat16(0.01f));
    auto x_host = Tensor::from_vector(
        x_vec,
        TensorSpec(ttnn::SimpleShape({1, 1, sM, sK}),
                   TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)));
    auto x_dev = x_host.to(dev, in_mc);

    for (auto dt : dtypes) {
        std::vector<float> w_vals(static_cast<size_t>(sK) * sN, 0.01f);
        auto w_host = Tensor::from_vector(
            w_vals,
            TensorSpec(ttnn::SimpleShape({1, 1, sK, sN}),
                       TensorLayout(dt, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)));
        MemoryConfig w_mc(TensorMemoryLayout::WIDTH_SHARDED, BufferType::DRAM,
                          ShardSpec(dram_crs, {sK, sN / nbanks}, ShardOrientation::ROW_MAJOR));
        auto w_dev = w_host.to(dev, w_mc);

        ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig pcfg{
            .in0_block_w = sK / (32 * 16),
            .per_core_M = 1,
            .per_core_N = sN / (32 * 16),
            .fused_activation = std::nullopt,
        };
        ttnn::DeviceComputeKernelConfig ccfg = ttnn::GrayskullComputeKernelConfig{
            .math_fidelity = MathFidelity::LoFi,
            .math_approx_mode = true,
        };

        for (int w = 0; w < 5; ++w) {
            auto y = ttnn::matmul(x_dev, w_dev, false, false, out_mc, DataType::BFLOAT16, pcfg, std::nullopt, ccfg);
            y.deallocate(true);
        }
        Synchronize(dev);

        constexpr int reps = 60;
        auto t0 = Clock::now();
        for (int r = 0; r < reps; ++r) {
            auto y = ttnn::matmul(x_dev, w_dev, false, false, out_mc, DataType::BFLOAT16, pcfg, std::nullopt, ccfg);
            y.deallocate(true);
        }
        Synchronize(dev);
        double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;

        double flops = 2.0 * sM * sK * sN;
        double w_bytes = static_cast<double>(sK) * sN * bytes_per_elem(dt);  // weights streamed from DRAM; x/y stay in L1!
        double oi = flops / w_bytes;
        double tflops = (flops / 1e12) / (wall_ms / 1e3);
        double gbs = (w_bytes / 1e9) / (wall_ms / 1e3);

        std::printf("  [DRAM_SHARDED | %-4s | LoFi  | M=%4u] OI=%6.1f F/B | %6.3f ms | %6.2f TFLOPS | %5.1f GB/s\n",
                    dt_name(dt).c_str(), sM, oi, wall_ms, tflops, gbs);
        std::fflush(stdout);

        csv << card << ",dram_width_sharded," << dt_name(dt) << ",LoFi,"
            << sM << "," << sK << "," << sN << "," << std::fixed << std::setprecision(2) << oi << ","
            << std::setprecision(4) << wall_ms << ","
            << std::setprecision(3) << tflops << "," << std::setprecision(2) << gbs << "\n";

        w_dev.deallocate(true);
    }

    x_dev.deallocate(true);
    csv.close();
    ttnn::close_device(*dev);
    ::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    std::printf("=== EXP 04 (%s) COMPLETE ===\n", card.c_str());
    return 0;
}
