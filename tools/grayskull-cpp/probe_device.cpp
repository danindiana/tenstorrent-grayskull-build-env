// Minimal standalone C++20 verification against physical Grayskull e150 (zero Python!)
#include <chrono>
#include <cstdio>
#include <vector>

#include "ttnn/device.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/serialization.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

int main() {
    auto* dev = &ttnn::open_device(0);
    dev->enable_program_cache();

    auto comp_grid = dev->compute_with_storage_grid_size();
    auto dram_grid = dev->dram_grid_size();
    std::printf("[C++ tt-metal] Opened Grayskull device 0: compute=%zux%zu (%zu cores), dram=%zux%zu (%zu banks)\n",
                comp_grid.x, comp_grid.y, comp_grid.x * comp_grid.y,
                dram_grid.x, dram_grid.y, dram_grid.x * dram_grid.y);

    // Verify native C++ loading of a pre-tiled .bin weight tensor + DRAM-sharded matmul!
    const std::string sample_bin =
        "grayskull-e150-qwen3/.tt_weight_cache_e150/qwen3_4b-q4_K_M_bfp4_mlp/L0_w_down.bin";
    auto t0 = std::chrono::steady_clock::now();
    auto w_host = tt::tt_metal::load_tensor(sample_bin, static_cast<tt::tt_metal::IDevice*>(nullptr));
    auto shape = w_host.get_logical_shape();
    uint32_t K = shape[-2], N = shape[-1];
    uint32_t n_banks = dram_grid.x * dram_grid.y;

    tt::tt_metal::CoreRangeSet dram_crs({tt::tt_metal::CoreRange({0, 0}, {dram_grid.x - 1, dram_grid.y - 1})});
    tt::tt_metal::ShardSpec w_spec(dram_crs, {K, N / n_banks}, tt::tt_metal::ShardOrientation::ROW_MAJOR);
    tt::tt_metal::MemoryConfig w_mc(
        tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED, tt::tt_metal::BufferType::DRAM, w_spec);
    auto w_dev = w_host.to(dev, w_mc);

    tt::tt_metal::CoreRangeSet cg({tt::tt_metal::CoreRange({0, 0}, {7, 1})});
    tt::tt_metal::MemoryConfig in_mc(
        tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED, tt::tt_metal::BufferType::L1,
        tt::tt_metal::ShardSpec(cg, {32, K / 16}, tt::tt_metal::ShardOrientation::ROW_MAJOR));
    tt::tt_metal::MemoryConfig out_mc(
        tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED, tt::tt_metal::BufferType::L1,
        tt::tt_metal::ShardSpec(cg, {32, N / 16}, tt::tt_metal::ShardOrientation::ROW_MAJOR));

    std::vector<bfloat16> x_vec(32 * K, bfloat16(0.01f));
    auto x_host = tt::tt_metal::Tensor::from_vector(
        x_vec,
        tt::tt_metal::TensorSpec(
            ttnn::SimpleShape({1, 1, 32, K}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                ttnn::DRAM_MEMORY_CONFIG)));
    auto x_dev = x_host.to(dev, in_mc);

    ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig pcfg{
        .in0_block_w = K / (32 * 16),
        .per_core_M = 1,
        .per_core_N = N / (32 * 16),
        .fused_activation = std::nullopt,
    };
    ttnn::DeviceComputeKernelConfig ccfg = ttnn::GrayskullComputeKernelConfig{
        .math_fidelity = MathFidelity::LoFi,
        .math_approx_mode = true,
    };

    for (int i = 0; i < 5; ++i) {
        auto y = ttnn::matmul(x_dev, w_dev, false, false, out_mc, tt::tt_metal::DataType::BFLOAT16, pcfg, std::nullopt, ccfg);
        y.deallocate(true);
    }
    tt::tt_metal::Synchronize(dev);
    auto ts = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) {
        auto y = ttnn::matmul(x_dev, w_dev, false, false, out_mc, tt::tt_metal::DataType::BFLOAT16, pcfg, std::nullopt, ccfg);
        y.deallocate(true);
    }
    tt::tt_metal::Synchronize(dev);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count() / 100.0;
    double gb_s = (double(K) * double(N) * 0.5625 / 1e9) / (ms / 1000.0);
    std::printf("[C++ tt-metal] REAL L0_w_down (%ux%u bfp4) DRAM-sharded matmul: %.3f ms (%.1f GB/s)!\n",
                K, N, ms, gb_s);

    w_dev.deallocate(true);
    x_dev.deallocate(true);
    ttnn::close_device(*dev);
    return 0;
}
