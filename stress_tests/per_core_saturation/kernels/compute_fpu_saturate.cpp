// SPDX-License-Identifier: Apache-2.0
// Custom TT-Metalium TRISC compute kernel: saturates the Tensix FPU / Matrix Engine
// purely out of L1 SRAM using back-to-back 32x32 BF16 matmul_tiles across 4 DST regs.
// Each inner matmul_tiles executes 2 * 32 * 32 * 32 = 65,536 FLOPs.
// Total FLOPs per core = outer_iters * inner_k * 4 * 65,536.

#include <cstdint>
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/matmul.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t outer_iters = get_arg_val<uint32_t>(0);
    const uint32_t inner_k     = get_arg_val<uint32_t>(1);

    if (outer_iters == 0) {
        return;
    }

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    mm_init(cb_in0, cb_in1, cb_out);

    cb_wait_front(cb_in0, 1);
    cb_wait_front(cb_in1, 1);

    // Saturate the FPU matrix engine across 4 DST registers per outer block.
    // Re-acquiring DST each outer iteration prevents FP16/BF16 accumulator overflow
    // while keeping pipeline utilization near 100%.
    for (uint32_t o = 0; o < outer_iters; ++o) {
        acquire_dst();
        for (uint32_t k = 0; k < inner_k; ++k) {
            matmul_tiles(cb_in0, cb_in1, 0, 0, 0, false);
            matmul_tiles(cb_in0, cb_in1, 0, 0, 1, false);
            matmul_tiles(cb_in0, cb_in1, 0, 0, 2, false);
            matmul_tiles(cb_in0, cb_in1, 0, 0, 3, false);
        }
        if (o + 1 == outer_iters) {
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, 1);
        }
        release_dst();
    }

    cb_pop_front(cb_in0, 1);
    cb_pop_front(cb_in1, 1);
}
}  // namespace NAMESPACE
