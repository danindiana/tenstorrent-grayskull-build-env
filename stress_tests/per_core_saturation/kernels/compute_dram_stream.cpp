// SPDX-License-Identifier: Apache-2.0
// Custom TT-Metalium TRISC kernel: consumes streamed DRAM tiles from CB0 & CB1,
// runs FPU matmul_tiles per pair, and packs result tiles into CB16 for DRAM writeback.

#include <cstdint>
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/matmul.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    mm_init(cb_in0, cb_in1, cb_out);

    for (uint32_t t = 0; t < num_tiles; ++t) {
        cb_wait_front(cb_in0, 1);
        cb_wait_front(cb_in1, 1);

        acquire_dst();
        matmul_tiles(cb_in0, cb_in1, 0, 0, 0, false);
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        cb_push_back(cb_out, 1);
        release_dst();

        cb_pop_front(cb_in0, 1);
        cb_pop_front(cb_in1, 1);
    }
}
}  // namespace NAMESPACE
