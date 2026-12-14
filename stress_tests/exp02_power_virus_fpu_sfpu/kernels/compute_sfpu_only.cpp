// SPDX-License-Identifier: Apache-2.0
// TRISC Pure SFPU Vector Engine Saturation Kernel:
// Hammers exp_tile + gelu_tile + sqrt_tile back-to-back across 4 DST registers in L1.

#include <cstdint>
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/exp.h"
#include "compute_kernel_api/eltwise_unary/gelu.h"
#include "compute_kernel_api/eltwise_unary/sqrt.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t outer_iters = get_arg_val<uint32_t>(0);
    const uint32_t inner_k     = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    init_sfpu(cb_in0, cb_out);
    cb_wait_front(cb_in0, 1);
    cb_wait_front(cb_in1, 1);

    for (uint32_t o = 0; o < outer_iters; ++o) {
        acquire_dst();
        copy_tile(cb_in0, 0, 0);
        copy_tile(cb_in0, 0, 1);
        copy_tile(cb_in0, 0, 2);
        copy_tile(cb_in0, 0, 3);
        for (uint32_t k = 0; k < inner_k; ++k) {
            gelu_tile_init();
            gelu_tile(0);
            gelu_tile(1);
            exp_tile_init();
            exp_tile(2);
            sqrt_tile_init();
            sqrt_tile(3);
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
