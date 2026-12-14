// SPDX-License-Identifier: Apache-2.0
// BRISC kernel for Exp 02 Power Virus: preloads CB0 & CB1 for compute, and optionally
// performs background DRAM reads on NOC1 to keep data-movement + NoC power active concurrently.

#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t src0_addr  = get_arg_val<uint32_t>(0);
    const uint32_t src1_addr  = get_arg_val<uint32_t>(1);
    const uint32_t dram_iters = get_arg_val<uint32_t>(2);
    const uint32_t core_idx   = get_arg_val<uint32_t>(3);
    const uint32_t buf_tiles  = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_bg  = tt::CBIndex::c_2;
    constexpr bool is_dram = true;

    const uint32_t tb = get_tile_size(cb_in0);
    const DataFormat fmt = get_dataformat(cb_in0);
    const InterleavedAddrGenFast<is_dram> s0{.bank_base_address = src0_addr, .page_size = tb, .data_format = fmt};
    const InterleavedAddrGenFast<is_dram> s1{.bank_base_address = src1_addr, .page_size = tb, .data_format = fmt};

    cb_reserve_back(cb_in0, 1);
    cb_reserve_back(cb_in1, 1);
    noc_async_read_tile(0, s0, get_write_ptr(cb_in0));
    noc_async_read_tile(0, s1, get_write_ptr(cb_in1));
    noc_async_read_barrier();
    cb_push_back(cb_in0, 1);
    cb_push_back(cb_in1, 1);

    // Optional concurrent NoC + DRAM read traffic while TRISC burns MXU+SFPU
    if (dram_iters > 0) {
        cb_reserve_back(cb_bg, 1);
        const uint32_t l1_scratch = get_write_ptr(cb_bg);
        uint32_t idx = (core_idx * 17u) % buf_tiles;
        for (uint32_t i = 0; i < dram_iters; ++i) {
            if (idx >= buf_tiles) idx = 0;
            noc_async_read_tile(idx, s0, l1_scratch);
            noc_async_read_barrier();
            ++idx;
        }
        cb_push_back(cb_bg, 1);
    }
}
