// SPDX-License-Identifier: Apache-2.0
// NCRISC kernel for Exp 02 Power Virus: writes verification tile and optional background
// DRAM writes on NOC0 to maximize concurrent NoC + DRAM + Compute switching power.

#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr   = get_arg_val<uint32_t>(0);
    const uint32_t core_idx   = get_arg_val<uint32_t>(1);
    const uint32_t dram_iters = get_arg_val<uint32_t>(2);
    const uint32_t buf_tiles  = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_bg  = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr bool is_dram = true;

    const uint32_t tb = get_tile_size(cb_out);
    const DataFormat fmt = get_dataformat(cb_out);
    const InterleavedAddrGenFast<is_dram> dst{.bank_base_address = dst_addr, .page_size = tb, .data_format = fmt};

    if (dram_iters > 0) {
        cb_wait_front(cb_bg, 1);
        const uint32_t l1_addr = get_read_ptr(cb_bg);
        uint32_t idx = (core_idx * 23u) % buf_tiles;
        for (uint32_t i = 0; i < dram_iters; ++i) {
            if (idx >= buf_tiles) idx = 0;
            noc_async_write_tile(idx, dst, l1_addr);
            noc_async_write_barrier();
            ++idx;
        }
        cb_pop_front(cb_bg, 1);
    }

    cb_wait_front(cb_out, 1);
    noc_async_write_tile(core_idx, dst, get_read_ptr(cb_out));
    noc_async_write_barrier();
    cb_pop_front(cb_out, 1);
}
