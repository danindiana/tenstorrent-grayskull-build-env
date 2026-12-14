// SPDX-License-Identifier: Apache-2.0
// Custom TT-Metalium BRISC kernel: streams interleaved BF16 tiles from all 8 LPDDR4
// DRAM banks into CB0 and CB1 to saturate the NoC + DRAM read bandwidth across all cores.

#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t src0_addr  = get_arg_val<uint32_t>(0);
    const uint32_t src1_addr  = get_arg_val<uint32_t>(1);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(2);
    const uint32_t start_tile = get_arg_val<uint32_t>(3);
    const uint32_t buf_tiles  = get_arg_val<uint32_t>(4);

    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr bool is_dram = true;

    const uint32_t tile_bytes = get_tile_size(cb_in0);
    const DataFormat fmt = get_dataformat(cb_in0);
    const InterleavedAddrGenFast<is_dram> s0 = {
        .bank_base_address = src0_addr, .page_size = tile_bytes, .data_format = fmt
    };
    const InterleavedAddrGenFast<is_dram> s1 = {
        .bank_base_address = src1_addr, .page_size = tile_bytes, .data_format = fmt
    };

    uint32_t idx = start_tile;
    for (uint32_t t = 0; t < num_tiles; ++t) {
        if (idx >= buf_tiles) {
            idx = 0;
        }
        cb_reserve_back(cb_in0, 1);
        cb_reserve_back(cb_in1, 1);
        noc_async_read_tile(idx, s0, get_write_ptr(cb_in0));
        noc_async_read_tile(idx, s1, get_write_ptr(cb_in1));
        noc_async_read_barrier();
        cb_push_back(cb_in0, 1);
        cb_push_back(cb_in1, 1);
        ++idx;
    }
}
