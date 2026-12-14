// SPDX-License-Identifier: Apache-2.0
// Custom TT-Metalium NCRISC kernel: writes computed output tiles from CB16 back to
// interleaved DRAM across all 8 LPDDR4 banks simultaneously.

#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr   = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(1);
    const uint32_t start_tile = get_arg_val<uint32_t>(2);
    const uint32_t buf_tiles  = get_arg_val<uint32_t>(3);

    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr bool is_dram = true;

    const uint32_t tile_bytes = get_tile_size(cb_out);
    const DataFormat fmt = get_dataformat(cb_out);
    const InterleavedAddrGenFast<is_dram> dst = {
        .bank_base_address = dst_addr, .page_size = tile_bytes, .data_format = fmt
    };

    uint32_t idx = start_tile;
    for (uint32_t t = 0; t < num_tiles; ++t) {
        if (idx >= buf_tiles) {
            idx = 0;
        }
        cb_wait_front(cb_out, 1);
        noc_async_write_tile(idx, dst, get_read_ptr(cb_out));
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
        ++idx;
    }
}
