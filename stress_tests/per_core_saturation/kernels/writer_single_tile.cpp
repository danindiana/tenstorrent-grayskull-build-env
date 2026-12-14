// SPDX-License-Identifier: Apache-2.0
// Custom TT-Metalium NCRISC writer kernel: writes one verification tile per active core
// to its dedicated slot `core_slot_id` in interleaved DRAM so host verifies every core.

#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr     = get_arg_val<uint32_t>(0);
    const uint32_t core_slot_id = get_arg_val<uint32_t>(1);
    const uint32_t active       = get_arg_val<uint32_t>(2);

    if (active == 0) {
        return;
    }

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr bool dst_is_dram = true;

    const uint32_t tile_bytes = get_tile_size(cb_out);
    const DataFormat fmt = get_dataformat(cb_out);
    const InterleavedAddrGenFast<dst_is_dram> dst = {
        .bank_base_address = dst_addr,
        .page_size = tile_bytes,
        .data_format = fmt
    };

    cb_wait_front(cb_out, 1);
    const uint32_t l1_read_addr = get_read_ptr(cb_out);
    noc_async_write_tile(core_slot_id, dst, l1_read_addr);
    noc_async_write_barrier();
    cb_pop_front(cb_out, 1);
}
