// SPDX-License-Identifier: Apache-2.0
// Custom TT-Metalium BRISC dataflow kernel: preload 1 tile each into CB0 and CB1
// so TRISC can saturate the Tensix FPU/MXU purely out of L1 SRAM with zero DRAM stalls.
// If runtime arg active == 0, exits immediately so a single compiled Program can drive
// arbitrary per-core and core-count subsets with zero JIT recompilation.

#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t src0_addr = get_arg_val<uint32_t>(0);
    const uint32_t src1_addr = get_arg_val<uint32_t>(1);
    const uint32_t active    = get_arg_val<uint32_t>(2);

    if (active == 0) {
        return;
    }

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr bool src_is_dram = true;

    const uint32_t tile_bytes_0 = get_tile_size(cb_in0);
    const uint32_t tile_bytes_1 = get_tile_size(cb_in1);
    const DataFormat fmt_0 = get_dataformat(cb_in0);
    const DataFormat fmt_1 = get_dataformat(cb_in1);

    const InterleavedAddrGenFast<src_is_dram> s0 = {
        .bank_base_address = src0_addr,
        .page_size = tile_bytes_0,
        .data_format = fmt_0
    };
    const InterleavedAddrGenFast<src_is_dram> s1 = {
        .bank_base_address = src1_addr,
        .page_size = tile_bytes_1,
        .data_format = fmt_1
    };

    cb_reserve_back(cb_in0, 1);
    cb_reserve_back(cb_in1, 1);

    const uint32_t l1_in0 = get_write_ptr(cb_in0);
    const uint32_t l1_in1 = get_write_ptr(cb_in1);

    noc_async_read_tile(0, s0, l1_in0);
    noc_async_read_tile(0, s1, l1_in1);
    noc_async_read_barrier();

    cb_push_back(cb_in0, 1);
    cb_push_back(cb_in1, 1);
}
