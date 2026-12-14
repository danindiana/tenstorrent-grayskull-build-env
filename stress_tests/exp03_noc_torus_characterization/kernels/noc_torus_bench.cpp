// SPDX-License-Identifier: Apache-2.0
// Custom bare-metal TT-Metalium NoC Torus characterization kernel (runs on BRISC/NOC0 or NCRISC/NOC1).
// Modes:
//   0 = Unicast L1->L1 Read Latency (blocking per-transfer barrier)
//   1 = Unicast L1->L1 Write Streaming (pipelined burst -> barrier, for Ring & Bisection TB/s)
//   2 = Hardware Multicast L1->N_dests (noc_async_write_multicast on NOC0)

#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t mode       = get_arg_val<uint32_t>(0);
    const uint32_t active     = get_arg_val<uint32_t>(1);
    const uint32_t iters      = get_arg_val<uint32_t>(2);
    const uint32_t xfer_bytes = get_arg_val<uint32_t>(3);
    const uint32_t dst_x0     = get_arg_val<uint32_t>(4);
    const uint32_t dst_y0     = get_arg_val<uint32_t>(5);
    const uint32_t dst_x1     = get_arg_val<uint32_t>(6);
    const uint32_t dst_y1     = get_arg_val<uint32_t>(7);
    const uint32_t num_dests  = get_arg_val<uint32_t>(8);

    if (active == 0 || iters == 0) {
        return;
    }

    // Use CB0 (source buffer in L1) and CB1 (destination buffer in L1) allocated identically on all cores
    const uint32_t src_l1 = get_write_ptr(tt::CBIndex::c_0);
    const uint32_t dst_l1 = get_write_ptr(tt::CBIndex::c_1);

    if (mode == 0) {
        // Blocking unicast L1-to-L1 read latency probe
        const uint64_t remote_src = get_noc_addr(dst_x0, dst_y0, src_l1);
        for (uint32_t i = 0; i < iters; ++i) {
            noc_async_read(remote_src, dst_l1, xfer_bytes);
            noc_async_read_barrier();
        }
    } else if (mode == 1) {
        // Pipelined unicast L1-to-L1 write streaming (saturates NoC links)
        const uint64_t remote_dst = get_noc_addr(dst_x0, dst_y0, dst_l1);
        for (uint32_t i = 0; i < iters; ++i) {
            noc_async_write(src_l1, remote_dst, xfer_bytes);
            if ((i & 7u) == 7u) {
                noc_async_write_barrier();
            }
        }
        noc_async_write_barrier();
    } else if (mode == 2) {
        // Hardware multicast on NOC0 (dst_x0 <= dst_x1, dst_y0 <= dst_y1, sender excluded)
        const uint64_t mcast_dst = get_noc_multicast_addr(dst_x0, dst_y0, dst_x1, dst_y1, dst_l1);
        for (uint32_t i = 0; i < iters; ++i) {
            noc_async_write_multicast(src_l1, mcast_dst, xfer_bytes, num_dests);
            if ((i & 3u) == 3u) {
                noc_async_write_barrier();
            }
        }
        noc_async_write_barrier();
    }
}
