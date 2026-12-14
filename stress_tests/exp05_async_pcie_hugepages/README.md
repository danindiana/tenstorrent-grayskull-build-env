# Exp 05: Asynchronous Pipelined PCIe Overlap (`H2D || Compute || D2H`) & Hugepage Host-Channel Audit

**Host:** `spinoza` | **Cards:** Grayskull `e150` (Gen4 ×16) & `e75` (Dual-Prom21 Gen3 ×4)  
**Questions Investigated:**
1. Why does `tt-metal` UMD log `NumHostMemChannels: 1 used for device_id: 0xfaca less than target: 2. Increase Number of Hugepages` on every launch?
2. Can software **hide `e75`'s PCIe 3.0 ×4 bottleneck** by overlapping non-blocking `EnqueueWriteBuffer(false)` + `EnqueueProgram(false)` + `EnqueueReadBuffer(false)` across 4 rotating device buffers on Grayskull's fast-dispatch `CommandQueue`?

---

## 1. Root Cause of `NumHostMemChannels: 1 < target: 2` (Hugepage Audit)

Live inspection of `/proc/cmdline`, `/sys/kernel/mm/hugepages/`, and `/dev/hugepages-1G` (archived in [`data/hugepage_audit.txt`](data/hugepage_audit.txt)) revealed an exact host configuration mismatch:

```text
/proc/cmdline:           ... iommu=pt hugepagesz=1G hugepages=8 ...
hugepages-1048576kB:     nr=2  free=0  resv=0   <-- ONLY 2 x 1GiB pages active!
hugepages-2048kB:        nr=2048 free=2048      <-- 4 GiB of unused 2MiB pages
/dev/hugepages-1G/:
  1.0G  tenstorrent             (Device 0 — e150: 1 host channel)
  1.0G  device_1_tenstorrent    (Device 1 — e75:  1 host channel)
```

- Although GRUB requests `hugepagesz=1G hugepages=8`, a post-boot systemd service (`tenstorrent-hugepages`) or sysctl overrides `hugepages-1048576kB/nr_hugepages` down to **`2`** (`1 × 1 GiB` per Grayskull card).
- `tt-metal v0.55.0` UMD targets **`2 × 1 GiB` host memory channels per Grayskull card (`4 × 1 GiB` total for 2 cards)** to support multi-CQ / larger host-pinned staging rings.
- **Actionable Fix:** Configure `hugepages-1048576kB/nr_hugepages = 4` (or `8`, matching GRUB) in the hugepage setup service so each card receives its full 2 host memory channels (`4 GiB` total out of `64 GiB` host RAM).

---

## 2. Single-CQ Non-Blocking Pipelining Reality Check

We benchmarked `16` pipelined steps across `4` rotating device & host buffers (`256 KiB`, `1 MiB`, `4 MiB`, `16 MiB` × compute durations `0.26 ms → 10.9 ms`) comparing strictly blocking **Serial** execution vs **Non-Blocking Async** submission on Grayskull's default `num_hw_cqs = 1` `CommandQueue`.

```mermaid
sequenceDiagram
    participant Host as Host CPU
    participant CQ as Single In-Order Fast-Dispatch CQ (num_hw_cqs=1)
    participant DMA as PCIe Prefetcher / DMA
    participant Tensix as Tensix Grid (108c / 88c)

    Host->>CQ: EnqueueWrite(buf0, non-blocking)
    Host->>CQ: EnqueueProgram(prog, non-blocking)
    Host->>CQ: EnqueueRead(buf0, non-blocking)
    Host->>CQ: EnqueueWrite(buf1, non-blocking)
    Note over CQ,Tensix: Single CQ Serializes H2D -> Compute -> D2H In-Order!
    CQ->>DMA: H2D buf0 (serialized)
    DMA->>Tensix: Launch Kernel 0 (serialized)
    Tensix->>DMA: D2H buf0 (serialized)
    Note over Host,Tensix: Only ~0.20-0.27ms host dispatch latency overlaps (~5-25% hiding)!
```

![Async PCIe Overlap Analysis](plots/01_async_pcie_overlap_analysis.png)

### Measured 4 MiB Pipeline Breakdown (`e150` vs `e75`)

| Card | Compute (`outer`) | Compute-Only (ms) | PCIe-Only (ms) | Serial Step (ms) | **Async Step (ms)** | Ideal `max(C,P)` | **Speedup** | **Overlap Eff (%)** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`e150`** | `16` | `0.265` | `2.099` | `2.326` | `2.106` | `2.099` | `1.11×` | `83.2%` *(dispatch)* |
| **`e150`** | `48` | `0.708` | `2.099` | `2.667` | `2.541` | `2.099` | `1.05×` | `17.8%` |
| **`e150`** | `128` | `1.810` | `2.099` | `3.809` | `3.621` | `2.099` | `1.05×` | `10.4%` |
| **`e150`** | `320` | `4.458` | `2.099` | `6.468` | `6.270` | `4.458` | `1.03×` | `9.4%` |
| **`e150`** | `640` | `8.871` | `2.099` | `10.947` | `10.703` | `8.871` | `1.02×` | `11.6%` |
| **`e75`** | `16` | `0.336` | `5.540` | `5.889` | `5.626` | `5.540` | `1.05×` | `78.2%` *(dispatch)* |
| **`e75`** | `48` | `0.843` | `5.540` | `6.377` | `6.154` | `5.540` | `1.04×` | `26.5%` |
| **`e75`** | `128` | `2.197` | `5.540` | `7.763` | `7.492` | `5.540` | `1.04×` | `12.3%` |
| **`e75`** | `320` | `5.480` | `5.540` | `10.995` | `10.732` | `5.540` | `1.03×` | `4.8%` |
| **`e75`** | `640` | `10.911` | `5.540` | `16.373` | `16.136` | `10.911` | `1.02×` | `4.3%` |

### Critical Software Engineering Conclusion
- Passing `blocking=false` to `EnqueueWriteBuffer` / `EnqueueProgram` / `EnqueueReadBuffer` on Grayskull's default single hardware command queue (`num_hw_cqs = 1`) **does NOT overlap large PCIe DMA with Tensix compute**: at the balanced `5.5 ms` compute / `5.5 ms` PCIe point on `e75`, `async` saves only **`0.26 ms` (`4.8%` overlap efficiency, `1.03×` speedup)** instead of the `5.5 ms` (`2.0×`) ideal!
- **Why:** The single fast-dispatch dispatcher core executes `CQ0` commands strictly in FIFO order; only host-side submission and tiny prefetcher startup latency (`~0.20–0.27 ms`) is hidden.
- **Architectural Prescription:** On Grayskull `e75` (especially behind Gen3 ×4), **eliminate per-step PCIe transfers altogether** by keeping weights/KV-cache resident in the card's `8 GiB` LPDDR4 and `88 MiB` L1 SRAM — or configure `num_hw_cqs = 2` (requiring `4 × 1 GiB` hugepages!) with explicit cross-CQ `EnqueueRecordEvent`/`EnqueueWaitForEvent` synchronization!

---

## 3. Reproduce

```bash
source ../../env.sh
cd stress_tests/exp05_async_pcie_hugepages
make
TT_METAL_LOGGER_LEVEL=WARNING ./exp05_async_pcie --device 0 --out data
TT_METAL_LOGGER_LEVEL=WARNING ./exp05_async_pcie --device 1 --out data
python3 generate_plots.py
```
