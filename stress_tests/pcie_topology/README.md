# PCIe Topology & Tenstorrent Grayskull Link Degradation Investigation

**Host:** `spinoza`  
**Date:** 2026-12-14  
**CPU:** AMD Ryzen 7 7700 (8C/16T, Zen 4 / Raphael, AM5)  
**Motherboard:** Gigabyte X670 GAMING X AX V2 (BIOS `F21`, 2024-01-10)  
**Chipset:** AMD X670 (Dual Daisy-Chained Promontory 21)  
**OS / Kernel / Driver:** Ubuntu 22.04.5 LTS | Linux `6.8.0-149-generic` | `TT-KMD 1.33` | `tt-smi 3.0.12`

---

## 1. Executive Summary

> **Note on Card Identification ("tt-e74"):** The degraded accelerator detected by `tt-smi` and `/sys/class/tenstorrent/tenstorrent!1` is a **Tenstorrent Grayskull e75** (`PCI 0000:10:00.0`, Subsystem `1e52:0007`, Board Serial `010000741171F143` — note the `0074` prefix in the board serial). The primary card at `0000:01:00.0` is a **Tenstorrent Grayskull e150** (Subsystem `1e52:0003`, Board Serial `010000361171A0FE`).

### Short Answer: What Is Causing the Link Degradation?

1. **The Grayskull e75 (`0000:10:00.0`) is running at PCIe 3.0 x4 (8.0 GT/s × 4 = ~3.94 GB/s unidirectional)** instead of its rated **PCIe 4.0 x16 (16.0 GT/s × 16 = ~31.5 GB/s unidirectional)** — **12.5% (1/8th) of its peak theoretical link bandwidth**.
2. **Primary Root Cause — Hardwired Motherboard Slot Limitation (NOT a defect, NOT bad seating, NOT signal error fallback):**
   - The e75 is installed in the Gigabyte X670 GAMING X AX V2's secondary physical x16 slot (**`PCIEX4`**).
   - Although physically x16-sized, **`PCIEX4` is electrically wired as PCIe 3.0 x4 maximum** to downstream port `0000:0b:04.0` on the **second daisy-chained Promontory 21 chipset (`Prom21-B`)**.
   - Kernel sysfs confirms the upstream bridge `0000:0b:04.0` itself has `max_link_speed = 8.0 GT/s` and `max_link_width = 4`. The e75 is operating at **100% of the electrical maximum that slot can physically provide**.
   - All PCIe Advanced Error Reporting (AER) counters (`Correctable`, `Non-Fatal`, `Fatal`) across the card and every upstream bridge are **zero (`0`)**, ruling out electrical noise, bad riser/seating, ASPM downclocking, or link-retraining fallback.
3. **Is It "PCIe Bus Starvation Because of the Particular AMD CPU"?**
   - **No — it is NOT a limitation specific to the Ryzen 7 7700 SKU.** Unlike AMD Ryzen 8000G (Phoenix) APUs that cut CPU PCIe lanes down to x8/x4, the **Ryzen 7 7700 is a full-lane AM5 Raphael CPU with 28 total / 24 usable PCIe 5.0 lanes** — the exact same lane budget as a flagship Ryzen 9 7950X or 9950X. In fact, **4 direct-to-CPU PCIe 5.0 lanes (`M2A_CPU`) are currently unused**.
   - **Yes — at the consumer platform + motherboard routing level:** Consumer AM5 allocates **16 CPU lanes** to primary PCIe expansion. Because the **Gigabyte X670 GAMING X AX V2 does not support CPU x8/x8 slot bifurcation**, all 16 CPU PCIe slot lanes go exclusively to `PCIEX16` (occupied by the Grayskull **e150** at full **Gen4 x16**). Any second PCIe add-in card is forced onto the **chipset**, two hops deep behind a shared **PCIe 4.0 x4 (~7.88 GB/s)** uplink.
4. **Bonus Finding — Secondary Bottleneck on 10GbE NIC:**
   - The **Intel X540-AT2 dual-port 10GbE NIC** (`0000:0c:00.0/.1`) installed in the bottom `PCIEX2` slot (`0000:0b:00.0`) is also severely link-degraded: rated **PCIe 2.0 x8** (~4.0 GB/s), but electrically capped to **PCIe 2.0 x2** (~1.0 GB/s raw / ~0.8 GB/s usable) — insufficient for simultaneous dual-port 10GbE line rate (20 Gbps = 2.5 GB/s). It also shares the same Promontory 21 #2 chip, uplink, and **IOMMU Group 20** with the Grayskull e75.

---

## 2. Tenstorrent Hardware Summary

| Attribute | Device 0 (`tenstorrent/0`) | Device 1 (`tenstorrent/1`) |
| :--- | :--- | :--- |
| **Card Model** | **Grayskull e150** | **Grayskull e75** |
| **PCI BDF** | `0000:01:00.0` | `0000:10:00.0` |
| **PCI VID:DID (Subsys)** | `1e52:faca` (`1e52:0003`) | `1e52:faca` (`1e52:0007`) |
| **Board Serial / ID** | `010000361171A0FE` | `010000741171F143` |
| **Motherboard Slot** | `PCIEX16` (CPU Direct) | `PCIEX4` (Chipset `Prom21-B`) |
| **Upstream Bridge** | `0000:00:01.1` (CPU Root Port) | `0000:0b:04.0` (`Prom21-B` Downstream) |
| **Hops to CPU Root Complex** | **1 hop** (Direct) | **3 hops** (`CPU → Prom21-A → Prom21-B → e75`) |
| **Card Max PCIe Capability** | PCIe 4.0 x16 (`16.0 GT/s × 16`) | PCIe 4.0 x16 (`16.0 GT/s × 16`) |
| **Upstream Port Max Capability** | PCIe 5.0 x16 (`32.0 GT/s × 16`) | **PCIe 3.0 x4 (`8.0 GT/s × 4`)** |
| **Negotiated Link (`LnkSta`)** | **PCIe 4.0 x16 (`16.0 GT/s × 16`)** | **PCIe 3.0 x4 (`8.0 GT/s × 4`)** |
| **Link Status** | **Healthy — 100% Rated Link** | **Degraded — 12.5% Rated Link (Slot-Capped)** |
| **Peak Unidirectional BW** | **~31.51 GB/s** | **~3.94 GB/s** (shared upstream cap: ~7.88 GB/s) |
| **PCIe BAR0 Size** | 512 MiB (64-bit prefetchable) | 512 MiB (64-bit prefetchable) |
| **IOMMU Group** | **Group 12 (Isolated)** | **Group 20 (Shared with 14 chipset devices)** |
| **AER Errors (Cor/NF/Fatal)** | `0 / 0 / 0` | `0 / 0 / 0` |
| **Firmware Bundle / ARC FW** | `80.17.0.0` / `1.7.0.0` | `80.17.0.0` / `1.7.0.0` |
| **DRAM Status / Speed** | Healthy (`3700 MT/s`) | Healthy (`3200 MT/s`) |
| **Idle Telemetry (Temp / Pwr)** | `25.1 °C` / `9.0 W` (TDP 170 W) | `31.6 °C` / `9.0 W` (TDP 56 W) |
| **`tt-smi` `PCIE_STATUS` Reg** | `0x11040040` (`Gen4`, `x16`) | `0x10430040` (`Gen3`, `x4`) |

---

## 3. System PCIe Topology Diagrams

### 3.1 Full Machine PCIe Topology (Mermaid)

```mermaid
flowchart TD
    CPU["AMD Ryzen 7 7700 CPU\nRoot Complex 0000:00\n28 Total / 24 Usable PCIe 5.0 Lanes"]

    %% CPU Direct Branches
    RP_X16["00:01.1 Root Port\nPCIEX16 Slot\nMax: Gen5 x16 | Cur: Gen4 x16"]
    RP_M2B["00:01.2 Root Port\nM2B_CPU Slot\nMax: Gen4 x4 | Cur: Gen4 x4"]
    RP_M2A["Unenumerated Root Port\nM2A_CPU Slot\nCap: Gen5 x4 - EMPTY"]
    RP_CHP["00:02.1 Root Port\nChipset Uplink\nMax: Gen4 x4 | Cur: Gen4 x4"]
    RP_INT["00:08.1 & 00:08.3\nInternal NBIO Bridges\nGen4 x16 Internal Fabric"]

    CPU -->|"16 lanes - Gen4 x16 (~31.5 GB/s)"| RP_X16
    CPU -->|"4 lanes - Gen4 x4 (~7.88 GB/s)"| RP_M2B
    CPU -.->|"4 lanes UNUSED"| RP_M2A
    CPU -->|"4 lanes - Gen4 x4 (~7.88 GB/s SHARED)"| RP_CHP
    CPU --> RP_INT

    %% Direct CPU Endpoints
    TT_E150["01:00.0 Tenstorrent Grayskull e150\n1e52:faca / Subsys 1e52:0003\nCur: Gen4 x16 | Max: Gen4 x16\nIOMMU Group 12 - HEALTHY 100%"]
    NVME["02:00.0 WD_BLACK SN770 2TB NVMe\n15b7:5017\nCur: Gen4 x4 | Max: Gen4 x4\nIOMMU Group 13"]
    IGPU["16:00.0-4 & 17:00.0\nRadeon iGPU, Audio, PSP/CCP, CPU USB"]

    RP_X16 --> TT_E150
    RP_M2B --> NVME
    RP_INT --> IGPU

    %% Promontory 21 #1
    P1_UP["03:00.0 Promontory 21 #1 Upstream\nAMD/ASMedia 1022:43f4\nCur: Gen4 x4 | Max: Gen4 x4"]
    RP_CHP --> P1_UP

    P1_M2C["04:00.0 Downstream\nM2C_SB - Max: Gen4 x4 - EMPTY"]
    P1_G3["04:04.0 - 04:07.0\n4x Gen3 x1 Ports - EMPTY/SATA"]
    P1_USB["04:0c.0 -> 14:00.0 USB xHCI\n04:0d.0 -> 15:00.0 SATA AHCI"]
    P1_DC["04:08.0 Downstream\nDaisy-Chain Link\nMax: Gen4 x4 | Cur: Gen4 x4"]

    P1_UP --> P1_M2C
    P1_UP --> P1_G3
    P1_UP --> P1_USB
    P1_UP -->|"4 lanes - Gen4 x4 (~7.88 GB/s SHARED)"| P1_DC

    %% Promontory 21 #2
    P2_UP["0a:00.0 Promontory 21 #2 Upstream\nAMD/ASMedia 1022:43f4\nCur: Gen4 x4 | Max: Gen4 x4\nIOMMU Group 20 Starts Here"]
    P1_DC --> P2_UP

    P2_X2["0b:00.0 Downstream - PCIEX2 Slot\nMax: Gen4 x2 | Cur: Gen2 x2"]
    P2_WIFI["0b:02.0 -> 0e:00.0\nRealtek Wi-Fi 6E - Gen2 x1"]
    P2_LAN["0b:03.0 -> 0f:00.0\nRealtek 2.5GbE - Gen2 x1"]
    P2_X4["0b:04.0 Downstream - PCIEX4 Slot\nHARD CAP: Max Gen3 x4 | Cur Gen3 x4"]
    P2_M2D["0b:08.0 Downstream\nM2D_SB - Max: Gen4 x4 - EMPTY"]
    P2_IO["0b:0c.0 -> 12:00.0 USB xHCI\n0b:0d.0 -> 13:00.0 SATA AHCI"]

    P2_UP --> P2_X2
    P2_UP --> P2_WIFI
    P2_UP --> P2_LAN
    P2_UP -->|"4 lanes - Gen3 x4 (~3.94 GB/s)"| P2_X4
    P2_UP --> P2_M2D
    P2_UP --> P2_IO

    %% Bottlenecked Endpoints
    NIC_10G["0c:00.0/.1 Intel X540-AT2 10GbE\n8086:1528\nCur: Gen2 x2 | Max: Gen2 x8\nBOTTLENECKED ~1.0 GB/s"]
    TT_E75["10:00.0 Tenstorrent Grayskull e75\n1e52:faca / Subsys 1e52:0007\nCur: Gen3 x4 | Max: Gen4 x16\nDEGRADED 12.5% - IOMMU Group 20"]

    P2_X2 --> NIC_10G
    P2_X4 --> TT_E75

    style TT_E150 fill:#1b5e20,color:#ffffff,stroke:#4caf50,stroke-width:2px
    style TT_E75 fill:#b71c1c,color:#ffffff,stroke:#ef5350,stroke-width:3px
    style P2_X4 fill:#e65100,color:#ffffff,stroke:#ff9800,stroke-width:2px
    style NIC_10G fill:#f57f17,color:#000000,stroke:#fbc02d,stroke-width:2px
    style RP_M2A fill:#37474f,color:#eceff1,stroke-dasharray: 5 5
```

---

### 3.2 Full System PCIe Tree (ASCII Diagram)

```text
AMD Ryzen 7 7700 (AM5 / Raphael) — Host Bridge [0000:00] (28 Total PCIe 5.0 Lanes)
│
├── [00:01.1] CPU Root Port (PCIEX16) ── Max: Gen5 x16 | Cur: Gen4 x16 (16 lanes, ~31.5 GB/s)
│   └── [01:00.0] Tenstorrent Grayskull e150 (1e52:faca / 1e52:0003)
│                 Cur: Gen4 x16 | Max: Gen4 x16 | IOMMU Grp 12 | AER: 0  [OK - 100%]
│
├── [00:01.2] CPU Root Port (M2B_CPU) ── Max: Gen4 x4  | Cur: Gen4 x4  (4 lanes, ~7.88 GB/s)
│   └── [02:00.0] WD_BLACK SN770 2TB NVMe (15b7:5017)
│                 Cur: Gen4 x4  | Max: Gen4 x4  | IOMMU Grp 13 | AER: 0  [OK - 100%]
│
├── [UNENUM ] CPU Root Port (M2A_CPU) ── Cap: Gen5 x4  | EMPTY          (4 lanes UNUSED!)
│
├── [00:02.1] CPU Root Port (Chipset) ── Max: Gen4 x4  | Cur: Gen4 x4  (4 lanes, ~7.88 GB/s SHARED)
│   └── [03:00.0] AMD X670 — Promontory 21 #1 Upstream (1022:43f4) [Gen4 x4]
│       ├── [04:00.0] Downstream (M2C_SB)     ── Max: Gen4 x4 | EMPTY (4 Gen4 lanes)
│       ├── [04:04.0..04:07.0] 4x Downstream  ── Max: Gen3 x1 | EMPTY (4 Gen3 lanes)
│       ├── [04:0c.0] -> [14:00.0] USB xHCI   ── Gen1 x1 (Internal)
│       ├── [04:0d.0] -> [15:00.0] SATA AHCI  ── Gen1 x1 (Internal)
│       └── [04:08.0] Daisy-Chain Link        ── Max: Gen4 x4 | Cur: Gen4 x4 (4 Gen4 lanes)
│           └── [0a:00.0] AMD X670 — Promontory 21 #2 Upstream (1022:43f4) [Gen4 x4]
│               │          *** ALL DEVICES BELOW SHARE IOMMU GROUP 20 ***
│               ├── [0b:00.0] Downstream (PCIEX2) ── Max: Gen4 x2 | Cur: Gen2 x2 (2 Gen4 lanes)
│               │   └── [0c:00.0/.1] Intel X540-AT2 10GbE Dual-Port (8086:1528)
│               │                     Cur: Gen2 x2 | Max: Gen2 x8          [DEGRADED - 25%]
│               ├── [0b:02.0] -> [0e:00.0] Realtek Wi-Fi 6E (10ec:c852)    [Gen2 x1]
│               ├── [0b:03.0] -> [0f:00.0] Realtek RTL8125 2.5GbE          [Gen2 x1]
│               ├── [0b:04.0] Downstream (PCIEX4) ── Max: Gen3 x4 | Cur: Gen3 x4 (4 Gen3 lanes)
│               │   └── [10:00.0] Tenstorrent Grayskull e75 (1e52:faca / 1e52:0007)
│               │                     Cur: Gen3 x4 | Max: Gen4 x16 | AER: 0 [DEGRADED - 12.5%]
│               ├── [0b:08.0] Downstream (M2D_SB) ── Max: Gen4 x4 | EMPTY (4 Gen4 lanes)
│               ├── [0b:0c.0] -> [12:00.0] USB xHCI   ── Gen1 x1 (Internal)
│               └── [0b:0d.0] -> [13:00.0] SATA AHCI  ── Gen1 x1 (Internal)
│
├── [00:08.1] Internal NBIO Bridge ── [16:00.0..4] Radeon iGPU, HDMI Audio, PSP/CCP, CPU USB
└── [00:08.3] Internal NBIO Bridge ── [17:00.0]    CPU USB Controller
```

---

### 3.3 Tenstorrent Data Path & Peer-to-Peer Asymmetry

```mermaid
flowchart LR
    subgraph Direct["Card 0: Grayskull e150 (Optimal Path)"]
        E150["Grayskull e150\n01:00.0\nPCIe 4.0 x16"]
    end

    RAM["Host DDR5 Memory\n64 GB / CPU Root Complex\nRyzen 7 7700"]

    subgraph Chipset["Card 1: Grayskull e75 (3-Hop Chipset Path)"]
        P1["Promontory 21 #1\n03:00.0 / 04:08.0"]
        P2["Promontory 21 #2\n0a:00.0 / 0b:04.0"]
        E75["Grayskull e75\n10:00.0\nPCIe 3.0 x4"]
        NIC["Intel X540 10GbE\n0c:00.0/.1\nPCIe 2.0 x2"]
    end

    E150 <==>|"Gen4 x16\n~31.51 GB/s\n1 Hop"| RAM
    RAM <-->|"Gen4 x4 SHARED\n~7.88 GB/s"| P1
    P1 <-->|"Gen4 x4 SHARED\n~7.88 GB/s"| P2
    P2 <-->|"Gen3 x4 HARD CAP\n~3.94 GB/s"| E75
    P2 <-->|"Gen2 x2 CAP\n~1.0 GB/s"| NIC

    style E150 fill:#1b5e20,color:#ffffff
    style E75 fill:#b71c1c,color:#ffffff
    style P2 fill:#e65100,color:#ffffff
```

### 3.4 Theoretical Unidirectional PCIe Bandwidth Comparison

```mermaid
xychart-beta
    title "Unidirectional PCIe Bandwidth (GB/s)"
    x-axis ["e150 Actual (Gen4 x16)", "e75 Rated (Gen4 x16)", "Bifurcated Board (Gen4 x8)", "Chipset Uplink (Gen4 x4)", "e75 Actual (Gen3 x4)", "X540 NIC Actual (Gen2 x2)"]
    y-axis "GB/s (Unidirectional)" 0 --> 35
    bar [31.51, 31.51, 15.75, 7.88, 3.94, 1.00]
```

| Link / Scenario | PCIe Spec | Raw Signaling | Encoding Overhead | Effective Max Unidirectional BW | % of e75 Rated BW |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **e150 Actual (`PCIEX16`)** | PCIe 4.0 x16 | 16.0 GT/s × 16 | 128b/130b | **31.51 GB/s** | 100.0% |
| **e75 Rated Capability** | PCIe 4.0 x16 | 16.0 GT/s × 16 | 128b/130b | **31.51 GB/s** | 100.0% |
| **x8/x8 Bifurcated AM5 Board** | PCIe 4.0 x8 | 16.0 GT/s × 8 | 128b/130b | **15.75 GB/s** | 50.0% (4× current) |
| **X670 Chipset Uplink (Shared)** | PCIe 4.0 x4 | 16.0 GT/s × 4 | 128b/130b | **7.88 GB/s** | 25.0% (shared) |
| **e75 Actual (`PCIEX4` Slot)** | **PCIe 3.0 x4** | **8.0 GT/s × 4** | **128b/130b** | **3.94 GB/s** | **12.5%** |
| **Intel X540-AT2 (`PCIEX2` Slot)** | PCIe 2.0 x2 | 5.0 GT/s × 2 | 8b/10b | **1.00 GB/s** | *(25% of NIC's Gen2 x8)* |

---

## 4. Complete Silicon Lane Accounting

Every single external PCIe lane on both the CPU and the dual Promontory 21 chipsets is accounted for from live sysfs hardware enumeration (`snapshots/pci_links.txt`).

### 4.1 AMD Ryzen 7 7700 CPU — 28 External PCIe 5.0 Lanes

| CPU Root Port | Motherboard Connector | Electrical Capability | Negotiated Link | Lanes | Connected Device |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `0000:00:01.1` | `PCIEX16` (Top x16 Slot) | PCIe 5.0 x16 *(board Gen4)* | PCIe 4.0 x16 | **16** | Tenstorrent Grayskull e150 (`01:00.0`) |
| `0000:00:01.2` | `M2B_CPU` (CPU M.2 #2) | PCIe 4.0 x4 | PCIe 4.0 x4 | **4** | WD_BLACK SN770 2TB NVMe (`02:00.0`) |
| *(Unenumerated)* | `M2A_CPU` (CPU M.2 #1) | PCIe 5.0 x4 | *(Empty)* | **4** | **UNUSED (4 direct CPU Gen5 lanes idle)** |
| `0000:00:02.1` | Chipset Interconnect | PCIe 4.0 x4 | PCIe 4.0 x4 | **4** | X670 `Prom21-A` Upstream (`03:00.0`) |
| **Total** | | | | **28** | **24 usable + 4 chipset = 28/28 accounted** |

### 4.2 AMD X670 Chipset — Promontory 21 #1 (`03:00.0` / `04:xx.0`)

Each Promontory 21 chip provides **8 downstream PCIe 4.0 lanes** + **4 downstream PCIe 3.0 lanes** (12 downstream lanes total) behind a **PCIe 4.0 x4** upstream port:

| Downstream Port | Silicon Pool | Max Capability | Negotiated | Lanes | Motherboard Function / Device |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `0000:04:00.0` | Gen4 Pool (8) | `16.0 GT/s x4` | `2.5 GT/s x1` (idle) | **4** | `M2C_SB` M.2 Slot (Empty) |
| `0000:04:08.0` | Gen4 Pool (8) | `16.0 GT/s x4` | `16.0 GT/s x4` | **4** | Daisy-Chain Link to `Prom21-B` (`0a:00.0`) |
| `0000:04:04.0`–`07.0` | Gen3 Pool (4) | `8.0 GT/s x1` (×4) | `2.5 GT/s x1` (idle) | **4** | Unused / SATA-muxed Gen3 x1 ports |
| `0000:04:0c.0` | Internal | `2.5 GT/s x1` | `2.5 GT/s x1` | — | `14:00.0` AMD/ASMedia USB xHCI (`1022:43f7`) |
| `0000:04:0d.0` | Internal | `2.5 GT/s x1` | `2.5 GT/s x1` | — | `15:00.0` AMD/ASMedia SATA AHCI (`1022:43f6`) |
| **Subtotal** | | | | **12** | **8 Gen4 + 4 Gen3 = 12/12 accounted** |

### 4.3 AMD X670 Chipset — Promontory 21 #2 (`0a:00.0` / `0b:xx.0`)

| Downstream Port | Silicon Pool | Max Capability | Negotiated | Lanes | Motherboard Function / Device |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `0000:0b:00.0` | Gen4 Pool (8) | `16.0 GT/s x2` | `5.0 GT/s x2` | **2** | `PCIEX2` Slot → **Intel X540-AT2 10GbE** (`0c:00.0/.1`) |
| `0000:0b:02.0` | Gen4 Pool (8) | `16.0 GT/s x1` | `5.0 GT/s x1` | **1** | Onboard Realtek Wi-Fi 6E (`0e:00.0`) |
| `0000:0b:03.0` | Gen4 Pool (8) | `16.0 GT/s x1` | `5.0 GT/s x1` | **1** | Onboard Realtek RTL8125 2.5GbE (`0f:00.0`) |
| `0000:0b:08.0` | Gen4 Pool (8) | `16.0 GT/s x4` | `2.5 GT/s x1` (idle) | **4** | `M2D_SB` M.2 Slot (Empty) |
| **`0000:0b:04.0`** | **Gen3 Pool (4)** | **`8.0 GT/s x4`** | **`8.0 GT/s x4`** | **4** | **`PCIEX4` Slot → Tenstorrent e75 (`10:00.0`)** |
| `0000:0b:0c.0` | Internal | `2.5 GT/s x1` | `2.5 GT/s x1` | — | `12:00.0` AMD/ASMedia USB xHCI (`1022:43f7`) |
| `0000:0b:0d.0` | Internal | `2.5 GT/s x1` | `2.5 GT/s x1` | — | `13:00.0` AMD/ASMedia SATA AHCI (`1022:43f6`) |
| **Subtotal** | | | | **12** | **8 Gen4 + 4 Gen3 = 12/12 accounted** |

**Key Architectural Insight:** Notice *why* `PCIEX4` (`0b:04.0`) is capped at **PCIe 3.0** even though X670 is a PCIe 4.0 chipset! Gigabyte routed `Prom21-B`'s 8 PCIe 4.0 lanes to `M2D_SB` (×4), `PCIEX2` (×2), Wi-Fi (×1), and 2.5GbE (×1). That left only `Prom21-B`'s **4× PCIe 3.0 lane block** (`0b:04.0`) to wire the full-length `PCIEX4` expansion slot.

---

## 5. Deep-Dive Root Cause Analysis

### 5.1 What Was Ruled Out

Before concluding the degradation is purely architectural, we verified all common software, electrical, and hardware failure modes:

| Hypothesis | Evidence Checked | Verdict |
| :--- | :--- | :--- |
| **Signal integrity / poor slot seating / broken lanes** | `aer_dev_correctable`, `aer_dev_nonfatal`, `aer_dev_fatal` on `10:00.0`, `0b:04.0`, `0a:00.0`, `04:08.0`, `03:00.0` are all `0`. Upstream port `0b:04.0` itself reports `max_link_speed=8.0 GT/s`, `max_link_width=4`. | **Ruled Out** — Link trained cleanly to 100% of slot electrical capability. |
| **ASPM / PCIe dynamic power downclocking** | `10:00.0` power state is `D0`, runtime PM `control=on`, and width degradation (`x16 → x4`) is never caused by ASPM. `0b:04.0` max capability is physically `8.0 GT/s x4`. | **Ruled Out** — Cannot exceed `0b:04.0` hardware maximum even under full load. |
| **Ryzen 7 7700 SKU-specific lane starvation** | `lscpu` confirms Zen 4 Raphael (Family 25, Model 97) with full 28 lanes (same as 7950X/9950X). `00:01.1` runs full x16, `00:01.2` runs full x4, and `M2A_CPU` (4× Gen5) is unused. | **Ruled Out (SKU-specific)** — Upgrading the CPU on this motherboard will change **nothing**. |
| **M.2 / SATA lane-sharing conflict** | Only 1 NVMe drive is installed (`M2B_CPU`); `M2A_CPU`, `M2C_SB`, and `M2D_SB` are all empty; no SATA drives attached. Gigabyte X670 GAMING X AX V2 does not share `PCIEX4` lanes with M.2 slots. | **Ruled Out** — Removing storage will not free lanes for `PCIEX4`. |
| **Firmware / Driver mismatch** | Both e150 and e75 run identical `TT-KMD 1.33`, FW bundle `80.17.0.0`, ARC FW `1.7.0.0`, healthy DRAM. | **Ruled Out** — Purely PCIe slot physical/electrical topology. |

### 5.2 Why "Link Degradation" Is Reported

Diagnostic tools (`tt-smi`, Tenstorrent UMD/KMD, `lspci`, Linux kernel PCI bandwidth checks) compare a PCIe endpoint's **Device Link Capabilities (`LnkCap`)** against its **Negotiated Link Status (`LnkSta`)**:

- **Grayskull e75 `LnkCap`:** `16.0 GT/s` (Gen4), Width `x16`
- **Grayskull e75 `LnkSta`:** `8.0 GT/s` (Gen3), Width `x4`

Because both **speed (Gen4 → Gen3)** and **width (x16 → x4)** are lower than the card's advertised capability, tooling flags a **link degradation warning**. In reality, the card is simply inserted into a **PCIe 3.0 x4 electrical slot** disguised as a full-length physical x16 connector.

### 5.3 Compounding Architectural Effects on `0000:10:00.0` (e75)

Beyond the `3.94 GB/s` slot ceiling, the `PCIEX4` placement introduces three additional system-level penalties:

1. **Double Chipset Hop Latency:** Every DMA transaction and MMIO read/write between the CPU/RAM and the e75 traverses **two PCIe switches in series** (`CPU 00:02.1 → Prom21-A 03:00.0/04:08.0 → Prom21-B 0a:00.0/0b:04.0 → e75 10:00.0`), increasing round-trip latency for small control/sync transfers compared to direct-to-CPU attachment.
2. **Shared Chipset Uplink Contention:** Both `CPU ↔ Prom21-A` and `Prom21-A ↔ Prom21-B` are **PCIe 4.0 x4 (~7.88 GB/s)** links shared by the e75, the Intel X540-AT2 10GbE NIC, Realtek 2.5GbE, Wi-Fi 6E, and all chipset USB/SATA controllers. Heavy network I/O on the 10GbE NIC competes directly with e75 DMA traffic on both links.
3. **IOMMU Group 20 Non-Isolation:** `0000:04:08.0` and every device behind `Prom21-B` (14 PCI functions including the e75, Intel 10GbE, Realtek 2.5GbE, Wi-Fi, USB, SATA) are collapsed into a single **IOMMU Group 20** due to missing downstream ACS isolation on the Promontory 21 bridge. While `iommu=pt` is enabled on this host (avoiding DMA translation overhead on bare metal), the e75 cannot be cleanly passed through to a VM via VFIO without passing through the entire second chipset (or using an unsupported ACS override kernel patch). By contrast, the e150 sits alone in **IOMMU Group 12**.

---

## 6. Practical Workload Impact

| Workload Pattern | Impact of PCIe 3.0 x4 (~3.2–3.5 GB/s real) on e75 |
| :--- | :--- |
| **Compute-bound inference (resident weights)** | **Low.** Model weights live in the e75's 8 GB LPDDR4 (102 GB/s internal bandwidth); only small activations/tokens cross PCIe. |
| **Model weight loading / cold start** | **Moderate.** Loading 4 GB of weights takes ~1.2 s over Gen3 x4 vs ~0.15 s over Gen4 x16. |
| **Streaming large activations / high-FPS vision** | **High.** Host-to-device input bottlenecks quickly if streaming >3 GB/s. |
| **Multi-chip host-routed e150 ↔ e75 pipelines** | **High.** 8:1 bandwidth asymmetry + 2 extra switch hops cause the e75 PCIe link to dictate pipeline throughput. |
| **Simultaneous 10GbE ingest + e75 DMA** | **Moderate–High.** Both traverse `Prom21-B → Prom21-A → CPU` shared Gen4 x4 uplinks. |

---

## 7. Remediation & Upgrade Options

### What Will **NOT** Fix It
- **Upgrading the AM5 CPU** (e.g., to Ryzen 9 7950X / 9950X): Same 28-lane AM5 architecture; `PCIEX4` remains hardwired to `Prom21-B` at Gen3 x4.
- **BIOS PCIe Gen/ASPM tweaks or reseating the card**: Cannot override the physical 4-lane PCIe 3.0 trace limit of `0b:04.0`.
- **Swapping e150 and e75 slots**: Would give the e75 Gen4 x16, but would downgrade the **faster 120-core e150** to Gen3 x4 — a net regression for primary workloads.

### Actionable Options (Ranked)

| Option | Target e75 Link | Expected Gain | Cost / Effort | Trade-offs |
| :--- | :--- | :--- | :--- | :--- |
| **1. Keep Current Hardware (Workload Partitioning)** | Gen3 x4 (~3.94 GB/s) | $0 / Immediate | None | Run bandwidth-heavy & primary workloads on **e150 (`tenstorrent/0`)**; use **e75 (`tenstorrent/1`)** for compute-bound resident-weight tasks. Avoid heavy 10GbE traffic during e75 DMA. |
| **2. Swap Motherboard to Bifurcating AM5 Board (x8/x8)** *(e.g., ASUS ProArt X670E/X870E-Creator, MSI MEG X670E Ace, ASRock X670E Taichi)* | **Gen4 x8 (~15.75 GB/s)** | **4× bandwidth** + 1-hop CPU direct + isolated IOMMU | Medium (~$350–$500; **keeps Ryzen 7 7700 & DDR5**) | Splits CPU x16 into **Gen4 x8 (e150) + Gen4 x8 (e75)**. e150 drops from x16 to x8 (~15.75 GB/s), which is still plenty for Grayskull inference while quadrupling e75 bandwidth and removing chipset hops. |
| **3. HEDT / Workstation Platform** *(Threadripper 7000 / EPYC / Xeon W)* | **Gen4 x16 (~31.51 GB/s)** | **8× bandwidth** (full Gen4 x16 on both cards + Gen2 x8 on 10GbE) | High (CPU + Motherboard + RDIMM) | Full uncompromised x16 + x16 + x8 direct-to-CPU topology; eliminates every bottleneck on the system. |
| **4. Bench/Lab Workaround: `M2A_CPU` → PCIe x4 Riser** *(OCuLink / ADT-Link)* | Gen4 x4 (~7.88 GB/s) | **2× bandwidth** + 1-hop CPU direct + isolated IOMMU | Low (~$40–$80) | Uses the 4 idle CPU Gen5 lanes on `M2A_CPU` (trains Gen4 x4). Requires external mounting + PCIe 12V power; still x4 (25% of rated), not clean for enclosed chassis. |

---

## 8. Captured Diagnostic Snapshots

Raw machine outputs captured on `spinoza` on `2026-12-14` are archived alongside this report for verification and diffing after future hardware changes:

- [`snapshots/lspci_tree.txt`](snapshots/lspci_tree.txt) — Full `lspci -tvnn` hierarchical PCIe bus tree
- [`snapshots/lspci_devices.txt`](snapshots/lspci_devices.txt) — `lspci -nnk` device & kernel driver bindings
- [`snapshots/pci_links.txt`](snapshots/pci_links.txt) — Sysfs dump of `current_link_speed/width`, `max_link_speed/width`, driver, and IOMMU group for all PCI devices
- [`snapshots/iommu_groups.txt`](snapshots/iommu_groups.txt) — Complete IOMMU group membership listing
- [`snapshots/tt_smi_snapshot.json`](snapshots/tt_smi_snapshot.json) — Full `tt-smi -s` telemetry, SMBus registers, firmware, and PCIe status JSON

### Quick Re-Verification Commands

```bash
# Inspect Tenstorrent links and their upstream bridges
for bdf in 0000:00:01.1 0000:01:00.0 0000:00:02.1 0000:03:00.0 0000:04:08.0 0000:0a:00.0 0000:0b:04.0 0000:10:00.0; do
  d="/sys/bus/pci/devices/$bdf"
  printf "%-12s cur=%-14s x%-2s | max=%-14s x%-2s\n" \
    "$bdf" "$(cat $d/current_link_speed)" "$(cat $d/current_link_width)" \
    "$(cat $d/max_link_speed)" "$(cat $d/max_link_width)"
done

# Inspect Tenstorrent telemetry & link status
tt-smi -s
```
