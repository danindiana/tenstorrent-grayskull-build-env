# Hardware, Driver, and Firmware Inventory

Captured on `2026-12-10` on an x86_64 Linux workstation (`Ubuntu 22.04.5 LTS`, kernel `6.8.0-149-generic`, 16 CPU cores, 64 GB RAM).

---

## Detected Tenstorrent Cards

Both cards share PCI Vendor/Device ID **`1e52:faca`** (Grayskull ASIC) and differ by Subsystem ID (`0003` = e150, `0007` = e75).

| Property | Device 0 (`/dev/tenstorrent/0`) | Device 1 (`/dev/tenstorrent/1`) |
|---|---|---|
| **Board Model** | **Grayskull e150** | **Grayskull e75** |
| **PCI Bus ID** | `0000:01:00.0` | `0000:10:00.0` |
| **PCI Device / Subsystem** | `1e52:faca` / `1e52:0003` | `1e52:faca` / `1e52:0007` |
| **BAR0 MMIO Region** | 512M, 64-bit prefetchable | 512M, 64-bit prefetchable |
| **PCIe Link** | **Gen4 x16** | **Gen3 x4** (chipset-routed slot) |
| **Board Serial** | `<redacted>` | `<redacted>` |
| **Tensix Worker Grid (`ttnn`)** | `12x9` (**108** worker cores; 120 physical) | `11x8` (**88** worker cores; 96 physical) |
| **DRAM Status & Speed** | Trained (`true`), `3700 MHz` | Trained (`true`), `3200 MHz` |
| **AICLK (Idle / Fmax)** | `250 MHz` / `1202 MHz` | `250 MHz` / `1000 MHz` |
| **ARCCLK / AXICLK** | `540 MHz` / `900 MHz` | `540 MHz` / `900 MHz` |
| **Idle Telemetry** | `0.74 V`, `12.0 A`, `9.0 W`, `27.7 °C` | `0.74 V`, `12.0 A`, `9.0 W`, `35.6 °C` |
| **Power / Thermal Limits** | `170 W` TDP / `300 A` TDC / `75 °C` (`83 °C` trip) | `56 W` TDP / `170 A` TDC / `75 °C` (`83 °C` trip) |
| **Firmware Bundle** | `80.17.0.0` | `80.17.0.0` |
| **ARC / CM Firmware** | `1.7.0.0` (date `2024-05-01`) | `1.7.0.0` (date `2024-05-01`) |
| **TT-Flash Boot Version** | `0.3.2.0` | `0.3.2.0` |

---

## Kernel Driver (TT-KMD) & Permissions

- **Module:** `/lib/modules/6.8.0-149-generic/updates/dkms/tenstorrent.ko`
- **Version:** `1.33` (installed via DKMS, Secure-Boot signed with `PKCS#7` / `sha512`)
- **Device Nodes:** `/dev/tenstorrent/0`, `/dev/tenstorrent/1` (`crw-rw---- root:tenstorrent`)
- **User Group Membership:** User must belong to the `tenstorrent` group (`sudo usermod -aG tenstorrent "$USER"`).
- **Action Taken:** Preserved the active Secure-Boot-signed DKMS driver untouched; cloned `tt-kmd` tag `ttkmd-1.33` into `repos/tt-kmd` as a matching source archive.
- **Warning:** Do **not** upgrade `tt-kmd` to `>= 2.2.0`, as Grayskull support was deprecated/dropped in the `2.x` series.

---

## Hugepages Configuration

- **Systemd Service:** `tenstorrent-hugepages.service` (`/opt/tenstorrent/bin/hugepages-setup.sh`) enabled at boot.
- **1 GB Hugepages:** `2` allocated (`2` free), mounted on `/dev/hugepages-1G` (`mode=777`).
- **2 MB Hugepages:** `2048` allocated (`2048` free = 4 GB), mounted on `/dev/hugepages`.
- **Runtime Note:** During `tt-metal` initialization, UMD prints:
  `NumHostMemChannels: 1 used for device_id: 0xfaca less than target: 2. Increase Number of Hugepages.`
  Basic and medium workloads run fine with 2× 1G hugepages (1 per card). For heavy multi-channel host-DMA workloads across both cards, allocate 4× 1G hugepages at runtime:
  ```bash
  echo 4 | sudo tee /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
  ```

---

## Firmware Notes & Safety

- Both cards are running **`fw_pack-80.17.0.0.fwbundle`** (combined Grayskull/Wormhole/Blackhole bundle; ARC FW `1.7.0.0`), verified working with `tt-kmd 1.33` and `tt-metal v0.55.0`.
- A local copy of `tt-firmware` at tag **`v80.17.0.0`** is cloned in `repos/tt-firmware/`.
- **Do NOT flash `v80.18.x` or newer `v19.x` firmware** onto Grayskull cards. If a recovery re-flash of `80.17.0.0` is ever needed, use the pinned `tt-flash 3.4.3` from `tools-venv`:
  ```bash
  source env.sh
  tt-flash --fw-tar "${TT_FIRMWARE_DIR}/fw_pack-80.17.0.0.fwbundle" --force
  ```
