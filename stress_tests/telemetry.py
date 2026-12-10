#!/usr/bin/env python3
"""Lock-free kernel sysfs/hwmon telemetry monitor for Tenstorrent Grayskull cards.

Reads directly from /sys/class/tenstorrent/tenstorrent!* and the bound hwmon
interfaces (no ARC/PCIe lock contention with active tt-metal/ttnn workloads).
Includes an automatic thermal safety guard (default cutoff: 72.0 C).
"""

from __future__ import annotations

import csv
import glob
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class DeviceTelemetryPaths:
    device_id: int
    card_type: str
    sysfs_dir: Path
    hwmon_dir: Optional[Path]


def _read_int(path: Optional[Path]) -> Optional[int]:
    if path is None or not path.exists():
        return None
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _read_str(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return "unknown"


def discover_devices() -> List[DeviceTelemetryPaths]:
    devices: List[DeviceTelemetryPaths] = []
    for entry in sorted(glob.glob("/sys/class/tenstorrent/tenstorrent!*")):
        p = Path(entry)
        try:
            dev_id = int(p.name.split("!")[-1])
        except ValueError:
            continue
        card_type = _read_str(p / "tt_card_type")
        hwmons = sorted((p / "device" / "hwmon").glob("hwmon*"))
        hwmon_dir = hwmons[0] if hwmons else None
        devices.append(
            DeviceTelemetryPaths(
                device_id=dev_id,
                card_type=card_type,
                sysfs_dir=p,
                hwmon_dir=hwmon_dir,
            )
        )
    return devices


def sample_device(dev: DeviceTelemetryPaths) -> Dict[str, Optional[float]]:
    temp_mc = _read_int(dev.hwmon_dir / "temp1_input" if dev.hwmon_dir else None)
    power_uw = _read_int(dev.hwmon_dir / "power1_input" if dev.hwmon_dir else None)
    curr_ma = _read_int(dev.hwmon_dir / "curr1_input" if dev.hwmon_dir else None)
    vcore_mv = _read_int(dev.hwmon_dir / "in0_input" if dev.hwmon_dir else None)
    aiclk_mhz = _read_int(dev.sysfs_dir / "tt_aiclk")
    return {
        "device_id": dev.device_id,
        "card_type": dev.card_type,
        "temp_c": round(temp_mc / 1000.0, 3) if temp_mc is not None else None,
        "power_w": round(power_uw / 1_000_000.0, 3) if power_uw is not None else None,
        "current_a": round(curr_ma / 1000.0, 3) if curr_ma is not None else None,
        "vcore_v": round(vcore_mv / 1000.0, 4) if vcore_mv is not None else None,
        "aiclk_mhz": float(aiclk_mhz) if aiclk_mhz is not None else None,
    }


class TelemetryRecorder:
    """Background 4Hz sysfs/hwmon sampler with phase annotations and thermal guard."""

    def __init__(
        self,
        csv_path: Path,
        interval_s: float = 0.25,
        thermal_limit_c: float = 72.0,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.interval_s = interval_s
        self.thermal_limit_c = thermal_limit_c
        self.devices = discover_devices()
        self._phase = "init"
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thermal_tripped = threading.Event()
        self._trip_reason: Optional[str] = None
        self._t0 = time.monotonic()
        self._rows: List[Dict[str, object]] = []
        self._thread: Optional[threading.Thread] = None

    @property
    def thermal_tripped(self) -> bool:
        return self._thermal_tripped.is_set()

    @property
    def trip_reason(self) -> Optional[str]:
        return self._trip_reason

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def current_temps(self) -> Dict[int, float]:
        out: Dict[int, float] = {}
        for dev in self.devices:
            s = sample_device(dev)
            if s["temp_c"] is not None:
                out[dev.device_id] = float(s["temp_c"])
        return out

    def start(self) -> None:
        self._t0 = time.monotonic()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            elapsed = round(time.monotonic() - self._t0, 3)
            with self._lock:
                phase = self._phase
            for dev in self.devices:
                s = sample_device(dev)
                row = {
                    "elapsed_s": elapsed,
                    "phase": phase,
                    **s,
                }
                self._rows.append(row)
                temp = s["temp_c"]
                if temp is not None and temp >= self.thermal_limit_c and not self._thermal_tripped.is_set():
                    self._trip_reason = f"Device {dev.device_id} ({dev.card_type}) reached {temp:.1f} C >= {self.thermal_limit_c:.1f} C"
                    self._thermal_tripped.set()
            self._stop_evt.wait(self.interval_s)

    def stop_and_save(self) -> List[Dict[str, object]]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "elapsed_s",
            "phase",
            "device_id",
            "card_type",
            "temp_c",
            "power_w",
            "current_a",
            "vcore_v",
            "aiclk_mhz",
        ]
        with self.csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self._rows)
        return self._rows


if __name__ == "__main__":
    for d in discover_devices():
        print(sample_device(d))
