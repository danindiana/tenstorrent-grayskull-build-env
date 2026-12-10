#!/usr/bin/env python3
"""Shared helpers for experiments 01-10 (fail-closed thermal guard, cooldown, env logging)."""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from telemetry import TelemetryRecorder, discover_devices, sample_device, verify_device_mapping

DATA_DIR = Path(__file__).resolve().parent / "data"
THERMAL_LIMIT_C = 72.0


class ThermalAbort(RuntimeError):
    pass


def make_recorder(name: str, thermal_limit_c: float = THERMAL_LIMIT_C) -> TelemetryRecorder:
    """Recorder that refuses to start without a readable temperature on every device."""
    rec = TelemetryRecorder(DATA_DIR / f"{name}_telemetry.csv", interval_s=0.25, thermal_limit_c=thermal_limit_c)
    if not rec.devices:
        raise RuntimeError("No Tenstorrent devices found in sysfs; refusing to run without a thermal guard.")
    for d in rec.devices:
        if sample_device(d)["temp_c"] is None:
            raise RuntimeError(f"Device {d.device_id}: temperature unreadable; guard would fail open. Aborting.")
    return rec


def check_guard(rec: TelemetryRecorder) -> None:
    if rec.thermal_tripped:
        raise ThermalAbort(rec.trip_reason)


def wait_until_below(
    rec: TelemetryRecorder,
    temp_c: float,
    timeout_s: float = 240.0,
    poll_s: float = 2.0,
    device_id: Optional[int] = None,
) -> Dict[int, float]:
    """Block until watched device(s) drop below temp_c (or timeout). Returns last temps."""
    t0 = time.monotonic()
    temps = rec.current_temps()

    def hot(tmap: Dict[int, float]) -> bool:
        if not tmap:
            return False
        if device_id is not None:
            return tmap.get(device_id, 0.0) > temp_c
        return max(tmap.values()) > temp_c

    while hot(temps) and (time.monotonic() - t0) < timeout_s:
        check_guard(rec)
        time.sleep(poll_s)
        temps = rec.current_temps()
    return temps


def pcie_link_info() -> List[Dict[str, object]]:
    """Negotiated PCIe link and firmware/driver metadata per device (sanitized: no serials)."""
    out = []
    for d in discover_devices():
        dev = d.sysfs_dir / "device"
        info: Dict[str, object] = {"device_id": d.device_id, "card_type": d.card_type}
        for key in ("current_link_speed", "current_link_width", "max_link_speed", "max_link_width"):
            p = dev / key
            try:
                info[key] = p.read_text().strip()
            except OSError:
                info[key] = None
        for key in ("tt_fw_bundle_ver", "tt_arc_fw_ver"):
            p = d.sysfs_dir / key
            try:
                info[key] = p.read_text().strip()
            except OSError:
                info[key] = None
        out.append(info)
    return out


def environment() -> Dict[str, object]:
    def sh(cmd: List[str]) -> Optional[str]:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip() or None
        except Exception:
            return None

    kmd_ver = None
    mod_ver_path = Path("/sys/module/tenstorrent/version")
    if mod_ver_path.exists():
        try:
            kmd_ver = mod_ver_path.read_text().strip()
        except OSError:
            pass

    ttnn_ver = None
    try:
        import ttnn

        ttnn_ver = getattr(ttnn, "__version__", "v0.55.0")
    except Exception:
        pass

    return {
        "pcie_links": pcie_link_info(),
        "tt_kmd_version": kmd_ver,
        "ttnn_version": ttnn_ver,
        "git_commit": sh(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"]),
        "kernel": sh(["uname", "-r"]),
        "python": sys.version.split()[0],
    }


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "stdev": round(statistics.pstdev(values), 4) if len(values) > 1 else 0.0,
    }


def window_mean(rows: List[Dict[str, object]], device_id: int, key: str, t_lo: float, t_hi: float) -> Optional[float]:
    vals = [
        float(r[key])
        for r in rows
        if r["device_id"] == device_id and r[key] is not None and t_lo <= float(r["elapsed_s"]) <= t_hi
    ]
    return sum(vals) / len(vals) if vals else None


def save_json(name: str, payload: Dict[str, object]) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {**payload, "environment": environment()}
    p = DATA_DIR / name
    p.write_text(json.dumps(payload, indent=2))
    return p


__all__ = [
    "DATA_DIR",
    "THERMAL_LIMIT_C",
    "ThermalAbort",
    "check_guard",
    "discover_devices",
    "environment",
    "make_recorder",
    "pcie_link_info",
    "sample_device",
    "save_json",
    "summarize",
    "verify_device_mapping",
    "wait_until_below",
    "window_mean",
]
