#!/usr/bin/env python3
"""Shared helpers for experiments 01-14 (fail-closed thermal guard, cooldown, provenance)."""

from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from telemetry import (
    ProcessTelemetryRecorder,
    TelemetryRecorder,
    compute_sampling_health,
    discover_devices,
    sample_device,
    verify_device_mapping,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
THERMAL_LIMIT_C = 72.0
HARD_LIMIT_C = 75.0


class ThermalAbort(RuntimeError):
    pass


def make_recorder(
    name: str,
    thermal_limit_c: float = THERMAL_LIMIT_C,
    use_process: bool = False,
):
    """Create a fail-closed telemetry recorder (validation runs in start(), audit2 #22)."""
    cls = ProcessTelemetryRecorder if use_process else TelemetryRecorder
    return cls(
        DATA_DIR / f"{name}_telemetry.csv",
        interval_s=0.25,
        thermal_limit_c=thermal_limit_c,
        hard_limit_c=HARD_LIMIT_C,
    )


def check_guard(rec) -> None:
    if rec.thermal_tripped:
        raise ThermalAbort(rec.trip_reason)


def wait_until_below(
    rec,
    temp_c: float,
    timeout_s: float = 240.0,
    poll_s: float = 2.0,
    device_id: Optional[int] = None,
) -> Tuple[Dict[int, float], bool]:
    """Block until watched device(s) drop below temp_c (or timeout).

    Returns (last_temps, reached) per audit2 #10.
    """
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
    return temps, (not hot(temps))


def pcie_link_info() -> List[Dict[str, object]]:
    """Negotiated PCIe link and firmware metadata per device (sanitized: no serials)."""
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
    """Record honest provenance: real ttnn.__version__ (None if unset), git dirty state & diff hash."""
    repo_dir = str(Path(__file__).resolve().parent)

    def sh(cmd: List[str]) -> Optional[str]:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None

    kmd_ver = None
    mod_ver_path = Path("/sys/module/tenstorrent/version")
    if mod_ver_path.exists():
        try:
            kmd_ver = mod_ver_path.read_text().strip()
        except OSError:
            pass

    ttnn_mod = sys.modules.get("ttnn")
    ttnn_ver = getattr(ttnn_mod, "__version__", None) if ttnn_mod is not None else None

    porcelain = sh(["git", "-C", repo_dir, "status", "--porcelain"])
    git_dirty = bool(porcelain) if porcelain is not None else None
    diff_sha256 = None
    if git_dirty:
        diff_txt = sh(["git", "-C", repo_dir, "diff"])
        if diff_txt:
            diff_sha256 = hashlib.sha256(diff_txt.encode("utf-8", errors="replace")).hexdigest()[:16]

    return {
        "pcie_links": pcie_link_info(),
        "tt_kmd_version": kmd_ver,
        "ttnn_version": ttnn_ver,
        "git_commit": sh(["git", "-C", repo_dir, "rev-parse", "--short", "HEAD"]),
        "git_dirty": git_dirty,
        "git_diff_sha256": diff_sha256,
        "kernel": sh(["uname", "-r"]),
        "python": sys.version.split()[0],
    }


def summarize(values: List[Optional[float]]) -> Dict[str, float]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"n": 0}
    return {
        "n": len(clean),
        "median": round(statistics.median(clean), 4),
        "min": round(min(clean), 4),
        "max": round(max(clean), 4),
        "stdev": round(statistics.pstdev(clean), 4) if len(clean) > 1 else 0.0,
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
    "HARD_LIMIT_C",
    "THERMAL_LIMIT_C",
    "ThermalAbort",
    "ProcessTelemetryRecorder",
    "TelemetryRecorder",
    "check_guard",
    "compute_sampling_health",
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
