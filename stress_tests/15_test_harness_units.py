#!/usr/bin/env python3
"""Test 15: Hardware-free unit and regression tests for the stress-test harness (pytest).

Needs no Tenstorrent hardware and no ttnn. Uses a fake sysfs/hwmon tree in tmp_path, fake ttnn
device objects, and CPU torch. Run with the tt-metal venv, which has pytest, torch and matplotlib:

    ../repos/tt-metal/python_env/bin/python -m pytest 15_test_harness_units.py -v

Two kinds of test:
  * plain tests       - behaviour that must stay correct (audit-1, audit-2, and data-freshness guards).
  * xfail(strict=True) - reserved for known open bugs (currently none; all audit2.md bugs are fixed).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stress_common  # noqa: E402
import telemetry  # noqa: E402
from telemetry import DeviceTelemetryPaths, TelemetryRecorder  # noqa: E402


# ----------------------------------------------------------------------------- fixtures
def make_fake_device(root: Path, dev_id: int, card: str, temp_c: float | None = 40.0, power_w: float = 20.0) -> DeviceTelemetryPaths:
    sysfs = root / f"tenstorrent!{dev_id}"
    hw = sysfs / "device" / "hwmon" / "hwmon0"
    hw.mkdir(parents=True)
    (sysfs / "tt_card_type").write_text(card + "\n")
    (sysfs / "tt_aiclk").write_text("1000\n")
    if temp_c is not None:
        (hw / "temp1_input").write_text(f"{int(temp_c * 1000)}\n")
    (hw / "power1_input").write_text(f"{int(power_w * 1_000_000)}\n")
    (hw / "curr1_input").write_text("20000\n")
    (hw / "in0_input").write_text("740\n")
    return DeviceTelemetryPaths(device_id=dev_id, card_type=card, sysfs_dir=sysfs, hwmon_dir=hw)


def set_temp(dev: DeviceTelemetryPaths, temp_c: float) -> None:
    (dev.hwmon_dir / "temp1_input").write_text(f"{int(temp_c * 1000)}\n")


@pytest.fixture
def fake_devices(tmp_path, monkeypatch):
    devs = [make_fake_device(tmp_path, 0, "e150", 35.0), make_fake_device(tmp_path, 1, "e75", 55.0)]
    monkeypatch.setattr(telemetry, "discover_devices", lambda: list(devs))
    monkeypatch.setattr(stress_common, "discover_devices", lambda: list(devs))
    return devs


def make_rec(tmp_path, **kw) -> TelemetryRecorder:
    kw.setdefault("interval_s", 0.02)
    kw.setdefault("hard_exit_grace_s", 0.0)  # never SIGINT the pytest process
    return TelemetryRecorder(tmp_path / "tel.csv", **kw)


def wait_for(pred, timeout=2.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


# ----------------------------------------------------------------------------- telemetry
def test_sample_device_units(fake_devices):
    s = telemetry.sample_device(fake_devices[0])
    assert s["temp_c"] == 35.0 and s["power_w"] == 20.0 and s["current_a"] == 20.0
    assert s["vcore_v"] == 0.74 and s["aiclk_mhz"] == 1000.0


def test_start_fails_closed_without_temperature(tmp_path, monkeypatch):
    dev = make_fake_device(tmp_path, 0, "e150", temp_c=None)
    monkeypatch.setattr(telemetry, "discover_devices", lambda: [dev])
    with pytest.raises(RuntimeError, match="unreadable"):
        make_rec(tmp_path).start()


def test_start_fails_with_no_devices(tmp_path, monkeypatch):
    monkeypatch.setattr(telemetry, "discover_devices", lambda: [])
    with pytest.raises(RuntimeError):
        make_rec(tmp_path).start()


def test_trip_at_soft_limit(tmp_path, fake_devices):
    rec = make_rec(tmp_path, thermal_limit_c=72.0)
    rec.start()
    try:
        assert not rec.thermal_tripped
        set_temp(fake_devices[0], 72.5)
        assert wait_for(lambda: rec.thermal_tripped)
        assert "Device 0" in rec.trip_reason
        with pytest.raises(stress_common.ThermalAbort):
            stress_common.check_guard(rec)
    finally:
        rec.stop_and_save()


def test_lost_temperature_trips_after_streak(tmp_path, fake_devices):
    rec = make_rec(tmp_path, max_consecutive_none=3)
    rec.start()
    try:
        (fake_devices[1].hwmon_dir / "temp1_input").unlink()
        assert wait_for(lambda: rec.thermal_tripped)
        assert "fail-closed" in rec.trip_reason
    finally:
        rec.stop_and_save()


def test_watch_restricts_soft_trip(tmp_path, fake_devices):
    rec = make_rec(tmp_path, thermal_limit_c=72.0)
    rec.set_watch_devices([0])
    rec.start()
    try:
        set_temp(fake_devices[1], 73.0)  # unwatched card above the soft limit
        time.sleep(0.2)
        assert not rec.thermal_tripped
    finally:
        rec.stop_and_save()


def test_unwatched_card_still_has_hard_limit(tmp_path, fake_devices):
    rec = make_rec(tmp_path, thermal_limit_c=72.0)
    rec.set_watch_devices([0])
    rec.start()
    try:
        set_temp(fake_devices[1], 80.0)  # above the 75 C hardware throttle point
        assert wait_for(lambda: rec.thermal_tripped, timeout=1.0)
    finally:
        rec.stop_and_save()


def test_csv_written_with_all_fields(tmp_path, fake_devices):
    rec = make_rec(tmp_path)
    rec.start()
    time.sleep(0.1)
    rows = rec.stop_and_save()
    assert rows and (tmp_path / "tel.csv").exists()
    header = (tmp_path / "tel.csv").read_text().splitlines()[0].split(",")
    assert header == ["elapsed_s", "phase", "device_id", "card_type", "temp_c", "power_w", "current_a", "vcore_v", "aiclk_mhz"]


def test_discover_devices_numeric_sort(tmp_path, monkeypatch):
    for i in (10, 2, 1):
        (tmp_path / f"tenstorrent!{i}").mkdir()
        (tmp_path / f"tenstorrent!{i}" / "tt_card_type").write_text("e150")
    monkeypatch.setattr(telemetry.glob, "glob", lambda pat: [str(p) for p in tmp_path.glob("tenstorrent!*")])
    assert [d.device_id for d in telemetry.discover_devices()] == [1, 2, 10]


class _Grid:
    def __init__(self, x, y):
        self.x, self.y = x, y


class _FakeDev:
    def __init__(self, x, y):
        self._g = _Grid(x, y)

    def compute_with_storage_grid_size(self):
        return self._g


def test_verify_device_mapping_accepts_correct(fake_devices):
    assert telemetry.verify_device_mapping({0: _FakeDev(12, 9), 1: _FakeDev(11, 8)}) == {0: "e150", 1: "e75"}


def test_verify_device_mapping_rejects_swap(fake_devices):
    with pytest.raises(RuntimeError, match="mismatch"):
        telemetry.verify_device_mapping({0: _FakeDev(11, 8), 1: _FakeDev(12, 9)})


def test_verify_device_mapping_rejects_unknown_card(tmp_path, monkeypatch):
    dev = make_fake_device(tmp_path, 0, "E150-rev2")
    monkeypatch.setattr(telemetry, "discover_devices", lambda: [dev])
    with pytest.raises(RuntimeError):
        telemetry.verify_device_mapping({0: _FakeDev(11, 8)})


# ----------------------------------------------------------------------------- stress_common
def test_summarize():
    assert stress_common.summarize([]) == {"n": 0}
    s = stress_common.summarize([1.0, 2.0, 3.0, 10.0])
    assert s["n"] == 4 and s["median"] == 2.5 and s["min"] == 1.0 and s["max"] == 10.0


def test_window_mean_filters_device_window_and_none():
    rows = [
        {"device_id": 0, "elapsed_s": 1.0, "power_w": 10.0},
        {"device_id": 0, "elapsed_s": 2.0, "power_w": None},
        {"device_id": 0, "elapsed_s": 3.0, "power_w": 30.0},
        {"device_id": 1, "elapsed_s": 2.0, "power_w": 99.0},
        {"device_id": 0, "elapsed_s": 9.0, "power_w": 99.0},
    ]
    assert stress_common.window_mean(rows, 0, "power_w", 0.5, 3.5) == 20.0
    assert stress_common.window_mean(rows, 0, "power_w", 4.0, 5.0) is None


class _TempRec:
    thermal_tripped = False
    trip_reason = None

    def __init__(self, temps):
        self._t = temps

    def current_temps(self):
        return dict(self._t)


def test_wait_until_below_per_device_returns_fast():
    rec = _TempRec({0: 30.0, 1: 65.0})
    t0 = time.monotonic()
    stress_common.wait_until_below(rec, 55.0, timeout_s=1.0, poll_s=0.05, device_id=0)
    assert time.monotonic() - t0 < 0.3


def test_wait_until_below_all_devices_waits_for_hottest():
    rec = _TempRec({0: 30.0, 1: 65.0})
    t0 = time.monotonic()
    stress_common.wait_until_below(rec, 55.0, timeout_s=0.4, poll_s=0.05)
    assert time.monotonic() - t0 >= 0.35  # times out: documents the Test 08 cost (audit2 #10)


def test_wait_until_below_reports_reached_flag():
    rec = _TempRec({0: 65.0})
    res = stress_common.wait_until_below(rec, 55.0, timeout_s=0.1, poll_s=0.05)
    assert isinstance(res, tuple) and res[1] is False


def test_environment_does_not_fabricate_ttnn_version(monkeypatch, fake_devices):
    monkeypatch.setitem(sys.modules, "ttnn", types.ModuleType("ttnn"))
    assert stress_common.environment()["ttnn_version"] is None


def test_environment_records_dirty_tree(fake_devices):
    env = stress_common.environment()
    assert "git_dirty" in env or "git_diff_sha256" in env


def test_environment_records_pcie_links(fake_devices):
    for dev in fake_devices:
        (dev.sysfs_dir / "device" / "current_link_width").write_text("4\n")
    links = stress_common.pcie_link_info()
    assert [l["current_link_width"] for l in links] == ["4", "4"]


# ----------------------------------------------------------------------------- source lints
REPEAT_RNG_BUG = re.compile(r"for\s+_\s+in\s+range\([^)]*\)\s+for\s+\w+\s+in\s+random\.Random\(")


@pytest.mark.parametrize("script", ["03_precision_fidelity_pareto.py"])
def test_rng_created_once_ok(script):
    assert not REPEAT_RNG_BUG.search((HERE / script).read_text())


@pytest.mark.parametrize(
    "script",
    ["05_dual_card_heterogeneous_pipeline.py", "08_free_running_dual_scaling.py", "09_overlapped_pipeline.py", "10_idle_floor_and_marginal_efficiency.py"],
)
def test_rng_created_once_open_bugs(script):
    assert not REPEAT_RNG_BUG.search((HERE / script).read_text())


@pytest.mark.parametrize("script", sorted(p.name for p in HERE.glob("[01][0-9]_*.py") if p.name != Path(__file__).name))
def test_scripts_compile(script):
    compile((HERE / script).read_text(), script, "exec")


# ----------------------------------------------------------------------------- numerics (CPU torch)
def test_sdc_alternating_pattern_is_nondegenerate(monkeypatch):
    torch = pytest.importorskip("torch")
    if "ttnn" not in sys.modules:
        monkeypatch.setitem(sys.modules, "ttnn", types.ModuleType("ttnn"))
    import importlib.util

    spec = importlib.util.spec_from_file_location("exp04_pat", HERE / "04_thermal_sdc_determinism.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for n in (64, 256):
        z_zero = mod.mlp_reference(
            torch.zeros((n, n), dtype=torch.bfloat16),
            torch.zeros((n, n), dtype=torch.bfloat16),
            torch.zeros((n, n), dtype=torch.bfloat16),
        )[1].to(torch.bfloat16)
        zero_sha = mod.tensor_sha256(z_zero)
        pats = mod.build_test_patterns(n)
        seen_shas = set()
        for name, (x, w1, w2) in pats.items():
            assert (x.float() @ w1.float()).abs().max().item() > 0, f"pattern {name} produced zero h1 at n={n}"
            y_ref, z_ref = mod.mlp_reference(x, w1, w2)
            assert y_ref.abs().max().item() > 1e-2, f"pattern {name} cancelled to zero after w2 at n={n}"
            z_bf16 = z_ref.to(torch.bfloat16)
            uniq = int(torch.unique(z_bf16).numel())
            std = float(z_bf16.float().std().item())
            sha = mod.tensor_sha256(z_bf16)
            assert uniq >= 100, f"pattern {name} final output has too few unique values ({uniq}) at n={n}"
            assert std > 1e-2, f"pattern {name} final output is nearly constant (std={std}) at n={n}"
            assert sha != zero_sha, f"pattern {name} collapsed to all-zeros pipeline hash at n={n}"
            assert sha not in seen_shas, f"pattern {name} collided with another pattern at n={n}"
            seen_shas.add(sha)


def test_sha256_is_bit_sensitive(monkeypatch):
    torch = pytest.importorskip("torch")
    if "ttnn" not in sys.modules:  # 04 imports ttnn at module load; stub it only for this test
        monkeypatch.setitem(sys.modules, "ttnn", types.ModuleType("ttnn"))
    import importlib.util

    spec = importlib.util.spec_from_file_location("exp04", HERE / "04_thermal_sdc_determinism.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t = torch.randn(32, 32, dtype=torch.bfloat16)
    u = t.clone()
    u.view(torch.int16)[0, 0] ^= 1  # flip one mantissa LSB
    assert mod.tensor_sha256(t) == mod.tensor_sha256(t.clone())
    assert mod.tensor_sha256(t) != mod.tensor_sha256(u)


# ----------------------------------------------------------------------------- data / plots
SCRIPT_TO_DATA = [
    ("01_sustained_thermal_stress.py", "01_thermal_stress_summary.json"),
    ("02_pcie_roofline_asymmetry.py", "02_pcie_roofline_results.json"),
    ("03_precision_fidelity_pareto.py", "03_precision_pareto_results.json"),
    ("04_thermal_sdc_determinism.py", "04_sdc_determinism_results.json"),
    ("05_dual_card_heterogeneous_pipeline.py", "05_dual_pipeline_results.json"),
    ("06_pcie_layout_isolation.py", "06_pcie_layout_results.json"),
    ("07_accuracy_confound_isolation.py", "07_accuracy_isolation_results.json"),
    ("08_free_running_dual_scaling.py", "08_free_running_scaling_results.json"),
    ("09_overlapped_pipeline.py", "09_overlapped_pipeline_results.json"),
    ("10_idle_floor_and_marginal_efficiency.py", "10_marginal_efficiency_results.json"),
    ("11_gemm_timing_validation.py", "11_gemm_timing_validation_results.json"),
    ("12_telemetry_gil_starvation.py", "12_telemetry_starvation_results.json"),
    ("13_idle_floor_hysteresis.py", "13_idle_floor_hysteresis_results.json"),
    ("14_multiprocess_dual_scaling.py", "14_multiprocess_scaling_results.json"),
]

CURRENT_SCHEMA = {
    "03_precision_pareto_results.json": lambda d: "environment" in d and "tflops_stats" in d["cards"][0]["entries"][0] and "max_window_mean_temp_c" in d["cards"][0]["entries"][0],
    "04_sdc_determinism_results.json": lambda d: "environment" in d and "pattern_checks" in d["cards"][0],
    "05_dual_pipeline_results.json": lambda d: "environment" in d and "stage1_compute_ms" in d["pipelines"][0],
}


def _effective_timestamp(path: Path) -> float:
    """Return file mtime if modified/untracked in git, else its last git commit unix timestamp."""
    status = subprocess.run(
        ["git", "-C", str(HERE.parent), "status", "--porcelain", "--", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if status:
        return path.stat().st_mtime
    out = subprocess.run(
        ["git", "-C", str(HERE.parent), "log", "-1", "--format=%ct", "--", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out, f"No git history found for {path}"
    return float(out)


@pytest.mark.parametrize("script,data_fname", SCRIPT_TO_DATA)
def test_committed_data_not_older_than_script(script, data_fname):
    """Ensure every experiment's dataset was produced by (or after) its script's latest code commit."""
    script_ts = _effective_timestamp(HERE / script)
    data_ts = _effective_timestamp(HERE / "data" / data_fname)
    assert data_ts >= script_ts, (
        f"Stale data: {data_fname} (ts={data_ts:.0f}) predates latest commit of {script} (ts={script_ts:.0f})"
    )


def test_committed_04_patterns_are_nondegenerate():
    """Verify Experiment 04 committed data uses non-degenerate patterns with rich, pairwise-distinct outputs."""
    d = json.loads((HERE / "data" / "04_sdc_determinism_results.json").read_text())
    expected_patterns = {"gaussian", "checkerboard", "walking_exponents"}
    degenerate_zero_hash = "8d18c6fc33e3c1e0"  # constant sin(0)+0.1*exp(0)=0.1 hash for N=1024 bf16
    per_card_hashes = []
    for card in d["cards"]:
        checks = card["pattern_checks"]
        assert set(checks.keys()) == expected_patterns
        hashes = []
        for pname, info in checks.items():
            assert info["output_max_abs"] > 0, f"{card['card_type']} pattern {pname} collapsed to zero"
            assert info.get("output_unique_bf16", 0) >= 100, (
                f"{card['card_type']} pattern {pname} output has too few unique bf16 values: {info}"
            )
            assert (info.get("output_std") or 0.0) > 1e-2, (
                f"{card['card_type']} pattern {pname} output is nearly constant: {info}"
            )
            assert info["sha256_prefix"] != degenerate_zero_hash, (
                f"{card['card_type']} pattern {pname} produced the degenerate constant-0.1 hash"
            )
            assert info["nan_or_inf"] is False
            hashes.append(info["sha256_prefix"])
        assert len(set(hashes)) == len(hashes), f"Duplicate pattern SHA-256 hashes on {card['card_type']}: {checks}"
        per_card_hashes.append({k: v["sha256_prefix"] for k, v in checks.items()})
    if len(per_card_hashes) >= 2:
        assert per_card_hashes[0] == per_card_hashes[1], "Cross-card pattern hashes diverged"


@pytest.mark.parametrize("fname", ["01_thermal_stress_summary.json", "02_pcie_roofline_results.json"])
def test_regenerated_data_has_provenance(fname):
    d = json.loads((HERE / "data" / fname).read_text())
    assert d.get("aborted") is None and "environment" in d


@pytest.mark.parametrize("fname", sorted(CURRENT_SCHEMA))
def test_committed_data_is_current_schema(fname):
    d = json.loads((HERE / "data" / fname).read_text())
    assert CURRENT_SCHEMA[fname](d)


def test_plot_results_renders_committed_data(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import plot_results

    monkeypatch.setattr(plot_results, "PLOTS_DIR", tmp_path)
    assert plot_results.main() == 0
    assert len(list(tmp_path.glob("*.png"))) >= 5


def test_no_real_hardware_touched():
    """Guard rail: this module must never import ttnn for real."""
    m = sys.modules.get("ttnn")
    assert m is None or not hasattr(m, "CreateDevices")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
