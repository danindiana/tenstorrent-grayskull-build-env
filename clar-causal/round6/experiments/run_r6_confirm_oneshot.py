"""CLAR-Causal Round 6 — One-Shot Untouched Confirmation Launcher.

Verifies SHA-256 integrity of ALL 17 frozen production files in `implementation_manifest_r6.json`
and verifies `results/r6_suite_val.json` exists (Audit Pass-2 Gate #1) BEFORE unlocking confirmation
in-memory and executing the one-shot untouched `confirm` split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROUND6_DIR = Path(__file__).resolve().parent.parent
if str(ROUND6_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND6_DIR))

from protocols import seed_guard_r6
from protocols.seed_guard_r6 import verify_manifest_integrity


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["suite", "hardware"], default="suite")
    args = ap.parse_args()

    manifest_path = ROUND6_DIR / "protocols" / "implementation_manifest_r6.json"
    proto_path = ROUND6_DIR / "protocols" / "protocol_r6_confirm.json"
    val_path = ROUND6_DIR / "results" / "r6_suite_val.json"

    if not manifest_path.exists() or not proto_path.exists():
        raise RuntimeError("Confirmation blocked: frozen protocol/manifest missing.")
    if args.mode == "suite" and not val_path.exists():
        raise RuntimeError("Confirmation blocked (Audit Gate #1): r6_suite_val.json must exist first.")

    # Verify 100% SHA-256 integrity of every frozen production module
    verify_manifest_integrity(manifest_path)
    print(f"[CONFIRM] Verified 100% SHA-256 integrity of {manifest_path}", flush=True)

    # Unlock in-memory ONLY after manifest verification (leaving seed_guard_r6.py locked on disk!)
    seed_guard_r6.CONFIRM_UNLOCKED = True

    if args.mode == "suite":
        from experiments.run_r6_suite import run_full_suite

        out_path = ROUND6_DIR / "results" / "r6_suite_confirm.json"
        if out_path.exists():
            raise RuntimeError(f"One-shot confirmation already executed: {out_path} exists!")
        run_full_suite("confirm")
    else:
        from hardware.behavioral_fidelity_r6 import run_r6_07_behavioral_fidelity

        out_path = ROUND6_DIR / "results" / "r6_07_behavioral_fidelity_confirm.json"
        if out_path.exists():
            raise RuntimeError(f"One-shot hardware confirmation already executed: {out_path} exists!")
        proto = json.loads(proto_path.read_text())
        res = run_r6_07_behavioral_fidelity(split="confirm", seeds=proto["confirm_hardware_seeds"])
        out_path.write_text(json.dumps(res, indent=2))
        print(f"[CONFIRM] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
