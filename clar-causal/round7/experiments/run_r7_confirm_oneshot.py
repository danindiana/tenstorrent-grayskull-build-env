"""SHA-256 verified one-shot confirmation runner for CLAR-Causal Round 7.

Refuses execution unless:
  1. protocols/implementation_manifest_r7.json exists and 100% SHA-256 matches disk.
  2. protocols/protocol_r7_confirm.json has audit_verdict in {PASS, PASS_WITH_LIMITATIONS}.
  3. Unlocks CONFIRM_UNLOCKED strictly in-memory via unlock_confirm_for_oneshot().
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROUND7_ROOT = Path(__file__).resolve().parent.parent
if str(ROUND7_ROOT) not in sys.path:
    sys.path.insert(0, str(ROUND7_ROOT))

from experiments.run_r7_suite import run_core_suite
from hardware.heterogeneous_r7 import run_heterogeneous_topologies_live, run_live_e150_workflows_and_long_context
from protocols.freeze_r7_protocol import verify_manifest_integrity
from protocols.seed_guard_r7 import unlock_confirm_for_oneshot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("core", "live", "hardware", "all"), default="all")
    args = ap.parse_args()

    manifest_path = ROUND7_ROOT / "protocols/implementation_manifest_r7.json"
    prot_path = ROUND7_ROOT / "protocols/protocol_r7_confirm.json"
    if not manifest_path.exists() or not prot_path.exists():
        raise RuntimeError("Frozen Round 7 manifest/protocol missing; complete adversarial audit & freeze first!")

    prot = json.loads(prot_path.read_text(encoding="utf-8"))
    if prot.get("audit_verdict") not in {"PASS", "PASS_WITH_LIMITATIONS"}:
        raise RuntimeError(f"Audit verdict {prot.get('audit_verdict')!r} blocks confirmation!")

    files = verify_manifest_integrity(manifest_path)
    print(f"[R7-CONFIRM] Verified 100% SHA-256 integrity of {len(files)} frozen modules ({prot['protocol_id']}).")

    with unlock_confirm_for_oneshot(manifest_verified=True):
        if args.mode in {"core", "all"}:
            res_core = run_core_suite("confirm", allow_confirm=True)
            print(f"[R7-CONFIRM] Core suite saved -> results/r7_core_confirm.json ({res_core['elapsed_seconds']}s)")

        if args.mode in {"live", "all"}:
            res_live = run_live_e150_workflows_and_long_context("confirm", allow_confirm=True)
            out_live = ROUND7_ROOT / "results/r7_live_e150_confirm.json"
            out_live.write_text(json.dumps(res_live, indent=2) + "\n", encoding="utf-8")
            print(f"[R7-CONFIRM] Live e150 workflows + 4K..40K long-context saved -> {out_live}")

        if args.mode in {"hardware", "all"}:
            res_hw = run_heterogeneous_topologies_live("confirm", allow_confirm=True)
            out_hw = ROUND7_ROOT / "results/r7_hardware_topologies_confirm.json"
            out_hw.write_text(json.dumps(res_hw, indent=2) + "\n", encoding="utf-8")
            print(f"[R7-CONFIRM] Live e150+e75 topologies saved -> {out_hw}")


if __name__ == "__main__":
    main()
