"""Freeze Round 7 SHA-256 implementation manifest, chronology, and protocol."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROUND7_ROOT = Path(__file__).resolve().parent.parent

FROZEN_MODULES: tuple[str, ...] = (
    "protocols/seed_guard_r7.py",
    "protocols/freeze_r7_protocol.py",
    "evaluators/immutable_verifier_r7.py",
    "persistence/strategic_store.py",
    "world_models/prospective_models.py",
    "procedures/procedure_library.py",
    "credit/three_credit.py",
    "search/planners.py",
    "repair/plan_repair.py",
    "executive/event_executive.py",
    "planner/clar_plan.py",
    "hermes/hermes_bridge_r7.py",
    "environments/planning_benchmarks.py",
    "environments/live_agent_workflows.py",
    "baselines/planning_baselines.py",
    "reference/clar_plan_reference.py",
    "hardware/heterogeneous_r7.py",
    "experiments/run_r7_suite.py",
    "experiments/run_r7_confirm_oneshot.py",
    "mutation_tests/test_r7_mutations.py",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest_integrity(manifest_path: Path) -> dict[str, str]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = data["files"]
    for rel, expected in files.items():
        p = ROUND7_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Frozen module missing: {rel}")
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"SHA-256 MISMATCH for {rel}: expected {expected}, got {actual}")
    return files


def freeze_confirm_protocol(audit_verdict: str = "PASS_WITH_LIMITATIONS") -> dict[str, Any]:
    if audit_verdict not in {"PASS", "PASS_WITH_LIMITATIONS"}:
        raise RuntimeError(f"Cannot freeze protocol under audit verdict {audit_verdict!r}.")
    # Enforce CONFIRM_UNLOCKED = False on disk
    sg_text = (ROUND7_ROOT / "protocols/seed_guard_r7.py").read_text(encoding="utf-8")
    if "CONFIRM_UNLOCKED: bool = False" not in sg_text:
        raise RuntimeError("seed_guard_r7.py must have CONFIRM_UNLOCKED: bool = False on disk!")

    now_utc = datetime.now(timezone.utc).isoformat()
    hashes = {rel: sha256_file(ROUND7_ROOT / rel) for rel in FROZEN_MODULES}
    manifest = {
        "round": 7,
        "frozen_utc": now_utc,
        "audit_verdict": audit_verdict,
        "n_files": len(hashes),
        "files": hashes,
    }
    manifest_path = ROUND7_ROOT / "protocols/implementation_manifest_r7.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest_sha = sha256_file(manifest_path)

    protocol = {
        "round": 7,
        "protocol_id": "CLAR-PLAN-R7-CONFIRM-v1.0",
        "frozen_utc": now_utc,
        "audit_verdict": audit_verdict,
        "manifest_sha256": manifest_sha,
        "confirm_seeds": list(range(79001, 79021)),
        "confirm_hw_seeds": list(range(79101, 79106)),
        "horizons": [1, 4, 8, 16, 32, 64, 128, 256],
        "dependency_depths": [4, 8, 16, 32, 64, 128, 256],
        "live_long_context_tiers": [4096, 8192, 16384, 32768, 40960],
        "preregistered_tolerances": {
            "noninferiority_margin": 0.03,
            "repair_preservation_min": 0.80,
            "repair_repeat_reduction_min": 0.40,
            "hierarchy_speedup_min_at_d64": 5.0,
            "class_a_max_disagreement": 0.0,
            "class_c_max_mean_regret": 0.015,
        },
        "chronology": [
            {"event": "protocol_frozen", "utc": now_utc, "manifest_sha256": manifest_sha}
        ],
    }
    prot_path = ROUND7_ROOT / "protocols/protocol_r7_confirm.json"
    prot_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return protocol


if __name__ == "__main__":
    p = freeze_confirm_protocol()
    print(f"Froze Round 7 protocol ({p['protocol_id']}), manifest_sha256={p['manifest_sha256'][:16]}...")
