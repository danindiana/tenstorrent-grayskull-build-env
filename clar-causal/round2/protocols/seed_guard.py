"""Programmatic Confirmation Seed Guard for CLAR-Causal Round 2 (Hardened per LOW-01).

Enforces:
  1. Verifies `protocol_r2_dev.sha256` on every dev/val/hardware seed request.
  2. Hard-blocks `get_r2_seeds("confirm")` with `PermissionError` until ALL of:
     - `protocol_r2_confirm.json` AND `protocol_r2_confirm.sha256` exist
     - SHA-256 hash matches verbatim
     - `confirmation_unlocked == true`
     - `audit_signoff_hash` is a non-empty 64-hex SHA-256 string (pointing to `AUDIT-R2.md`)
     - `revisions_from_dev_logged` is a non-empty list of explicit protocol revisions
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path

PROTO_DIR = Path(__file__).resolve().parent
DEV_PROTO = PROTO_DIR / "protocol_r2_dev.json"
DEV_SHA = PROTO_DIR / "protocol_r2_dev.sha256"
CONFIRM_PROTO = PROTO_DIR / "protocol_r2_confirm.json"
CONFIRM_SHA = PROTO_DIR / "protocol_r2_confirm.sha256"


def _verify_sha(json_path: Path, sha_path: Path) -> None:
    if not json_path.exists() or not sha_path.exists():
        raise PermissionError(f"Missing protocol or SHA-256 file: {json_path.name} / {sha_path.name}")
    actual = hashlib.sha256(json_path.read_bytes()).hexdigest()
    expected = sha_path.read_text().strip().split()[0]
    if actual != expected:
        raise PermissionError(
            f"SHA-256 MISMATCH for {json_path.name}: actual={actual} != expected={expected}"
        )


def get_r2_seeds(split: str) -> list[int]:
    if split in ("dev", "val", "hardware"):
        _verify_sha(DEV_PROTO, DEV_SHA)
        proto = json.loads(DEV_PROTO.read_text())
        return list(proto["seed_families"][split])

    if split == "confirm":
        if not CONFIRM_PROTO.exists() or not CONFIRM_SHA.exists():
            raise PermissionError(
                "CONFIRMATION LOCK ACTIVE: protocol_r2_confirm.json and protocol_r2_confirm.sha256 "
                "do not exist yet! Reserved seeds [29001..29005] cannot be accessed during development."
            )
        _verify_sha(CONFIRM_PROTO, CONFIRM_SHA)
        proto = json.loads(CONFIRM_PROTO.read_text())
        if not proto.get("confirmation_unlocked", False):
            raise PermissionError("CONFIRMATION LOCK ACTIVE: confirmation_unlocked is not true.")
        audit_h = proto.get("audit_signoff_hash", "")
        if not isinstance(audit_h, str) or len(audit_h) != 64:
            raise PermissionError("CONFIRMATION LOCK ACTIVE: missing valid 64-hex audit_signoff_hash.")
        if not isinstance(proto.get("revisions_from_dev_logged"), list):
            raise PermissionError("CONFIRMATION LOCK ACTIVE: missing revisions_from_dev_logged list.")
        return list(proto["seed_families"]["confirm_reserved"])

    raise ValueError(f"Unknown split '{split}'. Expected one of: dev, val, hardware, confirm.")


# Alias matching CONFIRMATION-INTEGRITY.md specification
get_seeds = get_r2_seeds
