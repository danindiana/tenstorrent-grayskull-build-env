"""CLAR-Causal Round 3 Confirmation Seed & Graph-Topology Guard (`HIGH-08` Remediated).

Hard-locks confirmation seeds `[39001..39005]` and unseen confirmation graph topologies
`G_confirm_0..4` until ALL four conditions hold:
  1. `protocols/protocol_r3_confirm.json` AND `protocols/protocol_r3_confirm.sha256` exist
     and match byte-for-byte SHA-256.
  2. `confirmation_unlocked` is strictly `True`.
  3. `audit_disposition` is strictly in `{"PASS", "PASS_WITH_LIMITATIONS"}` (NOT `"HOLD"`!).
  4. `audit_signoff_hash` is a valid 64-character lowercase hexadecimal SHA-256 digest that
     matches the ACTUAL on-disk `clar-causal/round3/AUDIT-R3.md` byte-for-byte!
"""

from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path

PROTO_DIR = Path(__file__).resolve().parent
AUDIT_MD = PROTO_DIR.parent / "AUDIT-R3.md"
DEV_PROTO = PROTO_DIR / "protocol_r3_dev.json"
DEV_SHA = PROTO_DIR / "protocol_r3_dev.sha256"
CONFIRM_PROTO = PROTO_DIR / "protocol_r3_confirm.json"
CONFIRM_SHA = PROTO_DIR / "protocol_r3_confirm.sha256"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_sha(proto_path: Path, sha_path: Path) -> None:
    if not proto_path.exists() or not sha_path.exists():
        raise PermissionError(f"Missing protocol or SHA-256 file: {proto_path.name}")
    expected = sha_path.read_text().strip().split()[0].lower()
    actual = _sha256_file(proto_path).lower()
    if expected != actual:
        raise PermissionError(
            f"SHA-256 MISMATCH on {proto_path.name}: expected {expected}, got {actual}!"
        )


def _verify_confirm_protocol() -> dict:
    if not CONFIRM_PROTO.exists() or not CONFIRM_SHA.exists():
        raise PermissionError(
            "R3 CONFIRMATION LOCK ACTIVE (MUT-R3-18): protocol_r3_confirm.json does not exist yet! "
            "Reserved seeds [39001..39005] and unseen confirmation topologies cannot be accessed."
        )
    _verify_sha(CONFIRM_PROTO, CONFIRM_SHA)
    proto = json.loads(CONFIRM_PROTO.read_text())
    if not proto.get("confirmation_unlocked", False):
        raise PermissionError("R3 CONFIRMATION LOCK ACTIVE: confirmation_unlocked is false.")
    disp = proto.get("audit_disposition", "HOLD")
    if disp not in ("PASS", "PASS_WITH_LIMITATIONS"):
        raise PermissionError(
            f"R3 CONFIRMATION LOCK ACTIVE: audit_disposition='{disp}' (must be PASS or PASS_WITH_LIMITATIONS)."
        )
    audit_h = proto.get("audit_signoff_hash", "")
    if not isinstance(audit_h, str) or not _HEX64.match(audit_h):
        raise PermissionError(
            "R3 CONFIRMATION LOCK ACTIVE: audit_signoff_hash must be a 64-char lowercase hex SHA-256 digest."
        )
    if not AUDIT_MD.exists():
        raise PermissionError(
            "R3 CONFIRMATION LOCK ACTIVE: AUDIT-R3.md does not exist on disk."
        )
    actual_audit_h = _sha256_file(AUDIT_MD)
    if audit_h != actual_audit_h:
        raise PermissionError(
            f"R3 CONFIRMATION LOCK ACTIVE: audit_signoff_hash mismatch against AUDIT-R3.md "
            f"(expected {audit_h}, actual {actual_audit_h})!"
        )
    return proto


def get_r3_seeds(split: str) -> list[int]:
    if split in ("dev", "dev20", "val", "hardware"):
        _verify_sha(DEV_PROTO, DEV_SHA)
        proto = json.loads(DEV_PROTO.read_text())
        return list(proto["seed_families"][split])
    if split == "confirm":
        proto = _verify_confirm_protocol()
        return list(proto["seed_families"]["confirm"])
    raise ValueError(f"Unknown split '{split}'")


def get_r3_graph_ids(split: str) -> list[str]:
    if split in ("dev", "val"):
        _verify_sha(DEV_PROTO, DEV_SHA)
        proto = json.loads(DEV_PROTO.read_text())
        return list(proto["graph_topologies"][split])
    if split == "confirm":
        proto = _verify_confirm_protocol()
        return list(proto["graph_topologies"]["confirm"])
    raise ValueError(f"Unknown graph split '{split}'")
