"""CLAR-Causal Round 4 Confirmation Seed, Topology & Implementation Manifest Guard (`seed_guard_r4.py`).

Hard-locks ALL Round 4 confirmation seeds (`[49001..49020]`) and unseen confirmation
graph topologies (`G4_confirm_0..9`) until ALL FIVE conditions hold:
  1. `protocols/protocol_r4_confirm.json` AND `protocols/protocol_r4_confirm.sha256` exist
     and match byte-for-byte SHA-256.
  2. `confirmation_unlocked` is strictly `True`.
  3. `audit_disposition` is strictly in `{"PASS", "PASS_WITH_LIMITATIONS"}` (NOT `"HOLD"`).
  4. `audit_signoff_hash` matches the exact byte-for-byte SHA-256 of `AUDIT-R4.md`.
  5. `implementation_manifest_sha256` matches the exact SHA-256 of `protocols/implementation_manifest_r4.json`.
"""

from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path

PROTO_DIR = Path(__file__).resolve().parent
R4_DIR = PROTO_DIR.parent
AUDIT_MD = R4_DIR / "AUDIT-R4.md"
DEV_PROTO = PROTO_DIR / "protocol_r4_dev.json"
DEV_SHA = PROTO_DIR / "protocol_r4_dev.sha256"
CONFIRM_PROTO = PROTO_DIR / "protocol_r4_confirm.json"
CONFIRM_SHA = PROTO_DIR / "protocol_r4_confirm.sha256"
MANIFEST_JSON = PROTO_DIR / "implementation_manifest_r4.json"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_sha(proto_path: Path, sha_path: Path) -> None:
    if not proto_path.exists() or not sha_path.exists():
        raise PermissionError(f"Missing protocol or SHA-256 file: {proto_path.name}")
    expected = sha_path.read_text().strip().split()[0].lower()
    actual = _sha256_file(proto_path).lower()
    if expected != actual:
        raise PermissionError(f"SHA-256 MISMATCH on {proto_path.name}: expected {expected}, got {actual}!")


def _verify_confirm_protocol() -> dict:
    if not CONFIRM_PROTO.exists() or not CONFIRM_SHA.exists():
        raise PermissionError(
            "R4 CONFIRMATION LOCK ACTIVE (MUT-R4-20): protocol_r4_confirm.json does not exist yet! "
            "Reserved seeds [49001..49020] and unseen confirmation topologies G4_confirm_0..9 are locked."
        )
    _verify_sha(CONFIRM_PROTO, CONFIRM_SHA)
    proto = json.loads(CONFIRM_PROTO.read_text())
    if not proto.get("confirmation_unlocked", False):
        raise PermissionError("R4 CONFIRMATION LOCK ACTIVE: confirmation_unlocked is false.")
    disp = proto.get("audit_disposition", "HOLD")
    if disp not in ("PASS", "PASS_WITH_LIMITATIONS"):
        raise PermissionError(f"R4 CONFIRMATION LOCK ACTIVE: audit_disposition='{disp}'.")
    audit_h = proto.get("audit_signoff_hash", "")
    if not isinstance(audit_h, str) or not _HEX64.match(audit_h):
        raise PermissionError("R4 CONFIRMATION LOCK ACTIVE: invalid audit_signoff_hash format.")
    if not AUDIT_MD.exists() or _sha256_file(AUDIT_MD) != audit_h:
        raise PermissionError("R4 CONFIRMATION LOCK ACTIVE: audit_signoff_hash mismatch against AUDIT-R4.md!")
    man_h = proto.get("implementation_manifest_sha256", "")
    if not isinstance(man_h, str) or not _HEX64.match(man_h) or not MANIFEST_JSON.exists() or _sha256_file(MANIFEST_JSON) != man_h:
        raise PermissionError("R4 CONFIRMATION LOCK ACTIVE: implementation_manifest_sha256 mismatch!")
    return proto


def get_r4_seeds(split: str) -> list[int]:
    if split in ("dev", "dev20", "val", "hardware"):
        _verify_sha(DEV_PROTO, DEV_SHA)
        proto = json.loads(DEV_PROTO.read_text())
        return list(proto["seed_families"][split])
    if split == "confirm":
        proto = _verify_confirm_protocol()
        return list(proto["seed_families"]["confirm"])
    raise ValueError(f"Unknown split '{split}'")


def get_r4_graph_ids(split: str) -> list[str]:
    if split in ("dev", "val"):
        _verify_sha(DEV_PROTO, DEV_SHA)
        proto = json.loads(DEV_PROTO.read_text())
        return list(proto["graph_topologies"][split])
    if split == "confirm":
        proto = _verify_confirm_protocol()
        return list(proto["graph_topologies"]["confirm"])
    raise ValueError(f"Unknown graph split '{split}'")


def assert_split_authorized(split: str, seeds: list[int]) -> None:
    """Strictly verify that requested seeds are authorized for `split` and NEVER contaminate confirm."""
    reserved_confirm = set(range(49001, 49021))
    if split != "confirm":
        leaked = reserved_confirm & set(seeds)
        if leaked:
            raise PermissionError(
                f"CONFIRMATION CONTAMINATION (MUT-R4-20): split='{split}' attempted to access reserved "
                f"confirmation seeds {sorted(leaked)}!"
            )
        allowed = set(get_r4_seeds("dev20" if split == "dev" else split))
        bad = set(seeds) - allowed
        if bad:
            raise PermissionError(f"Unauthorized seeds {sorted(bad)} for split='{split}'.")
    else:
        allowed = set(get_r4_seeds("confirm"))
        bad = set(seeds) - allowed
        if bad:
            raise PermissionError(f"Unauthorized confirmation seeds {sorted(bad)}.")


def clopper_pearson_upper_zero_failures(n: int, alpha: float = 0.05) -> float:
    """Exact (1 - alpha) upper confidence bound on underlying failure probability p when k = 0 failures in n runs:
    p_upper = 1 - alpha^(1/n) (exact Clopper-Pearson one-sided 95% bound!)."""
    if n <= 0:
        return 1.0
    return float(1.0 - (alpha ** (1.0 / n)))
