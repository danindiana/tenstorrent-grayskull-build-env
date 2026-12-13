"""CLAR-Causal Round 5 — 5-Condition Cryptographic Confirmation Lock.

Prevents any exploratory or validation script from touching:
  - Reserved confirmation seeds: [59001 .. 59060]
  - Reserved confirmation generators: G5_confirm_*
  - Reserved confirmation live-LLM task split: LLM_confirm_*

Confirmation access is permitted ONLY when ALL 5 conditions hold:
  1. split == 'confirm'
  2. protocols/protocol_r5_confirm.json AND .sha256 exist and verify
  3. protocols/implementation_manifest_r5.json AND .sha256 exist and verify
  4. AUDIT-R5.md exists and declares Status: PASS or PASS_WITH_LIMITATIONS
  5. Every file hash recorded in implementation_manifest_r5.json matches disk
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

ROUND5_DIR = Path(__file__).resolve().parent.parent
PROTOCOLS_DIR = ROUND5_DIR / "protocols"

DEV_SEEDS: tuple[int, ...] = tuple(range(51001, 51031))
VAL_SEEDS: tuple[int, ...] = tuple(range(52001, 52011))
HARDWARE_SEEDS: tuple[int, ...] = (51008,)
CONFIRM_SEEDS_ALL: tuple[int, ...] = tuple(range(59001, 59061))
CONFIRM_SEEDS_20: tuple[int, ...] = tuple(range(59001, 59021))
CONFIRM_SEEDS_SET: frozenset[int] = frozenset(CONFIRM_SEEDS_ALL)


class ConfirmationLockError(RuntimeError):
    """Raised when reserved confirmation seeds or generators are accessed illegally."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_sha256_sidecar(target: Path) -> None:
    sidecar = target.with_suffix(target.suffix + ".sha256")
    if not target.exists():
        raise ConfirmationLockError(f"Missing frozen file: {target.name}")
    if not sidecar.exists():
        raise ConfirmationLockError(f"Missing SHA-256 sidecar: {sidecar.name}")
    line = sidecar.read_text(encoding="utf-8").strip().splitlines()[0]
    expected = line.split()[0].strip().lower()
    actual = _sha256_file(target).lower()
    if actual != expected:
        raise ConfirmationLockError(
            f"SHA-256 mismatch for {target.name}: expected {expected[:12]}, got {actual[:12]}"
        )


def verify_confirm_unlock(round5_dir: Path | None = None) -> dict[str, str]:
    """Verify all 5 cryptographic conditions required to unlock confirmation."""
    root = round5_dir or ROUND5_DIR
    proto_dir = root / "protocols"
    proto_confirm = proto_dir / "protocol_r5_confirm.json"
    manifest_file = proto_dir / "implementation_manifest_r5.json"
    audit_file = root / "AUDIT-R5.md"

    # Conditions 2 & 3: frozen protocol & manifest + SHA-256 sidecars
    _verify_sha256_sidecar(proto_confirm)
    _verify_sha256_sidecar(manifest_file)

    # Condition 4: separate-context audit verdict PASS or PASS_WITH_LIMITATIONS
    if not audit_file.exists():
        raise ConfirmationLockError("Missing AUDIT-R5.md separate-context audit report")
    audit_text = audit_file.read_text(encoding="utf-8")
    verdict_match = re.search(
        r"Final\s+Audit\s+Verdict\s*:\s*\*?\*?(PASS|PASS_WITH_LIMITATIONS|HOLD)\*?\*?",
        audit_text,
        flags=re.IGNORECASE,
    )
    if not verdict_match:
        raise ConfirmationLockError(
            "AUDIT-R5.md does not contain a valid 'Final Audit Verdict:' line"
        )
    verdict = verdict_match.group(1).upper()
    if verdict not in {"PASS", "PASS_WITH_LIMITATIONS"}:
        raise ConfirmationLockError(f"AUDIT-R5.md verdict is {verdict}; confirmation locked")

    # Condition 5: verify every implementation file digest in manifest matches disk
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    files_map = manifest.get("files", {})
    if not files_map:
        raise ConfirmationLockError("implementation_manifest_r5.json contains no file hashes")
    for rel_path, expected_hex in files_map.items():
        fp = root / rel_path
        if not fp.exists():
            raise ConfirmationLockError(f"Manifest file missing on disk: {rel_path}")
        actual_hex = _sha256_file(fp)
        if actual_hex.lower() != expected_hex.lower():
            raise ConfirmationLockError(
                f"Manifest drift on {rel_path}: expected {expected_hex[:12]}, got {actual_hex[:12]}"
            )

    return {
        "audit_verdict": verdict,
        "protocol_sha256": _sha256_file(proto_confirm),
        "manifest_sha256": _sha256_file(manifest_file),
        "verified_files": str(len(files_map)),
    }


def guard_seeds(
    seeds: Iterable[int],
    split: str,
    *,
    generator_names: Iterable[str] = (),
    round5_dir: Path | None = None,
) -> list[int]:
    """Validate that seeds & generator names respect Round 5 confirmation isolation."""
    seed_list = [int(s) for s in seeds]
    gen_list = list(generator_names)
    touches_confirm_seed = any(s in CONFIRM_SEEDS_SET for s in seed_list)
    touches_confirm_gen = any(
        ("confirm" in g.lower()) for g in gen_list
    )

    if split != "confirm":
        if touches_confirm_seed:
            bad = [s for s in seed_list if s in CONFIRM_SEEDS_SET]
            raise ConfirmationLockError(
                f"Split '{split}' attempted to access reserved confirmation seeds: {bad[:5]}"
            )
        if touches_confirm_gen:
            raise ConfirmationLockError(
                f"Split '{split}' attempted to access reserved confirmation generators: {gen_list}"
            )
        return seed_list

    # split == 'confirm': enforce all 5 cryptographic unlock conditions + strict confirm seed membership
    verify_confirm_unlock(round5_dir=round5_dir)
    if not seed_list and not gen_list:
        raise ConfirmationLockError("Confirm split called with empty seeds and generators")
    non_confirm = [s for s in seed_list if s not in CONFIRM_SEEDS_SET]
    if non_confirm:
        raise ConfirmationLockError(
            f"Confirm split received non-confirmation seeds: {non_confirm[:5]}"
        )
    return seed_list


def get_split_seeds(
    split: str, *, n_r5_02: bool = False, round5_dir: Path | None = None
) -> list[int]:
    """Return guarded seed list for dev, val, or confirm splits."""
    if split == "dev":
        seeds = list(DEV_SEEDS) if n_r5_02 else list(DEV_SEEDS[:5])
    elif split == "val":
        seeds = list(VAL_SEEDS)
    elif split == "confirm":
        seeds = list(CONFIRM_SEEDS_ALL) if n_r5_02 else list(CONFIRM_SEEDS_20)
    else:
        raise ValueError(f"Unknown split: {split}")
    return guard_seeds(seeds, split, round5_dir=round5_dir)
