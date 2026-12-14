"""CLAR-Causal Round 6 — Confirmation Split & Seed Lock Guard (`MUT-R6-24`).

Blocks ANY access to untouched Round 6 confirmation tasks or confirmation random seeds
until independent separate-context audit approves (`PASS` or `PASS_WITH_LIMITATIONS`) and
the frozen protocol & implementation manifests are generated with SHA-256 checksums.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

CONFIRM_UNLOCKED: bool = False
CONFIRM_SEED_RANGE = range(69001, 69101)  # 100 confirmation seeds for numerical/coop/meta
CONFIRM_TASK_PREFIX = "r6_cfm_"


class ConfirmationLockError(RuntimeError):
    """Raised when confirmation tasks or seeds are accessed prior to protocol freeze."""


def guard_r6_split(
    split: str,
    *,
    seeds: Iterable[int] | None = None,
    task_ids: Iterable[str] | None = None,
) -> None:
    """Enforce untouched confirmation boundary (tested by MUT-R6-24)."""
    is_confirm = split == "confirm"
    if seeds is not None:
        for s in seeds:
            if int(s) in CONFIRM_SEED_RANGE:
                is_confirm = True
                break
    if task_ids is not None:
        for tid in task_ids:
            if str(tid).startswith(CONFIRM_TASK_PREFIX):
                is_confirm = True
                break
    if is_confirm and not CONFIRM_UNLOCKED:
        raise ConfirmationLockError(
            "Round 6 confirmation split/seeds are LOCKED until separate-context audit passes "
            "and protocol_r6_confirm.json + implementation_manifest_r6.json are SHA-256 frozen."
        )


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def verify_manifest_integrity(manifest_path: Path) -> bool:
    """Verify every listed file matches its frozen SHA-256 digest."""
    manifest = json.loads(manifest_path.read_text())
    base_dir = manifest_path.parent.parent
    for rel_path, expected_hash in manifest["files"].items():
        actual = compute_file_sha256(base_dir / rel_path)
        if actual != expected_hash:
            raise ValueError(f"Manifest integrity violation on {rel_path}: {actual} != {expected_hash}")
    return True
