"""Strict dev/val/confirm partition guard for CLAR-Causal Round 7 (MUT-R7-25)."""
from __future__ import annotations

import contextlib
import os
from typing import Iterator

CONFIRM_UNLOCKED: bool = False  # MUST remain False on disk until post-audit one-shot confirmation!

DEV_SEEDS: tuple[int, ...] = tuple(range(71001, 71021))
VAL_SEEDS: tuple[int, ...] = tuple(range(72001, 72021))
CONFIRM_SEEDS: tuple[int, ...] = tuple(range(79001, 79021))
CONFIRM_HW_SEEDS: tuple[int, ...] = tuple(range(79101, 79106))


class ConfirmAccessViolation(RuntimeError):
    """Raised when confirmation split or confirmation seeds are accessed before freeze."""


def guard_r7_split(split: str, *, allow_confirm: bool = False) -> str:
    s = split.lower().strip()
    if s not in {"dev", "val", "confirm"}:
        raise ValueError(f"Unknown split {split!r}; expected dev|val|confirm.")
    if s == "confirm" and not (CONFIRM_UNLOCKED or allow_confirm):
        raise ConfirmAccessViolation(
            "Confirmation split 'confirm' is LOCKED before adversarial audit and protocol freeze (MUT-R7-25)."
        )
    return s


def guard_r7_seed(seed: int, split: str, *, allow_confirm: bool = False) -> int:
    s = guard_r7_split(split, allow_confirm=allow_confirm)
    in_confirm_range = (79001 <= seed <= 79999)
    if s != "confirm" and in_confirm_range:
        raise ConfirmAccessViolation(f"Seed {seed} belongs to reserved confirmation range [79001..79999].")
    if s == "confirm" and not in_confirm_range:
        raise ValueError(f"Confirmation split requires reserved confirm seed in [79001..79999], got {seed}.")
    return int(seed)


@contextlib.contextmanager
def unlock_confirm_for_oneshot(manifest_verified: bool) -> Iterator[None]:
    """In-memory context manager used exclusively by run_r7_confirm_oneshot.py after SHA-256 verification."""
    global CONFIRM_UNLOCKED
    if not manifest_verified:
        raise ConfirmAccessViolation("Cannot unlock confirmation without verified SHA-256 manifest.")
    prev = CONFIRM_UNLOCKED
    CONFIRM_UNLOCKED = True
    try:
        yield
    finally:
        CONFIRM_UNLOCKED = prev
