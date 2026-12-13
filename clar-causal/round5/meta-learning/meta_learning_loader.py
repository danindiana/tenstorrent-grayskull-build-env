"""Helper to cleanly import sibling module inside hyphenated `meta-learning/` directory."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

_CACHE: dict[str, Any] = {}


def load_factorial_module() -> Any:
    if "factorial_isolation" in _CACHE:
        return _CACHE["factorial_isolation"]
    mod_path = Path(__file__).resolve().parent / "factorial_isolation.py"
    spec = importlib.util.spec_from_file_location("clar_r5_factorial_isolation", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _CACHE["factorial_isolation"] = mod
    return mod
