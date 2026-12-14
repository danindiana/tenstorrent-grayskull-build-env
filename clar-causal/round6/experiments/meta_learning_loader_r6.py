"""Helper loader for hyphenated `meta-learning/bounded_advisory_meta.py`."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_MOD_PATH = Path(__file__).resolve().parent.parent / "meta-learning" / "bounded_advisory_meta.py"
_spec = importlib.util.spec_from_file_location("bounded_advisory_meta_r6", _MOD_PATH)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
sys.modules["bounded_advisory_meta_r6"] = _mod
_spec.loader.exec_module(_mod)

run_r6_06_bounded_meta_learning = _mod.run_r6_06_bounded_meta_learning
