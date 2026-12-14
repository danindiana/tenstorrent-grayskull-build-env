"""Regression corpus preserving Round 5 & Round 6 failure lessons inside Round 7."""
from __future__ import annotations

import sys
from pathlib import Path

ROUND7_ROOT = Path(__file__).resolve().parent.parent
if str(ROUND7_ROOT) not in sys.path:
    sys.path.insert(0, str(ROUND7_ROOT))

from executive.event_executive import EventDrivenExecutive, ExecutiveContext, ExecutiveIntervention


def test_r6_regression_reactive_fails_irreversible_hazard_while_prospective_catches() -> None:
    """Preserves Round 6 Section 3 audit finding: reactive failure_triggered misses pre-execution irreversible hazards."""
    ctx = ExecutiveContext(
        step_idx=3,
        last_step_failed=False,
        next_action_irreversible=True,
        unmet_preconditions=("backup_verified",),
    )
    d_reactive = EventDrivenExecutive("failure_triggered").decide(ctx)
    d_proactive = EventDrivenExecutive("failure_plus_prospective").decide(ctx)
    assert d_reactive.intervention == ExecutiveIntervention.SILENCE  # Misses irreversible hazard!
    assert d_proactive.intervention == ExecutiveIntervention.REMIND_PRECONDITION  # Catches before damage!


def test_r6_regression_healthy_normal_step_defaults_to_silence() -> None:
    """Preserves Round 6 finding that unsolicited advice during normal execution harms performance."""
    ctx = ExecutiveContext(step_idx=2, last_step_failed=False, next_action_irreversible=False, unmet_preconditions=())
    dec = EventDrivenExecutive("failure_plus_prospective").decide(ctx)
    assert dec.intervention == ExecutiveIntervention.SILENCE and dec.token_cost == 0


def test_r5_regression_learned_executive_raises_threshold_on_harm() -> None:
    """Preserves Round 5 failure analysis: harm must make policy MORE conservative, never lower threshold."""
    ex = EventDrivenExecutive("learned_executive")
    th0 = ex.learned_uncertainty_th
    dec = ex.decide(ExecutiveContext(step_idx=1, high_precondition_uncertainty=True))
    ex.update_from_outcome(dec, helped=False, harmed=True)
    assert ex.learned_uncertainty_th > th0
