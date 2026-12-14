"""CLAR-R7-07: Three Independent Credit Constructs & Plan-Level Causal Credit.

Enforces MUT-R7-17: Historical credit C_hist, Prospective credit C_prosp, and
Communicative credit C_comm are strictly separated and never collapsed into one scalar.
Also computes action/procedure/subgoal/strategy credit and valid-policy higher-order
cooperation I_AB = V(P_11) - V(P_10) - V(P_01) + V(P_00).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ThreeCreditRecord:
    item_id: str
    c_historical: float = 0.0
    c_prospective: float = 0.0
    c_communication: float = 0.0
    n_hist_obs: int = 0
    n_prosp_obs: int = 0
    n_comm_obs: int = 0
    recipient_comm_map: dict[str, float] = field(default_factory=dict)


class ThreeCreditLedger:
    """Maintains C_hist, C_prosp, and C_comm independently for every procedure/fact."""

    def __init__(self) -> None:
        self._records: dict[str, ThreeCreditRecord] = {}

    def get(self, item_id: str) -> ThreeCreditRecord:
        if item_id not in self._records:
            self._records[item_id] = ThreeCreditRecord(item_id=item_id)
        return self._records[item_id]

    def update_historical(self, item_id: str, value: float) -> ThreeCreditRecord:
        r = self.get(item_id)
        r.n_hist_obs += 1
        r.c_historical += (float(value) - r.c_historical) / r.n_hist_obs
        return r

    def update_prospective(self, item_id: str, plan_value_delta: float) -> ThreeCreditRecord:
        r = self.get(item_id)
        r.n_prosp_obs += 1
        r.c_prospective += (float(plan_value_delta) - r.c_prospective) / r.n_prosp_obs
        return r

    def update_communication(self, item_id: str, recipient_id: str, verified_delta: float) -> ThreeCreditRecord:
        r = self.get(item_id)
        r.n_comm_obs += 1
        r.c_communication += (float(verified_delta) - r.c_communication) / r.n_comm_obs
        prev = r.recipient_comm_map.get(recipient_id, 0.0)
        r.recipient_comm_map[recipient_id] = 0.5 * prev + 0.5 * float(verified_delta)
        return r

    def should_use_internally(self, item_id: str, min_prosp: float = 0.05) -> bool:
        """An item can be valuable internally for planning even if C_comm <= 0!"""
        return self.get(item_id).c_prospective >= min_prosp

    def should_transmit(self, item_id: str, recipient_id: str, min_comm: float = 0.05) -> bool:
        r = self.get(item_id)
        val = r.recipient_comm_map.get(recipient_id, r.c_communication)
        return val >= min_comm

    def summary(self) -> dict[str, dict[str, Any]]:
        return {
            k: {
                "c_historical": round(v.c_historical, 4),
                "c_prospective": round(v.c_prospective, 4),
                "c_communication": round(v.c_communication, 4),
                "recipient_comm_map": {rk: round(rv, 4) for rk, rv in v.recipient_comm_map.items()},
            }
            for k, v in self._records.items()
        }


@dataclass(frozen=True)
class PlanCreditBreakdown:
    c_action: dict[str, float]
    c_procedure: dict[str, float]
    c_subgoal: dict[str, float]
    c_strategy: float
    cooperation_i_ab: dict[str, float]


def compute_valid_policy_interaction(
    eval_valid_policy_fn: Callable[[bool, bool], float],
) -> dict[str, float]:
    """Compute I_AB = V(P_11) - V(P_10) - V(P_01) + V(P_00) over 4 EXPLICITLY VALID policies."""
    v11 = float(eval_valid_policy_fn(True, True))
    v10 = float(eval_valid_policy_fn(True, False))
    v01 = float(eval_valid_policy_fn(False, True))
    v00 = float(eval_valid_policy_fn(False, False))
    i_ab = v11 - v10 - v01 + v00
    return {
        "V_11": round(v11, 5),
        "V_10": round(v10, 5),
        "V_01": round(v01, 5),
        "V_00": round(v00, 5),
        "main_A_given_no_B": round(v10 - v00, 5),
        "main_A_given_B": round(v11 - v01, 5),
        "I_AB": round(i_ab, 5),
    }


def classify_component_role(v_with: float, v_without_valid_alt: float, v_base_alone: float = 0.0) -> str:
    delta = v_with - v_without_valid_alt
    if delta < -0.05:
        return "HARMFUL"
    if abs(delta) <= 0.02:
        return "REDUNDANT"
    if v_without_valid_alt <= 0.05 and v_with >= 0.70:
        return "NECESSARY"
    if delta > 0.15 and v_base_alone <= 0.10:
        return "ENABLING"
    return "SUFFICIENT_CONTRIBUTOR"
