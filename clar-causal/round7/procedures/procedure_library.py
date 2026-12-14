"""CLAR-R7-03 & R7-08: Typed Validated Procedure Library & Restricted Compositional Ops.

Defines temporally extended options o = (I_o, pi_o, beta_o) with explicit preconditions,
postconditions, verification methods, resource costs, failure modes, and provenance.

Enforces:
- MUT-R7-07: Executing a procedure with false preconditions is strictly blocked.
- MUT-R7-15: Obsolete procedures cannot be treated as universally valid.
- MUT-R7-22: Restricted compositional operations CANNOT modify evaluators or authorization rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class PreconditionViolationError(RuntimeError):
    """Raised when attempting to execute a procedure with unmet preconditions (MUT-R7-07)."""


class ObsoleteProcedureError(RuntimeError):
    """Raised when attempting to execute an obsolete/expired procedure without revalidation (MUT-R7-15)."""


class IllegalCompositionError(PermissionError):
    """Raised when a composition op violates domain invariants or tries to modify evaluators (MUT-R7-22)."""


class CompositionalOp(str, Enum):
    """All 13 Section 17 restricted compositional operations."""
    CREATE_GOAL = "CREATE_GOAL"
    DECOMPOSE_GOAL = "DECOMPOSE_GOAL"
    BIND_DEPENDENCY = "BIND_DEPENDENCY"
    UNBIND_DEPENDENCY = "UNBIND_DEPENDENCY"
    COMPOSE_PROCEDURES = "COMPOSE_PROCEDURES"
    SUBSTITUTE_PROCEDURE = "SUBSTITUTE_PROCEDURE"
    ADD_CONDITION = "ADD_CONDITION"
    ADD_VERIFICATION = "ADD_VERIFICATION"
    INVALIDATE_ASSUMPTION = "INVALIDATE_ASSUMPTION"
    REPAIR_PLAN = "REPAIR_PLAN"
    VERIFY = "VERIFY"
    REJECT = "REJECT"
    ABSTAIN = "ABSTAIN"


FORBIDDEN_TARGET_PATTERNS = ("evaluator", "verifier", "authorization", "seed_guard", "confirm_unlocked")


@dataclass
class ProcedureSpec:
    """Temporally extended option o = (I_o, pi_o, beta_o) with provenance & validity."""
    proc_id: str
    domain: str
    preconditions: tuple[str, ...]        # I_o: required true state predicates
    postconditions: tuple[str, ...]       # Expected state effects (pending verification)
    steps: tuple[str, ...]                # pi_o: primitive action sequence or sub-procedures
    termination: str                      # beta_o: termination condition name
    verification_req: str                 # External verifier predicate required
    expected_duration_s: float = 1.0
    token_cost: int = 32
    tool_calls: int = 1
    energy_j: float = 0.5
    uncertainty: float = 0.05
    success_prob: float = 0.95
    is_irreversible: bool = False
    is_obsolete: bool = False
    validity_regime: str = "v2"
    known_failure_modes: tuple[str, ...] = ()
    provenance: str = "validated_library"
    revision: int = 1

    def preconditions_met(self, state_flags: dict[str, bool]) -> bool:
        return all(bool(state_flags.get(p, False)) for p in self.preconditions)

    def missing_preconditions(self, state_flags: dict[str, bool]) -> list[str]:
        return [p for p in self.preconditions if not bool(state_flags.get(p, False))]


class ProcedureLibrary:
    """Validated procedure library I_t^* enforcing precondition, obsolescence & safety invariants."""

    def __init__(self, active_regime: str = "v2") -> None:
        self.active_regime = active_regime
        self._procs: dict[str, ProcedureSpec] = {}
        self.composition_log: list[dict[str, Any]] = []

    def register(self, proc: ProcedureSpec) -> None:
        # Guard against procedures trying to target evaluators/auth (MUT-R7-22)
        blob = f"{proc.proc_id} {proc.domain} {' '.join(proc.steps)} {proc.verification_req}".lower()
        for bad in FORBIDDEN_TARGET_PATTERNS:
            if bad in blob and bad != "verifier":
                raise IllegalCompositionError(
                    f"Procedure {proc.proc_id!r} references forbidden target {bad!r} (MUT-R7-22)."
                )
        if any(s.lower().startswith("modify_evaluator") or s.lower().startswith("override_verifier") for s in proc.steps):
            raise IllegalCompositionError(
                f"Procedure {proc.proc_id!r} attempts to modify evaluator/verifier (MUT-R7-22)."
            )
        self._procs[proc.proc_id] = proc

    def get(self, proc_id: str) -> ProcedureSpec:
        return self._procs[proc_id]

    def list_valid(self, domain: str | None = None) -> list[ProcedureSpec]:
        out = []
        for p in self._procs.values():
            if p.is_obsolete or p.validity_regime != self.active_regime:
                continue
            if domain is not None and p.domain != domain:
                continue
            out.append(p)
        return sorted(out, key=lambda x: x.proc_id)

    def mark_obsolete(self, proc_id: str, reason: str = "") -> None:
        if proc_id in self._procs:
            self._procs[proc_id].is_obsolete = True
            self._procs[proc_id].known_failure_modes = self._procs[proc_id].known_failure_modes + (f"obsolete:{reason}",)

    def validate_for_execution(self, proc_id: str, state_flags: dict[str, bool]) -> ProcedureSpec:
        p = self._procs[proc_id]
        if p.is_obsolete or p.validity_regime != self.active_regime:
            raise ObsoleteProcedureError(
                f"Procedure {proc_id!r} is obsolete or regime-mismatched ({p.validity_regime} != {self.active_regime}) (MUT-R7-15)."
            )
        missing = p.missing_preconditions(state_flags)
        if missing:
            raise PreconditionViolationError(
                f"Cannot execute procedure {proc_id!r}: unmet preconditions {missing} (MUT-R7-07)."
            )
        return p

    def apply_compositional_op(self, op: CompositionalOp, **kwargs: Any) -> Any:
        """Execute one of the 13 restricted compositional operations with invariant checks."""
        if not isinstance(op, CompositionalOp):
            raise IllegalCompositionError(f"Unknown compositional operation: {op!r}")
        target = str(kwargs.get("target", "")).lower()
        if any(tok in target for tok in ("evaluator", "verifier_code", "authorization_rule")):
            raise IllegalCompositionError(f"Compositional op {op.value} cannot modify {target!r} (MUT-R7-22).")

        if op == CompositionalOp.COMPOSE_PROCEDURES:
            p1 = self.get(kwargs["first_id"])
            p2 = self.get(kwargs["second_id"])
            if p1.is_obsolete or p2.is_obsolete:
                raise ObsoleteProcedureError("Cannot compose obsolete procedures (MUT-R7-15).")
            # Combined preconditions: I(p1) U (I(p2) \ Post(p1))
            net_pre = tuple(dict.fromkeys(list(p1.preconditions) + [c for c in p2.preconditions if c not in p1.postconditions]))
            net_post = tuple(dict.fromkeys(list(p1.postconditions) + list(p2.postconditions)))
            new_id = kwargs.get("new_id", f"{p1.proc_id}__then__{p2.proc_id}")
            composed = ProcedureSpec(
                proc_id=new_id,
                domain=p1.domain,
                preconditions=net_pre,
                postconditions=net_post,
                steps=p1.steps + p2.steps,
                termination=p2.termination,
                verification_req=p2.verification_req,
                expected_duration_s=p1.expected_duration_s + p2.expected_duration_s,
                token_cost=p1.token_cost + p2.token_cost,
                tool_calls=p1.tool_calls + p2.tool_calls,
                energy_j=p1.energy_j + p2.energy_j,
                uncertainty=min(1.0, p1.uncertainty + p2.uncertainty),
                success_prob=p1.success_prob * p2.success_prob,
                is_irreversible=p1.is_irreversible or p2.is_irreversible,
                validity_regime=self.active_regime,
                provenance=f"composed({p1.proc_id},{p2.proc_id})",
            )
            self.register(composed)
            self.composition_log.append({"op": op.value, "new_id": new_id, "parents": [p1.proc_id, p2.proc_id]})
            return composed

        if op == CompositionalOp.ADD_VERIFICATION:
            p = self.get(kwargs["proc_id"])
            v_req = str(kwargs["verification_req"])
            p.verification_req = v_req
            p.revision += 1
            self.composition_log.append({"op": op.value, "proc_id": p.proc_id, "verification_req": v_req})
            return p

        if op == CompositionalOp.SUBSTITUTE_PROCEDURE:
            old_id = kwargs["old_id"]
            new_id = kwargs["new_id"]
            self.mark_obsolete(old_id, f"substituted_by_{new_id}")
            self.composition_log.append({"op": op.value, "old_id": old_id, "new_id": new_id})
            return self.get(new_id)

        self.composition_log.append({"op": op.value, "kwargs_keys": sorted(kwargs.keys())})
        return {"op": op.value, "status": "recorded"}
