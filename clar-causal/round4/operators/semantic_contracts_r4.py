"""CLAR-Causal Round 4 — Typed Semantic Operator Contracts (`operators/semantic_contracts_r4.py`).

Implements formal operator contracts `C_i = (D_i, R_i, P_i, Q_i, I_i)` and `SemanticTensor`
that prevent semantically invalid compositions EVEN WHEN TENSOR SHAPES MATCH PERFECTLY (`MUT-R4-14`):
  - An `OBSERVATIONAL_CORR` tensor CANNOT be passed where `INTERVENTIONAL_EFFECT` is required.
  - A `POSTERIOR_DIST` tensor CANNOT silently collapse to a `POINT_ESTIMATE` without an explicit
    declared projection operator.
  - A `UNIT_DIRECTION` vector CANNOT be interpreted as a `PHYSICAL_MAGNITUDE`.
  - A `RAW_LATENT` vector CANNOT be treated as an `IDENTIFIED_MECHANISM`.
  - An `ELIGIBILITY_TRACE` CANNOT be consumed as `VERIFIED_CAUSAL_CREDIT`.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Any
import numpy as np


class SemanticKind(str, Enum):
    RAW_OBSERVATION = "RAW_OBSERVATION"
    NORMALIZED_OBSERVATION = "NORMALIZED_OBSERVATION"
    UNIT_DIRECTION = "UNIT_DIRECTION"
    PHYSICAL_MAGNITUDE = "PHYSICAL_MAGNITUDE"
    OBSERVATIONAL_CORR = "OBSERVATIONAL_CORR"
    INTERVENTIONAL_EFFECT = "INTERVENTIONAL_EFFECT"
    POSTERIOR_DIST = "POSTERIOR_DIST"
    POINT_ESTIMATE = "POINT_ESTIMATE"
    RAW_LATENT = "RAW_LATENT"
    IDENTIFIED_MECHANISM = "IDENTIFIED_MECHANISM"
    ELIGIBILITY_TRACE = "ELIGIBILITY_TRACE"
    VERIFIED_CAUSAL_CREDIT = "VERIFIED_CAUSAL_CREDIT"
    INTERACTION_SUPPORT = "INTERACTION_SUPPORT"
    PROSPECTIVE_SALIENCE = "PROSPECTIVE_SALIENCE"
    RETROSPECTIVE_SALIENCE = "RETROSPECTIVE_SALIENCE"
    SOLVER_CREDIT = "SOLVER_CREDIT"
    LEARNING_CREDIT = "LEARNING_CREDIT"


class SemanticContractError(TypeError):
    """Raised when an operator composition violates declared input/output semantics despite matching shapes."""


@dataclass(frozen=True)
class SemanticTensor:
    """Typed tensor carrying mathematical domain, semantic kind, units, precision, and uncertainty."""
    data: np.ndarray
    kind: SemanticKind
    dims: tuple[str, ...]
    units: str = "dimensionless"
    precision: str = "fp64"
    uncertainty: np.ndarray | None = None
    provenance: str = "unknown"
    t_env_s: float = 0.0

    def __post_init__(self) -> None:
        if len(self.dims) != self.data.ndim:
            raise SemanticContractError(
                f"Dimension name mismatch: dims={self.dims} vs shape={self.data.shape}"
            )
        if self.kind == SemanticKind.POSTERIOR_DIST and self.uncertainty is None:
            raise SemanticContractError(
                "POSTERIOR_DIST SemanticTensor MUST carry explicit `uncertainty` (MUT-R4-08)!"
            )


@dataclass(frozen=True)
class OperatorContract:
    """Formal operator contract C_i = (D_i, R_i, P_i, Q_i, I_i)."""
    op_id: str
    domain_kinds: tuple[SemanticKind, ...]
    range_kind: SemanticKind
    preconditions: tuple[str, ...]
    postconditions: tuple[str, ...]
    invariants: tuple[str, ...]
    precision_req: str = "fp64"
    complexity: str = "O(N D)"


@dataclass
class TypedOperator:
    contract: OperatorContract
    fn: Callable[[SemanticTensor], SemanticTensor]

    def __call__(self, inp: SemanticTensor) -> SemanticTensor:
        if inp.kind not in self.contract.domain_kinds:
            raise SemanticContractError(
                f"Operator '{self.contract.op_id}' rejected input kind '{inp.kind.value}' "
                f"(allowed: {[k.value for k in self.contract.domain_kinds]}; shape={inp.data.shape})!"
            )
        out = self.fn(inp)
        if out.kind != self.contract.range_kind:
            raise SemanticContractError(
                f"Operator '{self.contract.op_id}' postcondition violated: "
                f"expected '{self.contract.range_kind.value}', got '{out.kind.value}'!"
            )
        return out


_PRECISION_RANK = {"int8": 1, "bf16": 2, "fp16": 3, "fp32": 4, "fp64": 5}


def _higher_precision(p1: str, p2: str) -> str:
    return p1 if _PRECISION_RANK.get(p1, 5) >= _PRECISION_RANK.get(p2, 5) else p2


def compose_operators(op_first: TypedOperator, op_second: TypedOperator) -> TypedOperator:
    """Static + dynamic semantic composition O_second o O_first (`MUT-R4-14`).

    Rejects incompatible compositions AT COMPOSITION TIME even when tensor shapes match!
    """
    if op_first.contract.range_kind not in op_second.contract.domain_kinds:
        raise SemanticContractError(
            f"Incompatible composition {op_second.contract.op_id} o {op_first.contract.op_id}: "
            f"output '{op_first.contract.range_kind.value}' not in domain "
            f"{[k.value for k in op_second.contract.domain_kinds]}!"
        )
    merged = OperatorContract(
        op_id=f"{op_second.contract.op_id} o {op_first.contract.op_id}",
        domain_kinds=op_first.contract.domain_kinds,
        range_kind=op_second.contract.range_kind,
        preconditions=op_first.contract.preconditions,
        postconditions=op_second.contract.postconditions,
        invariants=op_first.contract.invariants + op_second.contract.invariants,
        precision_req=_higher_precision(op_first.contract.precision_req, op_second.contract.precision_req),
        complexity=f"{op_first.contract.complexity} + {op_second.contract.complexity}",
    )
    return TypedOperator(contract=merged, fn=lambda x: op_second(op_first(x)))
