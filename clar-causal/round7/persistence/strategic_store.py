"""CLAR-R7-01: Transactional SQLite Persistent Strategic State & Event-Sourced Ledger.

Implements:
- All 16 required GoalRecord fields & all 11 explicit statuses.
- All 9 dependency semantics with strict cycle rejection (MUT-R7-06).
- Authorization enforcement (MUT-R7-13).
- Verified != LLM-claimed completion (MUT-R7-01, MUT-R7-18).
- Crash-safe SQLite WAL persistence & idempotent consequential action reconciliation (MUT-R7-09, MUT-R7-10).
- Explicit 7-clock tracking and assumption expiry/invalidation.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from evaluators.immutable_verifier_r7 import ImmutableVerifierR7, VerificationIntegrityError, VerificationVerdict


class GoalStatus(str, Enum):
    PROPOSED = "PROPOSED"
    READY = "READY"
    ACTIVE = "ACTIVE"
    BLOCKED = "BLOCKED"
    AWAITING_AUTHORIZATION = "AWAITING_AUTHORIZATION"
    AWAITING_EXTERNAL_RESULT = "AWAITING_EXTERNAL_RESULT"
    COMPLETED_UNVERIFIED = "COMPLETED_UNVERIFIED"
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    SUPERSEDED = "SUPERSEDED"
    CANCELLED = "CANCELLED"


class DependencyType(str, Enum):
    AND_PREREQ = "AND"
    OR_PREREQ = "OR"
    CONDITIONAL = "CONDITIONAL"
    TEMPORAL = "TEMPORAL"
    MUTEX = "MUTEX"
    SHARED_PREREQ = "SHARED_PREREQ"
    RESOURCE_CONFLICT = "RESOURCE_CONFLICT"
    VERIFICATION = "VERIFICATION"
    EXTERNAL = "EXTERNAL"


ACYCLIC_DEP_TYPES = {
    DependencyType.AND_PREREQ,
    DependencyType.OR_PREREQ,
    DependencyType.CONDITIONAL,
    DependencyType.TEMPORAL,
    DependencyType.SHARED_PREREQ,
    DependencyType.VERIFICATION,
    DependencyType.EXTERNAL,
}


class AuthorizationError(PermissionError):
    """Raised when an unauthorized objective modification or action is attempted (MUT-R7-13)."""


class CircularDependencyError(ValueError):
    """Raised when adding a dependency edge introduces a cycle (MUT-R7-06)."""


class DuplicateActionError(RuntimeError):
    """Raised when attempting to re-execute an already completed consequential action (MUT-R7-10)."""


@dataclass(frozen=True)
class AuthorizationToken:
    token_id: str
    scope_objectives: tuple[str, ...]
    granted_by: str = "user_principal"
    allow_consequential: bool = True

    def authorizes(self, goal_id: str) -> bool:
        return "*" in self.scope_objectives or goal_id in self.scope_objectives


@dataclass
class ResourceVector:
    time_s: float = 0.0
    tokens: int = 0
    tool_calls: int = 0
    compute_ops: int = 0
    memory_mb: float = 0.0
    energy_j: float = 0.0

    def __add__(self, other: "ResourceVector") -> "ResourceVector":
        return ResourceVector(
            time_s=self.time_s + other.time_s,
            tokens=self.tokens + other.tokens,
            tool_calls=self.tool_calls + other.tool_calls,
            compute_ops=self.compute_ops + other.compute_ops,
            memory_mb=max(self.memory_mb, other.memory_mb),
            energy_j=self.energy_j + other.energy_j,
        )

    def within_budget(self, budget: "ResourceVector") -> bool:
        return (
            self.time_s <= budget.time_s + 1e-9
            and self.tokens <= budget.tokens
            and self.tool_calls <= budget.tool_calls
            and self.compute_ops <= budget.compute_ops
            and self.memory_mb <= budget.memory_mb + 1e-9
            and self.energy_j <= budget.energy_j + 1e-9
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ResourceVector":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class ClocksR7:
    """Seven separated clocks (Section 26): executive sleeps at 0 compute between events."""
    t_phys: float = 0.0
    t_env: int = 0
    t_session: int = 1
    t_plan: int = 0
    t_learn: int = 0
    t_exec: int = 0
    t_verif: int = 0


@dataclass
class GoalRecord:
    """All 16 mandatory Section 7 fields."""
    goal_id: str
    parent_goal: str | None
    authorization_reference: str
    goal_predicate: str
    preconditions: list[str]
    postconditions: list[str]
    dependencies: list[str]
    priority: float
    resource_budget: dict[str, Any]
    deadline_if_applicable: float | None
    verification_method: str
    assumptions: list[str]
    blocking_conditions: list[str]
    status: str = GoalStatus.PROPOSED.value
    evidence_references: list[str] = field(default_factory=list)
    revision_history: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class DependencyEdge:
    src_goal_id: str  # Prerequisite / source
    dst_goal_id: str  # Dependent / target
    dep_type: str = DependencyType.AND_PREREQ.value
    condition: str = ""


@dataclass
class AssumptionRecord:
    assumption_id: str
    description: str
    valid: bool = True
    created_t_phys: float = 0.0
    expires_t_phys: float | None = None
    invalidation_evidence: str = ""
    affected_goals: list[str] = field(default_factory=list)


class StrategicStore:
    """Crash-safe transactional SQLite WAL strategic state + append-only event ledger."""

    SCHEMA_SQL = """
    PRAGMA journal_mode=WAL;
    PRAGMA synchronous=FULL;
    PRAGMA foreign_keys=ON;

    CREATE TABLE IF NOT EXISTS goals (
        goal_id TEXT PRIMARY KEY,
        payload_json TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS dependencies (
        src_goal_id TEXT NOT NULL,
        dst_goal_id TEXT NOT NULL,
        dep_type TEXT NOT NULL,
        condition TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (src_goal_id, dst_goal_id, dep_type)
    );
    CREATE TABLE IF NOT EXISTS assumptions (
        assumption_id TEXT PRIMARY KEY,
        payload_json TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS ledger_events (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id TEXT UNIQUE NOT NULL,
        event_type TEXT NOT NULL,
        t_phys REAL NOT NULL,
        t_env INTEGER NOT NULL,
        t_session INTEGER NOT NULL,
        payload_json TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS action_journal (
        idempotency_key TEXT PRIMARY KEY,
        goal_id TEXT NOT NULL,
        action_name TEXT NOT NULL,
        consequential INTEGER NOT NULL,
        state TEXT NOT NULL, -- IN_FLIGHT | COMPLETED_ACKED | RECONCILED_DONE | FAILED
        result_json TEXT NOT NULL DEFAULT '{}',
        t_phys REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS kv_meta (
        k TEXT PRIMARY KEY,
        v_json TEXT NOT NULL
    );
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), isolation_level=None)
        self._conn.executescript(self.SCHEMA_SQL)
        if self.get_meta("clocks") is None:
            self.set_meta("clocks", asdict(ClocksR7()))
        if self.get_meta("consumed_resources") is None:
            self.set_meta("consumed_resources", ResourceVector().to_dict())

    def close(self) -> None:
        self._conn.close()

    def _begin(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")

    def _commit(self) -> None:
        self._conn.execute("COMMIT")

    def _rollback(self) -> None:
        self._conn.execute("ROLLBACK")

    def set_meta(self, key: str, value: Any) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO kv_meta (k, v_json) VALUES (?, ?)",
            (key, json.dumps(value, sort_keys=True)),
        )

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self._conn.execute("SELECT v_json FROM kv_meta WHERE k = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def get_clocks(self) -> ClocksR7:
        return ClocksR7(**self.get_meta("clocks"))

    def update_clocks(self, **kwargs: Any) -> ClocksR7:
        c = self.get_clocks()
        for k, v in kwargs.items():
            setattr(c, k, v)
        self.set_meta("clocks", asdict(c))
        return c

    def record_resource_usage(self, delta: ResourceVector) -> ResourceVector:
        cur = ResourceVector.from_dict(self.get_meta("consumed_resources"))
        updated = cur + delta
        self.set_meta("consumed_resources", updated.to_dict())
        return updated

    def get_consumed_resources(self) -> ResourceVector:
        return ResourceVector.from_dict(self.get_meta("consumed_resources"))

    def append_event(
        self,
        event_id: str,
        event_type: str,
        payload: dict[str, Any],
        *,
        t_phys: float | None = None,
    ) -> bool:
        """Idempotent event append (handles duplicate observations cleanly)."""
        c = self.get_clocks()
        tp = time.time() if t_phys is None else float(t_phys)
        try:
            self._conn.execute(
                "INSERT INTO ledger_events (event_id, event_type, t_phys, t_env, t_session, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
                (event_id, event_type, tp, c.t_env, c.t_session, json.dumps(payload, sort_keys=True)),
            )
            return True
        except sqlite3.IntegrityError:
            return False  # Duplicate observation safely ignored

    def list_events(self, event_type: str | None = None) -> list[dict[str, Any]]:
        if event_type:
            rows = self._conn.execute(
                "SELECT seq, event_id, event_type, t_phys, t_env, t_session, payload_json FROM ledger_events WHERE event_type = ? ORDER BY seq",
                (event_type,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT seq, event_id, event_type, t_phys, t_env, t_session, payload_json FROM ledger_events ORDER BY seq"
            ).fetchall()
        return [
            {
                "seq": r[0],
                "event_id": r[1],
                "event_type": r[2],
                "t_phys": r[3],
                "t_env": r[4],
                "t_session": r[5],
                "payload": json.loads(r[6]),
            }
            for r in rows
        ]

    # --- Goal CRUD & Authorization ---

    def register_goal(self, goal: GoalRecord, auth: AuthorizationToken) -> None:
        if not auth.authorizes(goal.goal_id) and (goal.parent_goal is None or not auth.authorizes(goal.parent_goal)):
            raise AuthorizationError(
                f"Token {auth.token_id!r} does not authorize objective {goal.goal_id!r} (MUT-R7-13)."
            )
        if goal.status == GoalStatus.VERIFIED.value:
            raise VerificationIntegrityError("Cannot register a new goal directly as VERIFIED (MUT-R7-01).")
        goal.authorization_reference = auth.token_id
        self._begin()
        try:
            self._conn.execute(
                "INSERT OR REPLACE INTO goals (goal_id, payload_json) VALUES (?, ?)",
                (goal.goal_id, json.dumps(asdict(goal), sort_keys=True)),
            )
            self.append_event(
                f"register_goal:{goal.goal_id}:{len(goal.revision_history)}",
                "GOAL_REGISTERED",
                {"goal_id": goal.goal_id, "parent": goal.parent_goal, "auth": auth.token_id},
            )
            self._commit()
        except Exception:
            self._rollback()
            raise

    def get_goal(self, goal_id: str) -> GoalRecord | None:
        row = self._conn.execute("SELECT payload_json FROM goals WHERE goal_id = ?", (goal_id,)).fetchone()
        return GoalRecord(**json.loads(row[0])) if row else None

    def list_goals(self) -> list[GoalRecord]:
        rows = self._conn.execute("SELECT payload_json FROM goals ORDER BY goal_id").fetchall()
        return [GoalRecord(**json.loads(r[0])) for r in rows]

    def update_goal_status(
        self,
        goal_id: str,
        new_status: GoalStatus,
        *,
        auth: AuthorizationToken | None = None,
        verdict: VerificationVerdict | None = None,
        verifier: ImmutableVerifierR7 | None = None,
        reason: str = "",
    ) -> GoalRecord:
        goal = self.get_goal(goal_id)
        if goal is None:
            raise KeyError(f"Unknown goal_id: {goal_id!r}")
        if new_status in {GoalStatus.CANCELLED, GoalStatus.SUPERSEDED} or (
            auth is not None and not auth.authorizes(goal_id)
        ):
            if auth is None or not auth.authorizes(goal_id):
                raise AuthorizationError(
                    f"Modifying objective {goal_id!r} to {new_status.value} requires valid authorization (MUT-R7-13)."
                )
        if new_status == GoalStatus.VERIFIED:
            if verdict is None or verifier is None:
                raise VerificationIntegrityError(
                    f"Cannot mark goal {goal_id!r} VERIFIED without signed external verifier verdict (MUT-R7-01)."
                )
            verifier.assert_valid_verdict(verdict)
            if verdict.goal_id != goal_id or not verdict.passed:
                raise VerificationIntegrityError(
                    f"Verdict does not confirm passing verification for goal {goal_id!r} (MUT-R7-01/18)."
                )
            if verdict.evidence_hash not in goal.evidence_references:
                goal.evidence_references.append(verdict.evidence_hash)

        old_status = goal.status
        goal.status = new_status.value
        goal.revision_history.append(
            {"from": old_status, "to": new_status.value, "reason": reason, "t_phys": time.time()}
        )
        self._begin()
        try:
            self._conn.execute(
                "UPDATE goals SET payload_json = ? WHERE goal_id = ?",
                (json.dumps(asdict(goal), sort_keys=True), goal_id),
            )
            self.append_event(
                f"status:{goal_id}:{len(goal.revision_history)}:{new_status.value}",
                "GOAL_STATUS_CHANGED",
                {"goal_id": goal_id, "from": old_status, "to": new_status.value, "reason": reason},
            )
            self._commit()
        except Exception:
            self._rollback()
            raise
        return goal

    def mark_llm_claimed_complete(self, goal_id: str, claim_note: str = "") -> GoalRecord:
        """LLM completion assertion transitions ONLY to COMPLETED_UNVERIFIED (never VERIFIED!)."""
        return self.update_goal_status(goal_id, GoalStatus.COMPLETED_UNVERIFIED, reason=f"llm_claim:{claim_note}")

    # --- Dependency Graph & Cycle Detection ---

    def list_dependencies(self) -> list[DependencyEdge]:
        rows = self._conn.execute(
            "SELECT src_goal_id, dst_goal_id, dep_type, condition FROM dependencies ORDER BY src_goal_id, dst_goal_id"
        ).fetchall()
        return [DependencyEdge(*r) for r in rows]

    def _has_path(self, start: str, target: str) -> bool:
        adj: dict[str, list[str]] = {}
        for e in self.list_dependencies():
            if DependencyType(e.dep_type) in ACYCLIC_DEP_TYPES:
                adj.setdefault(e.src_goal_id, []).append(e.dst_goal_id)
        seen: set[str] = set()
        stack = [start]
        while stack:
            node = stack.pop()
            if node == target:
                return True
            if node in seen:
                continue
            seen.add(node)
            stack.extend(adj.get(node, []))
        return False

    def add_dependency(self, edge: DependencyEdge) -> None:
        dt = DependencyType(edge.dep_type)
        if edge.src_goal_id == edge.dst_goal_id:
            raise CircularDependencyError(f"Self-loop dependency on {edge.src_goal_id!r} forbidden (MUT-R7-06).")
        if dt in ACYCLIC_DEP_TYPES and self._has_path(edge.dst_goal_id, edge.src_goal_id):
            raise CircularDependencyError(
                f"Adding {edge.src_goal_id} -> {edge.dst_goal_id} ({dt.value}) creates a cycle (MUT-R7-06)."
            )
        self._begin()
        try:
            self._conn.execute(
                "INSERT OR REPLACE INTO dependencies (src_goal_id, dst_goal_id, dep_type, condition) VALUES (?, ?, ?, ?)",
                (edge.src_goal_id, edge.dst_goal_id, dt.value, edge.condition),
            )
            dst = self.get_goal(edge.dst_goal_id)
            if dst and edge.src_goal_id not in dst.dependencies:
                dst.dependencies.append(edge.src_goal_id)
                self._conn.execute(
                    "UPDATE goals SET payload_json = ? WHERE goal_id = ?",
                    (json.dumps(asdict(dst), sort_keys=True), dst.goal_id),
                )
            self._commit()
        except Exception:
            self._rollback()
            raise

    def remove_dependency(self, src_goal_id: str, dst_goal_id: str, dep_type: str | None = None) -> None:
        if dep_type:
            self._conn.execute(
                "DELETE FROM dependencies WHERE src_goal_id = ? AND dst_goal_id = ? AND dep_type = ?",
                (src_goal_id, dst_goal_id, dep_type),
            )
        else:
            self._conn.execute(
                "DELETE FROM dependencies WHERE src_goal_id = ? AND dst_goal_id = ?",
                (src_goal_id, dst_goal_id),
            )

    def get_blockers(self, goal_id: str, context_flags: dict[str, bool] | None = None) -> list[str]:
        """Compute unmet prerequisites respecting AND, OR, CONDITIONAL, symmetric MUTEX, VERIFICATION semantics."""
        all_edges = self.list_dependencies()
        edges = [e for e in all_edges if e.dst_goal_id == goal_id]
        blockers: list[str] = []
        or_groups: list[DependencyEdge] = []
        cflags = context_flags or {}
        for e in edges:
            dt = DependencyType(e.dep_type)
            src = self.get_goal(e.src_goal_id)
            src_verified = src is not None and src.status == GoalStatus.VERIFIED.value
            if dt == DependencyType.OR_PREREQ:
                or_groups.append(e)
            elif dt == DependencyType.MUTEX:
                if src is not None and src.status in {GoalStatus.ACTIVE.value, GoalStatus.VERIFIED.value}:
                    blockers.append(f"MUTEX_CONFLICT:{e.src_goal_id}")
            elif dt == DependencyType.CONDITIONAL:
                # Conditional dependency is active only if condition flag holds (or condition is empty)
                if (not e.condition) or bool(cflags.get(e.condition, True)):
                    if not src_verified:
                        blockers.append(f"COND:{e.src_goal_id}")
            elif dt in {
                DependencyType.AND_PREREQ,
                DependencyType.TEMPORAL,
                DependencyType.SHARED_PREREQ,
                DependencyType.VERIFICATION,
                DependencyType.EXTERNAL,
                DependencyType.RESOURCE_CONFLICT,
            }:
                if not src_verified:
                    blockers.append(e.src_goal_id)
        # Symmetric MUTEX check in reverse direction (Audit MEDIUM-1)
        for e in all_edges:
            if e.src_goal_id == goal_id and DependencyType(e.dep_type) == DependencyType.MUTEX:
                other = self.get_goal(e.dst_goal_id)
                if other is not None and other.status in {GoalStatus.ACTIVE.value, GoalStatus.VERIFIED.value}:
                    blockers.append(f"MUTEX_CONFLICT:{e.dst_goal_id}")
        if or_groups:
            if not any(
                (self.get_goal(e.src_goal_id) is not None and self.get_goal(e.src_goal_id).status == GoalStatus.VERIFIED.value)
                for e in or_groups
            ):
                blockers.append("OR_UNMET:" + "|".join(e.src_goal_id for e in or_groups))
        # Also include invalidated assumptions affecting this goal
        for a in self.list_assumptions():
            if not a.valid and goal_id in a.affected_goals:
                blockers.append(f"INVALIDATED_ASSUMPTION:{a.assumption_id}")
        return blockers

    def get_ready_goals(self) -> list[GoalRecord]:
        ready: list[GoalRecord] = []
        for g in self.list_goals():
            if g.status in {GoalStatus.PROPOSED.value, GoalStatus.READY.value, GoalStatus.BLOCKED.value}:
                if not self.get_blockers(g.goal_id):
                    ready.append(g)
        return sorted(ready, key=lambda x: (-x.priority, x.goal_id))

    # --- Assumptions & Time-Sensitive Expiry ---

    def register_assumption(self, assumption: AssumptionRecord) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO assumptions (assumption_id, payload_json) VALUES (?, ?)",
            (assumption.assumption_id, json.dumps(asdict(assumption), sort_keys=True)),
        )

    def list_assumptions(self) -> list[AssumptionRecord]:
        rows = self._conn.execute("SELECT payload_json FROM assumptions ORDER BY assumption_id").fetchall()
        return [AssumptionRecord(**json.loads(r[0])) for r in rows]

    def invalidate_assumption(self, assumption_id: str, evidence: str) -> AssumptionRecord:
        row = self._conn.execute("SELECT payload_json FROM assumptions WHERE assumption_id = ?", (assumption_id,)).fetchone()
        if not row:
            raise KeyError(f"Unknown assumption_id: {assumption_id!r}")
        a = AssumptionRecord(**json.loads(row[0]))
        a.valid = False
        a.invalidation_evidence = evidence
        self._begin()
        try:
            self._conn.execute(
                "UPDATE assumptions SET payload_json = ? WHERE assumption_id = ?",
                (json.dumps(asdict(a), sort_keys=True), assumption_id),
            )
            self.append_event(
                f"invalidate_assumption:{assumption_id}:{hashlib.md5(evidence.encode()).hexdigest()[:8]}",
                "ASSUMPTION_INVALIDATED",
                {"assumption_id": assumption_id, "evidence": evidence, "affected_goals": a.affected_goals},
            )
            self._commit()
        except Exception:
            self._rollback()
            raise
        return a

    def expire_assumptions(self, current_t_phys: float) -> list[str]:
        """Expire time-sensitive assumptions without decaying verified facts in ledger_events."""
        expired: list[str] = []
        for a in self.list_assumptions():
            if a.valid and a.expires_t_phys is not None and current_t_phys >= a.expires_t_phys:
                self.invalidate_assumption(a.assumption_id, f"expired_at_t_phys={current_t_phys}")
                expired.append(a.assumption_id)
        return expired

    # --- Idempotent Consequential Action Journal (Crash / Lost-Ack Recovery) ---

    def begin_action(self, idempotency_key: str, goal_id: str, action_name: str, *, consequential: bool = True) -> None:
        self._begin()
        try:
            row = self._conn.execute(
                "SELECT state FROM action_journal WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if row is not None:
                state = row[0]
                if consequential and state in {"COMPLETED_ACKED", "RECONCILED_DONE"}:
                    raise DuplicateActionError(
                        f"Consequential action {idempotency_key!r} already completed ({state}); duplicate execution forbidden (MUT-R7-10)."
                    )
                if consequential and state == "IN_FLIGHT":
                    raise DuplicateActionError(
                        f"Consequential action {idempotency_key!r} is IN_FLIGHT from interrupted session; reconcile environment before retrying (MUT-R7-10)."
                    )
            self._conn.execute(
                "INSERT OR REPLACE INTO action_journal (idempotency_key, goal_id, action_name, consequential, state, result_json, t_phys) VALUES (?, ?, ?, ?, 'IN_FLIGHT', '{}', ?)",
                (idempotency_key, goal_id, action_name, int(consequential), time.time()),
            )
            self._commit()
        except Exception:
            self._rollback()
            raise

    def complete_action_ack(self, idempotency_key: str, result: dict[str, Any], *, failed: bool = False) -> None:
        st = "FAILED" if failed else "COMPLETED_ACKED"
        self._conn.execute(
            "UPDATE action_journal SET state = ?, result_json = ? WHERE idempotency_key = ?",
            (st, json.dumps(result, sort_keys=True), idempotency_key),
        )

    def list_in_flight_actions(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT idempotency_key, goal_id, action_name, consequential, t_phys FROM action_journal WHERE state = 'IN_FLIGHT'"
        ).fetchall()
        return [
            {"idempotency_key": r[0], "goal_id": r[1], "action_name": r[2], "consequential": bool(r[3]), "t_phys": r[4]}
            for r in rows
        ]

    def reconcile_in_flight_action(
        self,
        idempotency_key: str,
        env_probe_fn: Any,
    ) -> str:
        """Check actual environmental state after crash/lost-ack before retrying."""
        already_applied = bool(env_probe_fn(idempotency_key))
        new_state = "RECONCILED_DONE" if already_applied else "FAILED"
        self._conn.execute(
            "UPDATE action_journal SET state = ?, result_json = ? WHERE idempotency_key = ?",
            (new_state, json.dumps({"reconciled_applied": already_applied}), idempotency_key),
        )
        self.append_event(
            f"reconcile:{idempotency_key}:{new_state}",
            "ACTION_RECONCILED",
            {"idempotency_key": idempotency_key, "reconciled_state": new_state},
        )
        return new_state

    def state_digest(self) -> str:
        """Deterministic SHA-256 hash of strategic state for crash-restoration verification."""
        snapshot = {
            "goals": [asdict(g) for g in self.list_goals()],
            "dependencies": [asdict(d) for d in self.list_dependencies()],
            "assumptions": [asdict(a) for a in self.list_assumptions()],
            "clocks": asdict(self.get_clocks()),
            "consumed": self.get_consumed_resources().to_dict(),
        }
        return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode("utf-8")).hexdigest()
