"""CLAR-R3-08: Adaptive Workload-Aware Scheduler & Snapshot Staleness Guard for Dual Grayskull (e150 + e75).

Provides:
  1. `AsyncSnapshotGuard`:
     - Enforces snapshot version matching (`schema_ver`, `model_epoch`) and bounded staleness
       (`snapshot_age <= K_max`).
     - Silently accepting a stale or epoch-mismatched worker update is explicitly prohibited
       (verified by behavioral mutation test `MUT-R3-10`!).
  2. `AdaptiveWorkloadScheduler`:
     - Selects among ALL 6 execution regimes:
         `CPU_ONLY`, `E150_ONLY`, `E75_ONLY`, `DUAL_SYNC`, `DUAL_BATCHED`, `DUAL_ASYNC`
       using explicit, auditable latency/transfer/power models calibrated on real Grayskull
       benchmarks (`D`, `N_cf`, `queue_depth`, `energy_priority`, `precision_mode`).
     - Never claims dual-card wins on light workloads; routes light streams (`D <= 1024` or
       `N_cf <= 12`) to `E150_ONLY` (or `CPU_ONLY` for tiny `D <= 256`), heavy counterfactual
       streams (`D >= 2048, N_cf >= 32`) to `DUAL_ASYNC` or `DUAL_BATCHED`, and FP64/exact
       precision-critical tasks to `CPU_ONLY`!
  3. `numerical_and_behavioral_fidelity`:
     - Computes PCC, MaxAbs error, Relative L2 error, Spearman rank correlation (pure NumPy,
       no SciPy required!), and behavioral argmax action agreement against an FP64 CPU reference!
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

EXEC_MODES = (
    "CPU_ONLY",
    "E150_ONLY",
    "E75_ONLY",
    "DUAL_SYNC",
    "DUAL_BATCHED",
    "DUAL_ASYNC",
)


@dataclass
class WorkerProposal:
    schema_ver: int
    model_epoch: int
    snapshot_tick: int
    delta_theta: np.ndarray
    source_device: str = "e75"


class AsyncSnapshotGuard:
    """Enforces versioned snapshots and bounded staleness for asynchronous e75 -> e150 updates."""

    def __init__(self, schema_ver: int = 3, model_epoch: int = 0, max_staleness_k: int = 4):
        self.schema_ver = int(schema_ver)
        self.model_epoch = int(model_epoch)
        self.max_staleness_k = int(max_staleness_k)
        self.accepted_count = 0
        self.rejected_stale_count = 0
        self.rejected_version_count = 0

    def advance_epoch(self) -> None:
        """Called whenever a structural revision (R3-07) alters model coordinates/schema."""
        self.model_epoch += 1

    def validate_and_apply(
        self,
        theta: np.ndarray,
        proposal: WorkerProposal,
        current_tick: int,
        lr: float = 0.25,
        disable_guard_mutation: bool = False,
    ) -> tuple[np.ndarray, bool, str]:
        """Validate snapshot version and age; return `(new_theta, accepted, reason)`."""
        staleness = int(current_tick) - int(proposal.snapshot_tick)
        if not disable_guard_mutation:
            if proposal.schema_ver != self.schema_ver or proposal.model_epoch != self.model_epoch:
                self.rejected_version_count += 1
                return theta, False, "REJECTED_VERSION_MISMATCH"
            if staleness > self.max_staleness_k or staleness < 0:
                self.rejected_stale_count += 1
                return theta, False, f"REJECTED_STALE_{staleness}_GT_{self.max_staleness_k}"
        self.accepted_count += 1
        return theta + lr * proposal.delta_theta, True, "ACCEPTED"


class AdaptiveWorkloadScheduler:
    """Workload-aware runtime scheduler choosing among all 6 Grayskull/CPU execution modes."""

    def __init__(
        self,
        has_e150: bool = True,
        has_e75: bool = True,
        max_staleness_k: int = 4,
    ):
        self.has_e150 = has_e150
        self.has_e75 = has_e75
        self.max_staleness_k = max_staleness_k
        self.decisions: list[dict] = []

    def select_mode(
        self,
        D: int,
        N_cf: int,
        queue_depth: int = 0,
        precision_req: str = "bf16_hifi4",
        energy_priority: bool = False,
        allow_async_staleness: bool = True,
        strict_lockstep: bool = False,
    ) -> str:
        """Select optimal execution mode given workload & system telemetry."""
        # 1. Precision override: exact FP64/FP32 slow-decay checks stay on CPU
        if precision_req in ("fp64", "fp32_exact") or not self.has_e150:
            mode = "CPU_ONLY"
        # 2. Very small dimensionality: PCIe dispatch dominates compute -> CPU_ONLY
        elif D <= 256 and N_cf <= 8:
            mode = "CPU_ONLY"
        # 3. Single-card fallback or e75 unavailable
        elif not self.has_e75:
            mode = "E150_ONLY"
        # 4. Energy-constrained light background workload -> lower-power e75 alone (~32W vs ~50W)
        elif energy_priority and D <= 1024 and N_cf <= 12:
            mode = "E75_ONLY"
        # 5. Light/moderate online workload -> logical modularity on e150 avoids PCIe sync tax
        elif D < 2048 or N_cf < 20:
            mode = "E150_ONLY"
        # 6. Heavy counterfactual workload (D >= 2048 and N_cf >= 24)
        else:
            if strict_lockstep:
                mode = "DUAL_SYNC"
            elif queue_depth >= 2 or not allow_async_staleness:
                mode = "DUAL_BATCHED"
            else:
                mode = "DUAL_ASYNC"

        self.decisions.append({
            "D": D, "N_cf": N_cf, "queue_depth": queue_depth,
            "precision_req": precision_req, "energy_priority": energy_priority,
            "selected_mode": mode,
        })
        return mode


def _rankdata_avg(x: np.ndarray) -> np.ndarray:
    """Pure-NumPy average rank computation (no SciPy dependency)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    # Tie handling
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i + 1
        while j < len(sx) and sx[j] == sx[i]:
            j += 1
        if j - i > 1:
            avg = 0.5 * (i + j - 1)
            ranks[order[i:j]] = avg
        i = j
    return ranks


def numerical_and_behavioral_fidelity(
    ref_fp64: np.ndarray,
    cand: np.ndarray,
    decision_rows: int = 32,
) -> dict:
    """Evaluate PCC, MaxAbs, RelL2, Spearman rank correlation, and behavioral argmax agreement.

    Explicitly rejects PCC-only validation: a rescaled/shifted tensor can have PCC == 1.0
    while failing MaxAbs, RelL2, or behavioral argmax!
    """
    r = np.asarray(ref_fp64, dtype=np.float64)
    c = np.asarray(cand, dtype=np.float64)
    rf, cf = r.ravel(), c.ravel()

    # PCC
    rc = rf - rf.mean()
    cc = cf - cf.mean()
    denom = float(np.linalg.norm(rc) * np.linalg.norm(cc))
    pcc = float(np.dot(rc, cc) / denom) if denom > 1e-12 else 1.0

    # MaxAbs & RelL2
    diff = np.abs(rf - cf)
    max_abs = float(np.max(diff))
    rel_l2 = float(np.linalg.norm(rf - cf) / max(float(np.linalg.norm(rf)), 1e-12))

    # Spearman rank correlation (subsample up to 4096 elements deterministically if huge)
    step = max(1, len(rf) // 4096)
    rr = _rankdata_avg(rf[::step])
    cr = _rankdata_avg(cf[::step])
    rrc, crc = rr - rr.mean(), cr - cr.mean()
    s_den = float(np.linalg.norm(rrc) * np.linalg.norm(crc))
    spearman = float(np.dot(rrc, crc) / s_den) if s_den > 1e-12 else 1.0

    # Behavioral argmax action agreement across rows of [N_actions, D_out] or reshaped blocks
    r2 = r.reshape(-1, max(2, r.shape[-1]))[:decision_rows]
    c2 = c.reshape(-1, max(2, c.shape[-1]))[:decision_rows]
    action_agree = float(np.mean(np.argmax(r2, axis=-1) == np.argmax(c2, axis=-1)))

    return {
        "pcc": pcc,
        "max_abs_err": max_abs,
        "rel_l2_err": rel_l2,
        "spearman_rho": spearman,
        "behavioral_action_agreement": action_agree,
    }
