"""CLAR-Causal Round 5 — R5-06: Meta-Policy Transplantation & Contract Enforcement.

Evaluates the cross-domain transplant matrix:
    T_ij = P(B_j, psi_i; theta_0, E_empty, O_0) - P(B_j, psi_0; theta_0, E_empty, O_0)
(using MAE reduction: MAE(B_j, psi_0) - MAE(B_j, psi_i) > 0 => positive transfer!)

Across 4 domains:
  D0: rapid_shift_nonlinear (dim=8)
  D1: moderate_shift_nonlinear (dim=8)
  D2: high_noise_drift (dim=8)
  D3: rotated_cross_dim (dim=12, arbitrary orthogonal rotation!)

Also verifies 100% rejection of incompatible meta-policy transplants by
`MetaPolicyContract` (schema mismatch, missing operator, dimension-bound mismatch).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROUND5_DIR = Path(__file__).resolve().parent.parent
if str(ROUND5_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND5_DIR))

from minimal.clar_minimal import (
    CLEAR_LEDGER,
    CLARMinimalState,
    ContractCompatibilityError,
    MetaLearningPolicy,
    MetaPolicyContract,
    RESET_OPTIMIZER,
    RESET_TASK_STATE,
    TRANSPLANT_META_STATE,
    verify_state_isolation,
)
from protocols.seed_guard_r5 import guard_seeds
from reference.metrics_r5 import paired_diff_ci, summarize_dist


def _load_factorial() -> Any:
    p = ROUND5_DIR / "meta-learning" / "factorial_isolation.py"
    spec = importlib.util.spec_from_file_location("clar_r5_fi_transplant", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def verify_incompatible_transplant_contracts() -> dict[str, bool]:
    """Verify MetaPolicyContract rejects all 3 incompatible transplant archetypes."""
    dst = CLARMinimalState.create(dim=8, seed=1)
    results: dict[str, bool] = {}

    # 1. Schema version mismatch
    bad_schema = CLARMinimalState.create(
        dim=8,
        seed=2,
        psi=MetaLearningPolicy.default(
            contract=MetaPolicyContract(schema_version="clar-r4-legacy-v0")
        ),
    )
    try:
        TRANSPLANT_META_STATE(dst, bad_schema)
        results["rejects_schema_mismatch"] = False
    except ContractCompatibilityError:
        results["rejects_schema_mismatch"] = True

    # 2. Missing required operator in destination
    bad_ops = CLARMinimalState.create(
        dim=8,
        seed=3,
        psi=MetaLearningPolicy.default(
            contract=MetaPolicyContract(
                operator_space=("rls_linear", "poly_resid", "unsupported_spectral_op")
            )
        ),
    )
    try:
        TRANSPLANT_META_STATE(dst, bad_ops)
        results["rejects_missing_operator"] = False
    except ContractCompatibilityError:
        results["rejects_missing_operator"] = True

    # 3. Dimension-bound policy transplanted into different dimension
    dst_dim12 = CLARMinimalState.create(
        dim=12,
        seed=4,
        psi=MetaLearningPolicy.default(
            contract=MetaPolicyContract(dimension_invariant=False, expected_dim=12)
        ),
    )
    src_dim8 = CLARMinimalState.create(
        dim=8,
        seed=5,
        psi=MetaLearningPolicy.default(
            contract=MetaPolicyContract(dimension_invariant=False, expected_dim=8)
        ),
    )
    try:
        TRANSPLANT_META_STATE(dst_dim12, src_dim8)
        results["rejects_dim_bound_mismatch"] = False
    except ContractCompatibilityError:
        results["rejects_dim_bound_mismatch"] = True

    # 4. Dimension-INVARIANT policy cleanly transplants from dim=8 to dim=12!
    dst_inv12 = CLARMinimalState.create(dim=12, seed=6)
    src_inv8 = CLARMinimalState.create(dim=8, seed=7)
    out = TRANSPLANT_META_STATE(dst_inv12, src_inv8)
    results["accepts_dim_invariant_8_to_12"] = (out.theta.dim == 12)
    return results


def run_r5_06_transplantation(
    seeds: list[int],
    split: str,
    *,
    eval_generator_prefix: str = "G5_dev",
) -> dict[str, Any]:
    """Build full 4x4 cross-domain & cross-dimension transplant matrix T_ij."""
    fi = _load_factorial()
    domains = [
        ("D0_rapid_shift_d8", "rapid_shift_nonlinear", 8, False),
        ("D1_moderate_shift_d8", "moderate_shift_nonlinear", 8, False),
        ("D2_high_noise_drift_d8", "high_noise_drift", 8, False),
        ("D3_rotated_crossdim_d12", "rapid_shift_nonlinear", 12, True),
    ]
    gen_names = [f"{eval_generator_prefix}_tr_{i}" for i in range(len(domains))]
    guarded = guard_seeds(seeds, split, generator_names=gen_names)

    n_dom = len(domains)
    # T_mat[i][j] accumulates per-seed MAE reduction on dest domain j from source psi_i
    t_mat: list[list[list[float]]] = [[[] for _ in range(n_dom)] for _ in range(n_dom)]
    off_diag_gains: list[float] = []
    cross_dim_gains: list[float] = []
    zero_leakage_verified = 0

    for s in guarded:
        # 1. Meta-train source policies psi_i on each source domain i
        src_states: list[CLARMinimalState] = []
        for i, (dname, reg, dim, rot) in enumerate(domains):
            src_tasks = [
                fi.generate_nonstationary_task(
                    seed=s * 1000 + i * 20 + k,
                    generator_name=f"src_{dname}_{k}",
                    dim=dim,
                    n_steps=100,
                    regime=reg,
                    rotate_obs=rot,
                )
                for k in range(3)
            ]
            psi_i, _, _ = fi.meta_train_policy(src_tasks, n_candidates=14, seed=s + i * 13)
            st_i = CLARMinimalState.create(dim=dim, seed=s + i, psi=psi_i)
            # Train st_i on src_tasks[0] so theta_i & ledger are populated (to prove NO leakage!)
            st_i = fi.evaluate_state_on_task(st_i, src_tasks[0]["obs"])["final_state"]
            src_states.append(st_i)

        # 2. Generate fresh destination tasks for each destination domain j
        dst_tasks_all = []
        base_maes = []
        for j, (dname, reg, dim, rot) in enumerate(domains):
            d_tasks = [
                fi.generate_nonstationary_task(
                    seed=s * 1000 + 500 + j * 20 + k,
                    generator_name=f"{eval_generator_prefix}_tr_{j}",
                    dim=dim,
                    n_steps=110,
                    regime=reg,
                    rotate_obs=rot,
                )
                for k in range(2)
            ]
            dst_tasks_all.append(d_tasks)
            st_base = CLARMinimalState.create(dim=dim, seed=s + 900 + j)
            b_mae = float(
                np.mean([fi.evaluate_state_on_task(st_base, dt["obs"])["mae"] for dt in d_tasks])
            )
            base_maes.append(b_mae)

        # 3. Transplant ONLY psi_i into fresh destination state j
        seed_off_diag = []
        for i in range(n_dom):
            for j, (_, _, dim_j, _) in enumerate(domains):
                st_dst = CLARMinimalState.create(dim=dim_j, seed=s + 900 + j)
                dig_pre = st_dst.component_digests()
                st_tr = TRANSPLANT_META_STATE(st_dst, src_states[i])
                st_tr = RESET_TASK_STATE(st_tr, seed=s + 900 + j)
                st_tr = CLEAR_LEDGER(st_tr)
                st_tr = RESET_OPTIMIZER(st_tr)
                verify_state_isolation(st_dst, st_tr, src_states[i], expect_meta_transplanted=True)
                zero_leakage_verified += 1
                tr_mae = float(
                    np.mean(
                        [
                            fi.evaluate_state_on_task(st_tr, dt["obs"])["mae"]
                            for dt in dst_tasks_all[j]
                        ]
                    )
                )
                gain = base_maes[j] - tr_mae
                t_mat[i][j].append(gain)
                if i != j:
                    seed_off_diag.append(gain)
        off_diag_gains.append(float(np.mean(seed_off_diag)))
        # Cross-dimension transfer: dim=8 sources (0,1,2) -> rotated dim=12 dest (3)
        cross_dim_gains.append(float(np.mean([t_mat[i][3][-1] for i in (0, 1, 2)])))

    matrix_summary = {
        domains[i][0]: {
            domains[j][0]: float(np.mean(t_mat[i][j])) for j in range(n_dom)
        }
        for i in range(n_dom)
    }

    contract_checks = verify_incompatible_transplant_contracts()
    return {
        "experiment": "R5-06",
        "split": split,
        "n_seeds": len(guarded),
        "domains": [d[0] for d in domains],
        "transplant_matrix_mae_reduction": matrix_summary,
        "off_diagonal_transfer": summarize_dist(off_diag_gains, higher_is_better=True),
        "off_diagonal_ci": paired_diff_ci(off_diag_gains, [0.0] * len(off_diag_gains)),
        "cross_dim_8_to_12_rotated": summarize_dist(cross_dim_gains, higher_is_better=True),
        "cross_dim_ci": paired_diff_ci(cross_dim_gains, [0.0] * len(cross_dim_gains)),
        "zero_leakage_transplants": zero_leakage_verified,
        "expected_total_transplants": len(guarded) * n_dom * n_dom,
        "contract_enforcement": contract_checks,
        "all_contracts_enforced": all(contract_checks.values()),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_r5_06_transplantation(list(range(51001, 51006)), "dev"), indent=2))
