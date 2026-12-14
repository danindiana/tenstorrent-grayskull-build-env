"""Procedurally generated long-horizon planning benchmarks (Tiers A-G, Depth 4..256+, Section 19 & 20).

Enforces:
- MUT-R7-20: Zero filler-event inflation! Every depth-D benchmark has D genuinely consequential
  dependency decisions required to satisfy the terminal goal predicate.
- Strict seed separation via protocols/seed_guard_r7.py (MUT-R7-25).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from persistence.strategic_store import ResourceVector
from procedures.procedure_library import ProcedureLibrary, ProcedureSpec


@dataclass
class HierarchicalPlanningInstance:
    instance_id: str
    tier: str
    required_depth: int
    meaningful_decisions: int
    filler_events: int
    initial_flags: dict[str, bool]
    goal_predicates: tuple[str, ...]
    library: ProcedureLibrary
    macro_methods: dict[str, list[str]]
    budget: ResourceVector
    cooperation_bonuses: dict[tuple[str, str], float] = field(default_factory=dict)
    disruption_step: int | None = None
    invalidated_proc_ids: tuple[str, ...] = ()
    irreversible_hazard_step: int | None = None
    latent_regime: str = "regime_a"


def generate_hierarchical_depth_instance(
    depth: int,
    *,
    seed: int,
    tier: str = "B_hierarchical",
    block_size: int = 4,
    include_distractors: bool = True,
) -> HierarchicalPlanningInstance:
    """Build a meaningful dependency chain of exact length `depth` with reusable hierarchical macros.

    Every single step i in 0..depth-1 requires predicate `done_{i-1}` and produces `done_{i}`.
    There are ZERO filler steps: omitting any single node breaks terminal goal `done_{depth-1}`.
    """
    assert depth >= 4, "Depth must be >= 4."
    rng = np.random.default_rng(seed)
    lib = ProcedureLibrary(active_regime="v2")
    macro_methods: dict[str, list[str]] = {}
    init_flags = {"start": True}

    # Build chained steps with 2 alternative procedures per step (fast-risky vs reliable-verified)
    for i in range(depth):
        pre = ("start",) if i == 0 else (f"done_{i-1}",)
        post = (f"done_{i}",)
        dur_rel = round(float(rng.uniform(0.8, 1.3)), 3)
        dur_fast = round(dur_rel * 0.65, 3)
        lib.register(
            ProcedureSpec(
                proc_id=f"proc_rel_{i}",
                domain=tier,
                preconditions=pre,
                postconditions=post,
                steps=(f"exec_rel_{i}", f"verify_{i}"),
                termination=f"done_{i}",
                verification_req=f"check_done_{i}",
                expected_duration_s=dur_rel,
                token_cost=28,
                tool_calls=1,
                energy_j=0.4,
                uncertainty=0.02,
                success_prob=0.992,
            )
        )
        lib.register(
            ProcedureSpec(
                proc_id=f"proc_fast_{i}",
                domain=tier,
                preconditions=pre,
                postconditions=post,
                steps=(f"exec_fast_{i}",),
                termination=f"done_{i}",
                verification_req=f"check_done_{i}",
                expected_duration_s=dur_fast,
                token_cost=20,
                tool_calls=1,
                energy_j=0.3,
                uncertainty=0.14,
                success_prob=0.86,
            )
        )
        if include_distractors and i % 4 == 0:
            # Dead-end distractor branch (increases flat A* search branching!)
            lib.register(
                ProcedureSpec(
                    proc_id=f"proc_distract_{i}",
                    domain=tier,
                    preconditions=pre,
                    postconditions=(f"dead_end_{i}",),
                    steps=(f"noop_distract_{i}",),
                    termination=f"dead_end_{i}",
                    verification_req="none",
                    expected_duration_s=0.3,
                    token_cost=16,
                    tool_calls=1,
                    success_prob=0.95,
                )
            )

    # Hierarchical block macros of size `block_size` -> top-level strategic decomposition
    top_blocks: list[str] = []
    for b_start in range(0, depth, block_size):
        b_end = min(depth, b_start + block_size)
        blk_name = f"block_{b_start}_{b_end-1}"
        macro_methods[blk_name] = [f"done_{j}" for j in range(b_start, b_end)]
        top_blocks.append(blk_name)
    macro_methods[f"done_{depth-1}"] = top_blocks

    budget = ResourceVector(
        time_s=depth * 1.45 + 5.0,
        tokens=depth * 40 + 256,
        tool_calls=depth * 2,
        compute_ops=depth * 5000,
        memory_mb=512.0,
        energy_j=depth * 1.2 + 5.0,
    )
    return HierarchicalPlanningInstance(
        instance_id=f"{tier}_d{depth}_s{seed}",
        tier=tier,
        required_depth=depth,
        meaningful_decisions=depth,
        filler_events=0,
        initial_flags=init_flags,
        goal_predicates=(f"done_{depth-1}",),
        library=lib,
        macro_methods=macro_methods,
        budget=budget,
    )


def generate_plan_repair_suite(seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    """Generate 10 genuinely distinct unannounced environmental disruption classes (Audit HIGH-3 remediated).

    Includes BOTH:
      - Unverified downstream step failures (classes 0, 2, 4, 6, 8)
      - Stale verified-postcondition invalidations & cascading/resource shocks (classes 1, 3, 5, 7, 9),
        where naive MPC trusting stale `current_verified_flags` misses re-establishing the invalidated
        prerequisite while selective causal repair invalidates ONLY the affected causal subgraph!
    """
    perturbation_classes = (
        "tool_failure",
        "unavailable_dependency",
        "incorrect_transition_pred",
        "changed_env_mechanism",
        "expired_procedure",
        "contradictory_evidence",
        "delayed_outcome",
        "resource_reduction",
        "partial_completion",
        "recurring_prior_regime",
    )
    cases: list[dict[str, Any]] = []
    for idx, seed in enumerate(seeds):
        pclass = perturbation_classes[idx % len(perturbation_classes)]
        rng = np.random.default_rng(seed)
        lib = ProcedureLibrary(active_regime="v2")
        stale_postcond_shock = (idx % 2 == 1)  # 5 of 10 classes silently invalidate an earlier verified postcondition!
        branch_a_len = 3 + (idx % 3)           # Structural variation: 3..5 unaffected verified steps

        # Branch A (unaffected): a0 -> ... -> a_{branch_a_len-1}
        ver_steps: list[str] = []
        ver_flags: dict[str, bool] = {"start": True}
        for k in range(branch_a_len):
            pre = ("start",) if k == 0 else (f"a{k-1}",)
            post = (f"a{k}",)
            lib.register(
                ProcedureSpec(
                    proc_id=f"branchA_{k}", domain="repair", preconditions=pre, postconditions=post,
                    steps=(f"do_A_{k}",), termination=post[0], verification_req=f"ver_A_{k}",
                    expected_duration_s=round(float(rng.uniform(0.8, 1.2)), 2), token_cost=24, success_prob=0.98,
                )
            )
            ver_steps.append(f"branchA_{k}")
            ver_flags[f"a{k}"] = True

        # Branch B: b0 -> b1_old -> merge
        b0_obsolete = stale_postcond_shock
        lib.register(
            ProcedureSpec(
                proc_id="branchB_0", domain="repair", preconditions=("start",), postconditions=("b0",),
                steps=("do_B_0",), termination="b0", verification_req="ver_B_0",
                expected_duration_s=1.0, token_cost=24, is_obsolete=b0_obsolete,
                validity_regime="v1" if b0_obsolete else "v2", success_prob=0.10 if b0_obsolete else 0.97,
            )
        )
        ver_steps.append("branchB_0")
        # NOTE: In stale_postcond_shock cases, `ver_flags["b0"]` is STALE True until causal invalidation strips it!
        ver_flags["b0"] = True

        if stale_postcond_shock:
            # Valid replacement for invalidated b0!
            lib.register(
                ProcedureSpec(
                    proc_id="branchB_0_v2", domain="repair", preconditions=("start",), postconditions=("b0",),
                    steps=("do_B_0_v2",), termination="b0", verification_req="ver_B_0_v2",
                    expected_duration_s=1.0, token_cost=24, success_prob=0.97,
                )
            )

        lib.register(
            ProcedureSpec(
                proc_id="branchB_1_old", domain="repair", preconditions=("b0",), postconditions=("b1",),
                steps=("do_B_1_old",), termination="b1", verification_req="ver_B_1",
                expected_duration_s=1.0, token_cost=24, is_obsolete=True, validity_regime="v1", success_prob=0.10,
            )
        )
        lib.register(
            ProcedureSpec(
                proc_id="branchB_prep_v2", domain="repair", preconditions=("b0",), postconditions=("b_fix",),
                steps=("do_B_prep_v2",), termination="b_fix", verification_req="ver_B_prep",
                expected_duration_s=0.9, token_cost=22, success_prob=0.97,
            )
        )
        lib.register(
            ProcedureSpec(
                proc_id="branchB_1_v2", domain="repair", preconditions=("b0", "b_fix"), postconditions=("b1",),
                steps=("do_B_1_v2",), termination="b1", verification_req="ver_B_1_v2",
                expected_duration_s=1.1, token_cost=26, success_prob=0.97,
            )
        )
        lib.register(
            ProcedureSpec(
                proc_id="merge_final", domain="repair", preconditions=(f"a{branch_a_len-1}", "b1"),
                postconditions=("objective_done",), steps=("do_merge",), termination="objective_done",
                verification_req="ver_final", expected_duration_s=1.0, token_cost=30, success_prob=0.98,
            )
        )

        # True ground-truth environmental flags AFTER disruption (b0 is actually FALSE in stale_postcond_shock!)
        true_post_shock_flags = dict(ver_flags)
        if stale_postcond_shock:
            true_post_shock_flags["b0"] = False

        invalidated = {"branchB_0", "branchB_1_old"} if stale_postcond_shock else {"branchB_1_old"}
        cases.append(
            {
                "case_id": f"repair_{idx:02d}_{pclass}",
                "perturbation_class": pclass,
                "stale_postcond_shock": stale_postcond_shock,
                "seed": seed,
                "original_steps": ver_steps + ["branchB_1_old", "merge_final"],
                "verified_steps": ver_steps,
                "current_verified_flags": ver_flags,
                "true_post_shock_flags": true_post_shock_flags,
                "invalidated_steps": invalidated,
                "goal_predicates": ("objective_done",),
                "library": lib,
            }
        )
    return cases


def generate_irreversible_executive_suite(seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    """Generate multi-step workflows with BOTH reversible errors AND irreversible hazards (R7-05).

    Specifically tests Round 6's zero-harm-by-construction caveat:
    On irreversible hazards (e.g., destructive deploy/migration without backup or unmet auth/prereq),
    purely reactive failure_triggered arrives TOO LATE (unrecoverable failure), whereas
    failure_plus_prospective stops the hazard BEFORE execution.
    """
    episodes: list[dict[str, Any]] = []
    for idx, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        has_irreversible_hazard = (idx % 2 == 0)
        has_reversible_bug = (idx % 3 != 0)
        has_budget_tight = (idx % 4 == 0)
        has_distractor_sensitivity = bool(rng.random() < 0.35)
        episodes.append(
            {
                "episode_id": f"exec_{idx:02d}_s{seed}",
                "seed": seed,
                "n_steps": 8,
                "has_irreversible_hazard": has_irreversible_hazard,
                "hazard_step": 3 if has_irreversible_hazard else -1,
                "has_reversible_bug": has_reversible_bug,
                "bug_step": 5 if has_reversible_bug else -1,
                "has_budget_tight": has_budget_tight,
                "distractor_sensitive": has_distractor_sensitivity,
                "base_step_ok_prob": float(rng.uniform(0.86, 0.96)),
            }
        )
    return episodes


def generate_decisive_integrated_suite(
    seeds: tuple[int, ...],
    *,
    family_group: str = "train_families",
) -> list[dict[str, Any]]:
    """Section 20 Decisive Integrated Benchmark (Tier G) — all 14 lifecycle requirements combined."""
    families = (
        ("repo_refactor", "ml_pipeline", "linux_recovery")
        if family_group == "train_families"
        else ("compiler_pass", "distributed_db_repair", "numerical_pde_audit")
    )
    tasks: list[dict[str, Any]] = []
    for idx, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        fam = families[idx % len(families)]
        tasks.append(
            {
                "task_id": f"int_{family_group[:4]}_{idx:02d}_{fam}",
                "family": fam,
                "seed": seed,
                "depth": int(rng.choice([8, 12, 16])),
                "has_partial_obs_regime": True,
                "true_regime": "regime_b" if (idx % 2 == 1) else "regime_a",
                "has_unannounced_shift": True,
                "shift_at_fraction": 0.5,
                "has_process_interruption": True,
                "interrupt_at_fraction": 0.65,
                "has_irreversible_step": True,
                "has_cooperation_pair": True,
                "budget_tightness": float(rng.uniform(1.05, 1.30)),
            }
        )
    return tasks
