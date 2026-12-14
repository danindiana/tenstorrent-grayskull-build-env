"""Transparent exact mathematical reference implementations for CLAR-Causal Round 7.

Used for independent differential verification of:
- Exact dynamic programming / Bellman optimal plan cost on deterministic DAGs.
- Exact Bayes posterior filtering on discrete latent regimes.
- Exact Value of Information (VoI) for diagnostic actions.
- Exact valid-policy interaction I_AB = V(P_11) - V(P_10) - V(P_01) + V(P_00).
"""
from __future__ import annotations

import itertools
from typing import Any

from procedures.procedure_library import ProcedureLibrary


def ref_exact_shortest_plan(
    initial_flags: dict[str, bool],
    goal_predicates: tuple[str, ...],
    library: ProcedureLibrary,
) -> tuple[float, list[str]]:
    """Exact exhaustive DP/BFS shortest-duration plan over small deterministic procedure libraries."""
    goal_set = frozenset(goal_predicates)
    start = frozenset(k for k, v in initial_flags.items() if v)
    procs = library.list_valid()
    best_cost: dict[frozenset[str], float] = {start: 0.0}
    best_path: dict[frozenset[str], list[str]] = {start: []}
    frontier = [start]

    while frontier:
        nxt_frontier = []
        for st in frontier:
            cur_c = best_cost[st]
            for p in procs:
                if all(pre in st for pre in p.preconditions):
                    ns = st | frozenset(p.postconditions)
                    nc = cur_c + p.expected_duration_s
                    if nc + 1e-12 < best_cost.get(ns, float("inf")):
                        best_cost[ns] = nc
                        best_path[ns] = best_path[st] + [p.proc_id]
                        nxt_frontier.append(ns)
        frontier = nxt_frontier

    winning = [(c, best_path[st]) for st, c in best_cost.items() if goal_set.issubset(st)]
    if not winning:
        return float("inf"), []
    winning.sort(key=lambda x: x[0])
    return winning[0]


def ref_exact_bayes_posterior(
    prior: dict[str, float],
    likelihood_obs: dict[str, float],
) -> dict[str, float]:
    num = {k: prior[k] * likelihood_obs[k] for k in prior}
    z = sum(num.values())
    return {k: num[k] / z for k in prior}


def ref_exact_voi(
    prior: dict[str, float],
    utilities: dict[str, dict[str, float]],
    obs_likelihoods: dict[str, dict[str, float]],
    cost: float,
) -> float:
    actions = list(next(iter(utilities.values())).keys())
    v0 = max(sum(prior[r] * utilities[r][a] for r in prior) for a in actions)
    observations = list(next(iter(obs_likelihoods.values())).keys())
    v1 = 0.0
    for o in observations:
        p_o = sum(prior[r] * obs_likelihoods[r][o] for r in prior)
        if p_o <= 0:
            continue
        post = ref_exact_bayes_posterior(prior, {r: obs_likelihoods[r][o] for r in prior})
        v1 += p_o * max(sum(post[r] * utilities[r][a] for r in prior) for a in actions)
    return (v1 - v0) - cost


def ref_exact_i_ab(v11: float, v10: float, v01: float, v00: float) -> float:
    return (v11 - v10) - (v01 - v00)
