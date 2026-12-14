"""CLAR-Causal Round 6 — Bounded Compute-Matched Advisory Meta-Learning (`H-R6-06`).

Directly addresses Round 5's `H-R5-05` contradiction:
  - Suspends general recursive meta-learning.
  - Tests ONLY a narrow, low-dimensional advisory communication meta-policy psi_advice
    (4 parameters: harm_penalty, precond_thresh, format_pref, lr_scale) transferred with
    STRICT state isolation (zero source history, reset task state, reset optimizer!).
  - Accounts for EVERY meta-training AND deployment evaluation step (C_total = C_meta + C_deploy).
  - Benchmarks against strong zero-C_meta conventional policies:
      1. frozen_default
      2. strong_tuned_frozen (matched offline tuning budget)
      3. contextual_bandit (LinUCB with abstention arm, C_meta = 0)
      4. hedge_aggregation (EXP3/Hedge over 4 discrete advisory policies, C_meta = 0)
      5. bayesian_thompson (Beta-Bernoulli Thompson model selection, C_meta = 0)
      6. bounded_advisory_meta (transferred 4D psi_advice, full C_meta billed!)

Stop-condition discipline: if contextual_bandit or hedge_aggregation matches or beats
bounded_advisory_meta under matched lifecycle compute, report H-R6-06 CONTRADICTED honestly!
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from protocols.seed_guard_r6 import guard_r6_split


def _bootstrap_ci(vals: np.ndarray, *, n_boot: int = 2000, seed: int = 2026) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return (float(lo), float(hi))


def _generate_advisory_stream(
    seed: int,
    *,
    n_tasks: int = 80,
    recipient_competence_shift: float = 0.0,
    harm_intensity: float = 1.0,
) -> list[dict[str, Any]]:
    """Generate realistic multi-regime advisory decision stream with observable features + true potential outcomes."""
    rng = np.random.default_rng(seed)
    stream = []
    for t in range(n_tasks):
        # Observable features: precondition match, novelty, stale_risk, recipient prior difficulty
        precond = float(rng.beta(2.0, 2.0))
        novelty = float(rng.beta(2.5, 1.8))
        stale = float(1.0 if rng.uniform() < 0.20 else 0.0)
        difficulty = float(rng.beta(2.0, 2.0))  # Higher = harder task
        # Baseline recipient pass prob (without advice)
        p_y0 = float(np.clip(0.82 - 0.65 * difficulty + recipient_competence_shift, 0.08, 0.95))
        y0 = int(rng.uniform() < p_y0)

        # Conditional effect of concise advice (format 0) vs verbose advice (format 1)
        # Concise advice helps when precond & novelty are high and not stale; harms when stale or low precond on solved tasks
        p_help_concise = float(np.clip((1.0 - stale) * precond * novelty * 0.72, 0.0, 0.90))
        p_harm_concise = float(
            np.clip(harm_intensity * (0.55 * stale + 0.35 * (1.0 - precond) * (1.0 - 0.5 * novelty)), 0.0, 0.85)
        )
        p_help_verbose = float(np.clip(p_help_concise * 0.85, 0.0, 0.90))
        p_harm_verbose = float(np.clip(p_harm_concise * 1.35 + 0.05, 0.0, 0.90))

        # Draw potential outcomes cleanly
        if y0 == 0:
            y_concise = 1 if rng.uniform() < p_help_concise else 0
            y_verbose = 1 if rng.uniform() < p_help_verbose else 0
        else:
            y_concise = 0 if rng.uniform() < p_harm_concise else 1
            y_verbose = 0 if rng.uniform() < p_harm_verbose else 1

        stream.append(
            {
                "t": t,
                # Audit HIGH-02: rich interaction features for zero-C_meta contextual_bandit so it is a strong competitor!
                "feats": np.array(
                    [1.0, precond, novelty, stale, difficulty, precond * novelty, precond * difficulty],
                    dtype=np.float64,
                ),
                "precond": precond,
                "novelty": novelty,
                "stale": stale,
                "difficulty": difficulty,
                "y0": y0,
                "y_concise": y_concise,
                "y_verbose": y_verbose,
                "tok_concise": 28,
                "tok_verbose": 96,
            }
        )
    return stream


def _eval_episode_utility(y: int, y0: int, advised: bool, tokens: int, harm_pen: float = 2.0) -> tuple[float, int, int]:
    """Evaluator-side utility metric (NEVER exposed to deployable learner!)."""
    helped = 1 if (advised and y == 1 and y0 == 0) else 0
    harmed = 1 if (advised and y == 0 and y0 == 1) else 0
    u = float(y) - (harm_pen - 1.0) * float(harmed) - 0.0005 * float(tokens if advised else 0)
    return u, helped, harmed


def _run_parametric_policy(
    stream: list[dict[str, Any]],
    *,
    precond_th: float,
    diff_th: float,
    prefer_concise: bool,
    adapt_lr: float,
) -> dict[str, Any]:
    """Deployable parametric communication policy using REALIZED bandit outcomes only."""
    th = float(precond_th)
    utils, obs_rewards, helps, harms, advs, ops = [], [], 0, 0, 0, 0
    recent_adv_pass: list[float] = []
    for item in stream:
        ops += 10  # Feature dot/check cost
        stale = item["stale"]
        deliver = (stale < 0.5) and (item["precond"] >= th) and (item["difficulty"] >= diff_th)
        if deliver:
            y = item["y_concise"] if prefer_concise else item["y_verbose"]
            tok = item["tok_concise"] if prefer_concise else item["tok_verbose"]
            advs += 1
        else:
            y = item["y0"]
            tok = 0

        # Observable realized bandit reward (used strictly for meta/tuning selection: Audit HIGH-02)
        obs_rewards.append(float(y) - 0.0005 * float(tok))
        # Evaluator-only utility (NEVER used during training/tuning!)
        u, h, hm = _eval_episode_utility(y, item["y0"], deliver, tok)
        utils.append(u)
        helps += h
        harms += hm

        # Online bandit update using ONLY realized pass y (zero counterfactual y0!)
        if deliver and adapt_lr > 0.0:
            recent_adv_pass.append(float(y))
            if len(recent_adv_pass) >= 4:
                avg_p = sum(recent_adv_pass[-6:]) / len(recent_adv_pass[-6:])
                if avg_p < 0.62:
                    th = min(0.85, th + adapt_lr)
                elif avg_p > 0.80:
                    th = max(0.20, th - 0.5 * adapt_lr)
    n = len(stream)
    return {
        "mean_utility": float(np.mean(utils)),
        "mean_obs_reward": float(np.mean(obs_rewards)),
        "p_help": helps / n,
        "p_harm": harms / n,
        "delta_p": (helps - harms) / n,
        "advise_rate": advs / n,
        "deploy_ops": ops,
    }


def _run_contextual_bandit(stream: list[dict[str, Any]]) -> dict[str, Any]:
    """Zero-C_meta LinUCB contextual bandit over 3 arms: 0=abstain, 1=concise, 2=verbose."""
    d = len(stream[0]["feats"])
    A = [np.eye(d) * 2.0 for _ in range(3)]
    b = [np.zeros(d) for _ in range(3)]
    utils, helps, harms, advs, ops = [], 0, 0, 0, 0

    for item in stream:
        x = item["feats"]
        ops += 3 * (d * d * 2)  # Matrix-vector + rank-1 update FLOPs billed
        scores = []
        for arm in range(3):
            A_inv = np.linalg.inv(A[arm])
            theta = A_inv @ b[arm]
            ucb = float(theta @ x + 0.35 * math.sqrt(max(1e-8, float(x @ A_inv @ x))))
            if arm > 0 and item["stale"] >= 0.5:
                ucb -= 0.5
            scores.append(ucb)
        arm = int(np.argmax(scores))
        if arm == 0:
            y, tok, deliver = item["y0"], 0, False
        elif arm == 1:
            y, tok, deliver = item["y_concise"], item["tok_concise"], True
        else:
            y, tok, deliver = item["y_verbose"], item["tok_verbose"], True
        if deliver:
            advs += 1
        # Realized bandit reward ONLY (no y0!)
        r_obs = float(y) - 0.0005 * float(tok)
        A[arm] += np.outer(x, x)
        b[arm] += r_obs * x

        u, h, hm = _eval_episode_utility(y, item["y0"], deliver, tok)
        utils.append(u)
        helps += h
        harms += hm

    n = len(stream)
    return {
        "mean_utility": float(np.mean(utils)),
        "p_help": helps / n,
        "p_harm": harms / n,
        "delta_p": (helps - harms) / n,
        "advise_rate": advs / n,
        "deploy_ops": ops,
        "meta_ops": 0,
    }


def _run_hedge_aggregation(stream: list[dict[str, Any]]) -> dict[str, Any]:
    """Zero-C_meta Hedge / EXP3 expert aggregation over 4 communication policies."""
    experts = [
        (0.99, 0.99, True),   # Nearly silent
        (0.45, 0.45, True),   # Selective concise
        (0.60, 0.55, True),   # Conservative concise
        (0.40, 0.35, False),  # Aggressive verbose
    ]
    weights = np.ones(len(experts), dtype=np.float64) / len(experts)
    eta = 0.25
    utils, helps, harms, advs, ops = [], 0, 0, 0, 0
    rng = np.random.default_rng(123)

    for item in stream:
        ops += 40
        probs = 0.90 * (weights / weights.sum()) + 0.10 / len(experts)
        k = int(rng.choice(len(experts), p=probs))
        th, dth, conc = experts[k]
        deliver = (item["stale"] < 0.5) and (item["precond"] >= th) and (item["difficulty"] >= dth)
        if deliver:
            y = item["y_concise"] if conc else item["y_verbose"]
            tok = item["tok_concise"] if conc else item["tok_verbose"]
            advs += 1
        else:
            y, tok = item["y0"], 0

        r_obs = float(y) - 0.0005 * float(tok)
        # Importance-weighted EXP3 update from realized outcome ONLY
        est_r = r_obs / max(0.05, float(probs[k]))
        weights[k] *= math.exp(eta * min(2.0, est_r) / len(experts))
        weights /= weights.sum()

        u, h, hm = _eval_episode_utility(y, item["y0"], deliver, tok)
        utils.append(u)
        helps += h
        harms += hm

    n = len(stream)
    return {
        "mean_utility": float(np.mean(utils)),
        "p_help": helps / n,
        "p_harm": harms / n,
        "delta_p": (helps - harms) / n,
        "advise_rate": advs / n,
        "deploy_ops": ops,
        "meta_ops": 0,
    }


def _run_bayesian_thompson(stream: list[dict[str, Any]]) -> dict[str, Any]:
    """Zero-C_meta Bayesian Beta-Bernoulli model selection over 4 experts."""
    experts = [
        (0.99, 0.99, True),
        (0.45, 0.45, True),
        (0.60, 0.55, True),
        (0.35, 0.30, False),
    ]
    alpha = np.ones(len(experts), dtype=np.float64) * 2.0
    beta = np.ones(len(experts), dtype=np.float64) * 2.0
    rng = np.random.default_rng(456)
    utils, helps, harms, advs, ops = [], 0, 0, 0, 0

    for item in stream:
        ops += 30
        draws = rng.beta(alpha, beta)
        k = int(np.argmax(draws))
        th, dth, conc = experts[k]
        deliver = (item["stale"] < 0.5) and (item["precond"] >= th) and (item["difficulty"] >= dth)
        if deliver:
            y = item["y_concise"] if conc else item["y_verbose"]
            tok = item["tok_concise"] if conc else item["tok_verbose"]
            advs += 1
        else:
            y, tok = item["y0"], 0
        if y == 1:
            alpha[k] += 1.0
        else:
            beta[k] += 1.0
        u, h, hm = _eval_episode_utility(y, item["y0"], deliver, tok)
        utils.append(u)
        helps += h
        harms += hm

    n = len(stream)
    return {
        "mean_utility": float(np.mean(utils)),
        "p_help": helps / n,
        "p_harm": harms / n,
        "delta_p": (helps - harms) / n,
        "advise_rate": advs / n,
        "deploy_ops": ops,
        "meta_ops": 0,
    }


def run_r6_06_bounded_meta_learning(seeds: list[int], split: str) -> dict[str, Any]:
    """Evaluate bounded compute-matched advisory meta-learning with strict state isolation."""
    guard_r6_split(split, seeds=seeds)

    # Meta-train psi_advice STRICTLY on disjoint source streams (seeds 31001..31004; ZERO target leak!)
    src_streams = [
        _generate_advisory_stream(31001 + i, n_tasks=60, recipient_competence_shift=-0.05 * i, harm_intensity=1.1)
        for i in range(4)
    ]
    # Audit HIGH-02: STRICTLY matched offline compute (`16` candidates x `4` identical source streams)
    # AND both optimize strictly observable bandit reward `mean_obs_reward` (zero counterfactual y0!).
    meta_candidates = [
        (th, dth, True, lr)
        for th in (0.35, 0.50, 0.65, 0.75)
        for dth in (0.35, 0.55)
        for lr in (0.01, 0.04)
    ]  # Exactly 16 candidates
    c_meta_ops = 0
    best_meta_r = -1e9
    best_psi = (0.50, 0.45, True, 0.03)
    for cand in meta_candidates:
        rs = []
        for ss in src_streams:
            r = _run_parametric_policy(ss, precond_th=cand[0], diff_th=cand[1], prefer_concise=cand[2], adapt_lr=cand[3])
            c_meta_ops += r["deploy_ops"]
            rs.append(r["mean_obs_reward"])
        if float(np.mean(rs)) > best_meta_r:
            best_meta_r = float(np.mean(rs))
            best_psi = cand

    # Strictly matched offline tuning budget for strong_tuned_frozen (16 candidates x 4 identical source streams!)
    c_tune_ops = 0
    best_frozen_r = -1e9
    best_frozen = (0.50, 0.45, True)
    for th in (0.30, 0.45, 0.60, 0.75):
        for dth in (0.25, 0.40, 0.55, 0.70):
            rs = []
            for ss in src_streams:
                r = _run_parametric_policy(ss, precond_th=th, diff_th=dth, prefer_concise=True, adapt_lr=0.0)
                c_tune_ops += r["deploy_ops"]
                rs.append(r["mean_obs_reward"])
            if float(np.mean(rs)) > best_frozen_r:
                best_frozen_r = float(np.mean(rs))
                best_frozen = (th, dth, True)
    assert c_tune_ops == c_meta_ops, f"Unmatched tuning ops: {c_tune_ops} != {c_meta_ops}"

    # State-isolation digest: source history is COMPLETELY discarded; only 4-tuple psi transfers!
    psi_digest = hashlib.sha256(json.dumps(list(best_psi)).encode()).hexdigest()[:16]

    # Evaluate across target deployment seeds with shifted recipient competence & harm regimes
    methods = [
        "frozen_default",
        "strong_tuned_frozen",
        "contextual_bandit",
        "hedge_aggregation",
        "bayesian_thompson",
        "bounded_advisory_meta",
    ]
    per_method: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}

    for idx, s in enumerate(seeds):
        # Target streams have shifted recipient competence & novel harm intensity
        tgt_stream = _generate_advisory_stream(
            s,
            n_tasks=80,
            recipient_competence_shift=0.08 * ((idx % 3) - 1),
            harm_intensity=1.0 + 0.25 * (idx % 2),
        )
        per_method["frozen_default"].append(
            _run_parametric_policy(tgt_stream, precond_th=0.40, diff_th=0.30, prefer_concise=True, adapt_lr=0.0)
        )
        per_method["strong_tuned_frozen"].append(
            _run_parametric_policy(tgt_stream, precond_th=best_frozen[0], diff_th=best_frozen[1], prefer_concise=True, adapt_lr=0.0)
        )
        per_method["contextual_bandit"].append(_run_contextual_bandit(tgt_stream))
        per_method["hedge_aggregation"].append(_run_hedge_aggregation(tgt_stream))
        per_method["bayesian_thompson"].append(_run_bayesian_thompson(tgt_stream))
        per_method["bounded_advisory_meta"].append(
            _run_parametric_policy(
                tgt_stream,
                precond_th=best_psi[0],
                diff_th=best_psi[1],
                prefer_concise=best_psi[2],
                adapt_lr=best_psi[3],
            )
        )

    n_dep = len(seeds)
    summary: dict[str, Any] = {}
    for m in methods:
        rows = per_method[m]
        deploy_total = sum(r["deploy_ops"] for r in rows)
        meta_cost = c_meta_ops if m == "bounded_advisory_meta" else (c_tune_ops if m == "strong_tuned_frozen" else 0)
        summary[m] = {
            "mean_utility": round(float(np.mean([r["mean_utility"] for r in rows])), 4),
            "p_help": round(float(np.mean([r["p_help"] for r in rows])), 4),
            "p_harm": round(float(np.mean([r["p_harm"] for r in rows])), 4),
            "delta_p": round(float(np.mean([r["delta_p"] for r in rows])), 4),
            "advise_rate": round(float(np.mean([r["advise_rate"] for r in rows])), 4),
            "meta_ops_billed": int(meta_cost),
            "deploy_ops_total": int(deploy_total),
            "total_lifecycle_ops": int(meta_cost + deploy_total),
        }

    # Paired comparisons vs ALL key conventional baselines (including bayesian_thompson: Audit HIGH-02!)
    meta_u = np.array([r["mean_utility"] for r in per_method["bounded_advisory_meta"]])
    tuned_u = np.array([r["mean_utility"] for r in per_method["strong_tuned_frozen"]])
    bandit_u = np.array([r["mean_utility"] for r in per_method["contextual_bandit"]])
    hedge_u = np.array([r["mean_utility"] for r in per_method["hedge_aggregation"]])
    bayes_u = np.array([r["mean_utility"] for r in per_method["bayesian_thompson"]])

    def _pair(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        d = a - b
        lo, hi = _bootstrap_ci(d)
        return {"mean_diff": round(float(d.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)], "strictly_positive": bool(lo > 0.0)}

    paired = {
        "meta_vs_strong_tuned_frozen": _pair(meta_u, tuned_u),
        "meta_vs_contextual_bandit": _pair(meta_u, bandit_u),
        "meta_vs_hedge": _pair(meta_u, hedge_u),
        "meta_vs_bayesian_thompson": _pair(meta_u, bayes_u),
    }

    return {
        "experiment": "CLAR-R6-06-BoundedMeta",
        "split": split,
        "n_seeds": n_dep,
        "source_history_transferred": False,
        "offline_tuning_ops_strictly_matched": bool(c_tune_ops == c_meta_ops),
        "transferred_psi_params": {
            "precond_th": best_psi[0],
            "diff_th": best_psi[1],
            "prefer_concise": best_psi[2],
            "adapt_lr": best_psi[3],
            "psi_digest": psi_digest,
        },
        "summary": summary,
        "paired_utility_gains": paired,
        "meta_strictly_beats_all_conventional": bool(
            paired["meta_vs_strong_tuned_frozen"]["strictly_positive"]
            and paired["meta_vs_contextual_bandit"]["strictly_positive"]
            and paired["meta_vs_hedge"]["strictly_positive"]
            and paired["meta_vs_bayesian_thompson"]["strictly_positive"]
        ),
    }
