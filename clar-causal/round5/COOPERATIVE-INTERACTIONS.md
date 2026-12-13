# CLAR-Causal Round 5 — Higher-Order Cooperative Interactions (`R5-01`)

> **Classification:** Confirmed Experimental Result (`n = 20`, untouched seeds `[59001..59020]`, `H-R5-01: CONFIRMED`).

---

## 1. Nonadditive Structure of Inter-Module Cooperation

Round 4 observed negative transfer from `M2` (interaction discovery) to `M3` (credit estimator) when `M0` (unmixing) was absent. Round 5 (`cooperation/higher_order_cooperation.py`) formalizes this via conditional transfer $T_{i\to j\mid S}$ and cooperative synergy $I_{M_0,M_2\to M_3} = P_3(\{M_0,M_2\}) - P_3(\{M_0\}) - P_3(\{M_2\}) + P_3(\varnothing)$.

Following Pass-1 audit remediation (`HIGH-02`), **`M0` runs strictly blind FastICA identically across BOTH regimes** (non-Gaussian identifiable vs Gaussian unidentifiable) with ZERO ground-truth regime flags and ZERO access to mixing matrix $Q$. Calibration score (`cal_score`) is computed strictly as mean absolute excess kurtosis on an internal **held-out 30% validation fold** of `X_tr`, preventing finite-sample Gaussian kurtosis overfitting.

---

## 2. One-Shot Confirmation Results (`R5-01`, `n = 20`)

| Quantity / Comparison | Mean ± Std | 95% Paired CI | Verdict |
|---|---:|---|---|
| $T_{M_2 \to M_3 \mid \varnothing}$ (Walsh `M2` without `M0` unmixing) | **`-0.5058 ± 0.6080`** | `< 0` | Confirmed negative transfer (`sign` breaks under rotation $Q$) |
| $T_{M_2 \to M_3 \mid \{M_0\}}$ (Walsh `M2` WITH blind `M0`) | **`+1.0430`** | `> 0` | Strong positive conditional transfer |
| **Higher-Order Synergy $I_{M_0,M_2\to M_3}$** | **`+1.5488`** | **`[+1.2783, +1.8342]`** | **Strictly positive synergy (`> +0.20` target)** |
| Context-gated $\pi_{\mathrm{comm}}$ vs `fully_connected` (after `c_comm`) | **`+0.1278`** | **`[+0.0991, +0.1628]`** | **Strictly beats always-on communication** |
| Context-gated $\pi_{\mathrm{comm}}$ vs `isolated` | **`+0.4974`** | **`[+0.4457, +0.5503]`** | **Strictly beats isolated `M3`** |
| Context-gated $\pi_{\mathrm{comm}}$ vs `shuffled_messages` | **`+0.9495`** | **`[+0.8707, +1.0334]`** | **Survives shuffled-message falsification** |
| Context-gated $\pi_{\mathrm{comm}}$ vs `delayed_messages` | **`+1.0807`** | **`[+0.9309, +1.2514]`** | **Survives delayed-message falsification** |

### Scientific Implication
Cooperation between computational mechanisms is **nonadditive and context-dependent**: wiring `M2 -> M3` unconditionally degrades performance whenever `M0` unmixing is uncalibrated (`-0.5058`). A simple observable held-out calibration gate $g_{M_2\to M_3,t} = \mathbb I[\text{kurt}_{\text{val}}(M_0) > 0.90]$ suppresses antagonistic transfer in Gaussian regimes while capturing `+1.5488` synergy in identifiable regimes.

![Higher-Order Cooperation Synergy](diagrams/fig_r5_01_cooperation_synergy.png)
