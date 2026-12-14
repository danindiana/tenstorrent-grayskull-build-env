# CLAR-Causal Round 6 — Statistical & Experimental Design (`STATISTICAL-DESIGN.md`)

## 1. Why Round 5's 18-Task Benchmark Was Underpowered

Round 5's `R5-09` compared `clar_frozen` (`11/18`) vs `unmodified_llm` (`10/18`) on `n = 18` tasks. Task-by-task forensic inspection (`CLAR-R6-00`) reveals that the paired discordance was:
- $n_{01} = 2$ tasks helped (`cfm_bug_02`, `cfm_sys_04`)
- $n_{10} = 1$ task harmed (`cfm_sys_03`)
- Net $\Delta p = (2 - 1)/18 = +0.0556$, exact two-sided McNemar $p = 1.000$!

With $n = 18$ tasks, even a zero-harm advisor that helps 3 tasks (`3 helped, 0 harmed`, $\Delta p = +16.7\%$) has exact McNemar $p = 0.250$. Therefore, **18 tasks cannot statistically distinguish modest advisory gains from noise**.

---

## 2. Power Analysis from Paired Discordance $(p_{01}, p_{10})$

For a paired binary comparison between an advisor $a$ and no-advice $\varnothing$ on $N$ independent tasks, let $p_{01} = P(Y_a=1, Y_0=0) = p_{\mathrm{help}}$ and $p_{10} = P(Y_a=0, Y_0=1) = p_{\mathrm{harm}}$.

The variance of the paired difference $D_i = Y_a(i) - Y_0(i) \in \{-1, 0, +1\}$ is:
$$\mathrm{Var}(D_i) = (p_{01} + p_{10}) - (p_{01} - p_{10})^2$$
The approximate required sample size for two-sided $\alpha = 0.05$ and power $1 - \beta = 0.80$ ($z_{\alpha/2}=1.96, z_\beta=0.84$) is:
$$N \approx \frac{\left(z_{\alpha/2}\sqrt{p_{01} + p_{10}} + z_\beta\sqrt{(p_{01}+p_{10}) - (p_{01}-p_{10})^2}\right)^2}{(p_{01} - p_{10})^2}$$

| Target Effect Scenario | $p_{\mathrm{help}}$ | $p_{\mathrm{harm}}$ | Net $\Delta p$ | Required $N$ (80% power, $\alpha=0.05$) | Status at $N=100$ |
|---|---:|---:|---:|---:|---|
| Strong selective advice (near-zero harm) | `0.15` | `0.01` | `+0.14` | **`57`** | Well-powered (`>94%`) |
| Moderate selective advice (low harm) | `0.14` | `0.02` | `+0.12` | **`82`** | Well-powered (`>86%`) |
| Modest selective advice | `0.12` | `0.02` | `+0.10` | **`105`** | Adequately powered (`~78%`) |
| Small/noisy advice (R5-like) | `0.11` | `0.055` | `+0.055` | **`424`** | Underpowered at $N=100$ (disclose honestly!) |

---

## 3. Staged Budget & Independence Accounting

To satisfy Section 18 without wasting compute on weak variants or leaking confirmation tasks:

1. **Development Screening (`dev`, `n = 25` distinct tasks, 5 families × 5 templates):** Used to debug harness, estimate empirical $(p_{01}, p_{10})$, screen 10 experimental arms in `R6-01`, 10 formats in `R6-03`, and 8 timing points.
2. **Intermediate Validation (`val`, `n = 25` distinct tasks, disjoint instances):** Used to fit/calibrate selective gating thresholds, validate semantic equivalence audits, and select the top 6 deployable comparators for expensive live confirmation.
3. **Untouched One-Shot Confirmation (`confirm`, `n = 100` distinct independently generated tasks across 5 task families × 20 distinct problem templates/instances each):**
   - **Family A (`software_engineering`, 20 tasks):** Wrong-axis ops, broadcasting, parameter sharing, omitted priors, precision loss, invalid causal masks, semantic defects (executable Python/NumPy sandbox verification).
   - **Family B (`mathematical_reasoning`, 20 tasks):** Incorrect derivations, counterexamples, numerical approximation errors, missing assumptions, invalid generalizations (exact executable / symbolic / protocol verification).
   - **Family C (`scientific_research`, 20 tasks):** Evidence vs speculation, contradictory findings, experimental protocol selection, avoiding falsified approaches, causal identifiability.
   - **Family D (`systems_troubleshooting`, 20 tasks):** Linux/hardware/config diagnosis, tool failures, staleness/precision guards, resource constraints, changing diagnostic relevance.
   - **Family E (`sequential_workflows`, 20 tasks):** Multi-step research workflows with procedure reuse, mechanism shift / obsolete rules, and retrospective failure prevention.
4. **Secondary Staged Slices (`R6-03`, `R6-05`):**
   - `R6-03` (10 audited formats × 6 token budgets × 8 timing points = 24 paired arms): evaluated on `n = 25` stratified untouched confirmation tasks (`5` per family) on primary `qwen3:4b-q4_K_M`.
   - `R6-05` (Cross-recipient 4×4 transfer matrix): evaluated on 4 distinct local frozen models (`qwen3:0.6b`, `qwen3:4b-q4_K_M`, `qwen3:8b`, `deepseek-r1:7b-qwen-distill-q8_0`) on a `n = 15` stratified untouched confirmation slice (`3` per family), with per-recipient policies frozen strictly out-of-sample on `val` (`n = 10`). Exact CIs and small-sample power limits on these secondary slices are disclosed verbatim.

### 3.1 Dependence & Clustering Controls (`MUT-R6-13`)
- **Zero pseudo-replication:** Repeated runs of the same task are NEVER counted as independent tasks in $N$; repeat runs are used strictly to measure inference determinism/variance.
- **Family-clustered uncertainty:** Alongside exact two-sided McNemar p-values and Newcombe/bootstrap paired 95% CIs over the $N=100$ independent tasks, we report **family-stratified results** and **cluster-aware bootstrap CIs** over task families.
- **Persistent Learning (`R6-10`):** Complete chronological trajectories (multi-episode streams) are treated as experimental units across independent stream permutations/seeds.
- **Non-Equivalence Discipline (`MUT-R6-19`):** Failure to reject $H_0$ ($p \ge 0.05$) is NEVER reported as equivalence; equivalence/noninferiority requires the entire 95% CI to lie inside the preregistered margin $\delta_{\mathrm{NI}} = 0.03$.
