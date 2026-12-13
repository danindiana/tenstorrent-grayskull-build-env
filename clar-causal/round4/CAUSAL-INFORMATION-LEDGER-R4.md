# CLAR-Causal Round 4 — Causal Information Provenance Ledger (`CAUSAL-INFORMATION-LEDGER-R4`)

| Experiment | Regime | Learner Receives (Strict Allowlist) | Strictly Excluded (Evaluator-Only) | Enforced By |
|---|---|---|---|---|
| **R4-01** Cooperation & Transfer Matrix | **L2–L3** | Mixed obs $X$, actions $A$, outcomes $R$, typed inter-module messages $m_{i\to j}$ | Ground-truth $Z$, true support, extra supervision not given to isolated controls | Schema allowlists + Shuffled-msg control (`MUT-R4-19`) |
| **R4-02** Adversarial Norm-Free Salience | **L2** | Unit-normalized / smaller-norm obs $X'$, actions $A$, terminal $R_T$ | Ground-truth consequential-step mask, norm distribution labels, future $X_{>t}$ during online $S_{\mathrm{on}}$ | `MUT-R4-01`, `MUT-R4-02` |
| **R4-03** Retrospective Clue-A+B Discovery | **L2–L3** | Online: prefix $H_t$ ONLY; Replay: full episode ledger $\mathcal E_T$ + $R_T$ | Prospective hint of $t_A$ at $t=t_A$; evaluator causal mask | `MUT-R4-02`, `MUT-R4-12` |
| **R4-04** Generalized Interaction Discovery | **L3** | Continuous/mixed/correlated inputs $X$, noisy $R$ (plus bounded active $do(X)$ queries where enabled) | True active subsets $S^*$, interaction orders, nonlinearity class labels | `MUT-R4-15` |
| **R4-05** Adaptive Learning Allocation | **L2–L4** | Online state $S_t$ (error, drift, uncertainty, cost budget), replay buffer $\mathcal E_t$ | Oracle best operator $\ell^*_t$, true shift time $t^*$ | `MUT-R4-04`, `MUT-R4-13` |
| **R4-06** Architectural Minimality | **L2–L4** | Identical data & resource accounting across Families A (Classical), B (Neural), C (Hybrid), D (Reservoir), E (R3 CLAR) | Privileged oracle bounds explicitly tagged `privileged_oracle=True` | `MUT-R4-05`, `MUT-R4-06` |
| **R4-07** Solver Selection & Contracts | **L2–L3** | Task samples $(X, A, R)$, resource budget $B_t$, operator contracts $\mathcal C_i$ | Hidden task-family ID, `true_solver_id`, hidden nonlinearity tag | `MUT-R4-03`, `MUT-R4-10`, `MUT-R4-14` |
| **R4-08** Precision-Aware Grayskull | **HW** | Live BF16 `HiFi4` activations/weights on `e150`+`e75`, calibrated empirical margin $\epsilon_\alpha$, snapshot version | Stale snapshots (`age > K_max`) or mismatched `model_epoch` | `MUT-R4-16`, `MUT-R4-17` |
| **R4-09** Procedural Expertise & Hermes | **L2–L4** | Real Python AST + sandboxed reproducer diagnostics + tool availability/cost telemetry | Ground-truth repair action, shift timestamps, fabricated lookup outcomes | `MUT-R4-10`, `MUT-R4-18` |
| **R4-10** Level-III Learning-to-Learn | **L3–L4** | Sequential novel task generators + meta-history $\mathcal H_t$ (matched identically against Level-I frozen $\psi_0$ control!) | Unseen generator parameters, hidden task family IDs | `MUT-R4-09`, `MUT-R4-11` |
