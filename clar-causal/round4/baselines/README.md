# Baselines Pointer

All matched-resource, frozen-policy, shuffled-message, classical, neural, and privileged-oracle baselines for Round 4 are co-located in their corresponding experiment modules to ensure identical observations, seeds, and resource accounting:
- `../cooperation/cooperative_learning.py` (9 communication/lesion/shuffled conditions)
- `../salience/adversarial_salience.py` (10 retrieval/salience baselines including R3 shortcut)
- `../learning-policies/adaptive_learning.py` (11 learning policies `P01..P11`)
- `../hybrid/minimality_benchmark.py` (5 architectural families + resource-matched retrained replacements)
- `../solver-selection/adaptive_solver.py` (9 solver selectors `O1..O5`, Random, Handwritten, CLAR, Oracle)
- `../hermes/hermes_r4_eval.py` (10 Hermes advisors `A00..A09`)
- `../meta-learning/level3_metalearner.py` (`M0` Scratch, `M1` Level-I Frozen Psi, `M2` Level-II Bandit, `M3` Level-III CLAR)
