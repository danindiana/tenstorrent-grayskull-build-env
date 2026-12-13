# Environments Pointer

Procedural nonstationary causal environments, adversarial norm-free salience regimes, retrospective Clue-A/B environments, continuous/confounded interaction SCMs, sandboxed Python debugging task suites, and unseen meta-learning task generators are implemented directly alongside their evaluation harnesses in:
- `../cooperation/cooperative_learning.py` (`R4-01`)
- `../salience/adversarial_salience.py` (`R4-02`, 5 adversarial norm-free regimes `E1..E5`)
- `../salience/retrospective_discovery.py` (`R4-03`, Clue-A + Clue-B latent match)
- `../interactions/generalized_discovery.py` (`R4-04`, 5 continuous/nonlinear/confounded regimes `G1..G5`)
- `../procedural/procedural_learner.py` (`R4-09`, 12 sandboxed Python debugging families across 4 shift phases)
- `../meta-learning/level3_metalearner.py` (`R4-10`, dev & unseen orthogonal-uniform dual-shift task generators)
