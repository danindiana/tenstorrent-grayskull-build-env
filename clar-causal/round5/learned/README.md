# Round 5 Learned Residual Mechanisms Pointer

Layer-2 learned residual mechanisms (conditional nonlinear residual head, learned contextual
operator composer, and online meta-policy adapter) are implemented alongside their analytical
counterparts in:
- [clar_minimal.py](../minimal/clar_minimal.py) — Conditional 8-unit nonlinear residual head (`resid_w1`, `resid_w2`)
- [operator_composition.py](../operators/operator_composition.py) — Learned contextual typed-pipeline composer
- [live_hermes_agent.py](../hermes/live_hermes_agent.py) — Online causal-credit & advisor meta-policy adaptation
