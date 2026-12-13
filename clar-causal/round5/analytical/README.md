# Round 5 Analytical Operators Pointer

Analytical Layer-1 operators (exact/lazy decay, drift-triggered RLS `P06`, CV-shrunk SVD,
sparse Walsh/cubic interaction screening, and typed backdoor/whitening operators) are
implemented directly in their active operational modules to keep `CLAR-Minimal` cohesive:
- [clar_minimal.py](../minimal/clar_minimal.py) — Layer-1 drift-triggered RLS & uncertainty covariance
- [reliable_retrospective.py](../retrospective/reliable_retrospective.py) — CV-shrunk projected-subspace SVD & posterior entropy
- [operator_composition.py](../operators/operator_composition.py) — Typed analytical operator catalog (`unit_norm`, `whiten_raw`, `linear_credit`, `poly_credit`, `backdoor_id`)
