# Round 3 Eligibility Module Pointer

In Round 3, multiscale eligibility, event-driven dormancy decay (`reference/clocks_r3.py`), and two-timescale local+global updates are composed inside [`../integrated/persistent_clar.py`](../integrated/persistent_clar.py) (`PersistentCLAR.learn_delayed`, `PersistentCLAR.apply_dormancy`) and evaluated independently in [`../hybrid-learning/two_timescale.py`](../hybrid-learning/two_timescale.py) and [`../memory/delayed_credit_diag.py`](../memory/delayed_credit_diag.py).
