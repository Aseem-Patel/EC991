# EC991Week7, Python version

Python code for the week 7 lab: aggregate shocks and transition dynamics, solved two ways. It mirrors the Julia package `../EC991Week7` file by file and function by function, and gives the same numbers. Part A is the state-space method of Krusell and Smith (1998). Households forecast aggregate capital with a log-linear rule; the code simulates the economy, re-estimates the rule, and repeats until the rule reproduces itself. Part B is the sequence-space method. The week 4 Aiyagari economy is hit by an unexpected productivity shock (an MIT shock) or a labour tax reform, and the shooting algorithm finds the transition. Adding up impulse responses then simulates the economy with many shocks (Boppart, Krusell and Mitman, 2018). Slide numbers in the source are the pages of the week 7 lecture, *Aggregate Shocks and Transition Dynamics*; `ec991week7/__init__.py` lists the files.

Layout: `ec991week7/` holds the model and solvers and never plots; `run/` holds scripts that call them, print results and draw figures; `test/` checks the code against known answers and against the Julia package; the Jupyter notebook `../week07_lab.ipynb` walks through the same code with the maths alongside.

From this folder, with the packages in `requirements.txt` at the top of the repository installed:

```
python run/solve_krusell_smith.py   # Part A: the rule, slides 35, 36, 43 and 44; graphs for slides 37 and 38
python run/mit_shock.py             # Part B: the steady state, then an MIT shock (slides 52 and 53)
python run/mit_shock.py 0.5         # the same with dampening ω = 0.5: it does not converge
python run/labour_tax.py            # the transition after a labour tax of 0.2 (slide 55)
python run/bkm_simulation.py        # linearity, then 200 years by adding up responses (slide 67)
python run/make_figures.py          # the lecture's figures into output/
python -m pytest                    # the checks
```

Or from an interactive session, started in this folder:

```python
from ec991week7 import *
eq = solve_krusell_smith(KSEconomy())      # Part A
eq.theta, eq.R2
forecast_errors(eq)
ss = solve_steady_state(Economy())         # Part B
tr = mit_shock(ss, eps=0.01, rho_Z=0.9)
tr.K
```

Part A defaults (lecture slides 28 to 33, quarterly): β = 0.99, log utility, α = 0.36, δ = 0.025; Z ∈ {0.99, 1.01} with P(Z' = Z | Z) = 0.875; y ∈ {0.25, 1}; unemployment 10% in recessions and 4% in booms. Assets on 100 points from 0 to 500, aggregate capital on 7 points within ±15% of the representative-agent steady state; the distribution on 1,000 points; 11,000 quarters simulated, the first 1,000 discarded. Change any of them by name, as in `KSEconomy(T_sim=4_000)`.

Part B defaults: week 4's economy (β = 0.96, γ = 2, ϕ = 0, α = 0.33, δ = 0.05; 7-state Rouwenhorst with ρ = 0.9, σ = 0.1; 300 asset points on [0, 250]), annual, with productivity Z = 1 and no tax in the steady state. The MIT shock is log Z_1 = 0.01, dying out at ρ_Z = 0.9; transitions last T = 300 years; dampening ω = 0.2.

Differences from the Julia version:

- Python counts from 0: date t of the slides is index `t - 1` of a path, and state 0 is a recession (`z`) or unemployment (`j`).
- Greek letters are spelled out: `beta`, `theta`, `omega`, `rho_Z`; the shock ε is `eps`. The distribution λ is `lam`, because `lambda` is a reserved word in Python.
- Functions that fill an array in place have no `!`: `egm_backward` is Julia's `egm_backward!`.
- Loops are compiled by Numba (`@njit`), which makes them about as fast as Julia. The first call of a function takes a few seconds, because it compiles. Some functions prepare their arguments and hand them to a compiled loop, whose name ends in `_loop`.
- NumPy and Julia draw different random numbers from the same seed. So the Krusell-Smith results, which depend on the simulated path of Z, and the 200 years of `bkm_simulation.py` differ a little from Julia's. Given the same shocks they are the same: the checks use Julia's.
