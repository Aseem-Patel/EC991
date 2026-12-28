# EC991Week8, Python version

Python code for the week 8 lab: sequence-space Jacobians and continuous-time methods. Part A takes week 7's Aiyagari economy and its MIT shock and solves the transition with the sequence-space Jacobian. The household Jacobians are built two ways, directly (one run of the household block per date) and by the fake news algorithm (one backward pass), and the transition is found three ways: week 7's shooting algorithm, the linear response −H_K⁻¹ H_Z dZ, and a quasi-Newton method that uses the steady state's Jacobian at every step. Part B solves the neoclassical growth model's HJB equation on a grid with the upwind scheme, by the explicit and by the implicit method. It mirrors the Julia package `../EC991Week8` file by file and function by function, and gives the same numbers. `ec991week8/__init__.py` lists the files.

Layout: `ec991week8/` holds the model and solvers and never plots, prints or times; `run/` holds scripts that call them, time them, print results and draw figures; `test/` checks the code against known answers and against the Julia package; the Jupyter notebook `../week08_lab.ipynb` walks through the same code with the maths alongside.

From this folder, with the packages in `requirements.txt` at the top of the repository installed:

```
python run/ssj.py              # Part A: Jacobians, then the MIT shock three ways, timed
python run/ssj.py 100          # the same with a shorter horizon T
python run/hjb_growth.py       # Part B: explicit against implicit, timed, on four grids
python run/make_figures.py     # the code guide's figures into output/
python -m pytest               # the checks
```

Or from Python, started in this folder:

```python
import numpy as np
from ec991week8 import *
ss = solve_steady_state(Economy())         # Part A
J = ssj_jacobians(ss, 300)
Z = mit_shock_path(300)
dK = linear_irf(J, np.log(Z))
nw = solve_newton(ss, Z, J)
m = Growth()                               # Part B
ex, im = hjb_explicit(m), hjb_implicit(m)
ex.iterations, im.iterations
```

Part A defaults: week 7's economy (β = 0.96, γ = 2, ϕ = 0, α = 0.33, δ = 0.05; 7-state Rouwenhorst with ρ = 0.9, σ = 0.1; 300 asset points on [0, 250]), annual. The MIT shock is log Z_1 = 0.01, dying out at ρ_Z = 0.9; transitions last T = 300 years; shooting dampens with ω = 0.2; both solvers stop when max_t |A_t − K_t| < 10⁻⁸.

Part B defaults: γ = 2, α = 0.3, δ = 0.05, ρ = 0.05, A = 1; 1,000 capital points equally spaced from 0.001 k* to 2 k*. The explicit step h is 0.9 Δk / max |s| at the initial guess (the CFL condition); the implicit step is h = 1,000. Both stop when the largest |HJB residual| is below 10⁻⁶.

Differences from the Julia version:

- Python counts from 0: `K[0]` is the paper's K_1, `Z[t]` is date t + 1, and `J[t, s]` is the response at date t + 1 to an input at date s + 1.
- Greek letters are spelled out: `beta`, `gamma`, `omega`, `eps`. The distribution λ is `lam`, because `lambda` is a word of the Python language, and Δk is `dk`.
- Functions that fill an array in place have no `!`: `egm_backward` is Julia's `egm_backward!`.
- Symbols are strings: `input="r"`, `method="direct"`.
- Loops are compiled by Numba (`@njit`), which makes them about as fast as Julia. The first call of a function takes a few seconds, because it compiles.
- Sparse matrices come from `scipy.sparse`, and `spsolve(B, b)` is Julia's `B \ b`.
