# EC991Week6, Python version

Python code for the week 6 lab: Hopenhayn and Rogerson (1993), the week 5 industry with firing costs. Firing a worker costs tau, so the employment a firm inherits, m, is a state next to its productivity z, and firms keep their workers inside an inaction region even when productivity changes. The household supplies labour with linear disutility, which gives week 5's demand C = D_bar / p. The package also measures the misallocation that firing costs cause. It mirrors the Julia package `../EC991Week6` file by file and function by function, and gives the same numbers. Slide numbers in the source are the pages of the week 6 tutorial, *Firing Costs: Hopenhayn and Rogerson*; `ec991week6/__init__.py` lists the files.

Layout: `ec991week6/` holds the model and solvers and never plots; `run/` holds scripts that call them, print results and draw figures; `test/` checks the code against known answers and against the Julia package; the Jupyter notebook `../week06_lab.ipynb` walks through the same code with the maths alongside.

From this folder, with the packages in `requirements.txt` at the top of the repository installed:

```
python run/solve_equilibrium.py            # the equilibrium at tau = 0.1, step by step
python run/solve_equilibrium.py 0          # the same at any other tau
python run/inaction_region.py              # slides 31 to 33: inaction_region.png, inaction_region_high_tax.png
python run/inaction_region.py 0.5          # the second graph at another tau
python run/firing_taxes.py                 # tau = 0, 0.1, 1 side by side; tau from 0 to 1, firing_taxes.png (11 equilibria)
python run/make_figures.py                 # the slides' figures and data
python -m pytest                           # the checks
```

Figures and data go to `output/`. Or from Python, started in this folder:

```python
from ec991week6 import *
eq = solve_equilibrium(Economy())
aggregates(eq)
misallocation(eq)
inaction_region(eq.sol, eq.s)
```

Defaults: eta = 2/3, beta = 0.8, c_e = 20 (workers), c_f = 20 (output), tau = 0.1, D_bar = 1/A = 100; log z an AR(1) with mean 1, rho = 0.9, sigma = 0.2, by Tauchen with 101 points over ±4 standard deviations; entrants draw from the invariant distribution of the chain; employment on n = 0 and 499 points evenly spaced in log n from 0.1 to 8,000. Change any of them by name, as in `Economy(tau=1.0)`. The firm's problem is solved by value function iteration with an exhaustive search over the employment grid: every candidate n is tried at every state (z, m), and choices stay on the grid. That makes every equilibrium slow to solve; `Economy(n_n=100)` is a quick, coarser version to experiment with.

Differences from the Julia version:

- Python counts from 0: `n[0]` is zero employment, and `pol[i, k]` holds an index that starts from 0.
- Greek letters and accents are spelled out: `tau`, `chi`, `mu`, `D_bar`, `Omega`.
- Functions that fill arrays in place have no `!`: `best_employment` is Julia's `best_employment!`.
- Loops are compiled by Numba (`@njit`), which makes them about as fast as Julia. The first call of a function takes a few seconds, because it compiles.
