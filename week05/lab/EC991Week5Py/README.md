# EC991Week5, Python version

Python code for the week 5 lab: the Hopenhayn (1992) model of industry dynamics. Firms differ in productivity, which follows a Markov chain; they pay a fixed cost every period they produce and an entry cost to come in. The equilibrium has two blocks: the price comes from free entry alone, then the mass of entrants from the goods market. The package also covers the lecture's static economy: aggregation, misallocation from wedges and the planner's choice of entry. It mirrors the Julia package `../EC991Week5` file by file and function by function, and gives the same numbers. Slide numbers in the source are the pages of the week 5 lecture, *Firm Dynamics: the Hopenhayn Model*; `ec991week5/__init__.py` lists the files.

Layout: `ec991week5/` holds the model and solvers and never plots; `run/` holds scripts that call them, print results and draw figures; `test/` checks the code against known answers and against the Julia package; the Jupyter notebook `../week05_lab.ipynb` walks through the same code with the maths alongside.

From this folder, with the packages in `requirements.txt` at the top of the repository installed:

```
python run/static_examples.py              # the static economy: two firms, wedges, entry
python run/solve_equilibrium.py            # the equilibrium by VFI, step by step
python run/solve_equilibrium.py howard     # the same with Howard (or policy_iteration)
python run/compare_methods.py              # VFI, Howard and policy iteration: iterations and time
python run/comparative_statics.py          # higher c_e, higher c_f; exit on the grid vs the lottery
python run/simulate_panel.py               # a 10-year panel of firms, written to output/panel.csv
python run/make_figures.py                 # the slides' figures and tables into output/
python -m pytest                           # the checks
```

Or from Python, started in this folder:

```python
from ec991week5 import *
eq = solve_equilibrium(Industry())
industry_stats(eq)
```

Defaults: eta = 2/3, beta = 0.8, c_e = 40, c_f = 20, D_bar = 100; log z an AR(1) with mean 1, rho = 0.9, sigma = 0.2, by Tauchen with 101 points over ±4 standard deviations; entrants draw from the invariant distribution of the chain. Change any of them by name, as in `Industry(c_e=60)`. `solve_equilibrium(ind, exit="lottery")` splits the grid cell that contains the exit threshold between exit and stay.

Differences from the Julia version:

- Python counts from 0: `z[0]` is the slides' z_1, and column `a` of `cohorts` holds the firms of age a.
- Greek letters and accents are spelled out: `beta`, `pi`, `chi`, `mu`, `z_tilde`, `F_hat`, `D_bar`.
- Symbols are strings: `method="howard"`, `exit="lottery"`.
- Functions that fill an array in place have no `!`: `bellman_step` is Julia's `bellman_step!`.
- Loops are compiled by Numba (`@njit`), which makes them about as fast as Julia. The first call of a function takes a few seconds, because it compiles.
- The simulated panel uses NumPy's random numbers, so its firms differ from those of the Julia version; the averages agree up to sampling noise.
