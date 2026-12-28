# EC991Week3, Python version

Python code for the week 3 lab: the household problem with income risk, solved by value function iteration. The income process is discretised by Tauchen or Rouwenhorst; the maximisation is done by grid search or by interpolating (linear or cubic spline) and optimising (Brent or golden section). It mirrors the Julia package `../EC991Week3` file by file and function by function, and gives the same numbers. `ec991week3/__init__.py` lists the files in slide order.

Layout: `ec991week3/` holds the model and solvers and never plots; `run/` holds scripts that call them, print results and draw figures (into `output/`); `test/` checks the code against known answers and against the Julia package; the Jupyter notebook `../week03_lab.ipynb` walks through the same code with the maths alongside; `../week03_code_guide.html` reads each file of the Julia package against the slides.

From this folder, with the packages in `requirements.txt` at the top of the repository installed:

```
python run/discretise_ar1.py         # Tauchen vs Rouwenhorst
python run/solve_household.py        # the 3 x 3 example, then VFI by grid search
python run/compare_grids.py          # equal vs growth-rate spacing
python run/compare_maximisation.py   # grid search vs interpolate-then-optimise
python run/make_figures.py           # the deck's figures into output/
python -m pytest                     # the checks
```

Lab defaults: beta = 0.96, gamma = 2, phi = 0, r = 0.03 with w from the firm's first-order condition (alpha = 0.33, delta = 0.05); 3-state Rouwenhorst with rho = 0.9, sigma = 0.1; 300 asset points on [0, 50] with growth rate nu = 0.02.

Differences from the Julia version:

- Python counts from 0: `a[0]` is a_1, and the state indices of `simulate_chain` start at 0.
- Greek letters are spelled out: `beta`, `gamma`, `phi`, `rho`, `sigma`, `nu`.
- Functions that fill an array in place have no `!`: `bellman_step` is Julia's `bellman_step!`.
- Options are strings: `spacing="growth"`, `interp="linear"`, `routine="brent"`.
- `brent(f, lo, hi, args=(...))` takes a compiled `f` and its other arguments separately, as SciPy does. For an ordinary Python function use `brent.py_func(f, lo, hi)`.
- The random shocks behind the simulated paths differ, because the two languages draw different random numbers.
- Loops are compiled by Numba (`@njit`), which makes them about as fast as Julia. The first call of a function takes a few seconds, because it compiles.
