# EC991Week4, Python version

Python code for the week 4 lab: the equilibrium of the Aiyagari model. It mirrors the Julia package `../EC991Week4` file by file and function by function, and gives the same numbers. The equilibrium loop is written once, and only the household step changes: value function iteration without interpolation (grid search), with interpolation, each with its speed-ups, and the endogenous grid method. From the policy the code computes the joint distribution of wealth and income, by histogram and by Monte Carlo, then the interest rate that clears the market and the model's statistics. Slide numbers in the source refer to the week 4 lecture, *Computing the Aiyagari Equilibrium*, unless they say week 3; `ec991week4/__init__.py` lists the files.

Layout: `ec991week4/` holds the model and solvers and never plots; `run/` holds scripts that call them, print results and draw figures; `test/` checks the code against known answers and against the Julia package; the Jupyter notebook `../week04_lab.ipynb` walks through the same code with the maths alongside.

From this folder, with the packages in `requirements.txt` at the top of the repository installed:

```
python run/compare_household.py            # five methods at one r: time and accuracy
python run/solve_distribution.py           # the joint distribution: histogram vs Monte Carlo
python run/solve_equilibrium.py            # the equilibrium by EGM, then the statistics
python run/solve_equilibrium.py vfi_fast   # the same by another method
python run/compare_equilibrium.py          # the race: every method, same bracket
python run/make_figures.py                 # the slides' figures into output/
python -m pytest                           # the checks
```

Or from an interactive session, started in this folder:

```python
from ec991week4 import *
eq = solve_equilibrium(Economy(), method="egm")
model_stats(eq)
```

Lab defaults: β = 0.96, γ = 2, ϕ = 0, α = 0.33, δ = 0.05; 7-state Rouwenhorst with ρ = 0.9, σ = 0.1; 300 asset points on [0, 250] with growth rate ν = 0.025. `dense_economy()` is the grid behind the lecture's figures: 1000 points with ν = 0.008, and the distribution on 5000 points with ν = 0.0016. Setting the environment variable `EC991_FULL=1` adds the dense grid to the two compare scripts, which then take much longer, and writes their tables to `output/`, where `make_figures.py` reads them for the speed figure.

Differences from the Julia version:

- Python counts from 0: `a[0]` is the paper's a_1, and the income state and grid indices that functions return count from 0.
- Greek letters are spelled out: `beta`, `phi`, `Phi`. The distribution λ is `lam`, because `lambda` is a reserved word in Python.
- The methods are strings: `method="vfi_fast"`.
- Functions that fill an array in place have no `!`: `egm_step` is Julia's `egm_step!`.
- Loops are compiled by Numba (`@njit`), which makes them about as fast as Julia. The first call of a function takes a few seconds, because it compiles. Some functions prepare their arguments and hand them to a compiled loop, whose name ends in `_loop`.
- The random draws of the Monte Carlo panel are not Julia's, so its numbers agree only up to sampling noise.
