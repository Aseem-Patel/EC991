# EC991Week2, Python version

Python code for the week 2 lab: the deterministic saving problem by value function iteration, and the finite-horizon problem by backward induction. It mirrors the Julia package `../EC991Week2` file by file and function by function, and gives the same numbers. `ec991week2/__init__.py` lists the files in slide order.

Layout: `ec991week2/` holds the model and solvers and never plots; `run/` holds scripts that call them and make figures; `test/` checks the solvers against theory and against the Julia package; the Jupyter notebook `../week02_lab.ipynb` walks through the same code with the maths alongside.

From this folder, with the packages in `requirements.txt` at the top of the repository installed:

```
python run/solve_infinite.py      # VFI and the two predictions
python run/solve_finite.py        # cake eating and a life cycle
python run/make_figures.py        # figures into output/
python -m pytest                  # the checks
```

Differences from the Julia version:

- Python counts from 0: `a[0]` is the paper's a_1, and column `t` of `V` is date t + 1.
- Greek letters are spelled out: `beta`, `phi`, `gamma`.
- Functions that fill an array in place have no `!`: `bellman_step` is Julia's `bellman_step!`.
- Loops are compiled by Numba (`@njit`), which makes them about as fast as Julia. The first call of a function takes a few seconds, because it compiles.
