# EC991Week9, Python version

Python code for the week 9 lab: heterogeneous agents in continuous time. Part A simulates randomness in continuous time: any diffusion dx = μ(x) dt + σ(x) dW by the Euler-Maruyama scheme, Brownian motion (which fans out) and the Ornstein-Uhlenbeck process (which settles), Ornstein-Uhlenbeck's exact step, the Poisson count, and an income state that switches at Poisson rates. Each simulator is checked against the means and variances of the lecture. Part B solves the Huggett model in continuous time: the household's HJB equation with two income states by the upwind scheme and the implicit method, the stationary distribution from A'g = 0, the distribution moved forward in time, and the equilibrium interest rate by bisection. Simulated households check the distribution. A last section lets income follow an Ornstein-Uhlenbeck diffusion on a grid instead of two states, with saving and the density drawn as surfaces. It mirrors the Julia package `../EC991Week9` file by file and function by function, and gives the same numbers. `ec991week9/__init__.py` lists the files.

Layout: `ec991week9/` holds the model and solvers and never plots, prints or times; `run/` holds scripts that call them, time them, print results and draw figures; `test/` checks the code against known answers and against the Julia package; the Jupyter notebook `../week09_lab.ipynb` walks through the same code with the maths alongside.

From this folder, with the packages in `requirements.txt` at the top of the repository installed:

```
python run/diffusions.py       # Part A: simulated moments against the formulas
python run/huggett.py          # Part B: S(r), r*, the density against simulation, grid sizes
python run/make_figures.py     # the code guide's figures into output/
python -m pytest               # the checks
```

Or from Python, started in this folder:

```python
from ec991week9 import *
t, X = simulate(ornstein_uhlenbeck(theta=0.5), 3.0, T=10, paths=1000)   # Part A
t, j = two_state_path(1.2, 1.2, T=100)
m = Huggett()                                                           # Part B
sol = solve_hjb(m, 0.03)
g = stationary_density(sol)
asset_supply(sol, g)
eq = solve_equilibrium(m)
eq.r
```

Part A defaults: simulations run to T = 10 with period Δt = 0.01; Ornstein-Uhlenbeck examples use θ = 0.5, σ = 1, x̄ = 0, so the stationary variance is σ²/(2θ) = 1.

Part B defaults: γ = 2, ρ = 0.05, income y = (0.1, 0.2), switching rates λ = (1.2, 1.2), borrowing limit ϕ = 0.15; 1,000 wealth points equally spaced on [−ϕ, 1]. The implicit step is h = 1,000 and the HJB solver stops when the largest |residual| is below 10⁻⁶; the bisection searches r in [0, 0.049] and stops when |S(r)| < 10⁻⁶.

Differences from the Julia version:

- Python counts from 0: `a[0]` is the paper's a_1, and the income state is `j = 0` for y_1 and `j = 1` for y_2.
- Greek letters are spelled out: `theta`, `sigma`, `gamma`, `rho`, `phi`. The switching rates λ are `lam`, because `lambda` is a word of the Python language, and Δt and Δa are `dt` and `da`.
- The random numbers are different, so simulated paths and moments differ by sampling error. Everything that is not simulated is the same.
- A diffusion of your own is two compiled functions: `Diffusion(njit(lambda x: -x**3), njit(lambda x: 0.5))`, with `from numba import njit`.
- `income_grid` and `switching_matrix` have one version for `Huggett` and one for `IncomeDiffusion`, chosen by `@singledispatch` from the class of the model.
- Loops are compiled by Numba (`@njit`), which makes them about as fast as Julia. The first call of a function takes a few seconds, because it compiles.
- Sparse matrices come from `scipy.sparse`, and `spsolve(B, b)` is Julia's `B \ b`. `ravel(order="F")` is Julia's `vec`: it stacks the columns of a matrix.
