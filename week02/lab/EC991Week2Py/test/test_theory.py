"""The solvers against theory: the same checks as the Julia package's runtests.jl."""
import numpy as np
from ec991week2 import *


def test_infinite_horizon():
    hh = Household()
    a = asset_grid(hh, amax=3.0, na=200)
    sol = solve_vfi(hh, a)
    assert sol.distances[-1] < 1e-6
    assert np.all(np.diff(sol.apol) >= 0)              # monotone savings policy
    assert np.all(sol.cpol > 0)
    apath, cpath = simulate(sol, 2.5, 300)
    assert apath[-1] == a[0]                           # drifts to the borrowing limit
    assert euler_residuals(cpath, hh).min() > -0.05    # Euler inequality, up to grid error
    # contraction: every successive distance shrinks by at least the factor beta
    d = sol.distances
    assert np.all(d[1:] <= hh.beta * d[:-1] + 1e-12)
    # a worse guess converges to the same V, geometrically
    V0, V1, pol = np.zeros(len(a)), np.zeros(len(a)), np.zeros(len(a), dtype=np.int64)
    for _ in range(400):
        bellman_step(V1, pol, V0, hh, a, hh.y)
        V0, V1 = V1, V0
    assert np.max(np.abs(V0 - sol.V)) < 1e-3


def test_finite_horizon_reuses_the_bellman_step():
    hh = Household()
    a = asset_grid(hh, amax=3.0, na=100)
    sol = solve_vfi(hh, a)
    # one backward pass from the converged V reproduces V (a fixed point stays put)
    fsol = solve_backward(hh, a, np.array([hh.y]), terminal=sol.V)
    assert np.max(np.abs(fsol.V[:, 0] - sol.V)) < 1e-6


def test_cake_eating_closed_form():
    T, a0 = 20, 1.0
    cake = Household(beta=0.95, R=1.0, y=0.0, phi=0.0, gamma=1.0)
    errs = []
    for na in (100, 400, 1600):
        fsol = solve_backward(cake, np.linspace(0.0, a0, na), np.zeros(T))
        apath, cpath = simulate_finite(fsol, a0)
        errs.append(np.max(np.abs(cpath - cake_eating_consumption(apath[:-1], np.arange(1, T + 1), T, cake.beta))))
    assert errs[-1] < 2e-3
    assert errs[0] > errs[1] > errs[2]                 # error shrinks with the grid
    ap, cp = cake_eating_path(a0, T, cake.beta)
    assert np.isclose(cp.sum(), a0)                    # the cake is eaten exactly
