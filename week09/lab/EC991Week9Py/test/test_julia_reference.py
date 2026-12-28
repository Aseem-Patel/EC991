"""The Python package gives the numbers of the Julia package (reference.txt)."""
from pathlib import Path

import numpy as np
import pytest
from ec991week9 import *

REF = {name: np.array(values, dtype=float) for name, *values in
       (line.split() for line in (Path(__file__).parent / "reference.txt").read_text().splitlines())}


def same(name, x, **tol):
    np.testing.assert_allclose(np.ravel(x, order="F"), REF[name], **({"rtol": 1e-9, "atol": 1e-9} | tol), err_msg=name)


# ---------------------------------------------------------------- Part A
def test_drift_without_shocks():
    grid = {"T": 4.0, "dt": 0.05}
    same("dates", simulate(brownian_motion(), 0.0, **grid)[0])
    same("bm_drift", simulate(brownian_motion(mu=0.3, sigma=0.0), 1.0, **grid)[1])
    same("ou_drift", simulate(ornstein_uhlenbeck(theta=0.5, x_bar=1.0, sigma=0.0), 3.0, **grid)[1])
    same("gbm_drift", simulate(geometric_brownian_motion(mu=0.05, sigma=0.0), 1.0, **grid)[1])
    same("ou_exact_drift", simulate_ou_exact(3.0, theta=0.5, x_bar=1.0, sigma=0.0, **grid)[1])
    ts = np.arange(0, 10.5, 0.5)
    same("ou_mean", ou_mean(3.0, ts, theta=0.5, x_bar=1.0))
    same("ou_variance", ou_variance(ts, theta=0.5, sigma=2.0))


# The two languages draw different shocks, so the simulated moments are compared statistically:
# the difference of two sample means has standard error sqrt(2 v / n), that of two sample
# variances sqrt(2 (m4 - v^2) / n), with v the variance and m4 the fourth central moment.
# Five standard errors.
paths = 20_000


@pytest.mark.parametrize("name, simulated", [
    ("bm", lambda: simulate(brownian_motion(mu=0.1, sigma=2.0), 0.0, T=4.0, paths=paths)[1]),
    ("ou", lambda: simulate(ornstein_uhlenbeck(theta=0.5), 3.0, T=4.0, dt=0.5, paths=paths)[1]),
    ("gbm", lambda: np.log(simulate(geometric_brownian_motion(), 1.0, T=4.0, paths=paths)[1])),
    ("ou_exact", lambda: simulate_ou_exact(3.0, theta=0.5, T=4.0, dt=0.5, paths=paths)[1]),
    ("poisson", lambda: poisson_count(0.5, T=10.0, paths=paths)[1]),
])
def test_moments_with_shocks(name, simulated):
    x = simulated()[-1]
    v, m4 = np.var(x), np.mean((x - np.mean(x)) ** 4)
    mean, var = REF[f"{name}_moments"]
    assert abs(np.mean(x) - mean) < 5 * np.sqrt(2 * v / paths)
    assert abs(np.var(x, ddof=1) - var) < 5 * np.sqrt(2 * (m4 - v**2) / paths)


# ---------------------------------------------------------------- Part B
m = Huggett()
a, da = asset_grid(m)


@pytest.fixture(scope="module")
def eq():
    return solve_equilibrium(m)


def test_upwind_scheme():
    same("grid", [da, *a[::10]])
    V = initial_guess(a, 0.03, m)
    p = upwind(V, a, da, 0.03, m)
    same("guess", V[::10])
    same("upwind", np.hstack([p.c, p.s, p.dV, p.iF, p.iB])[::10])


def test_household_problem_and_density():
    sol = solve_hjb(m, 0.03)
    same("hjb_V", sol.V[::10])
    same("hjb_c", sol.c[::10])
    same("hjb_s", sol.s[::10])
    # after three updates V falls at some grid points; its slope is raised to 10^-10 there, so
    # consumption is 10^5 and the next matrix has entries near 10^8. That solve loses digits, which
    # shows in the residuals of the iterations on the way, not in the solution
    same("hjb_history", sol.history, rtol=1e-6)
    for k in (-m.I, -1, 0, 1, m.I):
        same(f"hjb_A{k}", sol.A.diagonal(k)[::10])
    same("hjb_steps", [solve_hjb(m, 0.03, h=h).iterations for h in (10.0, 100.0, 1e5)])
    g = stationary_density(sol)
    same("density", g[::10])
    same("supply", asset_supply(sol, g))


def test_equilibrium(eq):
    same("equilibrium", [eq.r, eq.S, len(eq.history)])
    same("bisection_r", [r for r, S in eq.history])
    same("bisection_S", [S for r, S in eq.history])
    same("equilibrium_V", eq.sol.V[::10])
    same("equilibrium_g", eq.g[::10])
    same("equilibrium_grids", [solve_equilibrium(Huggett(I=I)).r for I in (250, 500, 2000)])
    same("equilibrium_other", solve_equilibrium(Huggett(gamma=3.0, lam=(0.8, 1.6), phi=0.3, I=500)).r)


def test_density_over_time(eq):
    g0 = np.zeros(eq.g.shape)
    g0[(0.2 <= a) & (a <= 0.3), :] = 1.0
    g0 /= da * np.sum(g0)
    path = kf_path(eq.sol, g0, dt=0.5, steps=100)
    same("kf_path_5", path[5][::10])
    same("kf_path_100", path[100][::10])


def test_simulated_households(eq):
    # different draws again: five standard errors of the difference between two samples of N households
    N = 20_000
    a_sim, j_sim = simulate_households(eq.sol, m, N=N, T=200.0, dt=0.05)
    mean, share_low, at_limit = REF["households"]
    assert abs(np.mean(a_sim) - mean) < 5 * np.sqrt(2 / N) * np.std(a_sim)
    assert abs(np.mean(j_sim == 0) - share_low) < 5 * np.sqrt(2 / N * 0.25)
    assert abs(np.mean(a_sim == a[0]) - at_limit) < 5 * np.sqrt(2 / N * at_limit * (1 - at_limit))
    for q, x in zip((0.1, 0.25, 0.5, 0.75, 0.9), REF["households_quantiles"]):
        density = np.interp(x, a, eq.g[:, 0] + eq.g[:, 1])         # the standard error of a quantile needs it
        assert abs(np.quantile(a_sim, q) - x) < 5 * np.sqrt(2 / N * q * (1 - q)) / density


def test_income_that_follows_a_diffusion():
    md = IncomeDiffusion()
    Lam = income_generator(md)
    same("income_generator", np.concatenate([Lam.diagonal(k) for k in (-1, 0, 1)]))
    same("income_density", income_density(md))
    sol = solve_hjb(md, 0.04)
    same("diffusion_V", sol.V[::10])
    same("diffusion_s", sol.s[::10])
    same("diffusion_history", sol.history)
    same("diffusion_g", stationary_density(sol)[::10])
