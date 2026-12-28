"""The checks of the Julia package's runtests.jl, in the same order."""
import numpy as np
from numpy.testing import assert_allclose
from ec991week9 import *


# ---------------------------------------------------------------- Part A: diffusions
def test_simulated_moments_match_the_formulas():
    paths = 20_000
    _, W = simulate(brownian_motion(), 0.0, T=2.0, dt=0.01, paths=paths)
    assert abs(np.mean(W[-1])) < 0.05
    assert abs(np.var(W[-1], ddof=1) - 2.0) < 0.1                      # Var W(t) = t

    theta, sigma, x0 = 0.5, 1.0, 3.0
    ou = ornstein_uhlenbeck(theta=theta, sigma=sigma)
    _, X = simulate(ou, x0, T=5.0, dt=0.01, paths=paths)
    assert abs(np.mean(X[-1]) - ou_mean(x0, 5.0, theta=theta)) < 0.05
    assert abs(np.var(X[-1], ddof=1) - ou_variance(5.0, theta=theta, sigma=sigma)) < 0.05
    assert_allclose(ou_variance(1e6, theta=theta, sigma=sigma), sigma**2 / (2 * theta))    # the stationary variance

    # the exact step has no error from a coarse period; Euler-Maruyama does
    _, Xx = simulate_ou_exact(x0, theta=theta, sigma=sigma, T=10.0, dt=1.0, paths=paths)
    _, Xe = simulate(ou, x0, T=10.0, dt=1.0, paths=paths)
    assert abs(np.var(Xx[-1], ddof=1) - ou_variance(10.0, theta=theta, sigma=sigma)) < 0.05
    assert np.var(Xe[-1], ddof=1) > 1.2 * ou_variance(10.0, theta=theta, sigma=sigma)

    _, N = poisson_count(0.5, T=10.0, paths=paths)
    assert abs(np.mean(N[-1]) - 5.0) < 0.1                             # E N(t) = lam t
    _, j = two_state_path(0.5, 1.5, T=20_000.0)
    assert abs(time_shares(j)[0] - 0.75) < 0.02                        # lam2 / (lam1 + lam2)


# ---------------------------------------------------------------- Part B: Huggett
m = Huggett(I=400)
a, da = asset_grid(m)


def test_the_matrix_A():
    V = initial_guess(a, 0.03, m)
    p = upwind(V, a, da, 0.03, m)
    A = transition_matrix(p, da, m)
    assert A.shape == (2 * m.I, 2 * m.I)
    assert np.max(np.abs(A.sum(axis=1))) < 1e-12                       # every row sums to zero
    entries = A.tocoo()
    assert np.all(entries.data[entries.row != entries.col] >= 0)       # rates are non-negative
    # A V is V' s plus the income switches
    AV = (A @ V.ravel(order="F")).reshape((-1, 2), order="F")
    assert_allclose(AV[:, 0], p.dV[:, 0] * p.s[:, 0] + m.lam[0] * (V[:, 1] - V[:, 0]), rtol=1e-8)


def test_the_household_problem():
    sol = solve_hjb(m, 0.03)
    assert sol.converged
    assert sol.iterations < 30
    assert sol.s[0, 0] == 0                     # the borrowing limit binds with low income
    assert sol.s[0, 1] > 0                      # but not with high income
    assert np.all(np.diff(sol.c, axis=0) > 0)   # consumption rises with wealth
    assert np.all(sol.c[:, 1] > sol.c[:, 0])    # and with income


def test_the_stationary_distribution():
    sol = solve_hjb(m, 0.03)
    g = stationary_density(sol)
    assert np.max(np.abs(sol.A.T @ g.ravel(order="F"))) < 1e-8         # A' g = 0
    assert np.all(g >= -1e-12)
    assert_allclose(da * np.sum(g), 1)
    assert abs(da * np.sum(g[:, 0]) - m.lam[1] / sum(m.lam)) < 1e-8    # the share with low income
    # the forward equation in time ends at the same density
    g0 = np.full((m.I, 2), 1 / (da * 2 * m.I))
    path = kf_path(sol, g0, dt=1.0, steps=500)
    assert_allclose(da * np.sum(path[-1]), 1)
    assert np.max(np.abs(path[-1] - g)) < 1e-4 * np.max(g)


def test_the_equilibrium():
    eq = solve_equilibrium(m)
    assert abs(eq.S) < 1e-6
    assert 0 < eq.r < m.rho
    supply = [S for r, S in sorted(eq.history)]
    assert supply == sorted(supply)             # S rises with r along the bisection
    # simulated households have the same median wealth as A' g = 0
    a_sim, _ = simulate_households(eq.sol, m, N=5_000, T=150.0, dt=0.02)
    cdf = np.cumsum(da * np.sum(eq.g, axis=1))
    assert abs(np.median(a_sim) - a[np.argmax(cdf >= 0.5)]) < 0.01


# ---------------------------------------------------------------- Part B: income that follows a diffusion
def test_income_that_follows_a_diffusion():
    md = IncomeDiffusion(I=60, J=20, amax=4.0)
    assert np.max(np.abs(income_generator(md).sum(axis=1))) < 1e-12   # every row sums to zero
    sol = solve_hjb(md, 0.04)
    assert sol.converged
    assert sol.A.shape == (md.I * md.J, md.I * md.J)
    assert np.max(np.abs(sol.A.sum(axis=1))) < 1e-10
    assert np.all(sol.s[0, :] >= 0)                                    # no saving below the borrowing limit
    assert np.all(np.diff(sol.c, axis=1) > 0)                          # consumption rises with income
    g = stationary_density(sol)
    assert_allclose(sol.da * np.sum(g), 1)
    assert np.all(g >= -1e-12)
    # the income marginal of g is the stationary distribution of income alone
    assert np.max(np.abs(sol.da * np.sum(g, axis=0) - income_density(md))) < 1e-10

    # which approaches the normal N(z_bar, sigma^2/(2 theta)) of the Ornstein-Uhlenbeck process as
    # the income grid gets finer: the upwind drift adds a variance error of order dz
    def variance_error(J):
        mJ = IncomeDiffusion(J=J)
        variance = np.sum(income_density(mJ) * (income_grid(mJ) - mJ.z_bar) ** 2)
        return abs(variance / (mJ.sigma**2 / (2 * mJ.theta)) - 1)

    errs = [variance_error(J) for J in (20, 40, 80, 160)]
    assert errs == sorted(errs, reverse=True)
    assert errs[-1] < 0.03
    assert abs(np.sum(income_density(md) * income_grid(md)) - md.z_bar) < 1e-3
