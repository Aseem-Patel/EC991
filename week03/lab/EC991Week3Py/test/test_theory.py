"""The checks of the Julia package's runtests.jl, in the same order."""
import numpy as np
import pytest
from numba import njit
from numpy.testing import assert_allclose
from ec991week3 import *

# The lab default: r = 0.03, 3-state Rouwenhorst (rho = 0.9, sigma = 0.1), 300 points on [0, 50]
hh = Household()
a = asset_grid(300, 50.0)
logy, P = rouwenhorst(3, 0.9, 0.1)
y = np.exp(logy)


@pytest.fixture(scope="module")
def sol():
    return solve_vfi(hh, a, y, P)


@pytest.fixture(scope="module")
def sol_lin():
    return solve_vfi(hh, a, y, P, step=bellman_step_interp, interp="linear")


@pytest.fixture(scope="module")
def sol_cub():
    return solve_vfi(hh, a, y, P, step=bellman_step_interp, interp="cubic")


def test_household_and_grids():
    # w_from_r: with K/L = (alpha/(r + delta))^(1/(1-alpha)), the firm's two first-order conditions hold
    k = (0.33 / (0.03 + 0.05)) ** (1 / 0.67)
    assert_allclose(0.33 * k ** (0.33 - 1) - 0.05, 0.03)
    assert_allclose(w_from_r(0.03), 0.67 * k**0.33)
    assert hh.R == 1 + hh.r and hh.w == w_from_r(hh.r)
    assert Household(r=0.02).w == w_from_r(0.02) and Household(r=0.02).R == 1.02
    for spacing in ("equal", "growth"):
        g = asset_grid(300, 50.0, phi=hh.phi, spacing=spacing)
        assert g[0] == -hh.phi and np.isclose(g[-1], 50.0) and np.all(np.diff(g) > 0)
    g = np.diff(asset_grid(10, 250.0, spacing="growth", nu=0.4))
    assert_allclose(g[1:] / g[:-1], 1.4)                       # each gap 1 + nu times the last
    assert asset_grid(5, 3.0, phi=1.0)[0] == -1.0


def test_rouwenhorst():
    for n_y in (2, 3, 5, 9):
        for rho in (0.4, 0.9, 0.99):
            ly, Q = rouwenhorst(n_y, rho, 0.1)
            assert_allclose(Q.sum(axis=1), 1)
            m = chain_moments(ly, Q)
            assert abs(m.sd - 0.1 / np.sqrt(1 - rho**2)) < 1e-12    # exact for every n
            assert abs(m.autocorr - rho) < 1e-12
    # n_y = 2, rho = 0.4 and a stationary standard deviation of 0.1: log y = +-0.1, p = 0.7
    ly, Q = rouwenhorst(2, 0.4, 0.1 * np.sqrt(1 - 0.4**2))
    assert_allclose(ly, [-0.1, 0.1])
    assert_allclose(Q, [[0.7, 0.3], [0.3, 0.7]])
    # slide 30 matrix and slide 31 grid: n = 3, rho = 0.9, sigma = 0.1
    assert_allclose(P, [[0.9025, 0.095, 0.0025], [0.0475, 0.905, 0.0475], [0.0025, 0.095, 0.9025]])
    assert list(np.round(y, 3)) == [0.723, 1.0, 1.383]


def test_tauchen():
    for n_y in (3, 5, 11):
        for rho in (0.5, 0.9, 0.99):
            _, Q = tauchen(n_y, rho, 0.1)
            assert_allclose(Q.sum(axis=1), 1)
            assert np.all(Q >= 0)

    # at rho = 0.5 the standard deviation approaches the truth as n grows
    def err(n_y):
        return abs(chain_moments(*tauchen(n_y, 0.5, 0.1)).sd - 0.1 / np.sqrt(0.75))

    assert err(21) < err(11) < err(5) and err(21) < 1e-3
    assert abs(chain_moments(*tauchen(21, 0.5, 0.1)).autocorr - 0.5) < 2e-3
    # at rho = 0.99 and n_y = 5 the middle state is absorbing to seven digits (slide 27)
    assert_allclose(tauchen(5, 0.99, 0.1)[1][2], [0, 0, 1, 0, 0], atol=1e-6)


def test_stationary_distribution_and_simulation():
    Q = np.array([[0.8, 0.2], [0.2, 0.8]])
    assert_allclose(stationary(Q), [0.5, 0.5])
    assert_allclose(stationary(rouwenhorst(5, 0.9, 0.1)[1]), np.array([1, 4, 6, 4, 1]) / 16)   # binomial(4, 1/2)
    # u <= P[j, 0] stays in state 0 of a two-state chain; u > P[j, 0] moves
    vals, idx = simulate_chain(np.array([-1.0, 1.0]), Q, [0.0, 0.1, 0.9, 0.5], j0=0)
    assert list(idx) == [0, 0, 1, 1] and list(vals) == [-1.0, -1.0, 1.0, 1.0]


def test_vfi_by_grid_search(sol, sol_lin):
    d = sol.distances
    assert d[-1] < 1e-7
    assert np.all(d[1:] <= hh.beta * d[:-1] + 1e-12)               # contraction with modulus beta
    assert policy_monotone(sol) == (True, True)
    assert sol.apol[0, 0] == a[0] and sol.apol[0, -1] > a[0]       # binds at low assets, low income only
    assert np.all(sol.cpol > 0)
    assert np.all(sol_lin.apol[-1] < a[-1])                        # the upper bound does not bind
    # the continuation values as one matrix product: EV[k, j] = Sum_m V[k, m] P[j, m]
    EV = sol.V @ P.T
    assert_allclose(EV[6, 1], sum(sol.V[6, m] * P[1, m] for m in range(3)))
    # one more Bellman step leaves the converged V where it is
    V1, pol = np.empty_like(sol.V), np.empty_like(sol.pol)
    bellman_step(V1, pol, sol.V, hh, a, y, P)
    assert np.max(np.abs(V1 - sol.V)) < 1e-7 and np.array_equal(pol, sol.pol)


def test_interpolation():
    x = np.array([0.0, 1.0, 2.5, 4.0, 7.0])
    t = np.linspace(0, 7, 50)
    for f in (LinearInterp(x, 3 + 2 * x), CubicSpline(x, 3 + 2 * x)):
        assert_allclose(f(t), 3 + 2 * t)                           # exact on lines
    v = np.sin(x)
    assert_allclose(LinearInterp(x, v)(x), v, atol=1e-15)          # through the nodes
    assert_allclose(CubicSpline(x, v)(x), v, atol=1e-15)
    # slides 45 to 48: the stored values come from V(a) = c + d log(1 + a), V(2) = 10, V(4) = 14
    xs = np.array([0.0, 2, 4, 6, 8])
    d = 4 / np.log(5 / 3)
    vs = 10 - d * np.log(3) + d * np.log(1 + xs)
    assert np.isclose(LinearInterp(xs, vs)(2.5), 11)               # the worked number
    assert abs(CubicSpline(xs, vs)(2.5) - 11.3796) < 1e-4          # the figure's spline

    # fourth-order accuracy where the natural end conditions are right (sin'' = 0 at 0 and pi)
    def err(n):
        g, t = np.linspace(0, np.pi, n), np.linspace(0, np.pi, 2001)
        return np.max(np.abs(CubicSpline(g, np.sin(g))(t) - np.sin(t)))

    assert err(9) / err(17) > 14


def test_one_dimensional_optimisers():
    f = njit(lambda x: np.log(x) - x)                              # maximum at x = 1
    xg, _, ng = golden_section(f, 0.1, 5.0)
    xb, _, nb = brent(f, 0.1, 5.0)
    assert abs(xg - 1) < 1e-6
    assert abs(xb - 1) < 1e-6
    assert nb < ng                                                 # Brent needs fewer evaluations
    assert abs(brent(njit(lambda x: -((x - 0.3) ** 2)), 0.0, 1.0)[0] - 0.3) < 1e-6


def test_interpolate_then_optimise(sol, sol_lin, sol_cub):
    assert sol_lin.distances[-1] < 1e-7 and sol_cub.distances[-1] < 1e-7
    assert policy_monotone(sol_lin) == (True, True)
    assert policy_monotone(sol_cub) == (True, True)
    assert np.max(np.abs(sol_lin.apol - sol_cub.apol)) < 0.02      # linear and cubic agree
    # each differs from grid search by about one grid gap next to the grid choice at most;
    # slightly more is possible (at one state, 1.06 gaps) because the two methods iterate on
    # slightly different value functions, so the margin is 10%
    da = np.diff(a)
    gap = np.maximum(np.append(0, da), np.append(da, 0))           # the wider gap next to each point
    for s in (sol_lin, sol_cub):
        assert np.max(np.abs(s.apol - sol.apol) / gap[sol.pol]) <= 1.1
