"""The checks of the Julia package's runtests.jl, in the same order."""
import numpy as np
import pytest
from numba import njit
from numpy.testing import assert_allclose
from ec991week4 import *

# ---------------------------------------------------------------- the week 3 checks, unchanged
# Week 3's lab default: r = 0.03, 3-state Rouwenhorst (rho = 0.9, sigma = 0.1), 300 points on [0, 50]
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
    # week 3 slide 30 matrix and slide 31 grid: n = 3, rho = 0.9, sigma = 0.1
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
    # at rho = 0.99 and n_y = 5 the middle state is absorbing to seven digits (week 3 slide 27)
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
    # week 3 slides 45 to 48: the stored values come from V(a) = c + d log(1 + a), V(2) = 10, V(4) = 14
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


# ---------------------------------------------------------------- new this week
# Close to the equilibrium: 7-state Rouwenhorst and the lab grid
hh7 = Household(r=0.0377)
a7 = asset_grid(300, 250.0, nu=0.025)
logy7, P7 = rouwenhorst(7, 0.9, 0.1)
y7 = np.exp(logy7)
da7 = np.diff(a7)
gap7 = np.maximum(np.append(0, da7), np.append(da7, 0))            # the wider gap next to each point


@pytest.fixture(scope="module")
def sol_grid():
    return solve_vfi(hh7, a7, y7, P7)


@pytest.fixture(scope="module")
def sol_interp():
    return solve_vfi(hh7, a7, y7, P7, step=bellman_step_interp)


@pytest.fixture(scope="module")
def sol_egm():
    return solve_egm(hh7, a7, y7, P7)


@pytest.fixture(scope="module")
def eq():
    return solve_equilibrium(Economy(), method="egm")


# The lecture's worked examples: every number below is printed on a slide.
def test_worked_examples():
    # slide 22: c_tilde = 1.5, a' = 2, w y_3 = 1, R = 1.02
    assert np.isclose(endogenous_assets(1.5, 2.0, 1.0, 1.02), 2.5 / 1.02)
    assert round(endogenous_assets(1.5, 2.0, 1.0, 1.02), 3) == 2.451
    assert np.isclose(inverse_marginal_utility(marginal_utility(1.5, 2.0), 2.0), 1.5)
    # slides 36 to 38: log utility, beta = 0.95, R = 1
    e = euler_error(2.0, np.array([1.5, 1.8, 2.0, 2.2, 2.5]), np.full(5, 0.2), 0.95, 1.0, 1.0)
    assert round(e.c_EE, 4) == 2.0425
    assert round(e.eps, 4) == -0.0213


def test_vfi_speedups_change_nothing_but_the_time(sol_grid, sol_interp):
    sol_fast = solve_vfi(hh7, a7, y7, P7, step=bellman_step_fast)
    sol_howard = solve_vfi(hh7, a7, y7, P7, step=bellman_step_fast, n_H=50)
    sol_interp_howard = solve_vfi(hh7, a7, y7, P7, step=bellman_step_interp, n_H=50, howard_from=0.01)
    assert np.array_equal(sol_fast.pol, sol_grid.pol)              # same choices, state by state
    assert sol_fast.iterations == sol_grid.iterations
    assert np.max(np.abs(sol_howard.apol - sol_grid.apol) / gap7[sol_grid.pol]) <= 1.1
    assert sol_howard.iterations < sol_grid.iterations / 5
    assert np.max(np.abs(sol_interp_howard.apol - sol_interp.apol)) < 1e-3
    assert sol_interp_howard.iterations < sol_interp.iterations / 2
    # one Howard update with a policy on the grid is the Bellman update at that policy
    V1, pol = np.empty_like(sol_grid.V), np.empty_like(sol_grid.pol)
    bellman_step(V1, pol, sol_grid.V, hh7, a7, y7, P7)
    W = sol_grid.V.copy(order="F")
    howard_update(W, pol, hh7, a7, y7, P7, n_H=1)
    assert_allclose(W, V1)
    # the same off the grid: a Howard update at the chosen a' reproduces the Bellman value
    V2, apol = np.empty_like(sol_interp.V), np.empty_like(sol_interp.V)
    bellman_step_interp(V2, apol, sol_interp.V, hh7, a7, y7, P7)
    W2 = sol_interp.V.copy(order="F")
    howard_update(W2, apol, hh7, a7, y7, P7, n_H=1)
    assert_allclose(W2, V2)


def test_egm(sol_egm, sol_interp):
    assert sol_egm.distances[-1] < 1e-7 and sol_egm.V is None
    assert policy_monotone(sol_egm) == (True, True)
    assert np.all(sol_egm.apol >= a7[0]) and np.all(sol_egm.cpol > 0)
    assert sol_egm.apol[0, 0] == a7[0] and sol_egm.apol[0, -1] > a7[0]   # binds at low assets, low income only
    assert_allclose(sol_egm.cpol, hh7.R * a7[:, None] + hh7.w * y7 - sol_egm.apol)   # the budget constraint
    # applying the step again leaves the converged policy where it is
    c1, apol = np.empty_like(sol_egm.cpol), np.empty_like(sol_egm.cpol)
    egm_step(c1, apol, sol_egm.cpol, hh7, a7, y7, P7)
    assert np.max(np.abs(c1 - sol_egm.cpol)) < 1e-6
    # the two ways of solving the household problem agree where people live
    # (the gap grows with a only because the grid does: it stays a few percent of the local gap)
    g = compare_policies(sol_egm, sol_interp, a_hi=50.0)
    k = np.searchsorted(a7, g.a, side="right") - 1
    assert g.gap < 0.05 * (a7[k + 1] - a7[k])


def test_euler_errors(sol_grid, sol_interp, sol_egm):
    e_grid, e_interp, e_egm = (euler_errors(sol, hh7, P7) for sol in (sol_grid, sol_interp, sol_egm))
    assert e_egm.mean_log10 < e_grid.mean_log10
    assert e_interp.mean_log10 < e_grid.mean_log10
    # on a finer grid the same method is more accurate
    a2 = asset_grid(1000, 250.0, nu=0.008)
    assert euler_errors(solve_egm(hh7, a2, y7, P7), hh7, P7).mean_log10 < e_egm.mean_log10


def test_the_lottery_and_Q():                                      # slides 48 to 50
    g5 = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    k, p = young_weights(1.3, g5)
    assert k == 1 and np.isclose(p, 0.7) and np.isclose(p * g5[k] + (1 - p) * g5[k + 1], 1.3)
    assert young_weights(-1.0, g5) == (0, 1.0) and young_weights(9.0, g5) == (3, 0.0)
    P5 = np.full((5, 5), 0.2)
    g = np.array([[np.clip(0.8 * x, 0, 4) for _ in range(5)] for x in g5])
    g[2, 2] = 1.3                                                  # the policy at (2, y_3)
    Q = build_Q(g, g5, P5)
    s = 2 * 5 + 2                                                  # the state (2, y_3)
    assert np.isclose(Q[s, 1], 0.14) and np.isclose(Q[s, 2], 0.06)     # to (1, y_1) and (2, y_1)
    assert_allclose(Q.sum(axis=1), 1)
    assert np.all((Q > 0).sum(axis=1) <= 2 * 5)
    # the forward loop finds the same lambda as lambda = Q' lambda
    lam = stationary_distribution(g, g5, P5, tol=1e-13).lam.ravel(order="F")
    assert_allclose(lam @ Q, lam, atol=1e-11)


def test_stationary_distribution(sol_grid, sol_egm):
    g = policy_on_grid(sol_egm, a7)
    lam = stationary_distribution(g, a7, P7).lam
    assert np.isclose(lam.sum(), 1) and np.all(lam >= 0)
    assert_allclose(lam.sum(axis=0), stationary(P7), atol=1e-8)    # the income marginal is pi
    # one step preserves mass and the mean: next period's mean is the mean of the policy
    mu = np.zeros_like(lam)
    for j in range(7):
        for i in range(300):
            k, p = young_weights(g[i, j], a7)
            mu[k, j] += p * lam[i, j]
            mu[k + 1, j] += (1 - p) * lam[i, j]
    assert np.isclose(mu.sum(), 1)
    assert np.isclose(np.sum(a7 * mu.sum(axis=1)), np.sum(g * lam))
    assert abs(np.sum(a7 * (mu @ P7).sum(axis=1)) - np.sum(a7 * lam.sum(axis=1))) < 1e-6   # stationarity
    # Monte Carlo finds the same distribution. After 600 periods from the borrowing limit the mean is
    # still 1% below its long-run value, so compare with the histogram after the same 600 periods.
    # With 20,000 households the sampling error of the mean is 0.6%: the tolerance is three times that.
    panel = simulate_panel(g, a7, y7, P7, n_households=20_000, T=600)
    lam_600 = stationary_distribution(g, a7, P7, maxiter=600).lam
    assert_allclose(panel.a.mean(), np.sum(a7 * lam_600.sum(axis=1)), rtol=0.02)
    edges = [0.0, 1.0, 5.0, 10.0, 20.0, np.inf]
    assert np.max(np.abs(joint_table(lam_600, a7, edges) - panel_table(panel, edges, 7))) < 0.01
    assert np.isclose(joint_table(lam, a7, edges).sum(), 1)
    # a policy on the grid has absorbing states; the same economy off the grid has none
    abs_k = absorbing_states(sol_grid)
    assert abs_k and not absorbing_states(sol_egm)
    assert all(np.all(sol_grid.apol[k] == a7[k]) for k in abs_k)
    # mass that starts on one stays, so the start matters on the grid and not off it
    g_grid = policy_on_grid(sol_grid, a7)
    lam_abs = np.zeros_like(lam)
    lam_abs[abs_k[0]] = stationary(P7)
    assert np.isclose(stationary_distribution(g_grid, a7, P7, lam_start=lam_abs).lam[abs_k[0]].sum(), 1)
    uniform = np.full(g.shape, 1 / g.size)
    assert_allclose(stationary_distribution(g, a7, P7, lam_start=uniform).lam, lam, atol=1e-6)
    # the density integrates to the mass off the limit
    d = conditional_density(lam, a7, 0)
    width = (a7[2:] - a7[:-2]) / 2
    assert np.isclose(np.sum(d.density * width) + d.at_limit + lam[-1, 0] / lam[:, 0].sum(), 1)


def test_statistics(sol_egm):
    # two equal groups, one with all the wealth: Gini of a two-point distribution
    x = wealth_inequality(np.array([0.0, 1.0]), np.array([0.5, 0.5]))
    assert_allclose(x, (0.5, 0.2, 0.02))
    assert abs(wealth_inequality(np.array([2.0, 3.0]), np.array([0.0, 1.0])).gini) < 1e-12   # everyone the same
    x = wealth_inequality(np.array([1.0, 2.0, 3.0]), np.array([0.5, 0.5, 0.0]))
    assert np.isclose(x.top10, 0.2 / 1.5)                          # empty nodes at the top
    g3, lam3 = np.array([0.0, 1.0, 2.0]), np.array([0.2, 0.4, 0.4])
    assert np.isclose(percentile(g3, lam3, 0.4), 0.5)
    assert percentile(g3, lam3, 0.1) == 0.0
    m = mpc(sol_egm, hh7)
    assert abs(m[0, 0] - 1) < 1e-9                                 # constrained: spends any windfall
    assert np.all(m[-51:] < 0.1)                                   # the rich save it


def test_the_firm_and_the_setup(eq):
    s = setup(Economy())
    assert np.isclose(s.N, np.sum(s.y * s.pi))
    K, w = capital_demand(0.03, s.N), w_from_r(0.03)
    assert np.isclose(0.33 * (K / s.N) ** (0.33 - 1) - 0.05, 0.03)     # the two first-order conditions
    assert np.isclose(w, 0.67 * (K / s.N) ** 0.33)
    assert eq.history[0][1] < 0 < eq.history[1][1]                 # Phi changes sign on the bracket


def test_the_equilibrium(eq):
    stats = model_stats(eq)
    assert abs(eq.Phi) < 1e-3
    assert eq.hh.beta * eq.hh.R < 1
    assert np.isclose(eq.K, capital_demand(eq.r, eq.s.N)) and np.isclose(eq.w, w_from_r(eq.r))
    assert np.all(eq.sol.apol[np.searchsorted(a7, 50.0, side="right") - 1] < a7[-1])
    # the statistics on the lab grid
    assert abs(stats.r - 0.0377) < 2e-4
    assert abs(stats.w - 1.2871) < 2e-3
    assert abs(stats.N - 1.0266) < 1e-3
    assert abs(stats.A_Y - 3.766) < 0.02
    assert abs(stats.at_limit - 0.035) < 2e-3
    assert abs(stats.p50 - 5.58) < 0.1
    assert abs(stats.p99 - 29.1) < 0.3


@pytest.mark.parametrize("method", ["vfi_fast", "vfi_interp_howard"])
def test_the_other_methods_reach_the_same_equilibrium(eq, method):
    assert abs(solve_equilibrium(Economy(), method=method).r - eq.r) < 2e-3
