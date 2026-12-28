"""The checks of the Julia package's runtests.jl, in the same order. `conftest.py` solves the models."""
import numpy as np
from numpy.testing import assert_allclose
from ec991week7 import *


# ---------------------------------------------------------------- shared tools
def test_lottery_gini_and_top_shares():
    a = asset_grid(50, 100.0)
    for a_next in (0.0, 0.3, 17.2, 99.9):
        k, p = young_weights(a_next, a)
        assert np.isclose(p * a[k] + (1 - p) * a[k + 1], a_next)
    # everyone the same: no inequality; 1% of households hold everything: Gini 0.99
    assert abs(gini(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 0.0]))) < 1e-12
    assert np.isclose(gini(np.array([0.0, 100.0]), np.array([0.99, 0.01])), 0.99)
    # equal mass on 0, 1, ..., 99: the top 10% hold (90 + ... + 99) / (0 + ... + 99)
    assert np.isclose(top_share(np.arange(100.0), np.ones(100), 0.10), sum(range(90, 100)) / sum(range(100)))


# ---------------------------------------------------------------- Part A: Krusell-Smith
eco = KSEconomy()
s = ks_setup(eco)


def test_transition_matrix():                                  # slides 28 to 33
    Pi = joint_transition(eco)
    Py = employment_transitions(eco)
    # every row is a probability distribution
    assert np.all(Pi >= 0)
    assert_allclose(Pi.sum(axis=1), 1)
    # the unemployed rows of slides 31 and 32
    assert np.isclose(Py[0, 0, 1, 1], 1 / 3)      # boom to boom: spell of 1.5 quarters
    assert np.isclose(Py[0, 0, 0, 0], 0.6)        # recession to recession: 2.5 quarters
    assert np.isclose(Py[0, 0, 1, 0], 0.75)       # boom to recession
    assert np.isclose(Py[0, 0, 0, 1], 0.25)       # recession to boom
    # an employed row worked by hand: boom to boom, (0.04 - 0.04 / 3) / 0.96
    assert np.isclose(Py[1, 0, 1, 1], (0.04 - 0.04 / 3) / 0.96)
    for z in range(2):
        for z_next in range(2):
            # adding up (slides 9 and 10): summing over y' gives P(Z' | Z), whatever y
            for j in range(2):
                assert np.isclose(Pi[2 * z + j, 2 * z_next:2 * z_next + 2].sum(), s.PZ[z, z_next])
            # consistency (slide 33): unemployment moves from u(Z) to u(Z')
            pi_y = np.array([eco.u[z], 1 - eco.u[z]])
            assert_allclose(pi_y @ Py[:, :, z, z_next], [eco.u[z_next], 1 - eco.u[z_next]])


def test_factor_prices_exhaust_output():
    for z in range(2):
        for K in (30.0, 37.0):
            R, w = ks_prices(eco.Z[z], K, s.N[z], eco)
            Y = eco.Z[z] * K**eco.alpha * s.N[z] ** (1 - eco.alpha)
            assert np.isclose((R - 1 + eco.delta) * K + w * s.N[z], Y)


def test_histogram_keeps_unemployment_at_u():
    theta = np.array([[np.log(s.K_ra), np.log(s.K_ra)], [0.0, 0.0]])
    sol = solve_ks_household(theta, eco, s)
    zpath = simulate_Z(eco, s)[:300]
    lam = initial_distribution(s.K_ra, zpath[0], eco, s)
    # move the distribution by hand, as simulate_capital does, and check the shares
    gd = policy_on_dist(sol, s)
    mu = np.empty_like(lam)
    for t in range(299):
        k, omega_K = bracket(np.sum(s.a_dist[:, None] * lam), s.Kgrid)
        g = omega_K * gd[:, :, zpath[t], k] + (1 - omega_K) * gd[:, :, zpath[t], k + 1]
        move_assets(mu, lam, g, s.a_dist)
        lam = np.asfortranarray(mu @ s.Py[:, :, zpath[t], zpath[t + 1]])
        assert np.isclose(lam.sum(), 1)
        assert np.isclose(lam[:, 0].sum(), eco.u[zpath[t + 1]])
    # the simulation function gives the same capital
    sim = simulate_capital(sol, zpath, eco, s, lam_start=initial_distribution(s.K_ra, zpath[0], eco, s))
    assert np.isclose(sim.K[-1], np.sum(s.a_dist[:, None] * lam))


def test_krusell_smith_the_approximate_equilibrium(eq):
    # the rule reproduces itself: one more pass gives the same coefficients
    assert eq.history[-1] < 1e-6
    # quasi-aggregation (slides 35 and 36): R^2 near one, tiny residuals, slopes just below one
    assert np.all(eq.R2 > 0.99999)
    assert np.all(eq.sigma < 1e-4)
    assert np.all((0.9 < eq.theta[1]) & (eq.theta[1] < 1))
    # booms raise tomorrow's capital at any K
    for K in s.Kgrid:
        assert forecast_K(K, 1, eq.theta) > forecast_K(K, 0, eq.theta)
    # simulated capital never leaves the K grid
    K = eq.K[eq.eco.T_burn:]
    assert s.Kgrid[0] < K.min() and K.max() < s.Kgrid[-1]
    # nobody reaches the top of the asset grid
    assert eq.lam[-21:].sum() < 1e-10
    # forecasts 25 years ahead are off by well under 1%
    assert forecast_errors(eq).horizon_max < 0.5


def test_krusell_smith_the_households_choices(eq):
    apol = eq.sol.apol
    # saving rises with assets, and the employed save more than the unemployed
    assert np.all(np.diff(apol, axis=0) >= 0)
    assert np.all(apol[:, 1] >= apol[:, 0])
    # the borrowing limit binds for poor unemployed households, never for rich ones
    assert np.any(apol[:, 0] == 0)
    assert np.all(apol[len(apol) // 2 - 1:] > 0)


# ---------------------------------------------------------------- Part B: sequence space
def test_the_steady_state_is_week_4s(ss):
    assert abs(ss.r - 0.0377) < 1e-4
    assert abs(ss.Ea - ss.K) < 1e-9
    # one more EGM step at the same prices changes nothing
    c, apol = np.empty_like(ss.c), np.empty_like(ss.c)
    R = 1 + ss.r
    egm_backward(c, apol, ss.c, R, R, income(ss.w, 0.0, ss.s.y, ss.s.N), ss.s.a, ss.s.P, ss.eco.beta, ss.eco.gamma)
    assert np.max(np.abs(c - ss.c)) < 1e-10


def test_no_shock_no_transition(ss):
    tr = mit_shock(ss, eps=0.0, T=100)
    assert np.max(np.abs(tr.K - ss.K)) < 1e-8
    assert np.max(np.abs(tr.r - ss.r)) < 1e-10


def test_the_mit_shock(ss, tr):
    delta = ss.eco.delta
    # the market clears at every date
    assert np.max(np.abs(tr.Ks[1:-1] - tr.K[1:-1])) < 1e-8
    # capital is predetermined at t = 1, then rises and returns
    assert np.isclose(tr.K[0], ss.K)
    assert tr.K.max() > ss.K * 1.005
    assert abs(tr.end_gap) < 1e-4 * ss.K
    # the goods market: C_t + K_{t+1} - (1 - delta) K_t = Y_t
    assert np.max(np.abs(tr.C[:-2] + tr.K[1:-1] - (1 - delta) * tr.K[:-2] - tr.Y[:-2])) < 1e-6
    # on impact the wage jumps with Z and the interest rate too
    assert tr.w[0] > ss.w and tr.r[0] > ss.r


def test_the_labour_tax_reform(ss, ss_tax, tr_tax):
    ss1, tr1 = ss_tax, tr_tax
    assert ss1.K < ss.K
    # capital falls step by step from the old steady state to the new one
    assert np.all(np.diff(tr1.K[:-1]) <= 1e-10)                # K_T is pinned at the new steady state
    assert abs(tr1.K[-2] - ss1.K) < 1e-3
    assert abs(tr1.end_gap) < 1e-4 * ss1.K


def test_bkm_adding_up_impulse_responses(ss, tr):
    h = impulse_response(tr.K, ss.K, 0.01)
    # one innovation at t = 1 gives back the impulse response, scaled
    eps = np.zeros(50)
    eps[0] = 0.02
    assert_allclose(bkm_simulate(h, eps), 0.02 * h[:50])
    # two innovations add up
    eps2 = np.zeros(50)
    eps2[9] = -0.01
    assert_allclose(bkm_simulate(h, eps + eps2), bkm_simulate(h, eps) + bkm_simulate(h, eps2))
    # and the model is close to linear for small shocks
    h_neg = impulse_response(mit_shock(ss, eps=-0.01).K, ss.K, -0.01)
    assert np.max(np.abs(h - h_neg)) < 0.05 * np.max(np.abs(h))
