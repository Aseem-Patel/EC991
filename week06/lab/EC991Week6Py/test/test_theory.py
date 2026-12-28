"""The checks of the Julia package's runtests.jl, in the same order."""
import numpy as np
from numpy.testing import assert_allclose
from ec991week6 import *


def close(x, y, rtol=1.5e-8):
    """|x - y| <= rtol |y| for whole arrays, with |.| the Euclidean norm."""
    return np.linalg.norm(x - y) <= rtol * np.linalg.norm(y)


def search(method, h, n, tau):
    """The values and the chosen indices of one of the two searches over n."""
    V, pol = np.zeros(len(n)), np.zeros(len(n), dtype=np.int64)
    method(V, pol, h, n, tau)
    return V, pol


# ---------------------------------------------------------------- the choice of n
def test_exhaustive_search_a_case_worked_by_hand():
    # four grid points, firing tax 2 per worker
    n, h, tau = np.array([0.0, 1.0, 2.0, 3.0]), np.array([1.0, 6.0, 5.0, 2.0]), 2.0
    V, pol = search(best_employment, h, n, tau)
    assert list(V) == [6.0, 6.0, 5.0, 3.0]
    assert list(n[pol]) == [1.0, 1.0, 2.0, 2.0]


def test_exhaustive_search_ties():
    # inheriting m = 2: staying at 2 is worth 4, firing down to 1 is worth 6 - 2 = 4.
    # On a tie the firm fires nobody.
    n, h, tau = np.array([0.0, 1.0, 2.0, 3.0]), np.array([1.0, 6.0, 4.0, 2.0]), 2.0
    V, pol = search(best_employment, h, n, tau)
    assert V[2] == 4.0
    assert pol[2] == 2
    # two choices that fire nobody and are worth the same: the smaller one
    V, pol = search(best_employment, np.array([5.0, 5.0, 1.0, 0.0]), n, tau)
    assert pol[0] == 0


def test_exhaustive_search_the_definition_on_an_uneven_grid():
    # an arbitrary h with several peaks: the value is the max of h(n) - tau max{0, m - n}
    n = np.append(0.0, np.sort(np.random.default_rng(1).random(40)) * 100)
    h = np.sin(n / 7) * 50 - 0.01 * (n - 40) ** 2
    for tau in (0.0, 0.3, 2.0):
        V, pol = search(best_employment, h, n, tau)
        for k in range(len(n)):
            vals = np.array([h[j] - firing_cost(n[j], n[k], tau) for j in range(len(n))])
            assert V[k] == np.max(vals)
            assert vals[pol[k]] == np.max(vals)


def test_one_pass_search_gives_the_same_answer_as_the_exhaustive_search():
    rng = np.random.default_rng(2)
    n = np.append(0.0, np.sort(rng.random(60)) * 100)
    for tau in (0.0, 0.3, 2.0):
        for _ in range(20):
            h = np.sin(n / 7) * 50 - 0.01 * (n - 40) ** 2 + rng.standard_normal(len(n))
            V1, pol1 = search(best_employment, h, n, tau)
            V2, pol2 = search(best_employment_fast, h, n, tau)
            assert_allclose(V1, V2)
            assert np.array_equal(pol1, pol2)


# ---------------------------------------------------------------- the frictionless benchmark
def test_no_tax_chosen_employment_does_not_depend_on_inherited_employment(equilibria):
    eq = equilibria[0.0]
    pol, n, eta = eq.sol.pol, eq.s.n, eq.eco.eta
    # every inherited m leads to the same n at a given z
    assert np.all(pol == pol[:, :1])
    # and that n is one of the two grid points around the first-order condition eta p z n^(eta-1) = 1
    n_foc = (eta * eq.p * eq.s.z) ** (1 / (1 - eta))
    for i in range(len(eq.s.z)):
        if n_foc[i] > n[1]:
            k = np.searchsorted(n, n_foc[i], side="right") - 1
            assert pol[i, 0] in (k, k + 1)
    # so the only misallocation left is the grid's
    assert misallocation(eq).mpl_gap < 0.5
    assert misallocation(eq).output_lost < 0.01


# ---------------------------------------------------------------- the baseline
def test_baseline_equilibrium_conditions(equilibria):
    eq = equilibria[0.1]
    a = aggregates(eq)
    assert abs(eq.Ve) < 1e-6                               # free entry
    assert_allclose(a.Y, a.C)                              # goods market
    assert_allclose(a.Ns, a.Nd, rtol=1e-8)                 # labour market, by Walras' law
    assert_allclose(a.entry_rate, a.exit_rate, rtol=1e-8)  # stationarity: entrants replace exits
    assert_allclose(a.job_creation, a.job_destruction, rtol=1e-8)
    n_new = eq.s.n[eq.sol.pol]
    tax = eq.eco.tau * (np.maximum(0, eq.s.n - n_new) + eq.sol.chi * n_new)
    assert_allclose(a.Pi, np.sum(eq.mu * (eq.p * output_per_firm(eq.sol, eq.s, eq.eco) - n_new - tax)) - eq.M * eq.eco.c_e)
    # mu is stationary under the law of motion
    mu1, tmp = np.empty_like(eq.mu), np.empty_like(eq.mu)
    law_of_motion(mu1, eq.mu, eq.sol, eq.s, eq.M, tmp)
    assert close(mu1, eq.mu, rtol=1e-9)
    # the employment grid is wide enough: no firm with mass chooses its top point
    assert np.all(eq.sol.pol[eq.mu > 0] < len(eq.s.n) - 1)


def test_baseline_inaction_region(equilibria):
    eq = equilibria[0.1]
    r = inaction_region(eq.sol, eq.s)
    assert np.all(r.nL <= r.nH)
    assert np.any(r.nL < r.nH)
    # policy: hire up to n_L below it, keep m inside, fire down to n_H above it
    for i in range(len(eq.s.z)):
        assert np.array_equal(eq.s.n[eq.sol.pol[i]], np.clip(eq.s.n, r.nL[i], r.nH[i]))


def test_higher_tax_wider_inaction_region_less_reallocation_more_misallocation(equilibria):
    eq0, eq, eq1 = equilibria.values()
    r, r1 = inaction_region(eq.sol, eq.s), inaction_region(eq1.sol, eq1.s)
    mid = (eq.s.z > 3.5) & (eq.s.z < 10)
    assert np.all(r1.nH[mid] / r1.nL[mid] > r.nH[mid] / r.nL[mid])
    a0, a, a1 = aggregates(eq0), aggregates(eq), aggregates(eq1)
    assert a0.p < a.p < a1.p
    assert a0.Y > a.Y > a1.Y
    assert a0.job_creation > a.job_creation > a1.job_creation
    m0, m, m1 = misallocation(eq0), misallocation(eq), misallocation(eq1)
    assert m0.mpl_gap < m.mpl_gap < m1.mpl_gap
    assert m0.output_lost < m.output_lost < m1.output_lost
    assert np.all(eq1.sol.pol[eq1.mu > 0] < len(eq1.s.n) - 1)
