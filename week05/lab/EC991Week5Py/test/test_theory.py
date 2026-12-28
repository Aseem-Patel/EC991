"""The checks of the Julia package's runtests.jl, in the same order."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from ec991week5 import *

ind = Industry()
s = setup(ind)


def close(x, y, rtol):
    """|x - y| <= rtol |y| for whole vectors, with |.| the Euclidean norm."""
    return np.linalg.norm(x - y) <= rtol * np.linalg.norm(y)


def increasing(x):
    return np.all(np.diff(x) >= 0)


# ---------------------------------------------------------------- the chain
def test_tauchen_around_a_mean_and_entrants():
    logz, F = tauchen(101, 0.9, 0.2, mean=1.0, m=4.0)
    assert_allclose(F.sum(axis=1), 1)
    assert np.all(F >= 0)
    assert_allclose([logz[50], logz[-1] - logz[0]], [1.0, 8 * 0.2 / np.sqrt(1 - 0.81)])
    f = stationary(F)
    assert_allclose(f.sum(), 1)
    assert close(f @ F, f, rtol=1e-8)
    assert abs(np.sum(f * logz) - 1.0) < 1e-8                      # symmetric chain: mean at the centre
    g = discretise_normal(logz, 0.5, 0.2)
    assert_allclose(g.sum(), 1)
    assert np.all(g >= 0)
    assert abs(np.sum(g * logz) - 0.5) < 1e-3


# ---------------------------------------------------------------- the static economy
def test_static_economy_two_firm_example():
    # slide 22 example: z = (1, 2), eta = 2/3, N = 9. n2/n1 = 2^3 = 8, so n = (1, 8)
    z, eta = np.array([1.0, 2.0]), 2 / 3
    e = efficient_allocation(z, 9.0, eta)
    assert_allclose(e.n, [1.0, 8.0])
    assert_allclose(e.Y, 9.0)
    # the marginal products are equal
    mpl = eta * z * e.n ** (eta - 1)
    assert_allclose(mpl[0], mpl[1])
    # Y = Z N^eta with Z = 9^(1/3)
    Z = aggregate_tfp(z, eta)
    assert_allclose(Z, 9 ** (1 / 3))
    assert_allclose(Z * 9**eta, e.Y)
    # an equal split: Y = 4.5^(2/3) (1 + 2), and Omega is the ratio to the efficient Y
    assert_allclose(np.sum(z * 4.5**eta), 3 * 4.5 ** (2 / 3))
    tau = z[0] / z - 1                                             # (1 + tau) z equal: the split is equal
    w = allocation_with_wedges(z, tau, 9.0, eta)
    assert_allclose(w.n, [4.5, 4.5])
    assert_allclose(w.Y, 3 * 4.5 ** (2 / 3))
    assert_allclose(misallocation(z, tau, eta), w.Y / e.Y)
    assert abs(w.Y / e.Y - 0.9086) < 1e-4


def test_static_economy_wedges_and_entry():
    eta = 0.6
    z = np.exp(np.linspace(-1, 1, 9))
    m = np.linspace(1.0, 2.0, 9)                                   # unequal masses
    assert_allclose(misallocation(z, np.full(9, 0.3), eta, m), 1)  # a common wedge moves only the wage
    tau = 0.4 * np.sin(np.arange(1, 10))
    Omega = misallocation(z, tau, eta, m)
    w = allocation_with_wedges(z, tau, 5.0, eta, m)
    assert 0 < Omega < 1
    assert_allclose(w.Y, Omega * aggregate_tfp(z, eta, m) * 5.0**eta)   # Y = Z Omega N^eta
    # planner: brute force over M
    N, c_e = 10.0, 0.5
    pe = planner_entry(N, c_e, eta)
    Ms = np.linspace(0.01, N / c_e - 0.01, 100_001)
    Ys = Ms ** (1 - eta) * (N - c_e * Ms) ** eta
    assert_allclose(Ms[np.argmax(Ys)], pe.M, rtol=1e-3)
    assert_allclose(pe.N_p, eta * N)
    assert_allclose(pe.Y, eta**eta * (1 - eta) ** (1 - eta) * c_e ** (-(1 - eta)) * N)


# ---------------------------------------------------------------- the incumbent
def test_static_decisions():
    p, eta, c_f = 1.3, ind.eta, ind.c_f
    d = static_decisions(p, s.z, eta, c_f)
    assert_allclose(eta * p * s.z * d.n ** (eta - 1), 1)           # first-order condition, w = 1
    assert_allclose(d.pi, (1 - eta) * (p * s.z) ** (1 / (1 - eta)) * eta ** (eta / (1 - eta)) - c_f)   # slides 44 and 45


def test_bellman_three_methods_one_answer():
    d = static_decisions(1.48, s.z, ind.eta, ind.c_f)
    sols = [solve_firm(d.pi, s.F, ind.beta, method=method) for method in ("vfi", "howard", "policy_iteration")]
    for sol in sols[1:]:
        assert close(sol.V, sols[0].V, rtol=1e-7)
        assert np.array_equal(sol.chi, sols[0].chi)
    sol = sols[2]
    # a fixed point of the Bellman operator
    V1 = np.empty_like(sol.V)
    bellman_step(V1, sol.V, d.pi, s.F, ind.beta)
    assert close(V1, sol.V, rtol=1e-12)
    # exit is a threshold rule: exit below z_tilde, stay above
    k = np.argmax(~sol.chi)
    assert np.all(sol.chi[:k]) and not np.any(sol.chi[k:])
    # some firms stay with negative profits, expecting z to recover (slide 48)
    assert np.any((d.pi < 0) & ~sol.chi)
    # the exit threshold lies between the last exiting and the first staying grid point
    assert s.z[k - 1] < exit_threshold(sol, s.z).z_tilde < s.z[k]
    # policy iteration converges in a handful of rounds, VFI takes many more
    assert sol.iterations <= 6 < sols[0].iterations
    # evaluating a fixed rule exactly = iterating it
    W = d.pi.copy()
    for _ in range(400):
        W = d.pi + ind.beta * (1 - sol.chi) * (s.F @ W)
    assert close(evaluate_policy(sol.chi, d.pi, s.F, ind.beta), W, rtol=1e-10)


def test_free_entry():
    Ves = [entry_value(p, ind, s).Ve for p in (1.2, 1.4, 1.6)]
    assert increasing(Ves)                                         # V^e rises with p
    e, history = solve_price(ind, s)
    assert abs(e.Ve) < 1e-6


# ---------------------------------------------------------------- the measure of firms
def test_measure_of_firms():
    e, _ = solve_price(ind, s)
    F_hat = exit_transition(s.F, e.sol.chi)
    mu_lin = stationary_measure(F_hat, s.g)
    mu_it = stationary_measure(F_hat, s.g, method="iterate")
    assert_allclose(mu_lin, mu_it, rtol=1e-9)
    assert_allclose(stationary_measure(F_hat, s.g, M=3.0), 3 * mu_lin)      # linear in M
    assert_allclose(cohorts(F_hat, s.g, 400).sum(axis=1), mu_lin, rtol=1e-9)
    # stationarity: entrants replace exits, M = Sum chi mu
    assert_allclose(np.sum(e.sol.chi * mu_lin), 1.0)


# ---------------------------------------------------------------- the equilibrium
def test_equilibrium():
    eq = solve_equilibrium()
    st = industry_stats(eq)
    assert_allclose(st.Y, st.demand, rtol=1e-10)                   # the goods market clears
    assert_allclose(st.N_prod, ind.eta * ind.D_bar)                # w N_prod = eta p Y = eta D_bar
    assert_allclose(st.entry_rate, st.exit_rate, rtol=1e-6)        # stationary
    # the three methods give the same equilibrium
    for method in ("howard", "policy_iteration"):
        assert_allclose(solve_equilibrium(method=method).p, eq.p, rtol=1e-8)
    # cohorts: survival falls, survivors grow, exit falls with age
    ap = age_profile(eq, 20)
    assert increasing(-ap.survival) and increasing(ap.avg_size) and ap.exit_rate[0] > ap.exit_rate[-1]
    sd = size_distribution(eq, [0, 10, 20, 50, 100, 500, np.inf])
    assert_allclose([sd.firms.sum(), sd.employment.sum()], 1)


def test_exit_lottery():
    eq = solve_equilibrium(exit="lottery")
    assert np.all((eq.chi >= 0) & (eq.chi <= 1))
    assert np.sum((eq.chi > 0) & (eq.chi < 1)) <= 1
    assert eq.p == solve_equilibrium().p                           # the price depends only on V
    fine = industry_stats(solve_equilibrium(Industry(n_z=2001))).entry_rate
    coarse = industry_stats(solve_equilibrium()).entry_rate
    lottery = industry_stats(eq).entry_rate
    assert abs(lottery - fine) < abs(coarse - fine) / 5


def test_simulated_panel():
    eq = solve_equilibrium()
    st = industry_stats(eq)
    panel = simulate_panel(eq, T=10, N=20_000, rng=np.random.default_rng(1))
    # one row per firm and year, years 1 to 10
    assert (panel.year.min(), panel.year.max()) == (1, 10)
    # firms never come back after exiting, and age by one year at a time
    last_year, last_age = {}, {}
    for f, year, age in zip(panel.firm, panel.year, panel.age):
        if f in last_year:
            assert year == last_year[f] + 1 and age == last_age[f] + 1
        last_year[f], last_age[f] = year, age
    # the panel's averages are close to the stationary equilibrium's
    assert abs(np.mean(panel.exit) - st.exit_rate) < 0.005
    assert abs(np.mean(panel.age == 0) - st.entry_rate) < 0.005
    assert abs(np.mean(panel.n) - st.avg_size) < 0.03 * st.avg_size
