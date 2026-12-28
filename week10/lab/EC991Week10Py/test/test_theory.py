"""The code against known answers: the same checks as the Julia package's runtests.jl."""
from math import exp, log

import numpy as np
import pytest
from ec991week10 import *

approx = pytest.approx

# ---------------------------------------------------------------- Part A: one product line
m = AghionHowitt()


def test_prices_wages_and_profits():
    assert is_drastic(m)
    assert markup(m) == approx(1 / m.alpha)
    low = AghionHowitt(alpha=0.5, gamma=1.1)                      # the lecture's non-drastic example
    assert not is_drastic(low)
    assert limit_price(low, 100) == approx(121)
    assert markup(low) * 100 == approx(121)
    assert markup(AghionHowitt(alpha=0.5, gamma=1.5)) * 100 == approx(200)
    s = static_equilibrium(m, 1.0, 80.0)
    assert s.w == approx(m.alpha**2 * 80.0 ** (m.alpha - 1))
    assert s.pi == approx((1 - m.alpha) / m.alpha * s.w * 80)     # profit is (1-alpha)/alpha of the wage bill
    s2 = static_equilibrium(m, m.gamma, 80.0)                     # one innovation later
    assert s2.w == approx(m.gamma * s.w)
    assert s2.pi == approx(m.gamma * s.pi)


def test_research_employment():
    assert profit_ratio(m) == approx(1)
    assert research_return(m, 10) == approx(90 / 70)
    assert research_employment(m) == approx(20)
    z, history = solve_research(m)
    assert z == approx(20, abs=1e-7)
    assert all(research_return(m, a) > research_return(m, b) for a, b in ((0, 10), (10, 50), (50, 99)))
    assert research_employment(AghionHowitt(rho=0.2)) == 0        # R(0) <= 1: nobody does research
    assert solve_research(AghionHowitt(rho=0.2))[0] == 0
    # occupational indifference: the wage equals lambda times the value of the next blueprint
    s = static_equilibrium(m, 1.0, m.L - 20)
    assert m.lam * innovation_value(m.gamma * s.pi, m.rho, m.lam * 20) == approx(s.w)
    assert research_employment(AghionHowitt(L=80.0)) == approx(10)


def test_growth_and_welfare():
    assert growth_rate(m) == approx(0.02 * log(1.5))
    assert expected_output_growth(m, 20) == approx(0.01)
    assert planner_research(m) == approx(70)
    assert welfare(m, 30) / welfare(m, 20) == approx((70 / 80) ** 0.6 * 0.05 / 0.045)
    zs = np.arange(0, 99.5, 0.5)
    assert zs[np.argmax(welfare(m, zs))] == 70                    # the formula's maximiser is the grid's
    low = AghionHowitt(gamma=1.375)
    assert research_employment(low) == approx(380 / 23)
    assert planner_research(low) == approx(10)
    with pytest.raises(ValueError):
        welfare(AghionHowitt(gamma=2.0), 80)


def test_simulated_innovations_match_the_formulas():
    T = waiting_times(0.02, 100_000, np.random.default_rng(1))
    assert abs(T.mean() - 50) < 0.5                               # E[T] = 1/rate
    assert abs(np.mean(T > 50) - exp(-1)) < 0.005                 # Pr(T > s) = exp(-rate s)
    N = innovation_counts(0.02, 100.0, paths=100_000)
    assert abs(N.mean() - 2) < 0.02                               # Poisson: mean and variance rate * t
    assert abs(N.var(ddof=1) - 2) < 0.05
    assert abs(log(np.mean(1.5**N)) / 100 - 0.01) < 5e-4          # log of mean output
    assert N.mean() * log(1.5) / 100 < log(np.mean(1.5**N)) / 100
    dates = innovation_dates(0.5, 20.0)
    assert np.all(np.diff(dates) >= 0) and np.all((0 < dates) & (dates <= 20))
    assert count_by(dates, 20.0) == len(dates)
    assert len(innovation_dates(0.0, 100.0)) == 0
    d = discounted_profits(100, 0.05, 0.10)
    assert abs(d.mean() - innovation_value(100, 0.05, 0.10)) < 4 * d.std(ddof=1) / np.sqrt(len(d))
    assert discounted_consumption(m, 0.0, paths=10) == approx(np.full(10, welfare(m, 0.0)))    # no research: no risk
    U = discounted_consumption(m, 20.0)
    assert abs(U.mean() - welfare(m, 20.0)) < 4 * U.std(ddof=1) / np.sqrt(len(U))


# ---------------------------------------------------------------- Part B: many product lines
k = KletteKortum()
b = solve_bgp(k)


def test_balanced_growth_path():
    assert b.omega == approx(1 / 1.1)
    assert b.z == approx(0.05)
    assert b.z_e == approx(0.035)
    assert b.x == approx(b.z + b.z_e)
    assert b.g == approx(0.085 * log(1.25))
    assert abs(bellman_residual(k, b)) < 1e-12
    assert b.v == approx(k.psi * b.omega)                         # free entry
    assert b.z == approx(incumbent_intensity(k, b.v, b.omega))    # the incumbents' first-order condition
    assert sum(b.labour) == approx(k.L)                           # the labour market clears
    # x in the model's parameters
    assert b.x == approx(profit_share(k) * k.L / k.psi + (k.eta - 1) / k.eta * b.z - k.rho / k.gamma)
    with pytest.raises(ValueError):
        solve_bgp(KletteKortum(psi=3.0))
    # a higher entry cost: more innovation by incumbents, less entry, less growth
    hi = solve_bgp(KletteKortum(psi=2.5))
    assert hi.z > b.z and hi.z_e < b.z_e and hi.g < b.g


def test_firm_bellman_equation_on_a_grid():
    fv = solve_firm_value(k, b.omega, b.x)
    n = np.arange(1, 101)
    assert fv.residual < 1e-9
    assert fv.iterations < 20
    assert np.max(np.abs(fv.V[:100] / n - b.v)) < 1e-8            # V_n = n v away from the top of the grid
    assert np.max(np.abs(fv.z[:100] - b.z)) < 1e-8                # the same intensity at every size
    assert fv.V[-1] / 200 < b.v                                   # at the top the firm cannot grow
    A = fv.A.toarray()
    assert A[0].sum() == approx(-b.x)                             # a one-line firm exits at rate x
    assert np.max(np.abs(A.sum(axis=1)[1:])) < 1e-10              # every other row sums to zero
    assert np.all(A[~np.eye(200, dtype=bool)] >= 0)


def test_firm_size_distribution():
    mu = size_distribution(b.z, b.z_e, 400)
    n = np.arange(1, 401)
    assert np.sum(n * mu) == approx(1)                            # the lines add up to one
    assert np.sum(mu) == approx(firm_mass(b.z, b.z_e))
    assert mu[0] * b.x == approx(b.z_e)                           # exit equals entry
    flow = n * mu                                                 # flows out of and into the sizes 2, ..., 50
    assert flow[1:50] * (b.z + b.x) == approx(flow[:49] * b.z + flow[2:51] * b.x)
    assert stationary_sizes(b.z, b.z_e, b.x) == approx(size_distribution(b.z, b.z_e, 200))
    assert np.sum(firm_shares(b.z, b.z_e, 400)) == approx(1)
    assert firm_shares(0.1, 0.07, 20) == approx(firm_shares(b.z, b.z_e, 20))    # only z_e / z matters


def test_firms_one_by_one():
    z, x = b.z, b.x
    S = simulate_firms(z, x, n0=1, T=10, firms=100_000)
    assert np.all(S[0] == 1)
    for t in (1, 10):
        assert abs(S[t].mean() - expected_size(1, t, z=z, x=x)) < 0.01
        assert abs(S[t].var(ddof=1) - size_variance(1, t, z=z, x=x)) < 0.02
        assert abs(np.mean(S[t] == 0) - exit_probability(1, t, z=z, x=x)) < 0.005
    assert np.all(S[1:][S[:-1] == 0] == 0)                        # exit is for good
    S5 = simulate_firms(z, x, n0=5, T=1, firms=100_000)[1]
    assert abs(S5.mean() / 5 - S[1].mean()) < 0.005               # mean growth does not depend on size
    assert abs(np.var(S5 / 5, ddof=1) - S[1].var(ddof=1) / 5) < 0.003    # its variance falls like 1/n
    assert exit_probability(1, 0.01, z=z, x=x) == approx(x * 0.01, rel=1e-2)    # a one-line firm exits at rate x


def test_an_economy_of_product_lines():
    e = simulate_economy(k, b, J=20_000, T=300)
    assert e.lines.sum() == 20_000                                # every line has one owner
    assert e.firms[-1] == len(e.lines)
    assert abs(e.logQ[-1] / 300 - b.g) < 0.02 * b.g               # growth is x log gamma
    assert abs(e.firms[-1] / e.J - firm_mass(b.z, b.z_e)) < 0.02
    assert abs(e.incumbent_share - b.z / b.x) < 0.01
    assert abs(e.entry[200:].mean() / e.J - b.z_e) < 0.002        # entry per line is z_e
    assert abs(e.exit[200:].mean() - e.entry[200:].mean()) < 0.02 * e.entry[200:].mean()
    assert np.max(np.abs(size_shares(e.lines, 5) - firm_shares(b.z, b.z_e, 5))) < 0.02
    one = simulate_economy(b.z, b.z_e, k.gamma, J=1, T=50)        # one line: a staircase of steps log gamma
    steps = np.diff(one.logQ) / log(k.gamma)
    assert np.all(np.abs(steps - np.round(steps)) < 1e-9)
