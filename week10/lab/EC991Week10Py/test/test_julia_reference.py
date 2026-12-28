"""The Python package gives the numbers of the Julia package (reference.txt)."""
from pathlib import Path

import numpy as np
import pytest
from ec991week10 import *
from ec991week10 import economy, firm_dynamics, innovations

REF = {name: np.array(values, dtype=float) for name, *values in
       (line.split() for line in (Path(__file__).parent / "reference.txt").read_text().splitlines())}


def same(name, x, **tol):
    np.testing.assert_allclose(np.ravel(x, order="F"), REF[name], **({"rtol": 1e-9, "atol": 1e-9} | tol), err_msg=name)


# ---------------------------------------------------------------- the solutions
@pytest.mark.parametrize("i, m", [(1, AghionHowitt()), (2, AghionHowitt(alpha=0.5, gamma=1.1)),
                                  (3, AghionHowitt(L=80.0, gamma=1.375)), (4, AghionHowitt(rho=0.07, lam=0.0011))])
def test_aghion_howitt(i, m):
    zs = np.arange(0.0, min(m.L, 100), 5)
    z, history = solve_research(m)
    s = static_equilibrium(m, 1.3, 70.0)
    same(f"ah{i}_prices", [monopoly_price(m, 100), limit_price(m, 100), markup(m), is_drastic(m), *s])
    same(f"ah{i}_research", [profit_ratio(m), research_employment(m), z, len(history), growth_rate(m), planner_research(m)])
    same(f"ah{i}_history", np.ravel(history))
    same(f"ah{i}_return", research_return(m, zs))
    same(f"ah{i}_welfare", welfare(m, zs))
    same(f"ah{i}_growth", [growth_rate(m, 30), expected_output_growth(m, 30), innovation_value(2.0, m.rho, m.lam * 30)])


@pytest.mark.parametrize("i, k", [(1, KletteKortum()), (2, KletteKortum(psi=2.5)), (3, KletteKortum(eta=2.5)),
                                  (4, KletteKortum(L=1.2, gamma=1.3, zeta=15.0))])
def test_klette_kortum(i, k):
    b = solve_bgp(k)
    same(f"kk{i}_bgp", [b.omega, b.v, b.z, b.z_e, b.x, b.g, *b.labour, profit_share(k)])
    fv = solve_firm_value(k, b.omega, b.x)
    A = fv.A.toarray()
    same(f"kk{i}_V", fv.V)
    same(f"kk{i}_z", fv.z)
    same(f"kk{i}_A", A[:10, :10])
    same(f"kk{i}_top", A[-10:, -10:])
    same(f"kk{i}_iterations", fv.iterations)
    same(f"kk{i}_stationary", stationary_sizes(b.z, b.z_e, b.x))
    same(f"kk{i}_sizes", size_distribution(b.z, b.z_e, 200))
    same(f"kk{i}_shares", [*firm_shares(b.z, b.z_e, 20), firm_mass(b.z, b.z_e)])
    same(f"kk{i}_moments", [f(n0, t, z=b.z, x=b.x) for t in (1, 20) for n0 in (1, 5)
                            for f in (expected_size, size_variance, exit_probability)])


# ---------------------------------------------------------------- the simulators on Julia's draws
class Replay:
    """Stands in for the random number generator: hands out given draws, one after the other."""
    def __init__(self, draws):
        self.draws = iter(draws)

    def random(self):
        return next(self.draws)

    def integers(self, low, high):
        return int(next(self.draws))


@pytest.fixture
def replay(monkeypatch):
    """Run the simulators as plain Python, so that `seed` can be a `Replay`."""
    for module in (innovations, firm_dynamics, economy):
        for name in ("waiting_time", "waiting_times", "draw_dates", "draw_counts", "draw_consumption", "draw_firms", "draw_economy"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, getattr(module, name).py_func)
    monkeypatch.setattr(np.random, "default_rng", lambda draws: Replay(draws))


def test_simulators_on_the_same_draws(replay):
    u = REF["uniforms"]
    dates = innovation_dates(0.5, 100.0, seed=u)
    same("sim_dates", dates)
    same("sim_count_by", count_by(dates, np.arange(0, 101, 10)))
    same("sim_counts", innovation_counts(0.02, 100.0, paths=500, seed=u))
    same("sim_profits", discounted_profits(100, 0.05, 0.10, draws=200, seed=u))
    same("sim_consumption", discounted_consumption(AghionHowitt(), 20.0, paths=50, seed=u))
    b = solve_bgp(KletteKortum())
    same("sim_firms", simulate_firms(b.z, b.x, n0=3, T=20, firms=60, seed=u))


def test_economy_on_the_same_draws(replay):
    k = KletteKortum()
    e = simulate_economy(k, solve_bgp(k), J=20, T=60, seed=REF["economy_draws"])
    for name in ("years", "logQ", "firms", "entry", "exit", "lines", "incumbent_share"):
        same(f"economy_{name}", getattr(e, name))
    same("economy_shares", size_shares(e.lines, 5))


# ---------------------------------------------------------------- the simulators on their own draws
# The two languages draw different random numbers. The difference between two independent means has
# standard error sqrt(se1^2 + se2^2), and it stays below four of these.
def close(name, x):
    mean, se = REF[name]
    assert abs(np.mean(x) - mean) < 4 * np.hypot(se, np.std(x, ddof=1) / np.sqrt(len(x))), name


def test_simulated_means():
    k = KletteKortum()
    b = solve_bgp(k)
    close("stat_profits", discounted_profits(100, 0.05, 0.10))
    close("stat_counts", innovation_counts(0.02, 100.0, paths=100_000))
    close("stat_consumption", discounted_consumption(AghionHowitt(), 50.0))
    S = simulate_firms(b.z, b.x, n0=1, T=20, firms=100_000)
    close("stat_size", S[20])
    close("stat_alive", S[20] > 0)
    # the share p of F firms with n lines has standard error sqrt(p (1 - p) / F)
    e = simulate_economy(k, b, J=50_000, T=300)
    *p, F = REF["stat_economy_shares"]
    p = np.array(p)
    assert np.all(np.abs(size_shares(e.lines, 6) - p) < 4 * np.sqrt(2 * p * (1 - p) / F))
