"""The Python package gives the numbers of the Julia package (reference.txt)."""
from pathlib import Path

import numpy as np
import pytest
from ec991week5 import *

REF = {name: np.array(values, dtype=float) for name, *values in
       (line.split() for line in (Path(__file__).parent / "reference.txt").read_text().splitlines())}


def same(name, x, **tol):
    np.testing.assert_allclose(np.ravel(x, order="F"), REF[name], **({"rtol": 1e-9, "atol": 1e-9} | tol), err_msg=name)


# The formula of normal_cdf jumps by 1e-9 at x = 0. In a few cells of F the argument is zero up
# to rounding, and the two languages round the grid differently, so they can fall on opposite
# sides of the jump: those entries of F differ by 1e-9, and what is computed from F by a little more.
from_F = {"rtol": 1e-7, "atol": 1e-7}

ind = Industry()
s = setup(ind)
dec = static_decisions(1.5, s.z, ind.eta, ind.c_f)


@pytest.fixture(scope="module")
def eq():
    return solve_equilibrium(ind)


def test_static_economy():
    z, tau, m = np.exp(np.linspace(-1, 1, 9)), 0.4 * np.sin(np.arange(1, 10)), np.linspace(1, 2, 9)
    same("efficient_allocation", np.hstack(efficient_allocation(z, 5.0, eta=0.6, m=m)))
    same("allocation_with_wedges", np.hstack(allocation_with_wedges(z, tau, 5.0, eta=0.6, m=m)))
    same("tfp_misallocation", [aggregate_tfp(z, eta=0.6, m=m), misallocation(z, tau, eta=0.6, m=m)])
    same("planner_entry", planner_entry(10.0, 0.5, eta=0.6))


def test_setup():
    same("industry", ind[:10])
    same("z", s.z)
    same("F_rows", s.F[::20])
    same("g", s.g)
    same("g_lognormal", setup(Industry(entrants="lognormal", mu_g=0.8)).g)


def test_static_decisions():
    same("dec_n", dec.n)
    same("dec_y", dec.y)
    same("dec_pi", dec.pi)


@pytest.mark.parametrize("method", ["vfi", "howard", "policy_iteration"])
def test_incumbent(method):
    sol = solve_firm(dec.pi, s.F, ind.beta, method=method)
    same(f"{method}_V", sol.V, **from_F)
    same(f"{method}_EV", sol.EV, **from_F)
    same(f"{method}_chi", sol.chi)
    same(f"{method}_distances", sol.distances, **from_F)              # the same number of iterations, too
    same(f"{method}_threshold", exit_threshold(sol, s.z), **from_F)
    same(f"{method}_lottery", exit_lottery(sol, s.z), **from_F)


@pytest.mark.parametrize("name, ind, options", [
    ("baseline", Industry(), {}),
    ("howard", Industry(), {"method": "howard"}),
    ("policy_iteration", Industry(), {"method": "policy_iteration"}),
    ("lottery", Industry(), {"exit": "lottery"}),
    ("c_e60", Industry(c_e=60.0), {}),
    ("c_f30", Industry(c_f=30.0), {}),
    ("lognormal", Industry(entrants="lognormal", mu_g=0.8), {}),
    ("rho95", Industry(rho=0.95), {"exit": "lottery"}),
    ("n_z501", Industry(n_z=501), {"exit": "lottery"}),
])
def test_equilibrium(name, ind, options):
    same(f"eq_{name}_stats", industry_stats(solve_equilibrium(ind, **options)), **from_F)


def test_price_and_measure(eq):
    same("eq_history_p", [p for p, _ in eq.history])
    same("eq_history_Ve", [Ve for _, Ve in eq.history], rtol=1e-7, atol=1e-6)
    same("eq_mu", eq.mu, **from_F)
    F_hat = exit_transition(s.F, eq.chi)
    same("measure_iterate", stationary_measure(F_hat, s.g, M=eq.M, method="iterate"), **from_F)
    same("cohorts", cohorts(F_hat, s.g, 40)[:, ::10], **from_F)


def test_statistics(eq):
    sd = size_distribution(eq, [0, 10, 20, 50, 100, 500, np.inf])
    same("size_firms", sd.firms, **from_F)
    same("size_employment", sd.employment, **from_F)
    ap = age_profile(eq, 20)
    same("age_survival", ap.survival, **from_F)
    same("age_avg_size", ap.avg_size, **from_F)
    same("age_exit_rate", ap.exit_rate, **from_F)


class GivenDraws:
    """The "random" numbers of make_reference.jl: the k-th draw is the fractional part of 0.618... k."""
    k = 0

    def random(self, size):
        k = np.arange(self.k + 1, self.k + size + 1)
        self.k += size
        return (k * 0.6180339887498949) % 1.0


def test_simulated_panel():
    panel = simulate_panel(solve_equilibrium(ind, exit="lottery"), T=3, N=200, burn_in=30, rng=GivenDraws())
    for name, column in panel._asdict().items():
        same(f"panel_{name}", column, **from_F)
