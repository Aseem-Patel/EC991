"""The Python package gives the numbers of the Julia package (reference.txt)."""
from pathlib import Path

import numpy as np
import pytest
from ec991week6 import *

REF = {name: np.array(values, dtype=float) for name, *values in
       (line.split() for line in (Path(__file__).parent / "reference.txt").read_text().splitlines())}


def same(name, x, **tol):
    np.testing.assert_allclose(np.ravel(x, order="F"), REF[name], **({"rtol": 1e-9, "atol": 1e-9} | tol), err_msg=name)


# The formula of normal_cdf jumps by 1e-9 at x = 0. In a few cells of F the argument is zero up
# to rounding, and the two languages round the grid differently, so they can fall on opposite
# sides of the jump: those entries of F differ by 1e-9, and V by a little more. At the last steps
# of the bisection V^e is zero up to that error, so its sign, and with it the last halving of the
# bracket, can differ. The equilibrium price then differs by up to the width of the last bracket,
# and the rest of the equilibrium by a multiple of that.
from_price = {"rtol": 1e-6, "atol": 1e-6}


def test_setup():
    same("economy", Economy())
    s = setup(Economy())
    same("z", s.z)
    same("g", s.g)
    same("n", s.n)
    same("F_rows", s.F[::20])


@pytest.mark.parametrize("tau", [0.0, 0.3, 2.0])
@pytest.mark.parametrize("name, search", [("exhaustive", best_employment), ("fast", best_employment_fast)])
def test_search_over_n(name, search, tau):
    n = np.append(0.0, np.exp(np.linspace(0, 5, 60)))
    h = np.sin(n / 7) * 50 - 0.01 * (n - 40) ** 2
    V, pol = np.zeros(len(n)), np.zeros(len(n), dtype=np.int64)
    search(V, pol, h, n, tau)
    same(f"{name}{tau}_V", V)
    same(f"{name}{tau}_pol", pol)


# the lab grid at three taxes, then other parameters on a coarser employment grid
@pytest.mark.parametrize("name, eco", [
    ("tau0.0", Economy(tau=0.0)),
    ("tau0.1", Economy()),
    ("tau1.0", Economy(tau=1.0)),
    ("rho0.6", Economy(rho=0.6, n_n=100)),
    ("c_e40", Economy(c_e=40.0, n_n=100)),
    ("n_z51", Economy(n_z=51, tau=0.5, n_n=100)),
])
def test_equilibrium(name, eco, equilibria):
    eq = equilibria[eco.tau] if name.startswith("tau") else solve_equilibrium(eco)
    sol, s = eq.sol, eq.s
    same(f"{name}_history_p", [p for p, _ in eq.history], rtol=0, atol=6e-8)
    same(f"{name}_history_Ve", [Ve for _, Ve in eq.history], rtol=1e-7, atol=1e-5)
    same(f"{name}_aggregates", aggregates(eq), **from_price)
    same(f"{name}_misallocation", misallocation(eq), **from_price)
    sd = size_distribution(eq, [10, 20, 50, 100, 1000])
    same(f"{name}_size", np.append(sd.firms, sd.employment), **from_price)
    r = inaction_region(sol, s)
    same(f"{name}_nL", r.nL)
    same(f"{name}_nH", r.nH)
    # every 10th productivity and every 10th employment
    same(f"{name}_V", sol.V[::10, ::10], **from_price)
    same(f"{name}_EV", sol.EV[::10, ::10], **from_price)
    same(f"{name}_pol", sol.pol[::10, ::10])
    same(f"{name}_chi", sol.chi[::10, ::10])
    same(f"{name}_mu_z", eq.mu.sum(axis=1), **from_price)
    same(f"{name}_mu_n", eq.mu.sum(axis=0)[::5], **from_price)
    same(f"{name}_output", output_per_firm(sol, s, eco)[::10, ::10])
