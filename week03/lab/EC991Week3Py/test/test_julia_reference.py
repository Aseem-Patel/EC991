"""The Python package gives the numbers of the Julia package (reference.txt)."""
from pathlib import Path

import numpy as np
import pytest
from numba import njit
from ec991week3 import *

REF = {name: np.array(values, dtype=float) for name, *values in
       (line.split() for line in (Path(__file__).parent / "reference.txt").read_text().splitlines())}


def same(name, x, **tol):
    np.testing.assert_allclose(np.ravel(x, order="F"), REF[name], **({"rtol": 1e-9, "atol": 1e-9} | tol), err_msg=name)


hh = Household()
a = asset_grid(300, 50.0)
logy, P = rouwenhorst(3, 0.9, 0.1)
y = np.exp(logy)


def test_household_and_grids():
    same("household", hh)
    same("grid_growth", a)
    same("grid_equal", asset_grid(300, 50.0, spacing="equal"))


@pytest.mark.parametrize("method", [tauchen, rouwenhorst])
@pytest.mark.parametrize("rho", [0.5, 0.9, 0.99])
def test_income_process(method, rho):
    name = f"{method.__name__}{round(100 * rho)}"
    ly, Q = method(5, rho, 0.1)
    same(f"{name}_logy", ly)
    same(f"{name}_P", Q)
    same(f"{name}_moments", chain_moments(ly, Q))


def test_simulated_chain():
    u = normal_cdf(2 * np.sin(7.0 * np.arange(1, 201)))
    same("chain_path", simulate_chain(*tauchen(5, 0.9, 0.1), u)[1])


# A maximiser is found to about the square root of the precision of the objective, because
# the objective is flat at its peak: with a' chosen off the grid the policies agree less
# closely than the values.
@pytest.mark.parametrize("name, options", [
    ("grid", {}),
    ("linear", {"step": bellman_step_interp, "interp": "linear"}),
    ("cubic", {"step": bellman_step_interp, "interp": "cubic"}),
    ("golden", {"step": bellman_step_interp, "routine": "golden"}),
])
def test_vfi(name, options):
    sol = solve_vfi(hh, a, y, P, **options)
    same(f"{name}_V", sol.V)
    same(f"{name}_distances", sol.distances)
    same(f"{name}_apol", sol.apol, **({} if name == "grid" else {"rtol": 0, "atol": 2e-6}))
    if name == "grid":
        same("grid_pol", sol.pol)
        same("spline", CubicSpline(a, sol.V[:, 0])(np.linspace(0, 6, 100)))
    if name == "linear":
        same("policy_gap", compare_policies(sol, solve_vfi(hh, a, y, P)), atol=2e-6)


def test_optimisers():
    f = njit(lambda x: np.log(x) - x)
    same("golden_section", golden_section(f, 0.1, 5.0), atol=1e-7)
    same("brent", brent(f, 0.1, 5.0), atol=1e-7)
