"""The Python package gives the numbers of the Julia package (reference.txt)."""
from pathlib import Path

import numpy as np
from ec991week2 import *

REF = {name: np.array(values, dtype=float) for name, *values in
       (line.split() for line in (Path(__file__).parent / "reference.txt").read_text().replace("Inf", "inf").splitlines())}


def same(name, x, **tol):
    np.testing.assert_allclose(np.ravel(x, order="F"), REF[name], **({"rtol": 1e-9, "atol": 1e-9} | tol), err_msg=name)


def test_infinite_horizon():
    hh = Household()
    a = asset_grid(hh, amax=3.0, na=300)
    sol = solve_vfi(hh, a)
    apath, cpath = simulate(sol, 2.5, 120)
    same("vfi_V", sol.V)
    same("vfi_pol", sol.pol)
    same("vfi_cpol", sol.cpol)
    same("vfi_distances", sol.distances)
    same("vfi_apath", apath)
    same("vfi_euler", euler_residuals(cpath, hh))


def test_cake_eating():
    cake = Household(beta=0.95, R=1.0, y=0.0, phi=0.0, gamma=1.0)
    fsol = solve_backward(cake, np.linspace(0.0, 1.0, 100), np.zeros(20))
    apath, cpath = simulate_finite(fsol, 1.0)
    same("cake_V", fsol.V)
    same("cake_cpath", cpath)
    same("cake_exact", cake_eating_path(1.0, 20, cake.beta)[1])


def test_life_cycle():
    hh = Household()
    y = life_cycle_income(60)
    fsol = solve_backward(hh, asset_grid(hh, amax=15.0, na=600), y)
    apath, cpath = simulate_finite(fsol, 0.0)
    same("life_y", y)
    same("life_V1", fsol.V[:, 0])
    same("life_apath", apath)
    same("life_cpath", cpath)
