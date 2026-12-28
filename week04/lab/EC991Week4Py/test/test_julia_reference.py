"""The Python package gives the numbers of the Julia package (reference.txt)."""
from pathlib import Path

import numpy as np
import pytest
from ec991week4 import *

REF = {name: np.array(values, dtype=float) for name, *values in
       (line.split() for line in (Path(__file__).parent / "reference.txt").read_text().splitlines())}


def same(name, x, **tol):
    np.testing.assert_allclose(np.ravel(x, order="F"), REF[name], **({"rtol": 1e-9, "atol": 1e-9} | tol), err_msg=name)


def thin(X):
    return X[::7]


# A maximiser is found to about the square root of the precision of the objective, because
# the objective is flat at its peak. So when Brent's method chooses a' the policies agree less
# closely than the values, and so does everything computed from the policies.
BRENT = {"vfi_interp", "vfi_interp_howard", "cubic_howard"}


def loose(method, atol):
    return {"rtol": 0, "atol": atol} if method in BRENT else {}


econ = Economy()
s = setup(econ)
hh = Household(r=0.0377)


def test_setup():
    same("economy", econ)
    same("setup_y", s.y)
    same("setup_P", s.P)
    same("setup_pi", s.pi)
    same("setup_N", s.N)
    same("setup_a", s.a)
    same("dense_a_dist", setup(dense_economy()).a_dist[::50])
    same("negative_r_guess", thin(initial_guess(Household(r=-0.04), s.a, s.y)))


@pytest.mark.parametrize("method", ["vfi_grid", "vfi_fast", "vfi_interp", "vfi_interp_howard", "egm"])
def test_household(method):
    sol = solve_household(hh, s, method=method)
    same(f"{method}_apol", thin(sol.apol), **loose(method, 1e-5))
    same(f"{method}_distances", sol.distances)
    if sol.V is not None:
        same(f"{method}_V", thin(sol.V))
    if sol.pol is not None:
        same(f"{method}_pol", thin(sol.pol))
    same(f"{method}_absorbing", absorbing_states(sol))
    e = euler_errors(sol, hh, s.P)
    same(f"{method}_euler", [e.max_log10, e.mean_log10, len(e.errors)], **loose(method, 1e-4))
    dist = stationary_distribution(policy_on_grid(sol, s.a_dist), s.a_dist, s.P)
    same(f"{method}_lambda", thin(dist.lam), **loose(method, 1e-7))
    same(f"{method}_lambda_iterations", [dist.iterations, dist.converged])


def test_cubic_howard():
    sol = solve_vfi(hh, s.a, s.y, s.P, step=bellman_step_interp, interp="cubic", n_H=50, howard_from=0.01)
    same("cubic_howard_V", thin(sol.V))
    same("cubic_howard_distances", sol.distances)
    same("cubic_howard_apol", thin(sol.apol), **loose("cubic_howard", 1e-5))


def test_egm_statistics():
    sol = solve_household(hh, s, method="egm")
    same("policy_gap", compare_policies(sol, solve_household(hh, s, method="vfi_grid"), a_hi=50.0))
    same("mpc", thin(mpc(sol, hh)))
    lam = stationary_distribution(policy_on_grid(sol, s.a_dist), s.a_dist, s.P).lam
    same("joint_table", joint_table(lam, s.a_dist, [0.0, 1.0, 5.0, 10.0, 20.0, 40.0, np.inf]))
    d = conditional_density(lam, s.a_dist, 0)
    same("density", d.density[::7])
    same("density_at_limit", d.at_limit)


def test_build_Q():
    a5 = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    g = np.array([[0.8 * x + 0.1 * j for j in (1, 2, 3)] for x in a5])
    same("Q", build_Q(g, a5, rouwenhorst(3, 0.9, 0.1)[1]))


@pytest.mark.parametrize("method", ["egm", "vfi_fast", "vfi_interp_howard"])
def test_equilibrium(method):
    eq = solve_equilibrium(econ, method=method)
    r, Phi = zip(*eq.history)
    same(f"eq_{method}_history_r", r)
    same(f"eq_{method}_history_Phi", Phi, **loose(method, 1e-5))
    same(f"eq_{method}_stats", model_stats(eq), **loose(method, 1e-5))


def test_dense_equilibrium():
    same("eq_dense_stats", model_stats(solve_equilibrium(dense_economy())))
