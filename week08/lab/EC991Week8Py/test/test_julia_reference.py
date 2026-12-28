"""The Python package gives the numbers of the Julia package (reference.txt)."""
from pathlib import Path

import numpy as np
import pytest
from ec991week8 import *

REF = {name: np.array(values, dtype=float) for name, *values in
       (line.split() for line in (Path(__file__).parent / "reference.txt").read_text().splitlines())}


def same(name, x, **tol):
    np.testing.assert_allclose(np.ravel(x, order="F"), REF[name], **({"rtol": 1e-9, "atol": 1e-9} | tol), err_msg=name)


T = 300
Z = mit_shock_path(T)


@pytest.fixture(scope="module")
def ss():
    return solve_steady_state(Economy())


@pytest.fixture(scope="module")
def J(ss):
    return ssj_jacobians(ss, T)


def test_steady_state(ss):
    same("ss_prices", [ss.r, ss.w, ss.K, ss.Ea])
    same("ss_setup", [*ss.s.y, *ss.s.pi, ss.s.N, *ss.s.a])
    same("ss_c", ss.c[::10])
    same("ss_apol", ss.apol[::10])
    same("ss_distribution", ss.lam[::10])


def test_household_block(ss):
    R, w = price_paths(np.full(T, ss.K), Z, ss)
    same("price_paths", [*R[::10], *w[::10]])
    pol = household_backward(R, w, ss)
    A, lam = household_forward(pol.apol, ss)
    same("block_apol", pol.apol[::10, :, 0])
    same("block_A", A)
    same("block_distribution", lam[::10, :, -1])


def test_jacobians(ss, J):
    same("direct_r", jacobian_direct(ss, 30, input="r")[:, ::5])
    same("direct_w", jacobian_direct(ss, 30, input="w")[:, ::5])
    # the fake news algorithm divides differences by h = 1e-4, which scales rounding errors up by
    # 10^4, and then adds up to T of them along each diagonal
    for name in ("JAr", "JAw", "HK", "HZ"):
        same(f"ssj_{name}", getattr(J, name)[::10, ::20], atol=1e-8)


def test_transitions(ss, J):
    same("irf", linear_irf(J, np.log(Z)))
    sh, nw = solve_shooting(ss, Z), solve_newton(ss, Z, J)
    same("shooting_K", sh.K)
    same("shooting_history", sh.history)
    same("newton_K", nw.K)
    same("newton_history", nw.history)
    big = solve_newton(ss, mit_shock_path(T, eps=0.1, rho_Z=0.95), J)
    same("newton_big_K", big.K)
    same("newton_big_iterations", big.iterations)


m = Growth(I=500)
k, dk = capital_grid(m)


def test_upwind_scheme():
    V = initial_guess(k, m)
    p = upwind(V, k, dk, m)
    same("growth_k", [steady_state_capital(m), dk, *k[::10]])
    same("growth_guess", V[::10])
    same("upwind", np.column_stack([p.c, p.s, p.dV, p.iF, p.iB])[::10])
    A = drift_matrix(p, dk)
    same("drift_matrix", np.concatenate([A.diagonal(j)[::10] for j in (-1, 0, 1)]))
    same("cfl_step", cfl_step(m))


@pytest.mark.parametrize("name, solve", [("explicit", hjb_explicit), ("implicit", hjb_implicit)])
def test_hjb(name, solve):
    sol = solve(m)
    same(f"{name}_V", sol.V[::10])
    same(f"{name}_c", sol.c[::10])
    same(f"{name}_s", sol.s[::10])
    same(f"{name}_history", sol.history[::max(1, len(sol.history) // 100)])
    same(f"{name}_iterations", sol.iterations)


def test_step_sizes():
    same("implicit_steps", [hjb_implicit(m, h=h).iterations for h in (1.0, 10.0, 100.0)])
    same("explicit_steps", hjb_explicit(m, h=3 * cfl_step(m)).iterations)


def test_capital_path():
    im = hjb_implicit(m)
    same("capital_path", np.concatenate([capital_path(im, share * k[-1])[1][::20] for share in (0.125, 0.875)]))
