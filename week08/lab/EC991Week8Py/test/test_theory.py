"""The checks of the Julia package's runtests.jl, in the same order."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from ec991week8 import *


# ---------------------------------------------------------------- Part A: sequence space
@pytest.fixture(scope="module")
def ss():
    return solve_steady_state(Economy())


def test_household_block_reproduces_the_steady_state(ss):
    T = 50
    A = household_block(np.full(T, 1 + ss.r), np.full(T, ss.w), ss)
    assert np.max(np.abs(A - ss.Ea)) < 1e-8
    assert np.max(np.abs(market_clearing(np.full(T, ss.Ea), np.ones(T), ss))) < 1e-8


@pytest.mark.parametrize("input", ["r", "w"])
def test_fake_news_equals_direct_jacobian(ss, input):
    T = 40
    Jd = jacobian_direct(ss, T, input=input)
    Jf = jacobian_fake_news(ss, T, input=input)
    assert np.max(np.abs(Jd - Jf)) < 1e-3 * np.max(np.abs(Jd))
    # A_1 is fixed by the initial distribution: no input moves it
    assert np.all(Jf[0, :] == 0)


def test_shooting_newton_and_linear_response_agree(ss):
    T = 150
    Z = mit_shock_path(T)
    J = ssj_jacobians(ss, T)
    sh = solve_shooting(ss, Z)
    nw = solve_newton(ss, Z, J)
    dK = linear_irf(J, np.log(Z))
    assert np.max(np.abs(sh.K - nw.K)) < 1e-6
    assert nw.iterations < sh.iterations / 5
    # a 1% shock: the linear response is within 1% of the peak of the non-linear one
    assert np.max(np.abs(ss.Ea + dK - nw.K)) < 0.01 * np.max(nw.K - ss.Ea)


# ---------------------------------------------------------------- Part B: continuous time
m = Growth(I=200)
k, dk = capital_grid(m)


def test_upwind_drift_matrix():
    V = initial_guess(k, m)
    p = upwind(V, k, dk, m)
    A = drift_matrix(p, dk)
    # every row sums to zero, and A V is V' s under the upwind scheme
    assert np.max(np.abs(A.sum(axis=1))) < 1e-12
    assert_allclose(A @ V, p.dV * p.s, atol=1e-8)


def test_explicit_and_implicit_reach_the_same_solution():
    ex = hjb_explicit(m)
    im = hjb_implicit(m)
    assert ex.converged and im.converged
    assert im.iterations < 20 < ex.iterations
    assert np.max(np.abs(ex.V - im.V)) < 1e-4
    assert np.max(np.abs(ex.c - im.c)) < 1e-4
    # saving changes sign once, at the steady state F'(k*) = rho + delta
    k_bar = steady_state_capital(m)
    assert np.all(im.s[k < 0.98 * k_bar] > 0) and np.all(im.s[k > 1.02 * k_bar] < 0)
    # consumption rises with capital
    assert np.all(np.diff(im.c) > 0)


def test_explicit_step_must_be_small():
    assert not hjb_explicit(m, h=5 * cfl_step(m)).converged
