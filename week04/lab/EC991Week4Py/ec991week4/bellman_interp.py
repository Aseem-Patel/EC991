import numpy as np
from numba import njit

from .household import utility
from .interpolation import LinearInterp, _Spline, linear_eval, spline_coefficients, spline_eval
from .optimise import brent, golden_section


@njit(cache=True)
def build_linear(a, v):
    return LinearInterp(a, v)


@njit(cache=True)
def build_spline(a, v):
    return _Spline(a, spline_coefficients(a, v))


# >>> bellman_step_interp
@njit
def objective(ap, cash, hh, Pj, V_hat, evaluate):
    """phi(a') = u(cash - a') + beta Sum_m P[j, m] V_hat(a', y_m), at one state."""
    EV = 0.0
    for m in range(len(V_hat)):
        EV += Pj[m] * evaluate(V_hat[m], ap)
    return utility(cash - ap, hh.gamma) + hh.beta * EV


@njit
def interp_loop(V1, apol, V0, hh, a, y, P, build, evaluate, search, tol):
    n_a, n_y = len(a), len(y)
    V_hat = [build(a, V0[:, m].copy()) for m in range(n_y)]   # once per iteration, per y_m
    c_min = 1e-10
    for j in range(n_y):
        for i in range(n_a):
            cash = hh.R * a[i] + hh.w * y[j]
            args = (cash, hh, P[j], V_hat, evaluate)
            hi = min(a[-1], cash - c_min)
            best_a, best_v = a[0], objective(a[0], *args)     # the corner: constraint binds
            if hi > a[0]:
                x, fx, _ = search(objective, a[0], hi, args, tol)
                if fx > best_v:
                    best_a, best_v = x, fx
            V1[i, j], apol[i, j] = best_v, best_a


def bellman_step_interp(V1, apol, V0, hh, a, y, P, interp="linear", routine="brent", tol=1e-8):
    """
    One application of the Bellman operator with a' chosen off the grid
    (week 3 slides 43, 52 and 53): construct once, evaluate many times.

    1. For each income tomorrow y_m, build one interpolant V_hat(., y_m) through the
       column V0[:, m] (`interp = "linear"` or `"cubic"`).
    2. For each state (a_i, y_j), maximise the continuous objective

           phi(a') = u(R a_i + w y_j - a') + beta Sum_m P[j, m] V_hat(a', y_m)

       over a_1 <= a' <= min(a_{n_a}, R a_i + w y_j - c_min) with a one-dimensional
       routine (`routine = "brent"` or `"golden"`), and compare with the corner
       a' = a_1, where the borrowing constraint binds.

    Today's y_j enters only through the weights P[j, m]. `apol[i, j]` is the
    chosen a' itself, not a grid index. This function picks the interpolant and the
    routine; the compiled loop is `interp_loop`. V1 and apol are filled in place.
    """
    build, evaluate = {"linear": (build_linear, linear_eval), "cubic": (build_spline, spline_eval)}[interp]
    search = {"brent": brent, "golden": golden_section}[routine]
    interp_loop(V1, apol, V0, hh, a, y, P, build, evaluate, search, tol)
# <<< bellman_step_interp
