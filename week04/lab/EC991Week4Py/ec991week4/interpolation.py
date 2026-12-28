from typing import NamedTuple

import numpy as np
from numba import njit


# >>> LinearInterp
@njit(cache=True)
def linear_eval(f, x):
    """The value at the number x of the `LinearInterp` f: find the gap, mix its two ends."""
    k = min(max(np.searchsorted(f.x, x, side="right") - 1, 0), len(f.x) - 2)
    return f.v[k] + (x - f.x[k]) / (f.x[k + 1] - f.x[k]) * (f.v[k + 1] - f.v[k])


class LinearInterp(NamedTuple):
    """
    LinearInterp(x, v): linear interpolation through the points (x_k, v_k), x increasing
    (week 3 slides 45 and 46). Call it like a function, on a number or an array: for x_k <= x <= x_{k+1},

        f(x) = v_k + (x - x_k) / (x_{k+1} - x_k) (v_{k+1} - v_k).

    Nothing is computed in advance: each call finds the gap and mixes its two
    ends. Outside [x_1, x_n] it extends the end segments. Inside a compiled loop,
    write `linear_eval(f, x)` instead of `f(x)`.
    """
    x: np.ndarray
    v: np.ndarray

    def __call__(self, x):
        return _on_arrays(linear_eval, self, x)
# <<< LinearInterp


# >>> CubicSpline
@njit(cache=True)
def spline_coefficients(x, v):
    """The coefficients b[k, :] = (b_k0, b_k1, b_k2, b_k3) of the natural cubic spline."""
    n = len(x)
    h = x[1:] - x[:-1]
    D = (v[1:] - v[:-1]) / h                 # Delta_k, the slope of each gap
    # the tridiagonal system for M_2, ..., M_{n-1}, solved by forward
    # elimination and back substitution
    M = np.zeros(n)
    if n > 2:
        off = h[1:-1]                        # below and above the diagonal
        di = 2 * (h[:-1] + h[1:])
        rhs = 6 * (D[1:] - D[:-1])
        for k in range(1, n - 2):
            mu = off[k - 1] / di[k - 1]
            di[k] -= mu * off[k - 1]
            rhs[k] -= mu * rhs[k - 1]
        m = n - 2
        M[m] = rhs[m - 1] / di[m - 1]
        for k in range(m - 2, -1, -1):
            M[k + 1] = (rhs[k] - off[k] * M[k + 2]) / di[k]
    b = np.zeros((n - 1, 4))
    for k in range(n - 1):
        b[k, 0] = v[k]
        b[k, 1] = D[k] - h[k] * (2 * M[k] + M[k + 1]) / 6
        b[k, 2] = M[k] / 2
        b[k, 3] = (M[k + 1] - M[k]) / (6 * h[k])
    return b


@njit(cache=True)
def spline_eval(f, x):
    """The value at the number x of the `CubicSpline` f: find the gap, evaluate its cubic."""
    k = min(max(np.searchsorted(f.x, x, side="right") - 1, 0), len(f.x) - 2)
    t = x - f.x[k]
    return f.b[k, 0] + t * (f.b[k, 1] + t * (f.b[k, 2] + t * f.b[k, 3]))


class _Spline(NamedTuple):
    x: np.ndarray
    b: np.ndarray


class CubicSpline(_Spline):
    """
    CubicSpline(x, v): the natural cubic spline through the points (x_k, v_k)
    (week 3 slides 47 and 48, week 3 backup slides 58 to 60). On each gap [x_k, x_{k+1}] it is the cubic

        p_k(x) = b_k0 + b_k1 (x - x_k) + b_k2 (x - x_k)^2 + b_k3 (x - x_k)^3.

    The coefficients are built once, when the spline is constructed: the
    curvatures M_k = p''(x_k) solve the tridiagonal system

        h_{k-1} M_{k-1} + 2 (h_{k-1} + h_k) M_k + h_k M_{k+1} = 6 (Delta_k - Delta_{k-1}),

    with h_k = x_{k+1} - x_k, Delta_k = (v_{k+1} - v_k) / h_k and M_1 = M_n = 0, and

        b_k0 = v_k,  b_k1 = Delta_k - h_k (2 M_k + M_{k+1}) / 6,  b_k2 = M_k / 2,
        b_k3 = (M_{k+1} - M_k) / (6 h_k).

    Each call then only finds the gap and evaluates its cubic. Inside a compiled
    loop, write `spline_eval(f, x)` instead of `f(x)`.
    """
    __slots__ = ()

    def __new__(cls, x, v):
        x, v = np.ascontiguousarray(x, dtype=float), np.ascontiguousarray(v, dtype=float)
        return super().__new__(cls, x, spline_coefficients(x, v))

    def __call__(self, x):
        return _on_arrays(spline_eval, _Spline(self.x, self.b), x)
# <<< CubicSpline


def _on_arrays(evaluate, f, x):
    """Apply a compiled evaluator to a number or to every element of an array."""
    x = np.asarray(x, dtype=float)
    values = np.array([evaluate(f, xi) for xi in x.ravel()]).reshape(x.shape)
    return values if x.ndim else float(values)
