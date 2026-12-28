from collections import namedtuple
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.sparse import diags_array, eye_array
from scipy.sparse.linalg import spsolve

from .tools import LinearInterp, linear_eval


# >>> Growth
class Growth(NamedTuple):
    """
    The neoclassical growth model in continuous time (lecture, Part 2):

        rho V(k) = max_c u(c) + V'(k) (F(k) - delta k - c),

    with u(c) = c^(1-gamma)/(1-gamma) and F(k) = A k^alpha. Defaults: gamma = 2, alpha = 0.3,
    delta = 0.05, rho = 0.05, A = 1. The capital grid has I points, equally spaced
    between kmin_share and kmax_share times the steady state k*.
    """
    gamma: float = 2.0
    alpha: float = 0.3
    delta: float = 0.05
    rho: float = 0.05
    A: float = 1.0
    I: int = 1000
    kmin_share: float = 0.001
    kmax_share: float = 2.0
# <<< Growth


# >>> steady_state_capital
def steady_state_capital(m):
    """
    Where saving is zero and consumption is flat: F'(k*) = rho + delta, so
    k* = (alpha A / (rho + delta))^(1/(1-alpha)).
    """
    return (m.alpha * m.A / (m.rho + m.delta)) ** (1 / (1 - m.alpha))
# <<< steady_state_capital


# >>> capital_grid
def capital_grid(m):
    """I equally spaced points k_1, ..., k_I with step dk."""
    k_bar = steady_state_capital(m)
    k = np.linspace(m.kmin_share * k_bar, m.kmax_share * k_bar, m.I)
    return k, k[1] - k[0]
# <<< capital_grid


@njit(cache=True)
def utility(c, gamma):
    return c ** (1 - gamma) / (1 - gamma)


# >>> upwind
Upwind = namedtuple("Upwind", "c s dV sF sB iF iB")


@njit(cache=True)
def upwind(V, k, dk, m):
    """
    The upwind scheme. The forward and backward differences of V,

        V'_{i,F} = (V_{i+1} - V_i)/dk,    V'_{i,B} = (V_i - V_{i-1})/dk,

    each give consumption from the first-order condition u'(c) = V', c = (V')^(-1/gamma),
    and saving s = F(k) - delta k - c. Use the forward difference where saving is
    positive, the backward one where it is negative, and zero saving otherwise.
    At the two ends of the grid the missing difference is replaced by zero saving,
    which keeps k on the grid. A difference below 10^(-10) is raised to it, since
    c = (V')^(-1/gamma) needs V' > 0. Returns consumption c, saving s, the upwind
    derivative dV and the indicators of forward (iF) and backward (iB) points.
    """
    gamma = m.gamma
    y = m.A * k**m.alpha - m.delta * k       # net output: consumption at zero saving
    dVF, dVB = np.empty_like(V), np.empty_like(V)
    dVF[:-1] = np.diff(V) / dk
    dVB[1:] = np.diff(V) / dk
    dVF[-1] = y[-1] ** (-gamma)
    dVB[0] = y[0] ** (-gamma)
    # V' > 0 in the solution; a guess can break that, and c = (V')^(-1/gamma) needs it
    dVF = np.maximum(dVF, 1e-10)
    dVB = np.maximum(dVB, 1e-10)
    sF = y - dVF ** (-1 / gamma)
    sB = y - dVB ** (-1 / gamma)
    sF[-1], sB[0] = 0.0, 0.0                 # exactly zero, not a rounding error away
    iF = sF > 0
    iB = (sB < 0) & ~iF
    dV0 = y ** (-gamma)
    dV = np.where(iF, dVF, np.where(iB, dVB, dV0))
    c = dV ** (-1 / gamma)
    return Upwind(c, y - c, dV, sF, sB, iF, iB)
# <<< upwind


# >>> hjb_residual
@njit(cache=True)
def hjb_residual(V, k, dk, m):
    """
    How far V is from solving the HJB equation at each grid point:

        R_i = u(c_i) + V'(k_i) s_i - rho V_i,

    model-implied rho V minus the current guess of rho V, with the upwind policy.
    """
    p = upwind(V, k, dk, m)
    return utility(p.c, m.gamma) + p.dV * p.s - m.rho * V, p
# <<< hjb_residual


# >>> initial_guess
def initial_guess(k, m):
    """
    The value of keeping capital where it is for ever, consuming net output:
    V_i^0 = u(F(k_i) - delta k_i) / rho.
    """
    return utility(m.A * k**m.alpha - m.delta * k, m.gamma) / m.rho
# <<< initial_guess


# >>> HJBSolution
@dataclass
class HJBSolution:
    """
    A solution of the HJB equation on the grid: capital k, the value V, consumption
    c and saving s, the number of iterations, the largest |residual| at each one,
    the step size h, and whether the method converged.
    """
    k: np.ndarray
    V: np.ndarray
    c: np.ndarray
    s: np.ndarray
    iterations: int
    history: np.ndarray
    h: float
    converged: bool
# <<< HJBSolution


# >>> cfl_step
def cfl_step(m, safety=0.9):
    """
    A step size for the explicit method that respects the CFL condition,
    h <= dk / max_i |s_i|, with the saving of the initial guess and a safety factor.
    """
    k, dk = capital_grid(m)
    p = upwind(initial_guess(k, m), k, dk, m)
    return safety * dk / np.max(np.abs(p.s))
# <<< cfl_step


# >>> hjb_explicit
def hjb_explicit(m, h=None, tol=1e-6, maxiter=1_000_000):
    """
    The explicit method; h is `cfl_step(m)` unless given. From the guess V^0, at each iteration n:

      1. the policy from V^n, by the upwind scheme
      2. the HJB residual R_i^n = u(c_i^n) + (V^n)'(k_i) s_i^n - rho V_i^n
      3. the update V_i^{n+1} = V_i^n + h R_i^n

    until max_i |R_i^n| < tol. Stops early, unconverged, if the residual explodes
    (above 10^10, or not finite): the sign that h is too large.
    """
    h = cfl_step(m) if h is None else h
    k, dk = capital_grid(m)
    V = initial_guess(k, m)
    history = []
    for n in range(1, maxiter + 1):
        R, p = hjb_residual(V, k, dk, m)
        d = np.max(np.abs(R))
        history.append(d)
        if d < tol or not np.isfinite(d) or d > 1e10:
            return HJBSolution(k, V, p.c, p.s, n, np.array(history), h, bool(d < tol))
        V += h * R
    R, p = hjb_residual(V, k, dk, m)
    return HJBSolution(k, V, p.c, p.s, maxiter, np.array(history), h, False)
# <<< hjb_explicit


# >>> drift_matrix
def drift_matrix(p, dk):
    """
    The sparse matrix A with (A V)_i = V'(k_i) s_i under the upwind scheme. Row i has
    X_i = -min(s_{i,B}, 0)/dk below the diagonal, Z_i = max(s_{i,F}, 0)/dk above,
    and Y_i = -X_i - Z_i on it, so every row sums to zero.
    """
    X = -np.minimum(p.sB, 0) * p.iB / dk
    Z = np.maximum(p.sF, 0) * p.iF / dk
    Y = -X - Z
    return diags_array([X[1:], Y, Z[:-1]], offsets=[-1, 0, 1], format="csc")
# <<< drift_matrix


# >>> hjb_implicit
def hjb_implicit(m, h=1_000.0, tol=1e-6, maxiter=1_000):
    """
    The implicit method. From the guess V^0, at each iteration n:

      1. the policy from V^n: the utility vector u^n and the drift matrix A^n
      2. hold them fixed and use the new values on the right of the HJB update,
         (V^{n+1} - V^n)/h = u^n + A^n V^{n+1} - rho V^{n+1}
      3. solve [(rho + 1/h) I - A^n] V^{n+1} = u^n + V^n / h for all new values at once

    until the HJB residual of V^n is below tol everywhere.
    """
    k, dk = capital_grid(m)
    V = initial_guess(k, m)
    history = []
    for n in range(1, maxiter + 1):
        R, p = hjb_residual(V, k, dk, m)
        d = np.max(np.abs(R))
        history.append(d)
        if d < tol:
            return HJBSolution(k, V, p.c, p.s, n, np.array(history), h, True)
        A = drift_matrix(p, dk)
        B = (m.rho + 1 / h) * eye_array(m.I, format="csc") - A
        V = spsolve(B, utility(p.c, m.gamma) + V / h)
    R, p = hjb_residual(V, k, dk, m)
    return HJBSolution(k, V, p.c, p.s, maxiter, np.array(history), h, False)
# <<< hjb_implicit


# >>> capital_path
def capital_path(sol, k0, t_max=100.0, dt=0.05):
    """
    The path of capital from k0 under the saving policy, dk/dt = s(k), with s
    interpolated linearly between grid points and Euler steps of length dt.
    """
    s = LinearInterp(sol.k, sol.s)
    t = np.arange(round(t_max / dt) + 1) * dt
    k = np.empty_like(t)
    k[0] = k0
    for n in range(1, len(t)):
        k[n] = k[n - 1] + dt * linear_eval(s, k[n - 1])
    return t, k
# <<< capital_path
