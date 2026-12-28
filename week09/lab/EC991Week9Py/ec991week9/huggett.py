"""
Households who save in a bond and face idiosyncratic income risk: `Huggett`, with
two income states that switch at Poisson rates, and `IncomeDiffusion`, with income
that follows a diffusion on a grid (income_diffusion.py). Both have the fields gamma,
rho, phi, amax and I, and their own version of `income_grid` and `switching_matrix`:
@singledispatch picks the version from the class of m. Everything else is shared.
"""
from collections import namedtuple
from dataclasses import dataclass
from functools import singledispatch
from typing import NamedTuple

import numpy as np
from scipy.sparse import block_array, block_diag, csc_array, diags_array, eye_array
from scipy.sparse.linalg import spsolve


# >>> Huggett
class Huggett(NamedTuple):
    """
    Households in continuous time (lecture, Part 5): wealth a and income y,

        max E_0 int e^(-rho t) u(c_t) dt   s.t.   da_t = (y_t + r a_t - c_t) dt,   a_t >= -phi,

    with u(c) = c^(1-gamma)/(1-gamma) and income y_t in {y_1, y_2}, which leaves y_1 at rate
    lam_1 and y_2 at rate lam_2. Bonds are in zero net supply. Defaults: gamma = 2,
    rho = 0.05, y = (0.1, 0.2), lam = (1.2, 1.2), borrowing limit phi = 0.15; the wealth
    grid has I = 1000 equally spaced points on [-phi, amax] with amax = 1.
    """
    gamma: float = 2.0
    rho: float = 0.05
    y: tuple = (0.1, 0.2)
    lam: tuple = (1.2, 1.2)
    phi: float = 0.15
    amax: float = 1.0
    I: int = 1000
# <<< Huggett


@singledispatch
def income_grid(m):
    """The income levels of the model m."""
    raise TypeError("m must be a Huggett or an IncomeDiffusion")


@income_grid.register
def income_grid_huggett(m: Huggett):
    return np.array(m.y)


# >>> asset_grid
def asset_grid(m):
    """I equally spaced wealth points a_1 = -phi, ..., a_I = amax, and the step da."""
    a = np.linspace(-m.phi, m.amax, m.I)
    return a, a[1] - a[0]
# <<< asset_grid


def utility(c, gamma):
    return c ** (1 - gamma) / (1 - gamma)


# >>> upwind
Upwind = namedtuple("Upwind", "c s dV sF sB iF iB")


def upwind(V, a, da, r, m):
    """
    The upwind scheme for both income states at once; V is I x 2, column j the
    value in state y_j. The forward and backward differences of V,

        V'_{i,F} = (V_{i+1} - V_i)/da,    V'_{i,B} = (V_i - V_{i-1})/da,

    each give consumption from u'(c) = V', c = (V')^(-1/gamma), and saving
    s = y_j + r a - c. Use the forward difference where saving is positive, the
    backward one where it is negative, and zero saving otherwise.

    The two ends of the grid need a value for the missing difference:

      - at a_1 = -phi, the borrowing limit: V'_{1,B} = u'(y_j - r phi), the boundary
        condition of the lecture. It makes s_{1,B} = 0, so no one saves below -phi
      - at a_I = amax: V'_{I,F} = u'(y_j + r amax), zero saving, so no one leaves
        the grid. With amax large it never binds

    Returns consumption c, saving s, the upwind derivative dV, the two savings sF,
    sB, and the indicators of forward (iF) and backward (iB) points, all I x 2.
    """
    gamma = m.gamma
    yy = income_grid(m)[None, :] + r * a[:, None]      # income: consumption at zero saving
    dVF, dVB = np.empty_like(V), np.empty_like(V)
    dVF[:-1, :] = np.diff(V, axis=0) / da
    dVB[1:, :] = np.diff(V, axis=0) / da
    dVF[-1, :] = yy[-1, :] ** (-gamma)
    dVB[0, :] = yy[0, :] ** (-gamma)                   # the borrowing limit
    dVF = np.maximum(dVF, 1e-10)                       # c = (V')^(-1/gamma) needs V' > 0
    dVB = np.maximum(dVB, 1e-10)
    sF = yy - dVF ** (-1 / gamma)
    sB = yy - dVB ** (-1 / gamma)
    sF[-1, :] = 0.0                                    # exactly zero, not a rounding error away
    sB[0, :] = 0.0
    iF = sF > 0
    iB = (sB < 0) & ~iF
    dV = np.where(iF, dVF, np.where(iB, dVB, yy ** (-gamma)))
    c = dV ** (-1 / gamma)
    return Upwind(c, yy - c, dV, sF, sB, iF, iB)
# <<< upwind


# >>> drift_matrix
def drift_matrix(p, da):
    """
    The 2I x 2I matrix of the saving terms: (A V) at grid point i in state j is
    V'(a_i) s_j(a_i) under the upwind scheme. Within each state, row i has
    X_i = -min(s_{i,B}, 0)/da below the diagonal, Z_i = max(s_{i,F}, 0)/da above,
    and -X_i - Z_i on it. The two states are stacked, state 1 first.
    """
    blocks = []
    for j in range(p.s.shape[1]):
        X = -np.minimum(p.sB[:, j], 0) * p.iB[:, j] / da
        Z = np.maximum(p.sF[:, j], 0) * p.iF[:, j] / da
        blocks.append(diags_array([X[1:], -X - Z, Z[:-1]], offsets=[-1, 0, 1]))
    return block_diag(blocks, format="csc")
# <<< drift_matrix


# >>> switching_matrix
@singledispatch
def switching_matrix(m):
    """The matrix of the income moves of the model m, wealth held fixed."""
    raise TypeError("m must be a Huggett or an IncomeDiffusion")


@switching_matrix.register
def switching_matrix_huggett(m: Huggett):
    """
    The 2I x 2I matrix of the income switches, the Poisson terms lam_j (V_k - V_j):

        [ -lam_1 I    lam_1 I ]
        [  lam_2 I   -lam_2 I ]

    It links each wealth point in state 1 to the same wealth point in state 2,
    I entries away from the diagonal.
    """
    Id = eye_array(m.I)
    lam1, lam2 = m.lam
    return block_array([[-lam1 * Id, lam1 * Id], [lam2 * Id, -lam2 * Id]], format="csc")
# <<< switching_matrix


# >>> transition_matrix
def transition_matrix(p, da, m):
    """
    A = drift + switching: the discretised HJB is rho V = u + A V. Every row sums to
    zero, its off-diagonal entries are rates of moving to another point, and its
    transpose moves the distribution (distribution.py).
    """
    return drift_matrix(p, da) + switching_matrix(m)
# <<< transition_matrix


# >>> hjb_residual
def hjb_residual(V, a, da, r, m):
    """
    How far V is from solving the HJB equation at each grid point and state:

        R = u(c) + V' s + lam_j (V_k - V_j) - rho V,

    with the upwind policy. Returns R (I x 2), the policy and the matrix A.
    `ravel` stacks the columns of V, state 1 first, and `reshape` puts them back.
    """
    p = upwind(V, a, da, r, m)
    A = transition_matrix(p, da, m)
    R = utility(p.c, m.gamma) + (A @ V.ravel(order="F")).reshape(V.shape, order="F") - m.rho * V
    return R, p, A
# <<< hjb_residual


# >>> initial_guess
def initial_guess(a, r, m):
    """The value of consuming income for ever: V_j^0(a) = u(y_j + r a) / rho."""
    return np.asfortranarray(utility(income_grid(m)[None, :] + r * a[:, None], m.gamma) / m.rho)
# <<< initial_guess


# >>> HJBSolution
@dataclass
class HJBSolution:
    """
    A solution of the HJB equation at interest rate r: the grid a, the value V,
    consumption c and saving s (each I x 2, column j for income y_j), the matrix A
    at the solution, the number of iterations, the largest |residual| at each one,
    and whether the method converged.
    """
    r: float
    a: np.ndarray
    da: float
    V: np.ndarray
    c: np.ndarray
    s: np.ndarray
    A: csc_array
    iterations: int
    history: np.ndarray
    converged: bool
# <<< HJBSolution


# >>> solve_hjb
def solve_hjb(m, r, V0=None, h=1_000.0, tol=1e-6, maxiter=500):
    """
    The implicit method of week 8 with two income states. From the guess V^0 (or
    V0, for example the solution at a nearby r), at each iteration n:

      1. the policy from V^n: the utility vector u^n and the matrix A^n
      2. solve [(rho + 1/h) I - A^n] V^{n+1} = u^n + V^n / h for all 2I values at once

    until the HJB residual of V^n is below tol everywhere.
    """
    a, da = asset_grid(m)
    V = initial_guess(a, r, m) if V0 is None else V0.copy(order="F")
    history = []
    for n in range(1, maxiter + 1):
        R, p, A = hjb_residual(V, a, da, r, m)
        d = np.max(np.abs(R))
        history.append(d)
        if d < tol:
            return HJBSolution(r, a, da, V, p.c, p.s, A, n, np.array(history), True)
        B = (m.rho + 1 / h) * eye_array(V.size, format="csc") - A
        V = spsolve(B, (utility(p.c, m.gamma) + V / h).ravel(order="F")).reshape(V.shape, order="F")
    R, p, A = hjb_residual(V, a, da, r, m)
    return HJBSolution(r, a, da, V, p.c, p.s, A, maxiter, np.array(history), False)
# <<< solve_hjb
