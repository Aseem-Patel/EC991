from typing import NamedTuple

import numpy as np
from scipy.sparse import diags_array, eye_array, kron, vstack
from scipy.sparse.linalg import spsolve

from .huggett import income_grid, switching_matrix


# >>> IncomeDiffusion
class IncomeDiffusion(NamedTuple):
    """
    Households as in `Huggett`, but income z follows an Ornstein-Uhlenbeck diffusion
    instead of switching between two values (lecture, a continuum of income types):

        dz = theta (z_bar - z) dt + sigma dW,

    kept in [zmin, zmax] by reflecting barriers. The HJB equation gains the terms of
    the income diffusion,

        rho V(a, z) = max_c u(c) + V_a (z + r a - c) + V_z theta (z_bar - z) + (sigma^2/2) V_zz.

    Defaults: gamma = 2, rho = 0.05, z_bar = 1, theta = 0.3, sigma = 0.1, income grid of J = 40
    points on [0.5, 1.5] (about four stationary standard deviations either side of z_bar);
    wealth grid of I = 100 points on [-phi, amax] with phi = 0 and amax = 5.
    """
    gamma: float = 2.0
    rho: float = 0.05
    z_bar: float = 1.0
    theta: float = 0.3
    sigma: float = 0.1
    zmin: float = 0.5
    zmax: float = 1.5
    J: int = 40
    phi: float = 0.0
    amax: float = 5.0
    I: int = 100
# <<< IncomeDiffusion


@income_grid.register
def income_grid_diffusion(m: IncomeDiffusion):
    """J equally spaced income points z_1 = zmin, ..., z_J = zmax."""
    return np.linspace(m.zmin, m.zmax, m.J)


# >>> income_generator
def income_generator(m):
    """
    The J x J matrix Lam of the income diffusion: (Lam V)_j approximates
    mu(z_j) V_z + (sigma^2/2) V_zz at income point j, with mu(z) = theta (z_bar - z).
    The drift uses the upwind difference (forward where mu > 0, backward where
    mu < 0); the second derivative uses the three-point difference

        V_zz = (V_{j+1} - 2 V_j + V_{j-1}) / dz^2.

    So row j has a rate of moving down one point, -min(mu_j, 0)/dz + sigma^2/(2 dz^2),
    a rate of moving up one point, max(mu_j, 0)/dz + sigma^2/(2 dz^2), and minus their sum
    on the diagonal. The reflecting barriers, V_z = 0 at zmin and zmax, remove the
    move below z_1 and the move above z_J. Every row sums to zero.

    With two income points and the rates lam_1, lam_2 in place of these, Lam is the
    2 x 2 matrix [-lam_1 lam_1; lam_2 -lam_2] of the Huggett model.
    """
    z = income_grid(m)
    dz = z[1] - z[0]
    mu = m.theta * (m.z_bar - z)
    down = -np.minimum(mu, 0) / dz + m.sigma**2 / (2 * dz**2)
    up = np.maximum(mu, 0) / dz + m.sigma**2 / (2 * dz**2)
    down[0] = 0.0                                    # reflecting barrier at zmin
    up[-1] = 0.0                                     # reflecting barrier at zmax
    return diags_array([down[1:], -(down + up), up[:-1]], offsets=[-1, 0, 1], format="csc")
# <<< income_generator


# >>> transition_matrix_diffusion
@switching_matrix.register
def switching_matrix_diffusion(m: IncomeDiffusion):
    """
    The income moves when income follows a diffusion. `transition_matrix` adds them to the
    drift, A = drift + income moves, now (IJ) x (IJ). Stack V income point by income point,
    V = (V_1, ..., V_J), each V_j the I values at income z_j. The saving terms are J
    blocks on the diagonal, as before. The income terms are the Kronecker product of Lam
    and the I x I identity matrix: income moves to a neighbouring point, holding wealth
    fixed, so they sit I entries away from the diagonal on either side.
    """
    return kron(income_generator(m), eye_array(m.I), format="csc")
# <<< transition_matrix_diffusion


def income_density(m):
    """
    The stationary distribution of income alone on the grid, from Lam' pi = 0 with
    Sum_j pi_j = 1: the probability of each income point.
    """
    M = vstack([np.ones((1, m.J)), income_generator(m).T.tocsr()[1:]], format="csc")
    b = np.zeros(m.J)
    b[0] = 1.0
    return spsolve(M, b)
