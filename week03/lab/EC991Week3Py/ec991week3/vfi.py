from dataclasses import dataclass

import numpy as np

from .bellman import bellman_step
from .household import utility


# >>> Solution
@dataclass
class Solution:
    """
    The converged solution on the grids `a` and `y`: value function `V`
    (n_a x n_y), asset policy `apol`, consumption policy `cpol = R a + w y - apol`,
    the number of iterations, and the sup-norm distance at every iteration (for a
    convergence plot). `pol` holds the grid index of the choice when the
    maximisation is a grid search, and is `None` when a' is chosen off the grid.
    """
    a: np.ndarray
    y: np.ndarray
    V: np.ndarray
    pol: np.ndarray | None
    apol: np.ndarray
    cpol: np.ndarray
    iterations: int
    distances: np.ndarray
# <<< Solution


# >>> initial_guess
def initial_guess(hh, a, y):
    """
    Step 1 of VFI: the value of consuming interest plus labour income forever,
    V_0(a, y) = u(r a + w y) / (1 - beta). Any guess converges; this one starts close.
    """
    return np.asfortranarray(utility(hh.r * a[:, None] + hh.w * y[None, :], hh.gamma) / (1 - hh.beta))
# <<< initial_guess


# >>> solve_vfi
def solve_vfi(hh, a, y, P, step=bellman_step, tol=1e-7, maxiter=1200, **kwargs):
    """
    Steps 1 to 4 of VFI (slide 40): start from `initial_guess`, apply `step`
    (Steps 2 and 3), stop when max |V^{n+1} - V^n| < `tol` (Step 4). `step` is
    `bellman_step` (grid search) or `bellman_step_interp` (interpolate, then
    optimise); any keywords are passed on to it. Returns a `Solution`.
    """
    V0 = initial_guess(hh, a, y)
    V1 = np.empty_like(V0)
    gridsearch = step is bellman_step
    pol = np.empty_like(V0, dtype=np.int64 if gridsearch else float)   # index k, or a' itself
    distances = []
    for n in range(1, maxiter + 1):
        step(V1, pol, V0, hh, a, y, P, **kwargs)           # V1 = T V0
        d = np.max(np.abs(V1 - V0))
        distances.append(d)
        if d < tol:                                        # Step 4: converged
            apol = a[pol] if gridsearch else pol
            cpol = hh.R * a[:, None] + hh.w * y[None, :] - apol
            return Solution(a, y, V1, pol if gridsearch else None, apol, cpol, n, np.array(distances))
        V0, V1 = V1, V0                                    # the update becomes the guess
    raise RuntimeError(f"value function iteration did not converge in {maxiter} iterations")
# <<< solve_vfi
