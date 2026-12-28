from dataclasses import dataclass

import numpy as np

from .bellman import bellman_step
from .household import utility


# >>> Solution
@dataclass
class Solution:
    """
    The converged solution of the infinite-horizon problem on the grid `a`:
    value function `V`, policy index `pol`, asset policy `apol = a[pol]`,
    consumption policy `cpol = y + R a - apol`, the number of iterations, and
    the sup-norm distance at every iteration (for a convergence plot).
    """
    a: np.ndarray
    V: np.ndarray
    pol: np.ndarray
    apol: np.ndarray
    cpol: np.ndarray
    iterations: int
    distances: np.ndarray
# <<< Solution


# >>> initial_guess
def initial_guess(hh, a):
    """
    Step 2 of the algorithm: the value of consuming the interest plus income,
    r a + y, forever:  V_0(a) = u(r a + y) / (1 - beta).  Any guess converges;
    this one starts close.
    """
    return utility((hh.R - 1) * a + hh.y, hh.gamma) / (1 - hh.beta)
# <<< initial_guess


# >>> solve_vfi
def solve_vfi(hh, a, tol=1e-6, maxiter=2000):
    """
    Steps 2 to 4 of the algorithm: start from `initial_guess`, apply
    `bellman_step` (Step 3), stop when the sup-norm change in V is below
    `tol` (Step 4). Returns a `Solution`.
    """
    V0 = initial_guess(hh, a)
    V1 = np.empty_like(V0)
    pol = np.zeros(len(a), dtype=np.int64)
    distances = []
    for it in range(1, maxiter + 1):
        bellman_step(V1, pol, V0, hh, a, hh.y)     # Step 3: V1 = T V0
        d = np.max(np.abs(V1 - V0))
        distances.append(d)
        if d < tol:                                # Step 4: converged
            apol = a[pol]
            cpol = hh.y + hh.R * a - apol
            return Solution(a, V1, pol, apol, cpol, it, np.array(distances))
        V0, V1 = V1, V0                            # the update becomes the guess
    raise RuntimeError(f"value function iteration did not converge in {maxiter} iterations")
# <<< solve_vfi
