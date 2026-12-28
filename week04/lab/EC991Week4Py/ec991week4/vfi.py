from dataclasses import dataclass

import numpy as np

from .bellman import bellman_step
from .household import utility
from .vfi_speedups import bellman_step_fast, howard_update


# >>> Solution
@dataclass
class Solution:
    """
    The converged solution on the grids `a` and `y`: value function `V`
    (n_a x n_y, `None` for EGM, which never computes one), asset policy `apol`,
    consumption policy `cpol = R a + w y - apol`, the number of iterations, and the
    sup-norm distance at every iteration (for a convergence plot). `pol` holds the
    grid index of the choice when the maximisation is a grid search, and is
    `None` when a' is chosen off the grid.
    """
    a: np.ndarray
    y: np.ndarray
    V: np.ndarray | None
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
    V_0(a, y) = u(max(r, 0) a + w y) / (1 - beta). Any guess converges; this one starts
    close, and stays feasible when the equilibrium loop tries a negative r.
    """
    return np.asfortranarray(utility(max(hh.r, 0.0) * a[:, None] + hh.w * y[None, :], hh.gamma) / (1 - hh.beta))
# <<< initial_guess


# >>> solve_vfi
def solve_vfi(hh, a, y, P, step=bellman_step, n_H=0, howard_from=np.inf, V_start=None,
              tol=1e-7, maxiter=1200, **kwargs):
    """
    Steps 1 to 4 of VFI (week 3 slide 40): start from `V_start`, or from
    `initial_guess` if there is none, apply `step` (Steps 2 and 3), stop when
    max |V^{n+1} - V^n| < `tol` (Step 4). `step` is `bellman_step` (grid search),
    `bellman_step_fast` (grid search with monotonicity and concavity) or
    `bellman_step_interp` (interpolate, then optimise); any keywords are passed on
    to it. Between two steps, `n_H > 0` runs that many Howard updates (slides 9 to 11); the
    distance is always measured across a maximisation, so `tol` means the same with
    and without them. Howard's updates run only when that distance is below
    `howard_from` and the lowest so far. With interpolation, the objective has kinks
    and Brent assumes one peak, so far from the solution the policy can jump between
    sweeps, and evaluating a poor policy many times can stop the iteration from
    settling: there, let ordinary steps bring the distance down first. Returns a
    `Solution`.
    """
    V0 = initial_guess(hh, a, y) if V_start is None else V_start.copy(order="F")
    V1 = np.empty_like(V0)
    gridsearch = step is bellman_step or step is bellman_step_fast
    pol = np.empty_like(V0, dtype=np.int64 if gridsearch else float)   # index k, or a' itself
    interp = kwargs.get("interp", "linear")
    distances = []
    d_best = np.inf
    for n in range(1, maxiter + 1):
        step(V1, pol, V0, hh, a, y, P, **kwargs)           # V1 = T V0
        d = np.max(np.abs(V1 - V0))
        distances.append(d)
        if d < tol:                                        # Step 4: converged
            apol = a[pol] if gridsearch else pol
            cpol = hh.R * a[:, None] + hh.w * y[None, :] - apol
            return Solution(a, y, V1, pol if gridsearch else None, apol, cpol, n, np.array(distances))
        # run Howard only if the distance is below howard_from and the lowest so far
        if d < d_best and d < howard_from:
            d_best = d
            # evaluate the current policy n_H times, updating V1 in place
            if n_H > 0:
                howard_update(V1, pol, hh, a, y, P, n_H, interp)
        V0, V1 = V1, V0                                    # the update becomes the guess
    raise RuntimeError(f"value function iteration did not converge in {maxiter} iterations")
# <<< solve_vfi
