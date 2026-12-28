from dataclasses import dataclass

import numpy as np

from .bellman import bellman_step


# >>> FiniteSolution
@dataclass
class FiniteSolution:
    """
    The solution of the T-period problem on the grid `a`. Python counts from 0, so
    column t holds date t + 1: `V[i, t]` is V_{t+1}(a_i) for t = 0, ..., T (column T
    is the terminal condition), `pol[i, t]` the chosen index, `apol` and `cpol` the
    policies by date.
    """
    a: np.ndarray
    y: np.ndarray
    V: np.ndarray
    pol: np.ndarray
    apol: np.ndarray
    cpol: np.ndarray
# <<< FiniteSolution


# >>> solve_backward
def solve_backward(hh, a, y, terminal=None):
    """
    Finite horizon by backward induction (slides 20 to 23). `y[t]` is income at
    date t + 1, for t = 0, ..., T-1. The last column of V holds the terminal
    condition, V_{T+1}(a) = 0 unless a bequest motive is supplied through `terminal`.

        for t = T, ..., 1:   V_t = T_t V_{t+1}

    The inner step is the same `bellman_step` as in the infinite-horizon
    solver. There is no convergence check: after T passes we are done.
    """
    T = len(y)
    na = len(a)
    V = np.zeros((na, T + 1), order="F")                      # order F: each date's column is contiguous
    pol = np.zeros((na, T), dtype=np.int64, order="F")
    V[:, T] = 0.0 if terminal is None else terminal           # Step 1
    for t in reversed(range(T)):                              # Step 2
        bellman_step(V[:, t], pol[:, t], V[:, t + 1], hh, a, y[t])
    apol = a[pol]
    cpol = y[None, :] + hh.R * a[:, None] - apol
    return FiniteSolution(a, y, V, pol, apol, cpol)
# <<< solve_backward
