import numpy as np


# >>> simulate
def nearest_index(a, a0):
    return np.argmin(np.abs(a - a0))


def simulate(sol, a0, T):
    """
    Follow the converged policy forward for T periods from the grid point
    nearest to `a0`. Returns the asset path (length T+1) and the consumption
    path (length T). Because a' is on the grid, the path never leaves it.
    """
    i = nearest_index(sol.a, a0)
    apath = np.zeros(T + 1)
    cpath = np.zeros(T)
    apath[0] = sol.a[i]
    for t in range(T):
        cpath[t] = sol.cpol[i]
        i = sol.pol[i]
        apath[t + 1] = sol.a[i]
    return apath, cpath


def simulate_finite(fsol, a0):
    """
    Step 3 of backward induction: follow the policies date by date from the grid
    point nearest to `a0` at the first date through the terminal date.
    """
    T = fsol.pol.shape[1]
    i = nearest_index(fsol.a, a0)
    apath = np.zeros(T + 1)
    cpath = np.zeros(T)
    apath[0] = fsol.a[i]
    for t in range(T):
        cpath[t] = fsol.cpol[i, t]
        i = fsol.pol[i, t]
        apath[t + 1] = fsol.a[i]
    return apath, cpath
# <<< simulate
