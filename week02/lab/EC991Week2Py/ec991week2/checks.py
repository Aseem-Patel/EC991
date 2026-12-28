import numpy as np

from .household import marginal_utility


# >>> euler_residuals
def euler_residuals(cpath, hh):
    """
    The Euler inequality along a path (slide 18):  u'(c_t) - beta R u'(c_{t+1}),
    for t = 1, ..., T-1. Theory predicts it is >= 0, with equality while the
    borrowing limit is slack. On a grid the equality holds only approximately.
    """
    mu = marginal_utility(cpath, hh.gamma)
    return mu[:-1] - hh.beta * hh.R * mu[1:]
# <<< euler_residuals


# >>> cake_eating
def cake_eating_consumption(a, t, T, beta):
    """
    Closed form for the cake-eating problem (y_t = 0, R = 1, u = log),
    slide 25:  c_t = (1 - beta) / (1 - beta^(T - t + 1)) a_t.
    Here t is the date, t = 1, ..., T, as in the formula. `a` and `t` can be arrays.
    """
    return (1 - beta) / (1 - beta ** (T - t + 1)) * a


def cake_eating_path(a0, T, beta):
    """The exact asset and consumption paths of the cake-eating problem from a_1 = a0."""
    apath = np.zeros(T + 1)
    cpath = np.zeros(T)
    apath[0] = a0
    for t in range(T):
        cpath[t] = cake_eating_consumption(apath[t], t + 1, T, beta)
        apath[t + 1] = apath[t] - cpath[t]
    return apath, cpath
# <<< cake_eating


# >>> life_cycle_income
def life_cycle_income(T, peak=2 / 3, height=1.5, retire=0.4):
    """
    A hump-shaped income profile for the finite-horizon exercise: income rises
    to `height` times its starting level at fraction `peak` of working life,
    then drops to a pension of `retire` for the final quarter of life.
    """
    Tw = round(0.75 * T)
    y = np.zeros(T)
    for t in range(T):
        if t < Tw:
            x = t / (Tw - 1)
            y[t] = 1 + (height - 1) * (1 - ((x - peak) / peak) ** 2)
        else:
            y[t] = retire
    return y
# <<< life_cycle_income
