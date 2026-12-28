import numpy as np
from numba import njit


# >>> impulse_response
def impulse_response(x, x_bar, eps):
    """
    Step 3 of slides 65 and 66: the response of a variable at each horizon, per unit of the
    initial innovation, h_s = (x_{s+1} - x_bar) / eps for s = 0, 1, ..., T-1. The date
    of the shock, t = 1, is horizon s = 0.
    """
    return (x - x_bar) / eps
# <<< impulse_response


# >>> bkm_simulate
@njit(cache=True)
def bkm_simulate(h, eps):
    """
    Step 4 of slides 65 and 66 (Boppart, Krusell and Mitman, 2018): add up the effects of a
    sequence of innovations eps_1, eps_2, ..., each scaled by the response at its age,

        x_t - x_bar = h_0 eps_t + h_1 eps_{t-1} + h_2 eps_{t-2} + ... + h_{t-1} eps_1,

    approximately. Horizons beyond the impulse response, len(h), count as zero. Returns
    the deviations x_t - x_bar.
    """
    x = np.zeros(len(eps))
    for t in range(len(eps)):
        for s in range(min(t + 1, len(h))):
            x[t] += h[s] * eps[t - s]
    return x
# <<< bkm_simulate
