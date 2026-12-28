import numpy as np


# >>> asset_grid
def asset_grid(hh, amax=3.0, na=300):
    """
    Step 1 of the algorithm: a uniform grid of `na` asset levels from the
    borrowing limit, a_1 = -phi, to `amax`. Both the state a and the choice a'
    live on this grid.
    """
    return np.linspace(-hh.phi, amax, na)
# <<< asset_grid
