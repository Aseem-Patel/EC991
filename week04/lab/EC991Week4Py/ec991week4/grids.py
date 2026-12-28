import numpy as np


# >>> asset_grid
def asset_grid(n_a, a_max, phi=0.0, spacing="growth", nu=0.02):
    """
    Step 1 of the algorithm: the grid g_A = [a_1, ..., a_{n_a}] from the borrowing
    limit a_1 = -phi to the upper bound a_{n_a} = `a_max`. Both the state a and the
    choice a' live on it.

      spacing = "equal"    a_i = a_1 + (a_{n_a} - a_1) (i - 1) / (n_a - 1)
      spacing = "growth"   a_i = a_1 + (a_{n_a} - a_1) ((1 + nu)^(i-1) - 1) / ((1 + nu)^(n_a-1) - 1)

    With growth-rate spacing each gap is (1 + nu) times the one before, so the
    points bunch near the constraint, where the policy bends.
    """
    a_1 = -phi
    if spacing == "equal":
        return np.linspace(a_1, a_max, n_a)
    if spacing != "growth":
        raise ValueError('spacing must be "equal" or "growth"')
    i = np.arange(n_a)                       # i - 1 in the formula: Python counts from 0
    return a_1 + (a_max - a_1) * ((1 + nu) ** i - 1) / ((1 + nu) ** (n_a - 1) - 1)
# <<< asset_grid
