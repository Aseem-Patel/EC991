# Finite horizon: backward induction, the cake-eating check, and a life cycle.
# Run from the package folder:  python run/solve_finite.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ec991week2 import *

# Cake eating: y_t = 0, R = 1, u = log. The closed form is exact; the grid is not.
T, a0 = 20, 1.0
dates = np.arange(1, T + 1)
cake = Household(beta=0.95, R=1.0, y=0.0, phi=0.0, gamma=1.0)
print(f"Cake eating, T = {T}, a_1 = {a0}: max |c_numerical - c_closed form| by grid size")
for na in (100, 400, 1600):
    a = np.linspace(0.0, a0, na)
    fsol = solve_backward(cake, a, np.zeros(T))
    apath, cpath = simulate_finite(fsol, a0)
    exact = cake_eating_consumption(apath[:-1], dates, T, cake.beta)
    print(f"  na = {na:4d}:  {np.max(np.abs(cpath - exact)):.3g}")

# Life cycle: hump-shaped income, borrowing limit, no bequest.
hh = Household()
T = 60
y = life_cycle_income(T)
a = asset_grid(hh, amax=15.0, na=600)
fsol = solve_backward(hh, a, y)
apath, cpath = simulate_finite(fsol, 0.0)
print(f"\nLife cycle, T = {T}: peak assets {apath.max():.2f} at t = {np.argmax(apath) + 1}; "
      f"terminal assets {apath[-1]}; consumption range {cpath.min():.3f} to {cpath.max():.3f}")
