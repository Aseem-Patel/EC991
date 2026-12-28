# Infinite horizon: solve by VFI, then test the output against theory.
# Run from the package folder:  python run/solve_infinite.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ec991week2 import *

hh = Household()                          # beta = 1/1.05, R = 1.03: beta R < 1
a = asset_grid(hh, amax=3.0, na=300)
sol = solve_vfi(hh, a, tol=1e-6)

d = sol.distances
print(f"Converged in {sol.iterations} iterations; last change {d[-1]:.3g}")
print(f"Contraction check: every ratio d_l / d_(l-1) is at most beta = {hh.beta:.4f}; "
      f"largest observed {np.max(d[1:] / d[:-1]):.4f}")
print("  (few iterations because the guess is exact at the borrowing limit and paths reach it in finite time)")

apath, cpath = simulate(sol, 2.5, 200)
print(f"\nPrediction 1: with beta R = {hh.beta * hh.R:.4f} < 1 assets drift to the limit -phi = {-hh.phi}")
print(f"  a_0 = {apath[0]:.3f}, a_50 = {apath[50]:.3f}, a_200 = {apath[-1]}")

res = euler_residuals(cpath, hh)
print("\nPrediction 2: u'(c_t) - beta R u'(c_{t+1}) >= 0 along the path")
print(f"  minimum residual {res.min():.5f}; binding from t = {np.argmax(apath[1:] == a[0]) + 1}")
