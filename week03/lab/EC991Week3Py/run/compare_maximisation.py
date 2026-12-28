# The maximisation done two ways (slides 41 to 55), at the lab default: brute-force grid
# search, and interpolate-then-optimise with linear or cubic spline interpolation and Brent's
# method. Draws one column of V interpolated both ways, the objective phi(a') at one state with
# the two choices marked, and the three saving policies; prints the gaps between them and the
# evaluation counts of Brent and golden section. Plots go to output/compare_maximisation.pdf.
# Run from the package folder:  python run/compare_maximisation.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from ec991week3 import *

outdir = Path(__file__).resolve().parents[1] / "output"
outdir.mkdir(exist_ok=True)
plt.rcParams["figure.constrained_layout.use"] = True

hh = Household()
logy, P = rouwenhorst(3, 0.9, 0.1)
y = np.exp(logy)
a = asset_grid(300, 50.0)
sol_grid = solve_vfi(hh, a, y, P)
sol_lin = solve_vfi(hh, a, y, P, step=bellman_step_interp, interp="linear")
sol_cub = solve_vfi(hh, a, y, P, step=bellman_step_interp, interp="cubic")
print(f"iterations: grid search {sol_grid.iterations}, linear + Brent {sol_lin.iterations}, cubic + Brent {sol_cub.iterations}")
fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))

# ---------------------------------------------------------------- one column of V, two interpolants
# Seven stored points of V(., y_1) on [0, 6], read off the converged 300-point solution, which
# stands in for the truth between them (slides 45 to 48).
truth = CubicSpline(a, sol_cub.V[:, 0])
xs = np.linspace(0, 6, 7)
vs = truth(xs)
lin, spl = LinearInterp(xs, vs), CubicSpline(xs, vs)
xx = np.linspace(0, 6, 601)
print(f"\none column of V, 7 nodes on [0, 6]: largest error, linear {np.max(np.abs(lin(xx) - truth(xx))):.4f}, "
      f"cubic spline {np.max(np.abs(spl(xx) - truth(xx))):.4f}")
ax[0, 0].plot(xx, truth(xx), color="black", lw=1, label="V(a', $y_1$), 300 points")
ax[0, 0].plot(xx, lin(xx), color="steelblue", label="linear, 7 nodes")
ax[0, 0].plot(xx, spl(xx), color="darkorange", label="cubic spline, 7 nodes")
ax[0, 0].plot(xs, vs, "o", color="black", ms=4)
ax[0, 0].set(xlabel="a'", title="one column of V")

# ---------------------------------------------------------------- phi(a') at one state
i, j = 149, 1                                   # one state: the 150th asset point, middle income
cash = hh.R * a[i] + hh.w * y[j]
V_hat = [LinearInterp(a, sol_lin.V[:, m]) for m in range(3)]


def phi(ap):
    return utility(cash - ap, hh.gamma) + hh.beta * sum(P[j, m] * V_hat[m](ap) for m in range(3))


hi = min(a[-1], cash - 1e-10)
on_grid = a[a <= hi]
kg = np.argmax([phi(ap) for ap in on_grid])
xb, fb, nb = brent.py_func(phi, a[0], hi)       # .py_func: phi is ordinary Python, not compiled
xg, fg, ng = golden_section.py_func(phi, a[0], hi)
print(f"\nat the state a = {a[i]:.3f}, y_{j + 1}: grid search picks a' = {on_grid[kg]:.4f}, Brent a' = {xb:.4f}")
print(f"  evaluations: grid search {len(on_grid)}, Brent {nb}, golden section {ng} (golden section finds a' = {xg:.4f})")
win = np.linspace(max(a[0], xb - 0.3), min(hi, xb + 0.3), 301)
near = on_grid[(win[0] <= on_grid) & (on_grid <= win[-1])]
ax[0, 1].plot(win, [phi(x) for x in win], color="black", label="φ(a')")
ax[0, 1].plot(near, [phi(x) for x in near], "o", color="0.6", ms=3, label="grid points")
ax[0, 1].plot(on_grid[kg], phi(on_grid[kg]), "o", color="steelblue", ms=7, label="grid search")
ax[0, 1].plot(xb, fb, "D", color="darkorange", ms=6, label="Brent")
ax[0, 1].set(xlabel="a'", title=f"objective at a = {a[i]:.2f}, $y_{j + 1}$")

# ---------------------------------------------------------------- the three policies
gl, gc, glc = compare_policies(sol_lin, sol_grid), compare_policies(sol_cub, sol_grid), compare_policies(sol_lin, sol_cub)
print("\nlargest gaps between the saving policies:")
print(f"  linear vs grid search {gl.gap:.4f} (at a = {gl.a:.2f}), cubic vs grid search {gc.gap:.4f} (at a = {gc.a:.2f})")
print(f"  linear vs cubic {glc.gap:.4f}: the two interpolated policies agree far more closely")
k = min(np.searchsorted(a, gl.a, side="right") - 1, len(a) - 2)
print(f"  the grid gap there is {a[k + 1] - a[k]:.4f}: the gaps are less than one grid gap")
print(f"  at the top of the grid with y_3: grid search a' = {sol_grid.apol[-1, 2]:.2f}, "
      f"linear + Brent {sol_lin.apol[-1, 2]:.4f}, cubic + Brent {sol_cub.apol[-1, 2]:.4f}")
ax[1, 0].step(a, sol_grid.apol[:, 1] - a, where="post", color="0.4", label="grid search")
ax[1, 0].plot(a, sol_lin.apol[:, 1] - a, color="steelblue", label="linear + Brent")
ax[1, 0].plot(a, sol_cub.apol[:, 1] - a, "--", color="darkorange", label="cubic + Brent")
ax[1, 0].set(xlabel="a", ylabel="a'(a, $y_2$) - a", title="net saving at $y_2$")
ax[1, 1].plot(a, sol_lin.apol[:, 1] - sol_grid.apol[:, 1], color="steelblue", label="linear")
ax[1, 1].plot(a, sol_cub.apol[:, 1] - sol_grid.apol[:, 1], color="darkorange", label="cubic")
ax[1, 1].plot(a[1:], np.diff(a) / 2, "--", color="0.6", label="± half the grid gap")
ax[1, 1].plot(a[1:], -np.diff(a) / 2, "--", color="0.6")
ax[1, 1].set(xlabel="a", ylabel="gap to grid search", title="a'(a, $y_2$): interpolated minus grid search")
for panel in ax.flat:
    panel.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=4, fontsize=8)
fig.savefig(outdir / "compare_maximisation.pdf")
print("\nplots written to output/compare_maximisation.pdf")
