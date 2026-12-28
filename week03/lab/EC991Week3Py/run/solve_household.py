# The household problem with income risk, solved by VFI with grid search (slides 35 to 41).
# First the 3 x 3 example of slides 37 to 39 by hand, then the lab default: r = 0.03,
# 3-state Rouwenhorst (rho = 0.9, sigma = 0.1), 300 asset points on [0, 50], growth-rate spacing.
# Plots go to output/solve_household.pdf.
# Run from the package folder:  python run/solve_household.py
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
print(f"r = {hh.r:.2f}, w = {hh.w:.4f}, R = {hh.R:.2f}, beta R = {hh.beta * hh.R:.4f}")
print(f"y = {np.round(y, 3)};  P =\n{np.round(P, 4)}")

# ---------------------------------------------------------------- the 3 x 3 example
a3 = np.array([0.0, 1.0, 2.0])
V0 = initial_guess(hh, a3, y)
EV = V0 @ P.T                                   # EV[k, j] = Sum_m V0[k, m] P[j, m]
print("\n3 x 3 example: the Bellman update, starting from V0 = u(r a + w y)/(1 - beta)")
for i, j in ((0, 0), (2, 2)):                   # slide 39's state, and one where every choice is feasible
    print(f"  at the state (a_{i + 1}, y_{j + 1}):")
    for k in range(3):
        c = hh.R * a3[i] + hh.w * y[j] - a3[k]
        v = utility(c, hh.gamma) + hh.beta * EV[k, j] if c > 0 else -np.inf
        print(f"    choose a' = a_{k + 1} = {a3[k]:.0f}:  c = {c:6.3f},  u(c) + beta Sum_m P_{j + 1}m V_{k + 1}m = {v:.4f}")
sol3 = solve_vfi(hh, a3, y, P)
print(f"  converged in {sol3.iterations} iterations; V =\n{np.round(sol3.V, 3)}")
print(f"  policy a'(a_i, y_j) =\n{sol3.apol}")

# ---------------------------------------------------------------- the lab default
a = asset_grid(300, 50.0)                       # nu = 0.02
sol = solve_vfi(hh, a, y, P)
d = sol.distances
print(f"\nLab default: converged in {sol.iterations} iterations, last distance {d[-1]:.4g}")
print(f"  largest ratio of successive distances {np.max(d[1:] / d[:-1]):.4f} (at most beta = {hh.beta:.2f})")
print("  policy increasing in a and in y:", policy_monotone(sol))
print(f"  constraint binds for a <= {a[sol.apol[:, 0] == a[0]][-1]:.3f} at y_1, never at y_3")
print("  at the top of the grid, a'(50, y_j) =", ", ".join(f"{v:.2f}" for v in sol.apol[-1]))
print(f"  (at y_3 the best choice lies between the grid points {a[-2]:.2f} and 50: compare_maximisation.py finds it)")

fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
for j, colour in enumerate(("steelblue", "0.4", "darkorange")):
    ax[0, 0].plot(a, sol.apol[:, j] - a, color=colour, label=f"$y_{j + 1}$")
    ax[0, 1].plot(a, sol.V[:, j], color=colour)
    ax[1, 0].plot(a, sol.cpol[:, j], color=colour)
ax[0, 0].axhline(0, color="black", ls="--", lw=1)
ax[0, 0].set(xlabel="a", ylabel="a'(a, y) - a", title="net saving")
ax[0, 1].set(xlabel="a", ylabel="V(a, y)", title="value")
ax[1, 0].set(xlabel="a", ylabel="c(a, y)", title="consumption")
ax[1, 1].semilogy(range(1, len(d) + 1), d)
ax[1, 1].set(xlabel="iteration n", ylabel="max $|V^{n+1} - V^n|$", title="convergence")
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
fig.savefig(outdir / "solve_household.pdf")
print("\nplots written to output/solve_household.pdf")
