# Equal against growth-rate spacing of the asset grid (slides 11 to 16), both with 300 points on
# [0, 50], at the lab default. Draws the two grids and the two saving policies, and prints the
# largest gap between the policies and where it occurs. Plots go to output/compare_grids.pdf.
# Run from the package folder:  python run/compare_grids.py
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
a_eq = asset_grid(300, 50.0, spacing="equal")
a_gr = asset_grid(300, 50.0, spacing="growth")              # nu = 0.02
print(f"equal spacing: every gap {a_eq[1] - a_eq[0]:.3f}")
print(f"growth-rate spacing: first gap {a_gr[1] - a_gr[0]:.4f}, last gap {a_gr[-1] - a_gr[-2]:.3f}; "
      f"{np.sum(a_gr < 5)} of the 300 points lie below a = 5")

sol_eq = solve_vfi(hh, a_eq, y, P)
sol_gr = solve_vfi(hh, a_gr, y, P)
g = compare_policies(sol_gr, sol_eq)
print(f"largest gap between the two saving policies: {g.gap:.4f}, at a = {g.a:.3f} with y_{g.j + 1}")
gaps = np.column_stack([np.abs(sol_gr.apol[:, j] - LinearInterp(a_eq, sol_eq.apol[:, j])(a_gr)) for j in range(3)])
for lo, hi in ((0, 5), (5, 50)):
    print(f"  on [{lo:2d}, {hi:2d}]: {gaps[(lo <= a_gr) & (a_gr <= hi)].max():.4f}")

fig, ax = plt.subplots(2, 1, figsize=(9, 7))
ax[0].plot(a_eq, np.full(300, 2), "o", ms=2, color="0.4")
ax[0].plot(a_gr, np.full(300, 1), "o", ms=2, color="steelblue")
ax[0].set(xlabel="a", yticks=[1, 2], yticklabels=["growth", "equal"], ylim=(0.5, 2.5), title="the two grids")
ax[1].plot(a_eq, sol_eq.apol[:, 0] - a_eq, "o-", ms=2, color="0.4", label="equal")
ax[1].plot(a_gr, sol_gr.apol[:, 0] - a_gr, "o-", ms=2, color="steelblue", label="growth")
ax[1].set(xlabel="a", ylabel="a'(a, $y_1$) - a", title="net saving at $y_1$, near the constraint", xlim=(0, 5))
near = sol_gr.apol[a_gr < 5, 0] - a_gr[a_gr < 5]
ax[1].set_ylim(near.min() - 0.05, 0.05)
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2)
fig.savefig(outdir / "compare_grids.pdf")
print("plots written to output/compare_grids.pdf")
