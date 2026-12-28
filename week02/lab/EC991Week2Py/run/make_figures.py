# The figures of the lab deck (slides 17 and 18) and of the notebook, written to output/.
# Run from the package folder:  python run/make_figures.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from ec991week2 import *

figdir = Path(__file__).resolve().parents[1] / "output"
figdir.mkdir(exist_ok=True)
plt.rcParams.update({"lines.linewidth": 2, "figure.constrained_layout.use": True})

hh = Household()
a = asset_grid(hh, amax=3.0, na=300)
sol = solve_vfi(hh, a)
apath, cpath = simulate(sol, 2.5, 120)

fig, ax = plt.subplots(1, 4, figsize=(17, 4.4))
ax[0].plot(a, sol.V)
ax[0].set(xlabel="a", title="Value function V(a)")
ax[1].plot(a, sol.apol, label="a'(a)")
ax[1].plot(a, a, "--", color="gray", label="45-degree line")
ax[1].set(xlabel="a", title="Savings policy")
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
ax[2].plot(a, sol.cpol)
ax[2].set(xlabel="a", title="Consumption c(a)")
ax[3].plot(apath)
ax[3].axhline(-hh.phi, ls="--", color="gray")
ax[3].set(xlabel="t", title="Asset path from a0 = 2.5")
fig.savefig(figdir / "week02_vfi_solution.pdf")

# Cake eating: numerical against the closed form, and the error by grid size.
T, a0 = 20, 1.0
dates = np.arange(1, T + 1)
cake = Household(beta=0.95, R=1.0, y=0.0, phi=0.0, gamma=1.0)


def cake_error(na):
    fs = solve_backward(cake, np.linspace(0.0, a0, na), np.zeros(T))
    ap, cp = simulate_finite(fs, a0)
    exact = cake_eating_consumption(ap[:-1], dates, T, cake.beta)
    return cp, exact, np.max(np.abs(cp - exact))


nas = (50, 100, 200, 400, 800, 1600)
errs = [cake_error(na)[2] for na in nas]
cp, exact, _ = cake_error(200)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(dates, exact, label="closed form")
ax[0].plot(dates, cp, "o", ms=4, label="backward induction")
ax[0].set(xlabel="t", title="Cake eating, na = 200")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
ax[1].loglog(nas, errs, "o-")
ax[1].set(xlabel="grid points na", title="Max error against the closed form")
fig.savefig(figdir / "week02_cake_eating.pdf")

# Life cycle.
y = life_cycle_income(60)
fs = solve_backward(hh, asset_grid(hh, amax=15.0, na=600), y)
ap, cp = simulate_finite(fs, 0.0)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(range(1, 61), y, label="income")
ax[0].plot(range(1, 61), cp, label="consumption")
ax[0].set(xlabel="t", title="Income and consumption")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
ax[1].plot(range(1, 62), ap)
ax[1].set(xlabel="t", title="Assets")
fig.savefig(figdir / "week02_life_cycle.pdf")
print(f"figures written to {figdir}")
