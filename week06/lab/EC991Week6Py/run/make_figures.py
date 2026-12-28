# EC991 Week 6: the tutorial's model output, from the package's own functions, into
# output/. The slides draw their graphs from the data files:
#   1. week06_hr_inaction.dat   z, n_L(z), n_H(z) at tau = 0.1 and tau = 1   (tutorial slides 31 to 33)
#      week06_hr_inaction.png   the same as a graph
#   2. week06_hr_policy.dat     chosen n against inherited m at one z, tau = 0, 0.1, 1  (tutorial slide 27)
#      week06_hr_macros.tex     that z and the targets n_L, n_H, as macros for the slide
#   3. week06_hr_taxes.dat      tau from 0 to 1: misallocation and aggregates   (tutorial slides 38 and 39)
#      week06_hr_taxes.png      the same as a graph
#   4. week06_hr_grid.tex       the MPL gap at tau = 0 and 0.1 as the n grid is refined
#      week06_hr_numbers.tex    numbers quoted on the slides, as comments
#
# Run from the package folder (15 equilibria, two of them on a 1000-point grid):
#   python run/make_figures.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from ec991week6 import *
from plotting import plot_inaction, plot_taxes

figdir = Path(__file__).resolve().parents[1] / "output"
figdir.mkdir(exist_ok=True)

taus = [k / 10 for k in range(11)]
eqs = {tau: solve_equilibrium(Economy(tau=tau)) for tau in taus}
regions = {tau: inaction_region(eq.sol, eq.s) for tau, eq in eqs.items()}
z, n = eqs[0.1].s.z, eqs[0.1].s.n
i6 = np.argmin(np.abs(z - 6.0))                          # the grid point nearest z = 6

# ---------------------------------------------------------------- 1. the inaction region
r1, r2 = regions[0.1], regions[1.0]
keep = z <= 12.5
np.savetxt(figdir / "week06_hr_inaction.dat", np.column_stack([z, r1.nL, r1.nH, r2.nL, r2.nH])[keep],
           fmt="%.4f %.3f %.3f %.3f %.3f", header="z nL1 nH1 nL2 nH2", comments="")     # 1: tau = 0.1, 2: tau = 1
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5))
plot_inaction(ax[0], eqs[0.1], title="τ = 0.1")
plot_inaction(ax[1], eqs[1.0], title="τ = 1.0")
fig.savefig(figdir / "week06_hr_inaction.png")

# ---------------------------------------------------------------- 2. the policy at one z
# n = n^d(z_i, m) on every grid point m from 100 to 700, at the z_i nearest 6
keep = (n >= 100) & (n <= 700)
policies = [n[eqs[tau].sol.pol[i6]] for tau in (0.0, 0.1, 1.0)]
np.savetxt(figdir / "week06_hr_policy.dat", np.column_stack([n, *policies])[keep],
           fmt="%.3f", header="nprev n0 n1 n2", comments="")                            # 0: tau = 0, 1: tau = 0.1, 2: tau = 1
with open(figdir / "week06_hr_macros.tex", "w") as io:
    print("% The policy at one z (tutorial slide 27).", file=io)
    print(rf"\def\hrz{{{z[i6]:.2f}}}", file=io)
    print(rf"\def\hrNzero{{{regions[0.0].nL[i6]:.0f}}}", file=io)
    print(rf"\def\hrNLa{{{r1.nL[i6]:.0f}}}\def\hrNHa{{{r1.nH[i6]:.0f}}}", file=io)
    print(rf"\def\hrNLb{{{r2.nL[i6]:.0f}}}\def\hrNHb{{{r2.nH[i6]:.0f}}}", file=io)

# ---------------------------------------------------------------- 3. tau from 0 to 1
sweep = [(aggregates(eq), misallocation(eq)) for eq in eqs.values()]
a0 = sweep[0][0]
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2))
plot_taxes(ax, taus, sweep)
fig.savefig(figdir / "week06_hr_taxes.png")
with open(figdir / "week06_hr_taxes.dat", "w") as io:
    print("tau gap lost dY dYN dJR", file=io)
    for tau, (a, m) in zip(taus, sweep):
        print(f"{tau:.2f} {m.mpl_gap:.4f} {m.output_lost:.4f} {100 * (a.Y / a0.Y - 1):.4f} "
              f"{100 * (a.Y / a.Ns / (a0.Y / a0.Ns) - 1):.4f} {100 * (a.job_creation / a0.job_creation - 1):.4f}", file=io)

# ---------------------------------------------------------------- 4. refining the n grid
with open(figdir / "week06_hr_grid.tex", "w") as io:
    print(r"\begin{tabular}{rrrr}", r"\toprule",
          r"Grid points $n_n$ & Step in $n$ & MPL gap, $\tau = 0$ & MPL gap, $\tau = 0.1$ \\", r"\midrule", sep="\n", file=io)
    for n_n in (250, 500, 1000):
        g0, g1 = (misallocation(eqs[tau] if n_n == 500 else solve_equilibrium(Economy(tau=tau, n_n=n_n))).mpl_gap
                  for tau in (0.0, 0.1))
        e = Economy(n_n=n_n)
        step = (e.n_max / e.n_min) ** (1 / (n_n - 2)) - 1
        print(rf"{n_n} & {100 * step:.1f}\% & {g0:.3f}\% & {g1:.3f}\% \\", file=io)
    print(r"\bottomrule", r"\end{tabular}", sep="\n", file=io)

# ---------------------------------------------------------------- numbers quoted on the slides
with open(figdir / "week06_hr_numbers.tex", "w") as io:
    print("% Numbers quoted in week06_hopenhayn_rogerson.tex.", file=io)
    for tau in (0.0, 0.1, 1.0):
        eq, r = eqs[tau], regions[tau]
        print(f"% τ = {tau:.1f}: p = {eq.p:.4f}, VFI iterations at the last price {eq.sol.iterations}, bisection steps "
              f"{len(eq.history)}; at z = {z[i6]:.2f}: n_L = {r.nL[i6]:.1f}, n_H = {r.nH[i6]:.1f}", file=io)
    # at tau = 1, where the exit decision depends on n: z_i at which small firms exit but large ones stay
    chi = eqs[1.0].sol.chi
    mixed = z[chi[:, 0] & ~chi[:, -1]]
    print(f"% τ = 1: small firms exit but large firms stay at z from {mixed[0]:.2f} to {mixed[-1]:.2f}", file=io)
print("wrote figures to", figdir)
