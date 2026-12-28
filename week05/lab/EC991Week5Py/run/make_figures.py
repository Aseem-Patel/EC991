# EC991 Week 5: the lecture's model output, drawn with the package's own functions,
# into output/, at the Industry() defaults:
#   1. week05_misallocation.pdf      output lost to wedges, random or taxing productive firms
#   2. week05_value_function.pdf     pi, beta E[V(z')|z] and V near the exit threshold
#   3. week05_free_entry.pdf         V^e(p), and the price where it is zero
#   4. week05_size_distribution.pdf  firms and employment by size
#   5. week05_stats.tex              LaTeX table of the equilibrium
#   6. week05_exit_grid.pdf          exit rate against c_e: grid, lottery, fine grid
#      week05_grid.tex               the statistics as the grid is refined
#   7. week05_comparative_statics.pdf  p, z_tilde, exit rate and size as c_e or c_f rise
#      week05_comparative_table.tex  baseline, c_e = 60, c_f = 30
#   8. week05_age_profile.pdf        a cohort of entrants: survival, size, exit by age
# The fine grids of 6 and 7 take the longest.
#
# Run from the package folder:  python run/make_figures.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from ec991week5 import *

figdir = Path(__file__).resolve().parents[1] / "output"
figdir.mkdir(exist_ok=True)

c_low, c_high, c_grid, c_text, c_dark = "#2a78d6", "#eb6834", "#d9d8d4", "#52514e", "#3d3c3a"
plt.rcParams.update({"lines.linewidth": 2, "figure.constrained_layout.use": True, "axes.grid": True,
                     "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": c_grid, "axes.edgecolor": c_grid,
                     "xtick.color": c_text, "ytick.color": c_text, "xtick.minor.size": 0, "font.size": 12,
                     "axes.labelsize": 14, "axes.titlesize": 14, "legend.frameon": False})


def log_axis(ax, ticks):
    """A log scale on the x-axis, labelled at `ticks` only."""
    ax.set_xscale("log")
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xticks([], minor=True)


ind = Industry()
eq = solve_equilibrium(ind)
st = industry_stats(eq)
z, logz, F, g = eq.s

# ---------------------------------------------------------------- 1. misallocation
# z from the model's invariant distribution. Random wedges: at every z, half the firms get
# log(1 + tau) = +sd and half -sd. Correlated: log(1 + tau) = -sd times standardised log z.
dev = logz - np.sum(g * logz)
zeta = dev / np.sqrt(np.sum(g * dev**2))
sds = np.linspace(0, 0.6, 61)
loss_rand = [100 * (1 - misallocation(np.append(z, z), np.exp(np.repeat([v, -v], len(z))) - 1, ind.eta, np.append(g, g) / 2))
             for v in sds]
loss_corr = [100 * (1 - misallocation(z, np.exp(-v * zeta) - 1, ind.eta, g)) for v in sds]
fig, ax = plt.subplots(figsize=(8.2, 5))
ax.plot(sds, loss_rand, color=c_low, label="random wedges")
ax.plot(sds, loss_corr, color=c_high, label="wedges that tax productive firms")
ax.set(xlabel="standard deviation of log(1 + τ)", ylabel="output lost, % (1 - Ω)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
fig.savefig(figdir / "week05_misallocation.pdf")

# ---------------------------------------------------------------- 2. the value function near the threshold
keep = (z >= 1.6) & (z <= 4.2)
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.axvspan(z[keep][0], eq.z_tilde, color="0.9", label="exit")
ax.axhline(0, color=c_grid, lw=1)
ax.plot(z[keep], eq.pi[keep], "--", color="0.45", label="profit today, π(z)")
ax.plot(z[keep], ind.beta * eq.sol.EV[keep], color=c_low, label="continuation, β E[V(z')|z]")
ax.plot(z[keep], eq.sol.V[keep], "o-", ms=3, color=c_high, label="value, V(z)")
ax.axvline(eq.z_tilde, color=c_dark, lw=1)
ax.text(eq.z_tilde * 1.02, 0.85 * np.max(eq.sol.V[keep]), rf"$\tilde z$ = {eq.z_tilde:.3f}", color=c_text)
log_axis(ax, [2, 3, 4])
ax.set(xlabel="productivity, z (log scale)", ylabel="value")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
fig.savefig(figdir / "week05_value_function.pdf")

# ---------------------------------------------------------------- 3. free entry
ps = np.linspace(1.2, 1.8, 61)
Ve = [entry_value(p, ind, eq.s).Ve for p in ps]
fig, ax = plt.subplots(figsize=(8.2, 5))
ax.axhline(0, color=c_grid, lw=1)
ax.plot(ps, Ve, color=c_high, label=r"$V^e(p) = \beta \sum_i g_i V(z_i; p) - c_e$")
tried = np.array([h for h in eq.history if 1.2 <= h[0] <= 1.8][:6])
ax.plot(tried[:, 0], tried[:, 1], "o", color=c_low, mec="white", ms=8, label="first bisection steps")
ax.plot(eq.p, 0, "o", color=c_dark, ms=8, label=f"p* = {eq.p:.4f}")
ax.set(xlabel="price, p", ylabel="value of entry", xlim=(1.2, 1.8))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
fig.savefig(figdir / "week05_free_entry.pdf")

# ---------------------------------------------------------------- 4. the size distribution
edges = [0, 10, 20, 50, 100, 500, np.inf]
names = ["<10", "10-19", "20-49", "50-99", "100-499", "500+"]
sd = size_distribution(eq, edges)
x = np.arange(len(names))
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5))
ax[0].bar(x - 0.2, 100 * sd.firms, 0.4, color=c_low, edgecolor="white", label="firms")
ax[0].bar(x + 0.2, 100 * sd.employment, 0.4, color=c_high, edgecolor="white", label="employment")
ax[0].set_xticks(x, names)
ax[0].set(xlabel="firm size, production workers", ylabel="share, %", title="by size class")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
# the share at every grid point, against size. On a log axis the grid is even.
# the top grid point is left out: it holds Tauchen's whole upper tail, so its mass spikes
ax[1].plot(eq.n[:-1], 100 * eq.mu[:-1] / np.sum(eq.mu), color=c_low, label="firms")
ax[1].plot(eq.n[:-1], 100 * eq.mu[:-1] * eq.n[:-1] / np.sum(eq.mu * eq.n), color=c_high, label="employment")
ax[1].axvline(eq.n[~eq.sol.chi][0], color=c_dark, lw=1, ls="--", label="smallest firm that stays")
log_axis(ax[1], [1, 10, 100, 1000])
ax[1].set(xlabel="firm size n(z), log scale", ylabel="share per grid point, %", title="at every grid point")
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
fig.savefig(figdir / "week05_size_distribution.pdf")

# ---------------------------------------------------------------- 5. the statistics table
left = [("Price $p$", f"{st.p:.4f}"), ("Mass of entrants $M$", f"{st.M:.4f}"),
        ("Number of firms", f"{st.firms:.4f}"), ("Entry rate = exit rate", f"{st.entry_rate:.3f}"),
        (r"Exit threshold $\tilde z$", f"{st.z_tilde:.3f}"), ("Average size (workers)", f"{st.avg_size:.1f}"),
        ("Mean age (years)", f"{st.mean_age:.1f}"), (r"Output $Y = \bar D / p$", f"{st.Y:.2f}"),
        ("Labour: production, fixed, entry", f"{st.N_prod:.1f}, {st.N_fixed:.1f}, {st.N_entry:.1f}")]
with open(figdir / "week05_stats.tex", "w") as io:
    print(r"\begin{tabular}{lr@{\hspace{10mm}}lrr}", r"\toprule",
          r"\multicolumn{2}{l}{\textbf{Equilibrium}} & \multicolumn{3}{l}{\textbf{Size classes (workers)}} \\",
          r" & & & Firms & Employment \\", r"\midrule", sep="\n", file=io)
    for k, (name, value) in enumerate(left):
        right = " & & "
        if k < len(names):
            right = rf"{names[k].replace('-', '--')} & {100 * sd.firms[k]:.1f}\% & {100 * sd.employment[k]:.1f}\%"
        print(name, "&", value, "&", right, r"\\", file=io)
    print(r"\bottomrule", r"\end{tabular}", sep="\n", file=io)


# ---------------------------------------------------------------- 6. exit decisions on a grid
def exit_rate(ind, **kwargs):
    return industry_stats(solve_equilibrium(ind, **kwargs)).entry_rate


ces = np.arange(30, 50.1, 0.25)
r_grid = [exit_rate(Industry(c_e=c)) for c in ces]
r_lot = [exit_rate(Industry(c_e=c), exit="lottery") for c in ces]
r_fine = [exit_rate(Industry(c_e=c, n_z=1001)) for c in ces]
fig, ax = plt.subplots(figsize=(8, 4.7))
ax.plot(ces, r_fine, color="0.6", lw=4, alpha=0.6, label="exit on the grid, $n_z = 1001$")
ax.plot(ces, r_grid, color=c_low, label="exit on the grid, $n_z = 101$")
ax.plot(ces, r_lot, color=c_high, label="exit lottery, $n_z = 101$")
ax.set(xlabel="entry cost, $c_e$", ylabel="entry rate = exit rate")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
fig.savefig(figdir / "week05_exit_grid.pdf")

with open(figdir / "week05_grid.tex", "w") as io:
    print(r"\begin{tabular}{rrrrr}", r"\toprule",
          r" & & \multicolumn{2}{c}{Entry rate = exit rate} & \\", r"\cmidrule(lr){3-4}",
          r"$n_z$ & Price $p$ & Exit on the grid & Exit lottery & Threshold $\tilde z$ \\", r"\midrule", sep="\n", file=io)
    for n_z in (51, 101, 201, 501, 1001, 2001):
        e1 = solve_equilibrium(Industry(n_z=n_z))
        e2 = solve_equilibrium(Industry(n_z=n_z), exit="lottery")
        print(rf"{n_z} & {e1.p:.5f} & {industry_stats(e1).entry_rate:.4f} & {industry_stats(e2).entry_rate:.4f} & {e1.z_tilde:.4f} \\",
              file=io)
    print(r"\bottomrule", r"\end{tabular}", sep="\n", file=io)

# ---------------------------------------------------------------- 7. comparative statics
# The fine grid with the lottery, so the lines show the economics, not the grid.
ks = np.linspace(0.5, 1.5, 41)
S_e = [industry_stats(solve_equilibrium(Industry(c_e=40 * k, n_z=1001), exit="lottery")) for k in ks]
S_f = [industry_stats(solve_equilibrium(Industry(c_f=20 * k, n_z=1001), exit="lottery")) for k in ks]
fig, axes = plt.subplots(2, 2, figsize=(10, 6.8))
for ax, key, label in zip(axes.ravel(), ("p", "z_tilde", "entry_rate", "avg_size"),
                          ("price p", r"exit threshold $\tilde z$", "entry rate = exit rate", "average size")):
    ax.plot(ks, [getattr(x, key) for x in S_e], color=c_low, label="entry cost $c_e$")
    ax.plot(ks, [getattr(x, key) for x in S_f], "--", color=c_high, label="fixed cost $c_f$")
    ax.plot(1.0, getattr(S_e[20], key), "o", color=c_dark, label="baseline")        # ks[20] = 1
    ax.set(xlabel="cost relative to baseline", ylabel=label)
axes[0, 0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
fig.savefig(figdir / "week05_comparative_statics.pdf")

S = [industry_stats(solve_equilibrium(c)) for c in (Industry(), Industry(c_e=60.0), Industry(c_f=30.0))]
with open(figdir / "week05_comparative_table.tex", "w") as io:
    print(r"\begin{tabular}{lrrr}", r"\toprule", r" & Baseline & $c_e = 60$ & $c_f = 30$ \\", r"\midrule", sep="\n", file=io)
    for name, key, digits in [("Price $p$", "p", 4), (r"Exit threshold $\tilde z$", "z_tilde", 3),
                              ("Entry rate = exit rate", "entry_rate", 3), ("Mean age (years)", "mean_age", 1),
                              ("Number of firms", "firms", 3), ("Average size (workers)", "avg_size", 1),
                              ("Output $Y$", "Y", 2), ("Aggregate profits", "profits", 2)]:
        print(name, "&", " & ".join(f"{getattr(x, key):.{digits}f}" for x in S), r"\\", file=io)
    print(r"\bottomrule", r"\end{tabular}", sep="\n", file=io)

# ---------------------------------------------------------------- 8. a cohort of entrants
ap = age_profile(eq, 20)
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].plot(ap.age, ap.survival, "o-", ms=4, color=c_low)
ax[0].set(xlabel="age", ylabel="share of cohort", ylim=(0, 1.05), title="survival")
ax[1].plot(ap.age, ap.avg_size, "o-", ms=4, color=c_high, label="cohort")
ax[1].plot([0, 20], [st.avg_size, st.avg_size], "--", color="0.5", lw=1.5, label="all firms")
ax[1].set(xlabel="age", ylabel="workers per firm", title="average size of survivors")
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
ax[2].plot(ap.age, ap.exit_rate, "o-", ms=4, color=c_dark, label="cohort")
ax[2].plot([0, 20], [st.exit_rate, st.exit_rate], "--", color="0.5", lw=1.5, label="all firms")
ax[2].set(xlabel="age", ylabel="share of age group", title="exit rate")
ax[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
fig.savefig(figdir / "week05_age_profile.pdf")

negative = (eq.pi < 0) & ~eq.sol.chi                         # firms that stay with negative profits
print(f"p = {eq.p:.6f}, M = {eq.M:.5f}, z_tilde = {eq.z_tilde:.4f}")
print(f"cohort: survival at 1 = {ap.survival[1]:.3f}, size at 0 and 20 = {ap.avg_size[0]:.1f}, {ap.avg_size[-1]:.1f}")
print(f"misallocation at sd 0.5: random {loss_rand[50]:.2f}%, correlated {loss_corr[50]:.2f}%")
print(f"firms staying with pi < 0: {np.sum(negative)} grid points, z from {z[negative][0]:.3f} to {z[negative][-1]:.3f}")
print("figures written to", figdir)
