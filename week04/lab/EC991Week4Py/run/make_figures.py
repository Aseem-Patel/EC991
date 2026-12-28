# EC991 Week 4: the lecture's model output, drawn with the package's own
# functions, into output/. From the equilibrium on the dense grid, solved by EGM:
#   1. week04_policy_functions.pdf  g_c and g_a, one line per income state (lecture slides 29 and 30)
#   2. week04_policy_zoom.pdf       g_a near the borrowing limit (lecture slide 31)
#   3. week04_distribution.pdf      density of assets at the lowest and highest income, and the
#                                   joint distribution as a heat map
#      week04_distribution_3d.pdf   the same with the joint distribution in 3D (lecture slides 51 and 52)
#   4. week04_model_stats.tex       booktabs table (lecture slide 63)
#   5. week04_mpc.pdf               MPCs at the lowest and highest income (lecture slide 64)
# and from the lab grid:
#   6. week04_supply_jumps.pdf      E a(r) near the equilibrium: grid search jumps, EGM does not
#   7. week04_speed.pdf             time by method (lecture slides 61 and 62), read from the tables that
#                                   compare_household.py and compare_equilibrium.py write with EC991_FULL=1
#   8. week04_policy_methods.pdf    the saving policy near the limit, all methods
#
# Run from the package folder:  python run/make_figures.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from ec991week4 import *

figdir = Path(__file__).resolve().parents[1] / "output"
figdir.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "lines.linewidth": 2,
                     "axes.titlesize": 16, "axes.labelsize": 16, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 12, "figure.constrained_layout.use": True})

c_low, c_high, c_grid, c_text = "#2a78d6", "#eb6834", "#d9d8d4", "#52514e"


def base(ax, **labels):
    """The look of every panel: no frame, light horizontal grid lines."""
    ax.set(**labels)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color=c_grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=c_text)


eq = solve_equilibrium(dense_economy(), method="egm")
a, y, a_dist = eq.s.a, eq.s.y, eq.s.a_dist
sol, hh = eq.sol, eq.hh
n_y = len(y)
low_to_high = LinearSegmentedColormap.from_list("low_to_high", [c_low, c_high])
shade = [low_to_high(j / (n_y - 1)) for j in range(n_y)]
ylabels = [f"y = {v:.2f}" for v in y]

# ---------------------------------------------------------------- 1. policy functions
keep = a <= 20
fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
base(ax[0], xlabel="assets, a", ylabel="consumption, c", title="consumption policy")
base(ax[1], xlabel="assets, a", ylabel="saving, a'", title="saving policy")
for j in range(n_y):
    ax[0].plot(a[keep], sol.cpol[keep, j], color=shade[j], label=ylabels[j])
    ax[1].plot(a[keep], sol.apol[keep, j], color=shade[j], label=ylabels[j])
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
fig.savefig(figdir / "week04_policy_functions.pdf")

# ---------------------------------------------------------------- 2. near the limit
keep = a <= 0.08
fig, ax = plt.subplots(figsize=(8.2, 5.2))
base(ax, xlabel="assets, a", ylabel="saving, a'", title="saving policy near the limit", xlim=(0, 0.08), ylim=(0, 0.13))
for j in range(n_y):
    if sol.apol[0, j] < 0.13:                   # the rest start above the window
        ax.plot(a[keep], sol.apol[keep, j], color=shade[j], label=ylabels[j])
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
fig.savefig(figdir / "week04_policy_zoom.pdf")

# ---------------------------------------------------------------- 3. the distribution
# Density on narrow equal-width bins, leaving out the point mass at the limit: the node-by-node
# density of conditional_density ripples when the distribution grid is finer than the policy grid.
bins = np.arange(0.0, 50.25, 0.25)
lam_off = eq.lam.copy()
lam_off[0, :] = 0.0


def binned_density(j):
    T = joint_table(lam_off, a_dist, np.append(bins, np.inf))[:-1, j]
    return T / (np.sum(eq.lam[:, j]) * np.diff(bins))


mid = (bins[:-1] + bins[1:]) / 2


def density_panel(ax):
    base(ax, xlabel="assets, a", ylabel="density given y", title="assets at the lowest and highest income")
    for j, color in ((0, c_low), (n_y - 1, c_high)):
        d = conditional_density(eq.lam, a_dist, j)
        ax.plot(mid, binned_density(j), color=color, label=f"{ylabels[j]} ({100 * d.at_limit:.1f}% at the limit)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)


# joint density on equal-width asset bins, so the picture does not depend on the grid's spacing
edges = np.arange(0.0, 51.0)
T = joint_table(eq.lam, a_dist, np.append(edges, np.inf))[:-1] / np.diff(edges)[:, None]
heat = LinearSegmentedColormap.from_list("heat", [(0.0, "white"), (0.55, c_high), (1.0, "black")])
fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
density_panel(ax[0])
image = ax[1].pcolormesh(edges, np.arange(n_y + 1) + 0.5, T.T, cmap=heat)
ax[1].set(xlabel="assets, a", ylabel="income, y", title="joint distribution of wealth and income",
          yticks=range(1, n_y + 1), yticklabels=[f"{v:.2f}" for v in y])
fig.colorbar(image, ax=ax[1])
fig.savefig(figdir / "week04_distribution.pdf")

# The same joint distribution in three dimensions, for the lecture: one density curve per income
# state, because income takes only these values. A surface would invent values between them.
bins3 = np.arange(0.0, 40.5, 0.5)
mid3 = (bins3[:-1] + bins3[1:]) / 2
T3 = joint_table(lam_off, a_dist, np.append(bins3, np.inf))[:-1] / np.diff(bins3)[:, None]
fig = plt.figure(figsize=(14, 6.4))
grid = fig.add_gridspec(1, 2, width_ratios=[0.4, 0.6])
density_panel(fig.add_subplot(grid[0]))
ax = fig.add_subplot(grid[1], projection="3d")
for j in reversed(range(n_y)):
    for k in range(len(mid3)):                  # the area under the curve
        ax.plot([mid3[k], mid3[k]], [j + 1, j + 1], [0, T3[k, j]], color=shade[j], alpha=0.22, lw=1)
    ax.plot(mid3, np.full(len(mid3), j + 1), T3[:, j], color=shade[j], lw=2.2)
ax.set(xlabel="assets, a", ylabel="income, y", zlabel="density", xlim=(0, 40), ylim=(0.5, n_y + 0.5),
       zlim=(0, 1.05 * T3.max()), yticks=range(1, n_y + 1), yticklabels=[f"{v:.2f}" for v in y],
       title=f"joint distribution ({100 * np.sum(eq.lam[0]):.1f}% at the limit not shown)")
ax.view_init(elev=28, azim=-55)
fig.savefig(figdir / "week04_distribution_3d.pdf")

# ---------------------------------------------------------------- 4. the statistics table
m = model_stats(eq)
left = [("Interest rate $r$", f"{m.r:.4f}"), ("Wage $w$", f"{m.w:.4f}"), ("Capital $K$", f"{m.K:.3f}"),
        (r"Asset supply $\E a$", f"{m.Ea:.3f}"), ("Labour supply $N$", f"{m.N:.3f}"), ("$K/N$", f"{m.K_N:.3f}"),
        ("Output $Y$", f"{m.Y:.3f}"), ("Assets to output", f"{m.A_Y:.3f}"), ("Constrained households", f"{m.constrained:.3f}")]
right = [("Mean", m.mean_a), ("Standard deviation", m.std_a), ("25th percentile", m.p25), ("Median", m.p50),
         ("95th percentile", m.p95), ("99th percentile", m.p99), ("Gini", m.gini), (r"Top 10\% share", m.top10),
         (r"Top 1\% share", m.top1)]
rows = [rf"{l} & {v} & {name} & {x:.3f} \\" for (l, v), (name, x) in zip(left, right)]
lines = [r"\begin{tabular}{lr@{\hspace{10mm}}lr}", r"\toprule",
         r"\multicolumn{2}{l}{\textbf{Prices and aggregates}} & \multicolumn{2}{l}{\textbf{Distribution of assets}} \\",
         r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
(figdir / "week04_model_stats.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- 5. MPCs
M = mpc(sol, hh)
keep = a[:-1] <= 50
fig, ax = plt.subplots(figsize=(8.2, 5.2))
base(ax, xlabel="assets, a", ylabel="MPC", title="marginal propensity to consume")
ax.plot(a[:-1][keep], M[keep, 0], color=c_low, label=ylabels[0])
ax.plot(a[:-1][keep], M[keep, -1], color=c_high, label=ylabels[-1])
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
fig.savefig(figdir / "week04_mpc.pdf")

# ---------------------------------------------------------------- 6. asset supply near the equilibrium
econ = Economy()
s = setup(econ)
rs = np.linspace(0.0365, 0.0382, 69)


def supply(method):
    prev, out = None, []
    for r in rs:
        prev = excess_demand(r, econ, s, method=method, start=None if prev is None else prev.sol)
        out.append(prev.Ea)
    return out


fig, ax = plt.subplots(figsize=(9, 5))
base(ax, xlabel="interest rate, r", ylabel="assets, capital")
ax.plot(rs, capital_demand(rs, s.N), color="0.4", label="capital demand K(r)")
ax.plot(rs, supply("vfi_fast"), color=c_low, drawstyle="steps-post", label="asset supply, grid search")
ax.plot(rs, supply("egm"), color=c_high, label="asset supply, EGM")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
fig.savefig(figdir / "week04_supply_jumps.pdf")


# ---------------------------------------------------------------- 7. speed by method
# Rows of the timing tables: method & n_a & time & ...  A log scale, so dots rather than bars.
def read_times(file):
    rows = [[x.strip() for x in line.split("&")] for line in (figdir / file).read_text().splitlines()
            if line.startswith(("VFI", "EGM"))]
    return [(r[0], int(r[1]), float(r[2])) for r in rows]


def label_time(t):
    return f"{t:.3f}" if t < 0.01 else f"{t:.2f}" if t < 1 else f"{t:.1f}" if t < 100 else f"{t:.0f}"


def speed_panel(ax, file, title):
    rows = read_times(file)
    names = list(dict.fromkeys(name for name, _, _ in rows))
    pos = {name: len(names) - i for i, name in enumerate(names)}
    base(ax, title=title, xlabel="time in seconds, log scale", xscale="log", xlim=(0.0005, 3000), ylim=(0.4, len(names) + 0.6))
    ax.set_xticks([0.001, 0.01, 0.1, 1, 10, 100, 1000], ["0.001", "0.01", "0.1", "1", "10", "100", "1000"])
    ax.set_yticks([pos[name] for name in names], names)
    ax.minorticks_off()
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color=c_grid, lw=0.8)
    for n_a, color, off in ((300, c_low, -0.16), (1000, c_high, 0.16)):
        sub = [(name, t) for name, n, t in rows if n == n_a]
        ax.plot([t for _, t in sub], [pos[name] + off for name, _ in sub], "o", color=color, ms=8, mec="white", label=f"$n_a = {n_a}$")
        for name, t in sub:
            ax.text(1.5 * t, pos[name] + off, label_time(t), fontsize=11, color=c_text, va="center")


if (figdir / "week04_timing_household.tex").is_file() and (figdir / "week04_timing_equilibrium.tex").is_file():
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    speed_panel(ax[0], "week04_timing_household.tex", "one household solve")
    speed_panel(ax[1], "week04_timing_equilibrium.tex", "the full equilibrium")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
    fig.savefig(figdir / "week04_speed.pdf")
else:
    print("speed figure skipped: run the two compare scripts with EC991_FULL=1 first")

# ---------------------------------------------------------------- 8. the policy by three methods
hh_lab = Household(r=eq.r)
methods = [("grid search", "vfi_fast", "0.4", "steps-post"), ("interpolation", "vfi_interp_howard", c_low, "default"),
           ("EGM", "egm", c_high, "default")]
keep = s.a <= 2
fig, ax = plt.subplots(figsize=(7.6, 4.6))
base(ax, xlabel="assets, a", ylabel="a'(a, $y_1$)", title="lab grid, lowest income")
for name, method, color, style in methods:
    ax.plot(s.a[keep], solve_household(hh_lab, s, method=method).apol[keep, 0], color=color, drawstyle=style, label=name)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
fig.savefig(figdir / "week04_policy_methods.pdf")

print(f"r = {m.r:.5f}, K = {m.K:.4f}, Φ = {eq.Phi:.5f}")
print(f"constrained {m.constrained:.4f}, at the limit {m.at_limit:.4f}, top of grid a' at y_max: {sol.apol[-1, -1]:.2f}")
print("zoom: a' = a_1 up to a =", [round(float(np.max(a[sol.apol[:, j] <= a[0]], initial=a[0])), 4) for j in range(n_y)])
print(f"figures written to {figdir}")
