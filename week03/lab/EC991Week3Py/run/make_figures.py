# The figures of the tutorial deck and of the code guide, drawn with the package's own
# functions, into output/. The discretisation figures:
#   week03_asset_grid.pdf          equal vs growth-rate spacing of the asset grid
#                                  (a_1 = 0, a_{n_a} = 250, n_a = 10, nu = 0.4)
#   week03_tauchen_bins.pdf        Tauchen: the conditional density of log y' given y_j,
#                                  carved into bins around the grid points
#   week03_tauchen_rouwenhorst.pdf simulated paths of the true AR(1) and of the two chains
#                                  (n_y = 5, rho = 0.9, sigma = 0.1), driven by the same shocks
#   week03_tauchen_persistence.pdf Tauchen at low and high persistence (n_y = 5, sigma = 0.1,
#                                  rho = 0.5 vs 0.99), on one common axis in units of sigma
# The interpolation figures: one column of the value table, V^n(., y_m) for a fixed y_m,
# stored at a = 0, 2, 4, 6, 8, with V(a) = c + d log(1 + a), V(2) = 10, V(4) = 14
#   week03_interp_question.pdf     the stored dots and the missing value at a' = 2.5
#   week03_interp_linear.pdf       linear interpolation: V^n(2.5) = 11
#   week03_interp_spline.pdf       piecewise linear (corner) vs cubic spline (smooth join)
#   week03_interp_chebyshev.pdf    four spline pieces vs one Chebyshev polynomial through
#                                  five Chebyshev nodes
#   week03_interp_nodes.pdf        11 equally spaced vs 11 Chebyshev nodes
# The code guide's figures:
#   week03_code_guide_value.png    the value function at the lab default (linear + Brent)
#   week03_code_guide_policy.png   the saving policy near the limit, consumption on the whole grid
# Run from the package folder:  python run/make_figures.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from ec991week3 import *

figdir = Path(__file__).resolve().parents[1] / "output"
figdir.mkdir(exist_ok=True)
blue, orange, grid, text, dot = "#2a78d6", "#eb6834", "#d9d8d4", "#52514e", "#1a1a1a"
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 14, "axes.titlesize": 15,
    "figure.constrained_layout.use": True, "lines.linewidth": 2, "axes.edgecolor": grid, "axes.labelcolor": text,
    "xtick.color": text, "ytick.color": text, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
    "grid.color": grid, "legend.frameon": False})


def save(fig, name):
    fig.savefig(figdir / name, dpi=110)
    plt.close(fig)


def density(x):
    return np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi)


def two_rows(ax, lo, hi, rows):
    """Two sets of grid points on two horizontal lines."""
    for height, (points, colour) in zip((2, 1), rows):
        ax.plot([lo, hi], [height, height], color=grid, lw=1.5)
        ax.plot(points, np.full(len(points), height), "o", color=colour, ms=9)
    ax.set(ylim=(0.4, 2.6), yticks=[1, 2])


# ---------------------------------------------------------------- asset grid
g_equal = asset_grid(10, 250.0, spacing="equal")
g_growth = asset_grid(10, 250.0, spacing="growth", nu=0.4)
fig, ax = plt.subplots(figsize=(10, 3.4))
two_rows(ax, 0, 250, ((g_equal, blue), (g_growth, orange)))
ax.set(xlabel="assets, a", yticklabels=["growth-rate\nspacing", "equal\nspacing"])
save(fig, "week03_asset_grid.pdf")
gaps = np.diff(g_growth)
print(f"asset grid, nu = 0.40: first gaps {gaps[0]:.2f}, {gaps[1]:.2f}; last gap {gaps[-1]:.2f}")


# ---------------------------------------------------------------- Tauchen bins
def draw_bins(ax, z, mean, probs, j, lo, hi):
    """The density of tomorrow's value, in units of sigma, shaded bin by bin; j is today's point."""
    edges = np.concatenate(([-np.inf], (z[:-1] + z[1:]) / 2, [np.inf]))
    top = density(0)
    for k in range(len(z)):
        left, right = max(edges[k], lo), min(edges[k + 1], hi)
        if left < right:
            xs = np.linspace(left, right, 200)
            ax.fill_between(xs, density(xs - mean), color=(blue, orange)[k % 2], alpha=0.35, lw=0)
        if lo < z[k] < hi and probs[k] > 0.0005:
            ax.text(z[k], 1.12 * top, f"{probs[k]:.2f}", ha="center", color=text)
    for e in edges[(lo < edges) & (edges < hi)]:
        ax.axvline(e, color=text, lw=0.8, ls="--")
    xs = np.linspace(lo, hi, 1200)
    ax.plot(xs, density(xs - mean), color=text)
    ax.axhline(0, color=text, lw=0.8)
    inside = z[(lo < z) & (z < hi)]
    ax.plot(inside, np.zeros(len(inside)), "o", color=text, ms=5, clip_on=False)
    ax.plot(z[j], 0, "o", color=orange, ms=9, clip_on=False)
    ax.text(z[j], 0.06 * top, "today", ha="center", color=orange)
    ax.set(xlim=(lo, hi), ylim=(-0.1 * top, 1.25 * top), yticks=[])


rho, sigma = 0.9, 0.1
logy, P = tauchen(7, rho, sigma)
z = logy / sigma                              # grid points in units of sigma
j = 4                                         # today's point is log y_5
fig, ax = plt.subplots(figsize=(10, 4.4))
draw_bins(ax, z, rho * z[j], P[j], j, z[0] - (z[1] - z[0]), z[-1] + (z[1] - z[0]))
ax.set(xlabel="log endowment tomorrow, $\\log y'$", ylabel="density of $\\log y'$ given $y_5$",
       xticks=z, xticklabels=[f"$\\log y_{k + 1}$" for k in range(7)])
ax.text(z[0], 1.12 * density(0), "$P_{5k}$:", ha="center", color=text)
save(fig, "week03_tauchen_bins.pdf")

# ---------------------------------------------------------------- Tauchen vs Rouwenhorst
# Common shocks: eps drives the AR(1); u = Phi(eps) picks the next state of each chain.
T = 200
eps = np.random.default_rng(991).standard_normal(T)
logy_ar1 = np.zeros(T)
for t in range(1, T):
    logy_ar1[t] = rho * logy_ar1[t - 1] + sigma * eps[t]
dates = np.arange(1, T + 1)
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(dates, logy_ar1, color=text, lw=1.5, label="true AR(1)")
ax.step(dates, simulate_chain(*tauchen(5, rho, sigma), normal_cdf(eps))[0], where="post", color=blue, label="Tauchen")
ax.step(dates, simulate_chain(*rouwenhorst(5, rho, sigma), normal_cdf(eps))[0], where="post", color=orange, label="Rouwenhorst")
ax.set(xlabel="period, t", ylabel="log endowment, $\\log y$", xlim=(1, T))
ax.grid(axis="y")
fig.legend(loc="outside lower center", ncols=3)
save(fig, "week03_tauchen_rouwenhorst.pdf")

# ---------------------------------------------------------------- Tauchen at high persistence
# Two rows on one horizontal axis, in units of sigma, the one-step standard deviation. The bell
# curve N(rho log y_3, sigma^2) = N(0, sigma^2) is then the same drawing in both rows; only the
# grid points and the bin edges move. The axis stops at +-12 sigma so that the rho = 0.5 grid stays
# legible; the two outer points of the rho = 0.99 grid (+-21.3 sigma) are off the axis.
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
for ax, rho in zip(axes, (0.5, 0.99)):
    logy, P = tauchen(5, rho, 0.1)
    z = logy / 0.1
    draw_bins(ax, z, 0.0, P[2], 2, -12, 12)
    for k in np.flatnonzero(np.abs(z) < 12):
        ax.text(z[k], -0.09, f"$\\log y_{k + 1}$", ha="center", color=text)
    ax.set(ylim=(-0.13, 0.5), title=f"$\\rho$ = {rho}: gap between grid points {z[1] - z[0]:.1f} $\\sigma$")
    print(f"Tauchen, rho = {rho:.2f}: bin width {z[1] - z[0]:.2f} sigma, grid +-{z[-1]:.1f} sigma, P_33 = {P[2, 2]:.3f}")
axes[1].set(xlabel="$\\log y'$, in units of $\\sigma$")
save(fig, "week03_tauchen_persistence.pdf")

# ---------------------------------------------------------------- the interpolants
d = 4 / np.log(5 / 3)
c = 10 - d * np.log(3)


def V(a):
    return c + d * np.log(1 + a)


ag = np.array([0.0, 2, 4, 6, 8])
Vg = V(ag)
print("stored values:", ", ".join(f"{v:.2f}" for v in Vg))


# Linear and the natural cubic spline come from the package; Chebyshev interpolation is a
# notebook exercise, so it is written out here: n nodes on [lo, hi], degree n - 1.
def chebyshev_nodes(n, lo, hi):
    i = np.arange(1, n + 1)
    return lo + (hi - lo) * (1 - np.cos((2 * i - 1) * np.pi / (2 * n))) / 2


def chebyshev_basis(x, n):
    """T_0(x), ..., T_{n-1}(x) by the recurrence, one column each."""
    T = np.ones((len(x), n))
    if n > 1:
        T[:, 1] = x
    for l in range(2, n):
        T[:, l] = 2 * x * T[:, l - 1] - T[:, l - 2]
    return T


def chebyshev(f, n, lo, hi):
    def to_unit(a):
        return 2 * (np.atleast_1d(a) - lo) / (hi - lo) - 1

    nodes = chebyshev_nodes(n, lo, hi)
    theta = chebyshev_basis(to_unit(nodes), n).T @ f(nodes) * 2 / n
    theta[0] /= 2
    return (lambda a: chebyshev_basis(to_unit(a), n) @ theta), nodes


lin, spl = LinearInterp(ag, Vg), CubicSpline(ag, Vg)
cheb, nodes = chebyshev(V, 5, 0.0, 8.0)
print(f"linear at 2.5: {lin(2.5):.3f}, spline: {spl(2.5):.3f}, Chebyshev: {cheb(2.5)[0]:.3f}, true: {V(2.5):.3f}")


def value_axes(ax, title=None):
    ax.grid(axis="y")
    ax.set(xlim=(-0.4, 8.4), ylim=(0, 21), xticks=range(0, 9, 2), yticks=range(0, 21, 5), xlabel="$a'$", title=title)


def pieces(ax):
    """The four cubics of the spline, in alternating colours."""
    for i in range(4):
        x, colour = np.linspace(ag[i], ag[i + 1], 200), (blue, orange)[i % 2]
        ax.plot(x, spl(x), color=colour, lw=3)
        ax.text(ag[i] + 1.25, spl(ag[i] + 1) - 2.2, f"$p_{i + 1}$", color=colour, fontsize=18, ha="center")


# ---------------------------------------------------------------- the missing value
fig, ax = plt.subplots(figsize=(8, 5.6))
value_axes(ax)
ax.set_ylabel("$V^n(a', y_m)$")
ax.plot([2.5, 2.5], [0, 11.3], "--", color=text, lw=1.5)
ax.plot(ag, Vg, "o", color=dot, ms=8)
ax.text(2.5, 12, "?", color=orange, fontsize=26, ha="center")
ax.text(2.65, 1.0, "$a' = 2.5$", color=text)
ax.annotate("stored values", (6, Vg[3] - 0.5), (6, 12.2), ha="center", color=dot, arrowprops={"arrowstyle": "->"})
save(fig, "week03_interp_question.pdf")

# ---------------------------------------------------------------- linear interpolation
fig, ax = plt.subplots(figsize=(8, 5.6))
value_axes(ax)
ax.set_ylabel("$V^n(a', y_m)$")
ax.plot(ag, Vg, color=blue, lw=1.5, alpha=0.45)
ax.plot([2, 4], [10, 14], color=blue, lw=3.5)
ax.plot([2.5, 2.5], [0, 11], "--", color=text, lw=1.5)
ax.plot(ag, Vg, "o", color=dot, ms=8)
ax.plot(2.5, 11, "o", color="white", markeredgecolor=blue, markeredgewidth=3, ms=9)
ax.text(2.3, 12, "11", color=blue, fontsize=18, ha="right")
save(fig, "week03_interp_linear.pdf")

# ---------------------------------------------------------------- linear vs spline
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
value_axes(ax[0], "piecewise linear")
value_axes(ax[1], "cubic spline")
ax[0].set_ylabel("$V^n(a', y_m)$")
ax[0].plot(ag, Vg, color=blue, lw=3)
pieces(ax[1])
for panel, label in zip(ax, ("corner", "smooth join")):
    panel.plot(ag, Vg, "o", color=dot, ms=8)
    panel.plot(2, 10, "o", ms=28, markerfacecolor="none", markeredgecolor=text, markeredgewidth=1.5)
    panel.text(2.6, 6.3, label, color=text)
save(fig, "week03_interp_spline.pdf")

# ---------------------------------------------------------------- spline pieces vs one Chebyshev polynomial
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
value_axes(ax[0], "cubic spline: four pieces")
value_axes(ax[1], "Chebyshev: one polynomial")
ax[0].set_ylabel("$V^n(a', y_m)$")
pieces(ax[0])
ax[0].plot(ag, Vg, "o", color=dot, ms=8)
xx = np.linspace(0, 8, 801)
ax[1].plot(xx, cheb(xx), color=blue, lw=3)
ax[1].plot(nodes, V(nodes), "o", color=dot, ms=8)
ax[1].text(4.6, cheb(4.0)[0] - 3.2, "$p$", color=blue, fontsize=18)
save(fig, "week03_interp_chebyshev.pdf")

# ---------------------------------------------------------------- node placement
fig, ax = plt.subplots(figsize=(10, 3))
two_rows(ax, 0, 8, ((np.linspace(0, 8, 11), dot), (chebyshev_nodes(11, 0.0, 8.0), blue)))
ax.set(xlabel="$a'$", xticks=range(0, 9, 2), yticklabels=["Chebyshev", "equally\nspaced"])
save(fig, "week03_interp_nodes.pdf")

# ---------------------------------------------------------------- code guide figures
# The lab default solved by interpolate-then-optimise (linear + Brent), one line per income
# level. Grid search gives the same shapes with jumps where the grid is coarse (slide 41),
# which would hide them here.
hh = Household()
a = asset_grid(300, 50.0)
logy, P = rouwenhorst(3, 0.9, 0.1)
y = np.exp(logy)
sol = solve_vfi(hh, a, y, P, step=bellman_step_interp, interp="linear")
colours = (blue, text, orange)
labels = [f"$y_1$ = {y[0]:.3f}", "$y_2$ = 1", f"$y_3$ = {y[2]:.3f}"]

fig, ax = plt.subplots(figsize=(10, 5.6))
for j in range(3):
    ax.plot(a, sol.V[:, j], color=colours[j], lw=3, label=labels[j])
ax.set(xlabel="assets today, $a$", ylabel="$V(a, y)$")
ax.grid(axis="y")
fig.legend(loc="outside lower center", ncols=3)
save(fig, "week03_code_guide_value.png")

fig, ax = plt.subplots(1, 2, figsize=(13, 5.6))
ax[0].plot([0, 5], [0, 5], "--", color="0.75", label="45-degree line")
for j in range(3):
    ax[0].plot(a, sol.apol[:, j], color=colours[j], lw=3, label=labels[j])
    ax[1].plot(a, sol.cpol[:, j], color=colours[j], lw=3)
ax[0].set(xlabel="$a$", ylabel="$a'(a, y)$", xlim=(0, 5), ylim=(0, 5), title="saving policy, near the borrowing limit")
ax[1].set(xlabel="$a$", ylabel="$c(a, y)$", title="consumption policy, whole grid")
for panel in ax:
    panel.grid(axis="y")
fig.legend(loc="outside lower center", ncols=4)
save(fig, "week03_code_guide_policy.png")

print("figures written to output/")
