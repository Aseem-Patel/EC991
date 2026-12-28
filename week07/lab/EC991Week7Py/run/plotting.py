# EC991 Week 7: plotting helpers shared by the run scripts. No model logic here:
# everything plotted comes from the package.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from ec991week7 import *

outdir = Path(__file__).resolve().parents[1] / "output"
outdir.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "lines.linewidth": 2.5,
                     "axes.titlesize": 14, "axes.labelsize": 14, "xtick.labelsize": 11, "ytick.labelsize": 11,
                     "legend.fontsize": 11, "figure.constrained_layout.use": True, "savefig.dpi": 150})
c_rec, c_boom, c_grid, c_text, c_dark = "#2a78d6", "#eb6834", "#d9d8d4", "#52514e", "#3d3c3a"


def base(ax, **labels):
    """The look of every panel: no frame, light horizontal grid lines."""
    ax.set(**labels)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color=c_grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=c_text)


# ---------------------------------------------------------------- Part A: Krusell-Smith

def plot_aggregate_rule(eq):
    """
    Lecture slide 37: tomorrow's against today's aggregate capital. The two lines are
    the law of motion for each Z (thin dark lines), over the range of K in the
    simulation; the dots are the simulated pairs (K_t, K_{t+1}), coloured by Z_t; the
    dashed line is the 45° line.
    """
    K, z = eq.K[eq.eco.T_burn:], eq.zpath[eq.eco.T_burn:]
    lo, hi = K.min(), K.max()
    grid = np.linspace(lo, hi, 100)
    fig, ax = plt.subplots(figsize=(7, 6))
    base(ax, xlabel="today's aggregate capital, K", ylabel="tomorrow's aggregate capital, K'", xlim=(lo, hi), ylim=(lo, hi))
    ax.plot([lo, hi], [lo, hi], "--", color=c_grid, lw=1.5, label=r"$45^\circ$ line")
    for zz, color, name in ((1, c_boom, "boom"), (0, c_rec, "recession")):
        ts = np.flatnonzero(z[:-1] == zz)
        ax.plot(K[ts], K[ts + 1], "o", color=color, ms=4, mew=0, alpha=0.35, label=f"simulated, {name}")
        ax.plot(grid, forecast_K(grid, zz, eq.theta), color=c_dark, lw=1, label="law of motion" if zz == 1 else None)
    ax.legend(markerscale=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
    return fig


def plot_individual_rules(eq):
    """
    Lecture slide 38: tomorrow's against today's individual assets, for the employed
    and the unemployed, in a boom (solid) and a recession (dashed), at the mean of
    aggregate capital. The right panel zooms in near the borrowing limit, where the
    rules bend (slide 39).
    """
    K_bar = np.mean(eq.K[eq.eco.T_burn:])
    a = eq.s.a
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
    for ax, amax, title in ((axes[0], 2.2 * K_bar, "all households"), (axes[1], 0.15 * K_bar, "near the borrowing limit")):
        keep = a <= amax
        base(ax, xlabel="today's assets, a", ylabel="tomorrow's assets, a'", title=title, xlim=(0, amax), ylim=(0, amax))
        ax.plot([0, amax], [0, amax], "--", color=c_grid, lw=1.5, label=r"$45^\circ$ line")
        for j, color, who in ((1, c_dark, "employed"), (0, c_rec, "unemployed")):
            ax.plot(a[keep], individual_rule(eq.sol, eq.s, j, 1, K_bar)[keep], color=color, label=f"{who}, boom")
            ax.plot(a[keep], individual_rule(eq.sol, eq.s, j, 0, K_bar)[keep], "--", color=color, label=f"{who}, recession")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
    return fig


def plot_ks_simulation(eq, quarters=400):
    """
    The first `quarters` after the burn-in: recessions shaded; aggregate capital, with
    the path the rule alone predicts from the first date (dashed); and output.
    """
    x = aggregate_series(eq)
    K_hat = forecast_errors(eq).K_hat[eq.eco.T_burn:]
    t = np.arange(1, quarters + 1)
    recession = x.Z[:quarters] < 1
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
    base(ax[0], xlabel="quarter", ylabel="aggregate capital", title="capital")
    base(ax[1], xlabel="quarter", ylabel="output", title="output")
    for panel in ax:                                # shade the recessions
        panel.fill_between(t, 0, 1, where=recession, step="mid", transform=panel.get_xaxis_transform(),
                           color=c_rec, alpha=0.12, lw=0, label="recession")
    ax[0].plot(t, x.K[:quarters], color=c_dark, label="simulated K")
    ax[0].plot(t, K_hat[:quarters], "--", color=c_boom, label="the rule alone")
    ax[1].plot(t, x.Y[:quarters], color=c_dark, label="Y")
    for panel in ax:
        panel.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
    return fig


# ---------------------------------------------------------------- Part B: sequence space

def with_ss(x, x_ss):
    """A path with the steady state put in front, at t = 0."""
    return np.append(x_ss, x)


def pct(x, x0):
    return 100 * (x / x0 - 1)


def plot_irf(tr, tmax=150):
    """
    Lecture slide 52: the responses to the MIT shock, from t = 0 (the steady state):
    Z, K, w, Y and C in % deviations, r in percentage points.
    """
    ss = tr.ss0
    t = np.arange(len(tr.K) + 1)
    C_bar = np.sum(ss.c * ss.lam)
    Y_bar = ss.K**ss.eco.alpha * ss.s.N ** (1 - ss.eco.alpha)
    series = (("productivity Z", pct(with_ss(tr.Z, ss.eco.Z), ss.eco.Z), "%"), ("capital K", pct(with_ss(tr.K, ss.K), ss.K), "%"),
              ("interest rate r", 100 * (with_ss(tr.r, ss.r) - ss.r), "p.p."), ("wage w", pct(with_ss(tr.w, ss.w), ss.w), "%"),
              ("output Y", pct(with_ss(tr.Y, Y_bar), Y_bar), "%"), ("consumption C", pct(with_ss(tr.C, C_bar), C_bar), "%"))
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (title, x, unit) in zip(axes.flat, series):
        base(ax, title=title, ylabel=unit, xlabel="t", xlim=(0, tmax))
        ax.axhline(0, color=c_grid, lw=1)
        ax.plot(t, x, color=c_rec)
    return fig


def plot_inequality(tr, tmax=150):
    """
    Lecture slide 53: the Gini of wealth for everyone, for the lowest and for the
    highest endowment, and the share of households at the borrowing limit, as
    changes from the steady state.
    """
    t = np.arange(len(tr.K) + 1)
    series = (("Gini of wealth, all", tr.gini, "change"), ("Gini of wealth, lowest y", tr.gini_low, "change"),
              ("Gini of wealth, highest y", tr.gini_high, "change"),
              ("share at the borrowing limit", 100 * tr.constrained, "p.p. change"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (title, x, unit) in zip(axes.flat, series):
        base(ax, title=title, ylabel=unit, xlabel="t", xlim=(0, tmax))
        ax.axhline(0, color=c_grid, lw=1)
        ax.plot(t, with_ss(x, x[-1]) - x[-1], color=c_rec)
    return fig


def plot_tax(tr, tmax=150):
    """
    Lecture slide 55: the labour tax, then K and w in % from the initial steady
    state and r in percentage points, with the final steady state dashed.
    """
    ss0, ss1 = tr.ss0, tr.ss1
    t = np.arange(len(tr.K) + 1)
    series = (("labour tax $\\tau$", with_ss(tr.tau, ss0.eco.tau), ss1.eco.tau, ""),
              ("capital K", pct(with_ss(tr.K, ss0.K), ss0.K), pct(ss1.K, ss0.K), "% from initial ss"),
              ("interest rate r", 100 * (with_ss(tr.r, ss0.r) - ss0.r), 100 * (ss1.r - ss0.r), "p.p. from initial ss"),
              ("wage w", pct(with_ss(tr.w, ss0.w), ss0.w), pct(ss1.w, ss0.w), "% from initial ss"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (title, x, final, unit) in zip(axes.flat, series):
        base(ax, title=title, ylabel=unit, xlabel="t", xlim=(0, tmax))
        ax.axhline(final, ls="--", color=c_grid, lw=1.5)
        ax.plot(t, x, color=c_rec, drawstyle="steps-post" if title == "labour tax $\\tau$" else "default")
    return fig


def plot_bkm(K, Y):
    """
    Lecture slide 67: capital and output simulated by adding up impulse responses,
    in % deviations from the steady state.
    """
    t = np.arange(1, len(K) + 1)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    base(ax, xlabel="year", ylabel="% deviation from steady state", title="simulated by Boppart, Krusell and Mitman")
    ax.axhline(0, color=c_grid, lw=1)
    ax.plot(t, Y, color=c_boom, lw=1.8, label="output Y")
    ax.plot(t, K, color=c_rec, label="capital K")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
    return fig
