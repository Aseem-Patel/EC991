# EC991 Week 10: plotting helpers shared by the run scripts and the notebook. No model
# logic here: everything plotted comes from the package. Every legend sits below its
# plot, in one row.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from ec991week10 import *

c_blue, c_orange, c_dark, c_grid, c_text = "#2a78d6", "#eb6834", "#3d3c3a", "#d9d8d4", "#52514e"

plt.rcParams.update({
    "figure.constrained_layout.use": True, "figure.constrained_layout.w_pad": 0.12, "savefig.dpi": 150,
    "lines.linewidth": 2.5, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": c_grid, "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": c_grid,
    "grid.linewidth": 0.8, "xtick.color": c_text, "ytick.color": c_text, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.labelsize": 12, "axes.titlesize": 12, "legend.fontsize": 10, "legend.frameon": False})
ONE_PANEL, TWO_PANELS = (7.5, 4.6), (12, 4.6)

outdir = Path(__file__).resolve().parents[1] / "output"


def save_figure(fig, name):
    """Save fig in the folder output/ of the package."""
    outdir.mkdir(exist_ok=True)
    fig.savefig(outdir / name)
    plt.close(fig)


def legend_below(ax):
    handles, labels = ax.get_legend_handles_labels()
    if ax.containers:                          # Matplotlib lists bars last: put them first, as they are drawn
        handles, labels = handles[-1:] + handles[:-1], labels[-1:] + labels[:-1]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=len(labels), columnspacing=1.5)


def staircase(dates, T):
    """The staircase that a list of innovation dates draws: (dates, counts) for a step plot."""
    return np.concatenate([[0.0], dates, [T]]), np.append(np.arange(len(dates) + 1), len(dates))


# ---------------------------------------------------------------- Part A: one product line

def plot_research_return(m):
    """
    The expected return to research relative to the wage, R(z), against the number
    of researchers z. Research pays more than manufacturing to the left of z*, less
    to the right.
    """
    zs = np.linspace(0, m.L, 200)
    zstar = research_employment(m)
    fig, ax = plt.subplots(figsize=ONE_PANEL)
    ax.plot(zs, research_return(m, zs), color=c_blue, label="research, R(z)")
    ax.axhline(1, color=c_dark, ls="--", lw=1.8, label="manufacturing")
    ax.plot(zstar, research_return(m, zstar), "o", ms=9, color=c_orange, label=f"z* = {round(zstar, 2)}")
    ax.set(xlabel="researchers z", ylabel="return relative to the wage")
    legend_below(ax)
    return fig


def plot_waiting_times(rate, draws=20_000, seed=1):
    """
    Left, a histogram of simulated waiting times until the next innovation against
    the density rate * e^(-rate * s). Right, the share of incumbents still in
    business s years after they innovated, against the survival probability
    e^(-rate * s).
    """
    T = np.sort(waiting_times(rate, draws, np.random.default_rng(seed)))
    smax = 4 / rate
    edges = np.linspace(0, smax, 41)
    w = edges[1] - edges[0]
    counts, _ = np.histogram(T, bins=edges)
    s = np.linspace(0, smax, 200)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=TWO_PANELS)
    ax1.bar(edges[:-1] + w / 2, counts / (draws * w), width=w, color=c_blue, alpha=0.3, label="simulated")
    ax1.plot(s, rate * np.exp(-rate * s), color=c_orange, label="rate × exp(-rate × s)")
    ax1.set(title="waiting time until the next innovation", xlabel="years s", ylabel="density")
    ax2.plot(T, 1 - np.arange(1, draws + 1) / draws, color=c_blue, label="simulated")
    ax2.plot(s, np.exp(-rate * s), color=c_orange, ls="--", label="exp(-rate × s)")
    ax2.set(title="still the incumbent after s years", xlabel="years s", ylabel="share", xlim=(0, smax))
    legend_below(ax1)
    legend_below(ax2)
    return fig


def plot_growth_paths(m, T=200.0, histories=5, paths=20_000, seed=1):
    """
    Left, log output on a few histories: flat between innovations, up by log gamma at
    each one, against the expected log change g t. Right, across many histories,
    the mean of log output and the log of mean output, against the formulas: the
    first grows at lambda z log gamma, the second at lambda z (gamma - 1).
    """
    z = research_employment(m)
    rate, step_size = m.lam * z, np.log(m.gamma)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=TWO_PANELS)
    for h in range(1, histories + 1):
        d, n = staircase(innovation_dates(rate, T, seed=seed + h), T)
        ax1.step(d, n * step_size, where="post", color=c_blue, alpha=0.55, lw=1.8, label="histories" if h == 1 else None)
    ax1.plot([0, T], [0, growth_rate(m, z) * T], color=c_orange, ls="--", label="expected log change")
    ax1.set(title=f"log output on {histories} histories", xlabel="years", ylabel="log output, relative to date 0")
    rng = np.random.default_rng(seed)
    ts = np.linspace(0, T, 41)
    N = np.array([count_by(innovation_dates(rate, T, seed=rng), ts) for _ in range(paths)])      # [history, date]
    ax2.plot(ts, N.mean(axis=0) * step_size, color=c_blue, label="mean of log Y")
    ax2.plot(ts, np.log(np.mean(m.gamma**N, axis=0)), color=c_dark, label="log of mean Y")
    ax2.plot(ts, growth_rate(m, z) * ts, color=c_orange, ls="--", label="formulas")
    ax2.plot(ts, expected_output_growth(m, z) * ts, color=c_orange, ls="--")
    ax2.set(title=f"across {paths} histories", xlabel="years")
    legend_below(ax1)
    legend_below(ax2)
    return fig


def plot_welfare(m, zsim=range(0, 71, 10), paths=20_000):
    """
    Expected lifetime utility U(z) relative to its value at the market's z*, with
    the market's and the planner's allocations, and U(z) estimated by simulation
    at the points zsim.
    """
    zstar, zsp = research_employment(m), planner_research(m)
    U0 = welfare(m, zstar)
    zs = np.linspace(0, m.L - 0.5, 300)
    simulated = np.array([discounted_consumption(m, z, paths=paths).mean() for z in zsim])
    fig, ax = plt.subplots(figsize=ONE_PANEL)
    ax.plot(zs, welfare(m, zs) / U0, color=c_blue, label="formula")
    ax.plot(zsim, simulated / U0, "D", ms=6, color=c_dark, label="simulated")
    ax.plot(zstar, 1.0, "o", ms=9, color=c_orange, label="market")
    ax.plot(zsp, welfare(m, zsp) / U0, "s", ms=9, color=c_orange, label="planner")
    ax.set(xlabel="researchers z", ylabel="U(z) / U(z*)")
    legend_below(ax)
    return fig


def plot_private_social(m, gammas=np.linspace(1.36, 1.59, 100)):
    """
    The market's research employment z* and the planner's against the quality step
    gamma, the other parameters held at m. The market does too much research where its
    line is above the planner's.
    """
    fig, ax = plt.subplots(figsize=ONE_PANEL)
    ax.plot(gammas, [research_employment(m._replace(gamma=g)) for g in gammas], color=c_blue, label="market z*")
    ax.plot(gammas, [planner_research(m._replace(gamma=g)) for g in gammas], color=c_orange, label="planner")
    ax.set(xlabel="quality step γ", ylabel="researchers")
    legend_below(ax)
    return fig


# ---------------------------------------------------------------- Part B: many product lines

def plot_lines_to_growth(z, z_e, gamma, Js=(1, 10, 100, 10_000), T=100):
    """
    log Q_t - log Q_0 in economies with J product lines. One line gives the
    staircase of Part A. With many lines the steps of the lines average out, and
    the path is the straight line g t with g = x log gamma.
    """
    g = (z + z_e) * np.log(gamma)
    shades = np.linspace(to_rgb("#9cc3ef"), to_rgb("#0b3d7a"), len(Js))
    fig, ax = plt.subplots(figsize=ONE_PANEL)
    for J, colour in zip(Js, shades):
        e = simulate_economy(z, z_e, gamma, J=J, T=T, seed=3)
        ax.plot(e.years, e.logQ, drawstyle="steps-post" if J <= 10 else "default", color=colour, lw=2, label=f"J = {J}")
    ax.plot([0, T], [0, g * T], color=c_orange, ls="--", label="g × t")
    ax.set(xlabel="years", ylabel="log quality, relative to date 0")
    legend_below(ax)
    return fig


def plot_firm_paths(z, x, T=60, firms=40, highlight=3, seed=9):
    """
    The number of lines of `firms` entrants, each with one line at date 0, until
    they exit. Each gains a line at rate n z and loses one at rate n x. The
    `highlight` firms that last longest are drawn in orange.
    """
    S = simulate_firms(z, x, n0=1, T=T, firms=firms, seed=seed)
    exited = S == 0
    last = np.where(exited.any(axis=0), exited.argmax(axis=0), T)         # the year to draw up to: the exit
    order = np.argsort(last + S.max(axis=0) / 1000, kind="stable")        # longest-lived, then largest, last
    fig, ax = plt.subplots(figsize=ONE_PANEL)
    for i, f in enumerate(order):
        top = i >= firms - highlight
        label = f"{firms - highlight} entrants" if i == 0 else f"the {highlight} that last longest" if i == firms - 1 else None
        ax.step(range(last[f] + 1), S[:last[f] + 1, f], where="post", color=c_orange if top else c_blue,
                alpha=1.0 if top else 0.35, lw=2.2 if top else 1.4, label=label)
    ax.set(xlabel="years since entry", ylabel="product lines n", yticks=range(S.max() + 1))
    legend_below(ax)
    return fig


def plot_gibrat(z, x, sizes=range(1, 13), firms=100_000, seed=1):
    """
    Growth over one year, n_1/n_0 - 1 with exits counted as -1, for firms that
    start with n_0 lines. Left, its mean: the same at every size. Right, its
    standard deviation: it falls like 1/sqrt(n_0).
    """
    growth = [simulate_firms(z, x, n0=n0, T=1, firms=firms, seed=seed)[1] / n0 - 1 for n0 in sizes]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=TWO_PANELS)
    ax1.plot(sizes, [g.mean() for g in growth], "o", ms=8, color=c_blue, label="simulated")
    ax1.plot(sizes, [expected_size(1, 1, z=z, x=x) - 1 for _ in sizes], color=c_orange, ls="--", label="exp(z - x) - 1")
    ax1.set(title="mean growth over one year", xlabel="lines at the start, n", xticks=sizes, ylim=(-0.08, 0.02))
    ax2.plot(sizes, [g.std(ddof=1) for g in growth], "o", ms=8, color=c_blue, label="simulated")
    ax2.plot(sizes, [np.sqrt(size_variance(n, 1, z=z, x=x)) / n for n in sizes], color=c_orange, ls="--",
             label="formula, ∝ 1/√n")
    ax2.set(title="standard deviation of growth", xlabel="lines at the start, n", xticks=sizes)
    legend_below(ax1)
    legend_below(ax2)
    return fig


def plot_size_distribution(z, z_e, lines, N=10):
    """
    The share of firms with n lines: the simulated economy (bars), the closed form
    and the linear system A'mu + entry = 0.
    """
    mu = stationary_sizes(z, z_e, z + z_e)
    n = np.arange(1, N + 1)
    fig, ax = plt.subplots(figsize=ONE_PANEL)
    ax.bar(n, size_shares(lines, N), width=0.7, color=c_blue, alpha=0.35, label="simulated economy")
    ax.plot(n, firm_shares(z, z_e, N), "o", ms=9, color=c_orange, label="closed form")
    ax.plot(n, mu[:N] / mu.sum(), "x", ms=9, mew=2, color=c_dark, label="linear system")
    ax.set(xlabel="product lines n", ylabel="share of firms", xticks=n, ylim=(0, 0.75))
    legend_below(ax)
    return fig


def plot_survival(z, x, T=50, firms=50_000, seed=1):
    """
    A cohort of entrants, each with one line at age 0. Left, the share still alive
    at each age. Right, the average number of lines of the survivors.
    """
    S = simulate_firms(z, x, n0=1, T=T, firms=firms, seed=seed)
    ages = np.arange(T + 1)
    alive = np.mean(S > 0, axis=1)
    surv = 1 - exit_probability(1, ages, z=z, x=x)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=TWO_PANELS)
    ax1.plot(ages, alive, color=c_blue, label="simulated")
    ax1.plot(ages, surv, color=c_orange, ls="--", label="formula")
    ax1.set(title="share of entrants still alive", xlabel="age in years")
    ax2.plot(ages, S.mean(axis=1) / alive, color=c_blue, label="simulated")
    ax2.plot(ages, expected_size(1, ages, z=z, x=x) / surv, color=c_orange, ls="--", label="formula")
    ax2.set(title="lines per surviving firm", xlabel="age in years")
    legend_below(ax1)
    legend_below(ax2)
    return fig


def plot_entry_cost(m, psis=np.linspace(0.8, 2.6, 60)):
    """
    The innovation rate of incumbents z, the entry rate z_e and the rate of
    creative destruction x = z + z_e against the entry cost psi, the other
    parameters held at m. Growth is x log gamma.
    """
    bs = [solve_bgp(m._replace(psi=psi)) for psi in psis]
    fig, ax = plt.subplots(figsize=ONE_PANEL)
    ax.plot(psis, [b.x for b in bs], color=c_dark, label="creative destruction")
    ax.plot(psis, [b.z_e for b in bs], color=c_orange, label="entrants")
    ax.plot(psis, [b.z for b in bs], color=c_blue, label="incumbents")
    ax.set(xlabel="entry cost ψ", ylabel="rate per year")
    legend_below(ax)
    return fig
