# EC991 Week 8: plotting helpers shared by the run scripts. No model logic here:
# everything plotted comes from the package. Each function returns a figure.
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from ec991week8 import capital_path, steady_state_capital

c_blue, c_orange, c_grid, c_text = "#2a78d6", "#eb6834", "#d9d8d4", "#52514e"
c_dark = "#3d3c3a"
blues = LinearSegmentedColormap.from_list("blues", ["#9cc3ef", "#0b3d7a"])

plt.rcParams.update({
    "figure.constrained_layout.use": True, "lines.linewidth": 2.5, "savefig.dpi": 150,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": c_grid, "grid.linewidth": 0.8,
    "axes.edgecolor": c_grid, "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 14, "axes.titlesize": 14, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
    "xtick.labelcolor": c_text, "ytick.labelcolor": c_text, "xtick.major.size": 0, "ytick.major.size": 0,
    "ytick.minor.size": 0, "xtick.minor.size": 0})


# ---------------------------------------------------------------- Part A: sequence space

def plot_jacobian_columns(J, cols=(1, 26, 51, 76, 101), tmax=150):
    """
    Columns of the household Jacobian J^{A,r}: the response of the capital
    households bring into each date t to a rise in the interest rate at date s, one
    line for each s. Before s, households save in anticipation; after s, the extra
    income keeps assets high for a while. Dates count from 1: date s is column s - 1.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(0, color=c_grid, lw=1)
    for s, shade in zip(cols, np.linspace(0, 1, len(cols))):
        ax.plot(range(1, tmax + 1), J[:tmax, s - 1], color=blues(shade), label=f"s = {s}")
    ax.set(xlabel="date t", ylabel="∂A(t) / ∂r(s)", xlim=(1, tmax))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
    return fig


def plot_transitions(ss, Z, K_shoot, K_newton, dK, tmax=100):
    """
    The MIT shock to productivity, solved three ways: week 7's shooting, the
    quasi-Newton method, and the linear response -H_K^{-1} H_Z dZ. Capital, as a
    percentage deviation from the steady state.
    """
    t = np.arange(1, tmax + 1)

    def pct(K):
        return 100 * (K[:tmax] / ss.Ea - 1)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(t, 100 * (Z[:tmax] - 1), color=c_dark)
    ax[0].set(title="productivity Z", ylabel="%", xlabel="t", xlim=(0, tmax))
    ax[1].plot(t, pct(K_shoot), color=c_blue, label="shooting (week 7)")
    ax[1].plot(t[::4], pct(K_newton)[::4], "o", color=c_orange, ms=5, label="quasi-Newton")
    ax[1].plot(t, 100 * dK[:tmax] / ss.Ea, "--", color=c_dark, lw=1.5, label="linear")
    ax[1].set(title="capital K", ylabel="%", xlabel="t", xlim=(0, tmax))
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
    return fig


def plot_linear_vs_nonlinear(ss, shocks, dK1, tmax=100):
    """
    Capital after MIT shocks of different sizes eps, divided by eps: the non-linear
    paths (solid, one per eps) and the linear response to a unit shock (dashed). If
    the economy were linear, every solid line would lie on the dashed one.
    """
    t = np.arange(1, tmax + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    for (eps, K), color in zip(shocks, (c_blue, c_orange, "#7a5195")):
        ax.plot(t, (K[:tmax] / ss.Ea - 1) / eps, color=color, label=f"non-linear, ε = {eps}")
    ax.plot(t, dK1[:tmax] / ss.Ea, "--", color=c_dark, lw=1.5, label="linear")
    ax.set(xlabel="t", ylabel="(K / steady-state K - 1) / ε", xlim=(0, tmax))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
    return fig


def plot_convergence(histories, xlabel="iteration", xscale="linear"):
    """
    The distance to the solution at each iteration (log scale), one line per method;
    `histories` is a list of (label, history) pairs.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for (label, h), color in zip(histories, (c_blue, c_orange, c_dark)):
        ax.plot(range(1, len(h) + 1), h, marker="o" if len(h) < 30 else None, ms=5, color=color, label=label)
    ax.set(xlabel=xlabel, ylabel="largest |residual|", yscale="log", xscale=xscale)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
    return fig


# ---------------------------------------------------------------- Part B: continuous time

def plot_hjb_solution(ex, im, m):
    """
    The solution of the growth model's HJB equation, explicit (solid) and implicit
    (dots): the value V(k), consumption c(k) and saving s(k) = dk/dt. The dotted
    vertical line is the steady state k*, where saving is zero.
    """
    k_bar = steady_state_capital(m)
    every = max(1, len(im.k) // 40)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, title, x, y in zip(axes, ("value V(k)", "consumption c(k)", "saving s(k) = dk/dt"),
                               (ex.V, ex.c, ex.s), (im.V, im.c, im.s)):
        ax.plot(ex.k, x, color=c_blue, label="explicit")
        ax.plot(im.k[::every], y[::every], "o", color=c_orange, ms=4, label="implicit")
        ax.axvline(k_bar, color=c_dark, ls=":", lw=1.5, label="k*")
        ax.set(title=title, xlabel="capital k")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
    axes[2].axhline(0, color=c_grid, lw=1, zorder=0)
    return fig


def plot_capital_paths(sol, m, starts=(0.25, 1.75), t_max=100):
    """
    Capital over time from below and from above the steady state, following the
    saving policy: both converge to k*.
    """
    k_bar = steady_state_capital(m)
    fig, ax = plt.subplots(figsize=(8, 5))
    for share, color in zip(starts, (c_blue, c_orange)):
        ax.plot(*capital_path(sol, share * k_bar, t_max=t_max), color=color, label=f"k(0) = {share} k*")
    ax.axhline(k_bar, color=c_dark, ls=":", lw=1.5, label="k*")
    ax.set(xlabel="time t", ylabel="capital k(t)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
    return fig
