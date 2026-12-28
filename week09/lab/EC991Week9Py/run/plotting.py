# EC991 Week 9: plotting helpers shared by the run scripts and the notebook. No model
# logic here: everything plotted comes from the package. Each function returns a figure.
# Every legend sits below its plot, in one row.
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from ec991week9 import (brownian_motion, ornstein_uhlenbeck, ou_variance, poisson_count, simulate,
                        simulate_ou_exact, two_state_path)

c_blue, c_orange, c_grid, c_text = "#2a78d6", "#eb6834", "#d9d8d4", "#52514e"
c_dark = "#3d3c3a"
blues = LinearSegmentedColormap.from_list("blues", ["#9cc3ef", "#0b3d7a"])

plt.rcParams.update({
    "figure.constrained_layout.use": True, "lines.linewidth": 2.5,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": c_grid, "grid.linewidth": 0.8,
    "axes.edgecolor": c_grid, "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 13, "axes.titlesize": 14, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
    "xtick.labelcolor": c_text, "ytick.labelcolor": c_text, "xtick.major.size": 0, "ytick.major.size": 0,
    "ytick.minor.size": 0, "xtick.minor.size": 0})


def legend_below(ax):
    """The legend of ax below its x label, in one row."""
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=len(labels), frameon=False,
              columnspacing=1.2, handlelength=1.6)


def save_figure(fig, file):
    """Save fig as a PNG, with the white border cut off."""
    fig.savefig(file, dpi=110, bbox_inches="tight", pad_inches=0.08)


# ---------------------------------------------------------------- Part A: diffusions

def plot_random_walk_limit(T=4.0, steps=(1.0, 1/4, 1/64), seed=1):
    """
    One Brownian path seen through random walks with shorter and shorter periods dt:
    the walk with period dt is the path read every dt, so each step is N(0, dt). As
    dt falls, the walk fills in the path.
    """
    t, W = simulate(brownian_motion(), 0.0, T=T, dt=1/1024, seed=seed)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(t, W[:, 0], color=c_grid, lw=1.5, label="Δt = 1/1024")
    for dt, color in zip(steps, (c_orange, c_blue, c_dark)):
        every = round(dt * 1024)
        ax.step(t[::every], W[::every, 0], where="post", color=color, lw=1.8,
                label="Δt = 1" if dt == 1 else f"Δt = 1/{round(1 / dt)}")
    ax.set(xlabel="time t", ylabel="W(t)")
    legend_below(ax)
    return fig


def plot_bm_and_ou(T=10.0, paths=20, theta=0.5, sigma=1.0, seed=1):
    """
    Left, Brownian motion: the paths fan out, and the band +-2 sqrt(t) (two standard
    deviations) keeps widening. Right, Ornstein-Uhlenbeck with the same shocks: the
    pull theta (x_bar - x) toward x_bar = 0 stops the fan, and the band settles at
    +-2 sigma/sqrt(2 theta), two standard deviations of the stationary distribution.
    """
    t, W = simulate(brownian_motion(sigma=sigma), 0.0, T=T, paths=paths, seed=seed)
    _, X = simulate(ornstein_uhlenbeck(theta=theta, sigma=sigma), 0.0, T=T, paths=paths, seed=seed)
    lim = 1.15 * max(np.max(np.abs(W)), 2 * sigma * np.sqrt(T))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, Y, band in zip(axes, (W, X), (2 * sigma * np.sqrt(t), 2 * np.sqrt(ou_variance(t, theta=theta, sigma=sigma)))):
        ax.plot(t, Y, color=c_blue, alpha=0.35, lw=1, label=["paths"] + ["_"] * (paths - 1))
        ax.plot(t, band, color=c_orange, label="± 2 standard deviations")
        ax.plot(t, -band, color=c_orange)
        ax.set(xlabel="time t", ylim=(-lim, lim))
        legend_below(ax)
    axes[0].set(title="Brownian motion", ylabel="x(t)")
    axes[1].set(title=f"Ornstein-Uhlenbeck, θ = {theta}")
    return fig


def plot_ou_variance(theta=0.5, sigma=1.0, x0=3.0, T=10.0, dt=0.5, paths=5_000):
    """
    The variance across paths of an Ornstein-Uhlenbeck process at each date,
    simulated by Euler-Maruyama and by the exact step, both with a coarse period dt,
    against the formula sigma^2 (1 - e^(-2 theta t)) / (2 theta).
    """
    t, Xe = simulate(ornstein_uhlenbeck(theta=theta, sigma=sigma), x0, T=T, dt=dt, paths=paths)
    _, Xx = simulate_ou_exact(x0, theta=theta, sigma=sigma, T=T, dt=dt, paths=paths)
    tf = np.linspace(0, T, 200)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(tf, ou_variance(tf, theta=theta, sigma=sigma), color=c_dark, label="formula")
    ax.plot(t, Xe.var(axis=1, ddof=1), "o", color=c_orange, label=f"Euler-Maruyama, Δt = {dt}")
    ax.plot(t, Xx.var(axis=1, ddof=1), "D", color=c_blue, ms=5, label=f"exact step, Δt = {dt}")
    ax.set(xlabel="time t", ylabel="variance of x(t) across paths")
    legend_below(ax)
    return fig


def plot_poisson(lam=0.5, lam1=1.2, lam2=1.2, T=20.0, paths=5):
    """
    Left, Poisson counts N(t) with arrival rate lam, against their mean lam t. Right, an
    income state that switches at rates lam1 (low to high) and lam2 (high to low).
    """
    t, N = poisson_count(lam, T=T, paths=paths)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].step(t, N, where="post", color=c_blue, alpha=0.6, lw=1.8, label=["paths"] + ["_"] * (paths - 1))
    ax[0].plot(t, lam * t, "--", color=c_orange, label="mean λt")
    ax[0].set(title=f"Poisson count, λ = {lam}", xlabel="time t", ylabel="N(t)")
    t2, j = two_state_path(lam1, lam2, T=T)
    ax[1].step(t2, j, where="post", color=c_blue, lw=1.8, label="state")
    ax[1].set(title=f"income state, λ1 = {lam1}, λ2 = {lam2}", xlabel="time t", ylabel="state j(t)", ylim=(-0.3, 1.3))
    ax[1].set_yticks([0, 1], ["low, y1", "high, y2"])
    legend_below(ax[0])
    legend_below(ax[1])
    return fig


# ---------------------------------------------------------------- Part B: the Huggett model

def plot_policies(sol, ashow=0.4):
    """
    Consumption c_j(a) and saving s_j(a) = da/dt in the two income states, for wealth
    up to ashow (where almost all households are). With low income, saving is zero
    at the borrowing limit -phi and negative above it.
    """
    k = sol.a <= ashow
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, title, Y in zip(axes, ("consumption c(a)", "saving s(a) = da/dt"), (sol.c, sol.s)):
        ax.plot(sol.a[k], Y[k, 0], color=c_blue, label="low income y1")
        ax.plot(sol.a[k], Y[k, 1], color=c_orange, label="high income y2")
        ax.set(title=title, xlabel="wealth a")
        legend_below(ax)
    axes[1].axhline(0, color=c_grid, lw=1, zorder=0)
    return fig


def plot_density(sol, g, a_sim, j_sim, ashow=0.4, bins=60):
    """
    The stationary densities g_1(a) and g_2(a) from A' g = 0 (lines) against
    histograms of simulated households (bars), scaled to the same units. The mass
    at the borrowing limit is a point mass: it is left out of both and reported in
    the titles.
    """
    a_min, da, N = sol.a[0], sol.da, len(a_sim)
    edges = np.linspace(a_min + da / 2, ashow, bins + 1)
    width = edges[1] - edges[0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for j, (ax, color, name) in enumerate(zip(axes, (c_blue, c_orange), ("low income y1", "high income y2"))):
        counts, _ = np.histogram(a_sim[(j_sim == j) & (a_sim > a_min)], edges)
        at_limit = np.sum((j_sim == j) & (a_sim == a_min)) / N
        ax.bar(edges[:-1], counts / (N * width), width=width, align="edge", color=color, alpha=0.3,
               label="simulated households")
        k = (sol.a <= ashow) & (sol.a > a_min)
        ax.plot(sol.a[k], g[k, j], color=color, label="A'g = 0")
        ax.set_title(f"{name}; at -ϕ: {at_limit:.3f} simulated, {da * g[0, j]:.3f} A'g = 0", fontsize=12)
        ax.set(xlabel="wealth a", ylabel="density")
        legend_below(ax)
    return fig


def plot_asset_supply(rs, Ss, eq, rho):
    """
    Asset supply S(r) on a grid of interest rates, with the equilibrium S(r*) = 0.
    S rises with r and explodes as r approaches rho.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.axvline(0, color=c_grid, lw=1)
    ax.plot(Ss, rs, color=c_blue, label="S(r)")
    ax.axhline(rho, color=c_dark, ls=":", lw=1.5, label="discount rate")
    ax.plot([eq.S], [eq.r], "o", color=c_orange, ms=8, label=f"r* = {eq.r:.4f}")
    ax.set(xlabel="asset supply S(r)", ylabel="interest rate r")
    legend_below(ax)
    return fig


def plot_kf_path(sol, path, dt, g, dates=(0, 2, 10, 50), ashow=0.4):
    """
    The wealth density g_1 + g_2 at several dates, moved forward by the implicit
    Kolmogorov forward step from the initial density path[0]. The dashed line is
    the stationary density, where the path ends.
    """
    k = (sol.a <= ashow) & (sol.a > sol.a[0])
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for d, shade in zip(dates, np.linspace(0, 1, len(dates))):
        gd = path[round(d / dt)]
        ax.plot(sol.a[k], gd[k, 0] + gd[k, 1], color=blues(shade), label=f"t = {d}")
    ax.plot(sol.a[k], g[k, 0] + g[k, 1], "--", color=c_orange, label="stationary")
    ax.set(xlabel="wealth a", ylabel="density g1 + g2")
    legend_below(ax)
    return fig


def plot_convergence(histories):
    """
    The largest |HJB residual| at each iteration of the implicit method (log scale),
    one line per run; `histories` is a list of (label, history) pairs.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for (label, h), color in zip(histories, (c_blue, c_orange, c_dark)):
        ax.semilogy(range(1, len(h) + 1), h, "o-", ms=5, color=color, label=label)
    ax.set(xlabel="iteration", ylabel="largest |HJB residual|")
    legend_below(ax)
    return fig


def plot_surfaces(sol, g, z, ashow=3.0, every=(3, 2)):
    """
    The income-diffusion model: saving s(a, z) (left) and the stationary density
    g(a, z) (right) as surfaces over wealth a and income z, for wealth up to ashow,
    in the colours of the lecture's figure (the "jet" map, with a black mesh drawn
    on every `every[0]`-th wealth and `every[1]`-th income point). Saving is
    negative for the rich at low income and positive at high income; the density
    piles up at the borrowing limit at low income.
    """
    k = sol.a <= ashow
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), subplot_kw={"projection": "3d"})
    for ax, title, zlabel, Y in zip(axes, ("saving s(a, z)", "density g(a, z)"), ("s", "g"), (sol.s, g)):
        ax.plot_surface(sol.a[k][:, None], z[None, :], Y[k, :], cmap="jet", rstride=every[0], cstride=every[1],
                        edgecolor="black", linewidth=0.4)
        ax.set(title=title, xlabel="wealth a", ylabel="income z", zlabel=zlabel)
        ax.view_init(elev=30, azim=-55)
    return fig
