# EC991 Week 6: plotting helpers shared by run/inaction_region.py, run/firing_taxes.py
# and run/make_figures.py. No model logic here: everything plotted comes from the package.
import matplotlib.pyplot as plt
from ec991week6 import inaction_region

c_low, c_high, c_grid, c_text, c_dark = "#2a78d6", "#eb6834", "#d9d8d4", "#52514e", "#3d3c3a"
plt.rcParams.update({"lines.linewidth": 2.5, "figure.constrained_layout.use": True, "axes.grid": True,
                     "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": c_grid, "axes.edgecolor": c_grid,
                     "xtick.color": c_text, "ytick.color": c_text, "font.size": 12,
                     "axes.labelsize": 14, "axes.titlesize": 14, "legend.frameon": False})


def plot_inaction(ax, eq, title="", zmax=12, nmax=1000):
    """
    Tutorial slides 31 to 33: the hiring target n_L(z) and the firing target n_H(z),
    with the inaction region between them shaded.
    """
    r = inaction_region(eq.sol, eq.s)
    keep = r.z <= zmax
    z, nL, nH = r.z[keep], r.nL[keep], r.nH[keep]
    ax.fill_between(z, nL, nH, color=c_low, alpha=0.12, lw=0, label="inaction: keep m")
    ax.plot(z, nH, "--", color=c_dark, label="$n_H(z)$: fire down to it")
    ax.plot(z, nL, color=c_low, label="$n_L(z)$: hire up to it")
    ax.set(xlabel="productivity, z", ylabel="employment", xlim=(0, zmax), ylim=(0, nmax), title=title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)


def plot_taxes(ax, taus, sweep):
    """
    Tutorial slides 38 and 39: misallocation (left) and the aggregates (right) as the firing tax rises.
    `sweep` holds one pair (aggregates, misallocation) for each tax in `taus`; the first tax is zero.
    """
    a0 = sweep[0][0]                                       # the economy without the tax, the reference
    ax[0].plot(taus, [m.mpl_gap for a, m in sweep], color=c_low, label="average MPL gap")
    ax[0].plot(taus, [m.output_lost for a, m in sweep], color=c_high, label="output lost, 1 - Ω")
    ax[0].set(xlabel="firing tax, τ", ylabel="%", title="misallocation")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
    ax[1].plot(taus, [100 * (a.Y / a0.Y - 1) for a, m in sweep], color=c_high, label="output Y")
    ax[1].plot(taus, [100 * (a.Y / a.Ns / (a0.Y / a0.Ns) - 1) for a, m in sweep], color=c_low, label="output per worker Y / N")
    ax[1].plot(taus, [100 * (a.job_creation / a0.job_creation - 1) for a, m in sweep], "--", color=c_dark, label="job reallocation")
    ax[1].set(xlabel="firing tax, τ", ylabel="% change from τ = 0", title="aggregates")
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
