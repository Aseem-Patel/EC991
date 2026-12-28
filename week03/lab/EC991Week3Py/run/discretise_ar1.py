# Tauchen vs Rouwenhorst for log y' = rho log y + sigma eps at rho = 0.5, 0.9, 0.99, with
# n_y = 5 and sigma = 0.1 (slides 18 to 32). Prints the chain's standard deviation and
# autocorrelation against the AR(1)'s, and draws the AR(1) and both chains on
# common shocks, one panel per rho, into output/discretise_ar1_paths.pdf.
# Run from the package folder:  python run/discretise_ar1.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from ec991week3 import *

outdir = Path(__file__).resolve().parents[1] / "output"
outdir.mkdir(exist_ok=True)
plt.rcParams["figure.constrained_layout.use"] = True

n_y, sigma, T = 5, 0.1, 200
rhos = (0.5, 0.9, 0.99)

print(f"n_y = {n_y}, sigma = {sigma}: standard deviation and autocorrelation of log y")
print(f"{'rho':>6}  {'AR(1) sd':>8} {'ac':>8}  {'Tauchen':>8} {'ac':>8} {'P_33':>6}  {'Rouwen.':>8} {'ac':>8}")
for rho in rhos:
    logyT, PT = tauchen(n_y, rho, sigma)
    logyR, PR = rouwenhorst(n_y, rho, sigma)
    mT, mR = chain_moments(logyT, PT), chain_moments(logyR, PR)
    print(f"{rho:6.2f}  {sigma / np.sqrt(1 - rho**2):8.4f} {rho:8.4f}  {mT.sd:8.4f} {mT.autocorr:8.4f} {PT[2, 2]:6.3f}"
          f"  {mR.sd:8.4f} {mR.autocorr:8.4f}")

# Common shocks: eps drives the AR(1); u = Phi(eps) picks the next state of each chain.
eps = np.random.default_rng(991).standard_normal(T)
u = normal_cdf(eps)
t = np.arange(1, T + 1)
fig, axes = plt.subplots(3, 1, figsize=(9, 9))
for ax, rho in zip(axes, rhos):
    logyT, PT = tauchen(n_y, rho, sigma)
    logyR, PR = rouwenhorst(n_y, rho, sigma)
    logy_ar1 = np.zeros(T)
    for s in range(1, T):
        logy_ar1[s] = rho * logy_ar1[s - 1] + sigma * eps[s]
    ax.plot(t, logy_ar1, color="0.4", lw=1.2, label="AR(1)")
    ax.step(t, simulate_chain(logyT, PT, u)[0], where="post", lw=2, label="Tauchen")
    ax.step(t, simulate_chain(logyR, PR, u)[0], where="post", lw=2, label="Rouwenhorst")
    ax.set(title=f"ρ = {rho}", xlabel="period, t", ylabel="log y")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
fig.savefig(outdir / "discretise_ar1_paths.pdf")
print("\npaths on common shocks written to output/discretise_ar1_paths.pdf")
