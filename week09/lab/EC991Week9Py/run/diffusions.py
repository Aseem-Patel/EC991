# EC991 Week 9, Part A: simulating randomness in continuous time. Checks each simulator
# against what the lecture says it should give, then writes four graphs to output/:
#   diffusion_rw_limit.png     a random walk with shorter and shorter periods
#   diffusion_bm_ou.png        Brownian motion fans out, Ornstein-Uhlenbeck settles
#   diffusion_ou_variance.png  Euler-Maruyama against the exact step
#   diffusion_poisson.png      a Poisson count and a two-state income process
# Run from the package folder:
#   python run/diffusions.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ec991week9 import *
from plotting import *

outdir = Path(__file__).resolve().parents[1] / "output"
outdir.mkdir(exist_ok=True)


def mean_var(x):
    """The mean and the variance across paths."""
    return np.mean(x), np.var(x, ddof=1)


paths = 10_000

print("Brownian motion: Var W(t) = t")
t, W = simulate(brownian_motion(), 0.0, T=4.0, dt=0.01, paths=paths)
for s in (1.0, 2.0, 4.0):
    mean, var = mean_var(W[round(s / 0.01)])
    print(f"  t = {s:.0f}: mean {mean:6.3f} (0), variance {var:.3f} ({s:.0f})")

theta, sigma, x0 = 0.5, 1.0, 3.0
print(f"\nOrnstein-Uhlenbeck, θ = {theta}, σ = {sigma}, x(0) = {x0}: mean and variance against the formulas")
print("    t     mean   formula   variance   formula")
t, X = simulate(ornstein_uhlenbeck(theta=theta, sigma=sigma), x0, T=10.0, dt=0.01, paths=paths)
for s in (0.5, 1.0, 2.0, 5.0, 10.0):
    mean, var = mean_var(X[round(s / 0.01)])
    print(f"  {s:4.1f}   {mean:6.3f}   {ou_mean(x0, s, theta=theta):6.3f}    {var:6.3f}    "
          f"{ou_variance(s, theta=theta, sigma=sigma):6.3f}")
print(f"  stationary variance σ²/(2θ) = {sigma**2 / (2 * theta):.3f}")

print("\nThe Euler-Maruyama error grows with the period Δt (variance at t = 10)")
for dt in (0.01, 0.1, 0.5, 1.0):
    _, Xe = simulate(ornstein_uhlenbeck(theta=theta, sigma=sigma), x0, T=10.0, dt=dt, paths=paths)
    _, Xx = simulate_ou_exact(x0, theta=theta, sigma=sigma, T=10.0, dt=dt, paths=paths)
    print(f"  Δt = {dt:4.2f}: Euler-Maruyama {mean_var(Xe[-1])[1]:.3f}, exact step {mean_var(Xx[-1])[1]:.3f}, "
          f"formula {ou_variance(10.0, theta=theta, sigma=sigma):.3f}")

lam = 0.5
t, N = poisson_count(lam, T=10.0, paths=paths)
mean, var = mean_var(N[-1])
print(f"\nPoisson count, λ = {lam:.1f}: N(10) has mean {mean:.3f} and variance {var:.3f} (λt = {lam * 10:.1f})")

for lam1, lam2 in ((1.2, 1.2), (0.5, 1.5)):
    _, j = two_state_path(lam1, lam2, T=10_000.0)
    s1, s2 = time_shares(j)
    print(f"Two states, λ1 = {lam1:.1f}, λ2 = {lam2:.1f}: time shares {s1:.3f}, {s2:.3f} "
          f"(λ2/(λ1+λ2) = {lam2 / (lam1 + lam2):.3f})")

save_figure(plot_random_walk_limit(), outdir / "diffusion_rw_limit.png")
save_figure(plot_bm_and_ou(), outdir / "diffusion_bm_ou.png")
save_figure(plot_ou_variance(), outdir / "diffusion_ou_variance.png")
save_figure(plot_poisson(), outdir / "diffusion_poisson.png")
print("\nwrote diffusion_rw_limit.png, diffusion_bm_ou.png, diffusion_ou_variance.png, diffusion_poisson.png to output/")
