# EC991 Week 9, Part B: the Huggett model in continuous time. Solves the household's HJB
# equation, the stationary distribution from A'g = 0 and the equilibrium interest rate,
# checks the distribution against simulated households, and shows how the answer moves
# with the grid. Writes five graphs to output/:
#   huggett_policies.png      consumption and saving in both income states
#   huggett_density.png       the stationary density against simulated households
#   huggett_supply.png        asset supply S(r) and the equilibrium r*
#   huggett_kf_path.png       the density moved forward in time to the stationary one
#   huggett_convergence.png   the HJB residual at each iteration
# Run from the package folder:
#   python run/huggett.py
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ec991week9 import *
from plotting import *

outdir = Path(__file__).resolve().parents[1] / "output"
outdir.mkdir(exist_ok=True)


def timed(f, *args, **kwargs):
    """Run f and return its result and the seconds it took."""
    start = perf_counter()
    result = f(*args, **kwargs)
    return result, perf_counter() - start


m = Huggett()
print(f"Huggett: γ = {m.gamma:.0f}, ρ = {m.rho:.2f}, y = {m.y}, λ = {m.lam}, ϕ = {m.phi:.2f}; "
      f"{m.I} wealth points on [-ϕ, {m.amax:.1f}]")

print("\nOne household problem at r = 0.03, implicit method, h = 1000")
sol = solve_hjb(m, 0.03)
print(f"  {sol.iterations} iterations, largest |residual| {sol.history[-1]:.1e}; "
      f"saving at -ϕ: {sol.s[0, 0]:.1e} (low), {sol.s[0, 1]:.3f} (high)")
print(f"  rows of A sum to {np.max(np.abs(sol.A.sum(axis=1))):.1e} at most")

print("\nAsset supply S(r): bonds households want to hold")
rs = [0.0, 0.01, 0.02, 0.025, 0.03, 0.035, 0.0375, 0.04, 0.0425, 0.045, 0.0465, 0.048]
Ss = []
for r in rs:
    s = solve_hjb(m, r)
    Ss.append(asset_supply(s, stationary_density(s)))
    print(f"  r = {r:.4f}: S = {Ss[-1]:8.4f}")

eq, seconds = timed(solve_equilibrium, m)
print(f"\nEquilibrium by bisection: r* = {eq.r:.5f}, S(r*) = {eq.S:.1e}, {len(eq.history)} steps, {seconds:.2f} seconds")
g = eq.g
print(f"  share with low income {eq.sol.da * np.sum(g[:, 0]):.3f} (λ2/(λ1+λ2) = {m.lam[1] / sum(m.lam):.3f}); "
      f"share at the borrowing limit {eq.sol.da * np.sum(g[0, :]):.4f}")

print("\nThe density from A'g = 0 against 20,000 simulated households (T = 200, Δt = 0.01)")
a_sim, j_sim = simulate_households(eq.sol, m, N=20_000, T=200.0, dt=0.01)
cdf = np.cumsum(eq.sol.da * (g[:, 0] + g[:, 1]))
print(f"  mean wealth: simulated {np.mean(a_sim):.4f}, A'g = 0 {eq.S:.4f}")
for q in (0.1, 0.25, 0.5, 0.75, 0.9):
    print(f"  {100 * q:2.0f}% quantile: simulated {np.quantile(a_sim, q):7.4f}, A'g = 0 {eq.sol.a[np.argmax(cdf >= q)]:7.4f}")

print("\nThe answer moves with the grid (first-order upwind scheme)")
for I in (250, 500, 1000, 2000, 4000):
    e, seconds = timed(solve_equilibrium, Huggett(I=I))
    print(f"  I = {I:4d}, Δa = {e.sol.da:.5f}: r* = {e.r:.5f}, mass at -ϕ {e.sol.da * np.sum(e.g[0, :]):.4f}, "
          f"{seconds:.2f} seconds")

# the distribution moved forward in time from wealth spread evenly on [0.2, 0.3]
dt = 0.5
g0 = np.zeros(g.shape)
g0[(0.2 <= eq.sol.a) & (eq.sol.a <= 0.3), :] = 1.0
g0 /= eq.sol.da * np.sum(g0)
path = kf_path(eq.sol, g0, dt=dt, steps=400)
print(f"\nForward equation from wealth in [0.2, 0.3]: after t = 200, max |g - stationary| = "
      f"{np.max(np.abs(path[-1] - g)):.1e}, mass {eq.sol.da * np.sum(path[-1]):.6f}")

save_figure(plot_policies(eq.sol), outdir / "huggett_policies.png")
save_figure(plot_density(eq.sol, g, a_sim, j_sim), outdir / "huggett_density.png")
save_figure(plot_asset_supply(rs, Ss, eq, m.rho), outdir / "huggett_supply.png")
save_figure(plot_kf_path(eq.sol, path, dt, g), outdir / "huggett_kf_path.png")
save_figure(plot_convergence([("h = 1000", solve_hjb(m, eq.r).history), ("h = 10", solve_hjb(m, eq.r, h=10.0).history)]),
            outdir / "huggett_convergence.png")
print("\nwrote huggett_policies.png, huggett_density.png, huggett_supply.png, huggett_kf_path.png, "
      "huggett_convergence.png to output/")
