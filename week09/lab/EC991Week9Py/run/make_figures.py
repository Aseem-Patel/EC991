# EC991 Week 9: the code guide's figures, from the package's own functions, as PNGs in
# output/ (drawn by run/plotting.py):
#   week09_code_guide_rw_limit.png    a random walk with shorter and shorter periods
#   week09_code_guide_bm_ou.png       Brownian motion and Ornstein-Uhlenbeck
#   week09_code_guide_ou_variance.png Euler-Maruyama against the exact step
#   week09_code_guide_poisson.png     a Poisson count and a two-state income process
#   week09_code_guide_policies.png    consumption and saving
#   week09_code_guide_density.png     the stationary density against simulated households
#   week09_code_guide_supply.png      asset supply S(r)
#   week09_code_guide_kf_path.png     the density moved forward in time
#   week09_code_guide_surfaces.png    saving and density with income that follows a diffusion
# Run from the package folder:
#   python run/make_figures.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ec991week9 import *
from plotting import *

outdir = Path(__file__).resolve().parents[1] / "output"
outdir.mkdir(exist_ok=True)


def out(name):
    return outdir / f"week09_code_guide_{name}.png"


# Part A
save_figure(plot_random_walk_limit(), out("rw_limit"))
save_figure(plot_bm_and_ou(), out("bm_ou"))
save_figure(plot_ou_variance(), out("ou_variance"))
save_figure(plot_poisson(), out("poisson"))

# Part B
m = Huggett()
eq = solve_equilibrium(m)
save_figure(plot_policies(eq.sol), out("policies"))
a_sim, j_sim = simulate_households(eq.sol, m, N=20_000, T=200.0, dt=0.01)
save_figure(plot_density(eq.sol, eq.g, a_sim, j_sim), out("density"))
rs = [0.0, 0.01, 0.02, 0.025, 0.03, 0.035, 0.0375, 0.04, 0.0425, 0.045, 0.0465, 0.048]
sols = [solve_hjb(m, r) for r in rs]
save_figure(plot_asset_supply(rs, [asset_supply(s, stationary_density(s)) for s in sols], eq, m.rho), out("supply"))
g0 = np.zeros(eq.g.shape)
g0[(0.2 <= eq.sol.a) & (eq.sol.a <= 0.3), :] = 1.0
g0 /= eq.sol.da * np.sum(g0)
save_figure(plot_kf_path(eq.sol, kf_path(eq.sol, g0, dt=0.5, steps=100), 0.5, eq.g), out("kf_path"))
md = IncomeDiffusion()
sol_d = solve_hjb(md, 0.04)
save_figure(plot_surfaces(sol_d, stationary_density(sol_d), income_grid(md)), out("surfaces"))
print(f"wrote the code guide's figures to {outdir}")
