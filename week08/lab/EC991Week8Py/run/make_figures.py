# EC991 Week 8: the code guide's figures, from the package's own functions, as PNGs in
# output/ (drawn by run/plotting.py):
#   week08_code_guide_jacobian.png      columns of J^{A,r}
#   week08_code_guide_transition.png    the MIT shock, three ways
#   week08_code_guide_nonlinear.png     linear against non-linear
#   week08_code_guide_hjb.png           V, c and s, explicit and implicit
#   week08_code_guide_convergence.png   the HJB residual at each iteration
#   week08_code_guide_path.png          capital over time
# Run from the package folder:
#   python run/make_figures.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ec991week8 import *
from plotting import *

outdir = Path(__file__).resolve().parents[1] / "output"
outdir.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(outdir / f"week08_code_guide_{name}.png")


# Part A
ss = solve_steady_state(Economy())
T = 300
Z = mit_shock_path(T)
J = ssj_jacobians(ss, T)
save(plot_jacobian_columns(J.JAr), "jacobian")
sh, nw = solve_shooting(ss, Z), solve_newton(ss, Z, J)
dK = linear_irf(J, np.log(Z))
save(plot_transitions(ss, Z, sh.K, nw.K, dK), "transition")
shocks = [(eps, solve_newton(ss, mit_shock_path(T, eps=eps), J).K) for eps in (0.01, 0.05, 0.10)]
save(plot_linear_vs_nonlinear(ss, shocks, dK / 0.01), "nonlinear")

# Part B
m = Growth()
ex, im = hjb_explicit(m), hjb_implicit(m)
save(plot_hjb_solution(ex, im, m), "hjb")
save(plot_convergence([("explicit", ex.history), ("implicit", im.history)], xscale="log"), "convergence")
save(plot_capital_paths(im, m), "path")
print(f"wrote the code guide's figures to {outdir}")
