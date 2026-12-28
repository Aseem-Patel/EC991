# EC991 Week 7: the figures of the lecture, from the package's own functions, as PNGs in
# output/ (drawn by run/plotting.py):
#   week07_aggregate.png    K' against K               (lecture slide 37)
#   week07_individual.png   a' against a               (slide 38)
#   week07_irf.png          the MIT shock              (slide 52)
#   week07_tax.png          the labour tax reform      (slide 55)
#   week07_bkm.png          adding up responses        (slide 67)
# Run from the package folder:
#   python run/make_figures.py
from plotting import *

# Part A
eq = solve_krusell_smith(KSEconomy())
plot_aggregate_rule(eq).savefig(outdir / "week07_aggregate.png")
plot_individual_rules(eq).savefig(outdir / "week07_individual.png")

# Part B
ss = solve_steady_state(Economy())
tr = mit_shock(ss)
plot_irf(tr).savefig(outdir / "week07_irf.png")
tr_tax = tax_reform(ss, solve_steady_state(Economy(tau=0.2)))
plot_tax(tr_tax).savefig(outdir / "week07_tax.png")
Y_bar = ss.K**ss.eco.alpha * ss.s.N ** (1 - ss.eco.alpha)
eps = 0.01 * np.random.default_rng(7).standard_normal(200)
K = 100 * bkm_simulate(impulse_response(tr.K, ss.K, 0.01), eps) / ss.K
Y = 100 * bkm_simulate(impulse_response(tr.Y, Y_bar, 0.01), eps) / Y_bar
plot_bkm(K, Y).savefig(outdir / "week07_bkm.png")
print(f"wrote the figures to {outdir}")
