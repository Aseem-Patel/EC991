# EC991 Week 7, Part A: the Krusell-Smith economy of lecture slides 28 to 33, step by
# step. Prints the forecasting rule at every iteration of the algorithm (slides 23 and 24),
# then the lecture's tables: the law of motion and its accuracy (slides 35 and 36), the
# wealth distribution (slide 43) and the aggregate time series (slide 44). Writes
# three graphs to output/:
#   ks_aggregate_rule.png     K' against K, by aggregate state       (slide 37)
#   ks_individual_rules.png   a' against a, by employment and state  (slide 38)
#   ks_simulation.png         400 quarters of K and Y
# Run from the package folder:
#   python run/solve_krusell_smith.py
import time

from plotting import *

eco = KSEconomy()
s = ks_setup(eco)
print(f"Krusell-Smith: β = {eco.beta}, γ = {eco.gamma}, α = {eco.alpha}, δ = {eco.delta}, Z = {eco.Z.tolist()}, y = {eco.y.tolist()}")
print(f"labour N(Z_l) = {s.N[0]:.4f}, N(Z_h) = {s.N[1]:.4f}; representative-agent K = {s.K_ra:.3f}")
print("\nP(y', Z' | y, Z), states (y_l, Z_l), (y_h, Z_l), (y_l, Z_h), (y_h, Z_h):")
for row in joint_transition(eco):
    print("   " + "".join(f"{x:8.5f}" for x in row))

print("\n  iter   θ_0(Z_l)  θ_1(Z_l)   θ_0(Z_h)  θ_1(Z_h)   distance")


def show_step(n, theta, d):
    print(f"  {n:4d}   {theta[0, 0]:8.5f}  {theta[1, 0]:8.5f}   {theta[0, 1]:8.5f}  {theta[1, 1]:8.5f}   {d:.2e}")


t0 = time.perf_counter()
eq = solve_krusell_smith(eco, callback=show_step)
print(f"converged in {len(eq.history)} iterations, {time.perf_counter() - t0:.0f} s")

print("\nLaw of motion (slides 35 and 36)")
for z, name in ((1, "Z = Z_h"), (0, "Z = Z_l")):
    print(f"  {name}:  log K' = {eq.theta[0, z]:.4f} + {eq.theta[1, z]:.4f} log K    R² = {eq.R2[z]:.7f}   σ = {100 * eq.sigma[z]:.5f}%")
fe = forecast_errors(eq)
print(f"  the rule alone, iterated over the whole sample: mean error {fe.dynamic_mean:.3f}%, max {fe.dynamic_max:.3f}%")
print(f"  the rule alone, {fe.horizon} quarters (25 years) ahead:  mean error {fe.horizon_mean:.3f}%, max {fe.horizon_max:.3f}%")
K_sim = eq.K[eco.T_burn:]
print(f"  simulated K in [{K_sim.min():.3f}, {K_sim.max():.3f}], inside the K grid [{s.Kgrid[0]:.3f}, {s.Kgrid[-1]:.3f}]")

w = wealth_stats(eq)
print("\nWealth distribution (slide 43), at the end of the simulation")
print("  top 1%   top 5%  top 10%  top 20%  top 30%   at a = 0    Gini")
print(f"  {w.top1:5.1f}    {w.top5:5.1f}    {w.top10:5.1f}    {w.top20:5.1f}    {w.top30:5.1f}     {w.at_limit:6.3f}    {w.gini:.3f}")

b = business_cycle_stats(eq)
print("\nAggregate time series (slide 44)")
print("  Mean(K)   corr(C, Y)   s.d.(I)   corr(Y, Y_-4)")
print(f"  {b.mean_K:7.3f}   {b.corr_CY:8.3f}    {b.sd_I:7.4f}   {b.corr_YY4:9.3f}")

plot_aggregate_rule(eq).savefig(outdir / "ks_aggregate_rule.png")
plot_individual_rules(eq).savefig(outdir / "ks_individual_rules.png")
plot_ks_simulation(eq).savefig(outdir / "ks_simulation.png")
print("\nwrote ks_aggregate_rule.png, ks_individual_rules.png, ks_simulation.png to output/")
