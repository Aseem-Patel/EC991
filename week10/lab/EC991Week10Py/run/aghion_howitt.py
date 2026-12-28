# EC991 Week 10, Part A: one product line (Aghion and Howitt 1992). Solves the lecture's
# economy, then checks each formula against simulated histories: the value of an
# innovation, the incumbent's survival, the two growth rates and the planner's welfare.
# Writes five graphs to output/:
#   ah_return.png     the return to research R(z) and z*
#   ah_waiting.png    waiting times and the incumbent's survival
#   ah_growth.png     log output on a few histories and across many
#   ah_welfare.png    lifetime utility U(z): formula and simulation
#   ah_planner.png    the market's and the planner's research against gamma
# Run from the package folder:  python run/aghion_howitt.py
import matplotlib

matplotlib.use("Agg")             # draw without opening a window
from plotting import *

m = AghionHowitt()
print(f"Aghion-Howitt: L = {m.L:.0f}, α = {m.alpha:.1f}, γ = {m.gamma:.1f}, λ = {m.lam:.3f}, ρ = {m.rho:.2f}")

print("\nPricing with w = 100: monopoly price, limit price, price charged")
for alpha, gamma in ((0.5, 1.1), (0.5, 1.5), (m.alpha, m.gamma)):
    e = AghionHowitt(alpha=alpha, gamma=gamma)
    print(f"  α = {alpha:.1f}, γ = {gamma:.1f}: {monopoly_price(e, 100):6.1f}  {limit_price(e, 100):6.1f}  "
          f"{markup(e) * 100:6.1f}  ({'drastic' if is_drastic(e) else 'non-drastic'})")

print("\nThe return to research relative to the wage, R(z)")
for z in range(0, 41, 10):
    print(f"  z = {z:2d}: R = {research_return(m, z):.2f}")
zstar = research_employment(m)
zbis, history = solve_research(m)
print(f"  z* = {zstar:.4f} by the formula, {zbis:.4f} by bisection in {len(history)} steps")

s = static_equilibrium(m, 1.0, m.L - zstar)
V = innovation_value(m.gamma * s.pi, m.rho, m.lam * zstar)
print(f"\nAt A = 1 and y = {m.L - zstar:.0f}: p = {s.p:.4f}, w = {s.w:.4f}, π = {s.pi:.4f}, Y = {s.Y:.3f}")
print(f"  the next blueprint is worth V = γ π / (ρ + λ z*) = {V:.3f}, and λ V = {m.lam * V:.4f} = w")

print("\nThe value of an innovation by simulation: π = 100, ρ = 0.05, displacement rate 0.10")
d = discounted_profits(100, 0.05, 0.10)
print(f"  average of {len(d)} histories {d.mean():.1f} (standard error {d.std(ddof=1) / np.sqrt(len(d)):.1f}); "
      f"formula {innovation_value(100, 0.05, 0.10):.1f}")

rate = m.lam * zstar
T = waiting_times(rate, 100_000, np.random.default_rng(1))
print(f"\nTime as the incumbent, rate λ z* = {rate:.2f}: mean {T.mean():.1f} years (1/rate = {1 / rate:.0f})")
for s in (10, 50, 100):
    print(f"  still the incumbent after {s:3d} years: {np.mean(T > s):.3f} simulated, {np.exp(-rate * s):.3f} = exp(-rate × s)")

print("\nGrowth over 100 years across 100,000 histories")
N = innovation_counts(rate, 100.0, paths=100_000)
print(f"  innovations: mean {N.mean():.3f}, variance {N.var(ddof=1):.3f} (λ z* t = {rate * 100:.0f})")
print(f"  mean of log Y: {N.mean() * np.log(m.gamma) / 100:.4f} per year; formula λ z* log γ = {growth_rate(m):.4f}")
print(f"  log of mean Y: {np.log(np.mean(m.gamma**N)) / 100:.4f} per year; "
      f"formula λ z* (γ - 1) = {expected_output_growth(m, zstar):.4f}")

print("\nThe scale effect")
for L in (80.0, 100.0):
    e = AghionHowitt(L=L)
    print(f"  L = {L:3.0f}: z* = {research_employment(e):.0f}, research share {100 * research_employment(e) / L:.1f}%, "
          f"growth {100 * growth_rate(e):.2f}% per year")

print("\nThe planner: U(z) by the formula and by simulation (20,000 histories)")
for z in (0.0, 20.0, 50.0, 70.0):
    U = discounted_consumption(m, z)
    print(f"  z = {z:2.0f}: formula {welfare(m, z):.2f}, simulated {U.mean():.2f} "
          f"(standard error {U.std(ddof=1) / np.sqrt(len(U)):.2f})")
zsp = planner_research(m)
print(f"  market z* = {zstar:.0f}, planner {zsp:.0f}; U(planner)/U(market) = {welfare(m, zsp) / welfare(m, zstar):.3f}")
e = AghionHowitt(gamma=1.375)
print(f"  with γ = 1.375: market z* = {research_employment(e):.2f}, planner {planner_research(e):.2f}")

save_figure(plot_research_return(m), "ah_return.png")
save_figure(plot_waiting_times(rate), "ah_waiting.png")
save_figure(plot_growth_paths(m), "ah_growth.png")
save_figure(plot_welfare(m), "ah_welfare.png")
save_figure(plot_private_social(m), "ah_planner.png")
print("\nwrote ah_return.png, ah_waiting.png, ah_growth.png, ah_welfare.png, ah_planner.png to output/")
