# EC991 Week 10, Part A: one product line (Aghion and Howitt 1992). Solves the lecture's
# economy, then checks each formula against simulated histories: the value of an
# innovation, the incumbent's survival, the two growth rates and the planner's welfare.
# Writes five graphs to this folder:
#   ah_return.png     the return to research R(z) and z*
#   ah_waiting.png    waiting times and the incumbent's survival
#   ah_growth.png     log output on a few histories and across many
#   ah_welfare.png    lifetime utility U(z): formula and simulation
#   ah_planner.png    the market's and the planner's research against γ
# Run from the package folder:
#   julia --project=. run/aghion_howitt.jl
using EC991Week10, Printf, Statistics, Random
include("plotting.jl")

m = AghionHowitt()
@printf("Aghion-Howitt: L = %.0f, α = %.1f, γ = %.1f, λ = %.3f, ρ = %.2f\n", m.L, m.α, m.γ, m.λ, m.ρ)

println("\nPricing with w = 100: monopoly price, limit price, price charged")
for (α, γ) in ((0.5, 1.1), (0.5, 1.5), (m.α, m.γ))
    e = AghionHowitt(; α, γ)
    @printf("  α = %.1f, γ = %.1f: %6.1f  %6.1f  %6.1f  (%s)\n", α, γ, monopoly_price(e, 100), limit_price(e, 100),
            markup(e) * 100, is_drastic(e) ? "drastic" : "non-drastic")
end

println("\nThe return to research relative to the wage, R(z)")
for z in 0:10:40
    @printf("  z = %2d: R = %.2f\n", z, research_return(m, z))
end
zstar = research_employment(m)
zbis, history = solve_research(m)
@printf("  z* = %.4f by the formula, %.4f by bisection in %d steps\n", zstar, zbis, length(history))

s = static_equilibrium(m, 1.0, m.L - zstar)
V = innovation_value(m.γ * s.π, m.ρ, m.λ * zstar)
@printf("\nAt A = 1 and y = %.0f: p = %.4f, w = %.4f, π = %.4f, Y = %.3f\n", m.L - zstar, s.p, s.w, s.π, s.Y)
@printf("  the next blueprint is worth V = γ π / (ρ + λ z*) = %.3f, and λ V = %.4f = w\n", V, m.λ * V)

println("\nThe value of an innovation by simulation: π = 100, ρ = 0.05, displacement rate 0.10")
d = discounted_profits(100, 0.05, 0.10)
@printf("  average of %d histories %.1f (standard error %.1f); formula %.1f\n", length(d), mean(d),
        std(d) / sqrt(length(d)), innovation_value(100, 0.05, 0.10))

rate = m.λ * zstar
rng = Xoshiro(1)
T = [waiting_time(rate, rng) for _ in 1:100_000]
@printf("\nTime as the incumbent, rate λ z* = %.2f: mean %.1f years (1/rate = %.0f)\n", rate, mean(T), 1 / rate)
for s in (10, 50, 100)
    @printf("  still the incumbent after %3d years: %.3f simulated, %.3f = exp(-rate × s)\n", s, mean(T .> s), exp(-rate * s))
end

println("\nGrowth over 100 years across 100,000 histories")
N = innovation_counts(rate, 100.0; paths = 100_000)
@printf("  innovations: mean %.3f, variance %.3f (λ z* t = %.0f)\n", mean(N), var(N), rate * 100)
@printf("  mean of log Y: %.4f per year; formula λ z* log γ = %.4f\n", mean(N) * log(m.γ) / 100, growth_rate(m))
@printf("  log of mean Y: %.4f per year; formula λ z* (γ - 1) = %.4f\n", log(mean(m.γ .^ N)) / 100,
        expected_output_growth(m, zstar))

println("\nThe scale effect")
for L in (80.0, 100.0)
    e = AghionHowitt(; L)
    @printf("  L = %3.0f: z* = %.0f, research share %.1f%%, growth %.2f%% per year\n", L, research_employment(e),
            100 * research_employment(e) / L, 100 * growth_rate(e))
end

println("\nThe planner: U(z) by the formula and by simulation (20,000 histories)")
for z in (0.0, 20.0, 50.0, 70.0)
    U = discounted_consumption(m, z)
    @printf("  z = %2.0f: formula %.2f, simulated %.2f (standard error %.2f)\n", z, welfare(m, z), mean(U),
            std(U) / sqrt(length(U)))
end
zsp = planner_research(m)
@printf("  market z* = %.0f, planner %.0f; U(planner)/U(market) = %.3f\n", zstar, zsp, welfare(m, zsp) / welfare(m, zstar))
e = AghionHowitt(γ = 1.375)
@printf("  with γ = 1.375: market z* = %.2f, planner %.2f\n", research_employment(e), planner_research(e))

save_figure(plot_research_return(m), "ah_return.png")
save_figure(plot_waiting_times(rate), "ah_waiting.png")
save_figure(plot_growth_paths(m), "ah_growth.png")
save_figure(plot_welfare(m), "ah_welfare.png")
save_figure(plot_private_social(m), "ah_planner.png")
println("\nwrote ah_return.png, ah_waiting.png, ah_growth.png, ah_welfare.png, ah_planner.png")
