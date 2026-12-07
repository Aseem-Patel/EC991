# EC991 Week 9, Part A: simulating randomness in continuous time. Checks each simulator
# against what the lecture says it should give, then writes four graphs to this folder:
#   diffusion_rw_limit.png     a random walk with shorter and shorter periods
#   diffusion_bm_ou.png        Brownian motion fans out, Ornstein-Uhlenbeck settles
#   diffusion_ou_variance.png  Euler-Maruyama against the exact step
#   diffusion_poisson.png      a Poisson count and a two-state income process
# Run from the package folder:
#   julia --project=. run/diffusions.jl
using EC991Week9, Printf, Statistics
include("plotting.jl")

paths = 10_000

println("Brownian motion: Var W(t) = t")
t, W = simulate(brownian_motion(), 0.0; T = 4.0, Δt = 0.01, paths)
for s in (1.0, 2.0, 4.0)
    k = round(Int, s / 0.01) + 1
    @printf("  t = %.0f: mean %6.3f (0), variance %.3f (%.0f)\n", s, mean(W[k, :]), var(W[k, :]), s)
end

θ, σ, x0 = 0.5, 1.0, 3.0
println("\nOrnstein-Uhlenbeck, θ = $θ, σ = $σ, x(0) = $x0: mean and variance against the formulas")
println("    t     mean   formula   variance   formula")
t, X = simulate(ornstein_uhlenbeck(; θ, σ), x0; T = 10.0, Δt = 0.01, paths)
for s in (0.5, 1.0, 2.0, 5.0, 10.0)
    k = round(Int, s / 0.01) + 1
    @printf("  %4.1f   %6.3f   %6.3f    %6.3f    %6.3f\n", s, mean(X[k, :]), ou_mean(x0, s; θ), var(X[k, :]),
            ou_variance(s; θ, σ))
end
@printf("  stationary variance σ²/(2θ) = %.3f\n", σ^2 / (2θ))

println("\nThe Euler-Maruyama error grows with the period Δt (variance at t = 10)")
for Δt in (0.01, 0.1, 0.5, 1.0)
    _, Xe = simulate(ornstein_uhlenbeck(; θ, σ), x0; T = 10.0, Δt, paths)
    _, Xx = simulate_ou_exact(x0; θ, σ, T = 10.0, Δt, paths)
    @printf("  Δt = %4.2f: Euler-Maruyama %.3f, exact step %.3f, formula %.3f\n", Δt, var(Xe[end, :]),
            var(Xx[end, :]), ou_variance(10.0; θ, σ))
end

λ = 0.5
t, N = poisson_count(λ; T = 10.0, paths)
@printf("\nPoisson count, λ = %.1f: N(10) has mean %.3f and variance %.3f (λt = %.1f)\n", λ, mean(N[end, :]),
        var(N[end, :]), λ * 10)

for (λ1, λ2) in ((1.2, 1.2), (0.5, 1.5))
    _, j = two_state_path(λ1, λ2; T = 10_000.0)
    s1, s2 = time_shares(j)
    @printf("Two states, λ1 = %.1f, λ2 = %.1f: time shares %.3f, %.3f (λ2/(λ1+λ2) = %.3f)\n", λ1, λ2, s1, s2,
            λ2 / (λ1 + λ2))
end

save_figure(plot_random_walk_limit(), "diffusion_rw_limit.png")
save_figure(plot_bm_and_ou(), "diffusion_bm_ou.png")
save_figure(plot_ou_variance(), "diffusion_ou_variance.png")
save_figure(plot_poisson(), "diffusion_poisson.png")
println("\nwrote diffusion_rw_limit.png, diffusion_bm_ou.png, diffusion_ou_variance.png, diffusion_poisson.png")
