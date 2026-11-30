# EC991 Week 8, Part A: the sequence-space Jacobian on week 7's Aiyagari economy.
# Builds the household Jacobians directly and by the fake news algorithm and compares
# them; then solves week 7's MIT shock three ways (shooting, the linear response,
# quasi-Newton) and times each. Writes three graphs to this folder:
#   ssj_jacobian.png      columns of J^{A,r}
#   ssj_transition.png    the MIT shock, three ways
#   ssj_nonlinear.png     linear against non-linear for larger shocks
# Run from the package folder:
#   julia --project=. run/ssj.jl          # T = 300; the direct Jacobian takes a while
#   julia --project=. run/ssj.jl 100      # any other horizon T
using EC991Week8, Printf, LinearAlgebra
BLAS.set_num_threads(1)     # small matrices: threads only add overhead
include("plotting.jl")

T = isempty(ARGS) ? 300 : parse(Int, ARGS[1])

ss = solve_steady_state(Economy())
@printf("Steady state (week 7's economy): r = %.6f, w = %.5f, K = %.5f\n", ss.r, ss.w, ss.K)

# compile everything once on a short horizon, so the timings below are run time only
let Z = mit_shock_path(10), J = ssj_jacobians(ss, 10; method = :direct)
    ssj_jacobians(ss, 10); linear_irf(J, log.(Z)); solve_newton(ss, Z, J); solve_shooting(ss, Z)
end

println("\nThe household Jacobian J^{A,r}, T = $T")
t_direct = @elapsed J_direct = jacobian_direct(ss, T; input = :r)
t_fake = @elapsed J_fake = jacobian_fake_news(ss, T; input = :r)
@printf("  direct (T runs of the household block): %8.3f s\n", t_direct)
@printf("  fake news (one backward pass):          %8.3f s\n", t_fake)
@printf("  largest difference %.1e, largest entry %.1f\n", maximum(abs, J_direct - J_fake), maximum(abs, J_fake))

println("\nThe MIT shock: ε = 0.01, ρ_Z = 0.9")
Z = mit_shock_path(T)
t_jac = @elapsed J = ssj_jacobians(ss, T)
t_lin = @elapsed dK = linear_irf(J, log.(Z))      # first order: dZ_t = log Z_t
t_newton = @elapsed nw = solve_newton(ss, Z, J)
t_shoot = @elapsed sh = solve_shooting(ss, Z)
println("  method                       iterations    seconds")
@printf("  shooting (week 7, ω = 0.2)   %10d   %8.3f\n", sh.iterations, t_shoot)
@printf("  Jacobians H_K and H_Z                 -   %8.3f\n", t_jac)
@printf("  linear response                       -   %8.3f\n", t_lin)
@printf("  quasi-Newton                 %10d   %8.3f\n", nw.iterations, t_newton)
@printf("  quasi-Newton - shooting: %.1e;  linear - quasi-Newton: %.1e (peak response %.1e)\n",
        maximum(abs, nw.K - sh.K), maximum(abs, ss.Ea .+ dK - nw.K), maximum(nw.K .- ss.Ea))

println("\nLarger shocks: the same Jacobian, no new computation")
shocks = []
for ε in (0.01, 0.05, 0.10)
    Zε = mit_shock_path(T; ε)
    nwε = solve_newton(ss, Zε, J)
    dKε = linear_irf(J, log.(Zε))
    @printf("  ε = %.2f: quasi-Newton in %d iterations; linear error %.1f%% of the peak\n", ε, nwε.iterations,
            100 * maximum(abs, ss.Ea .+ dKε - nwε.K) / maximum(nwε.K .- ss.Ea))
    push!(shocks, (ε, nwε.K))
end

savefig(plot_jacobian_columns(J_fake), "ssj_jacobian.png")
savefig(plot_transitions(ss, Z, sh.K, nw.K, dK), "ssj_transition.png")
savefig(plot_linear_vs_nonlinear(ss, shocks, linear_irf(J, log.(Z)) ./ 0.01), "ssj_nonlinear.png")
println("\nwrote ssj_jacobian.png, ssj_transition.png, ssj_nonlinear.png")
