# EC991 Week 8, Part B: the neoclassical growth model's HJB equation, solved by the
# explicit and the implicit finite difference methods. Times both on grids of
# different sizes, checks they reach the same solution, and shows the explicit
# method failing when its step is too large. Writes three graphs to this folder:
#   hjb_solution.png       V, c and s, both methods
#   hjb_convergence.png    the HJB residual at each iteration
#   hjb_capital_path.png   capital over time, from below and above k*
# Run from the package folder:
#   julia --project=. run/hjb_growth.jl
using EC991Week8, Printf, LinearAlgebra
include("plotting.jl")

# compile once on a small grid, so the timings are run time only
hjb_explicit(Growth(I = 50)); hjb_implicit(Growth(I = 50))

m = Growth()
@printf("Growth model: γ = %.0f, α = %.1f, δ = %.2f, ρ = %.2f; k* = %.4f\n", m.γ, m.α, m.δ, m.ρ,
        steady_state_capital(m))

println("\nExplicit against implicit (stop when the largest |HJB residual| < 1e-6)")
println("     I   explicit: h          iterations  seconds   implicit: h   iterations  seconds   max|V_ex - V_im|")
for I in (250, 500, 1000, 2000)
    mI = Growth(; I)
    t_ex = @elapsed ex = hjb_explicit(mI)
    t_im = @elapsed im = hjb_implicit(mI)
    @printf("  %4d   %10.2e  %10d  %8.3f   %10.0f  %10d  %8.4f   %.1e\n", I, ex.h, ex.iterations, t_ex,
            im.h, im.iterations, t_im, maximum(abs, ex.V - im.V))
end

println("\nThe explicit step must be small (I = $(m.I))")
h0 = cfl_step(m)
for f in (1, 3, 5)
    sol = hjb_explicit(m; h = f * h0)
    @printf("  h = %d × %.2e: %s after %d iterations\n", f, h0, sol.converged ? "converged" : "blew up", sol.iterations)
end

println("\nThe implicit step can be large")
for h in (1.0, 10.0, 100.0, 1000.0)
    @printf("  h = %6.0f: %3d iterations\n", h, hjb_implicit(m; h).iterations)
end

ex, im = hjb_explicit(m), hjb_implicit(m)
k̄ = steady_state_capital(m)
i = argmin(abs.(im.k .- k̄))
@printf("\nAt the grid point nearest k*: s = %.1e, c = %.5f = F(k*) - δk* = %.5f\n", im.s[i], im.c[i],
        m.A * im.k[i]^m.α - m.δ * im.k[i])

savefig(plot_hjb_solution(ex, im, m), "hjb_solution.png")
savefig(plot_convergence([("explicit", ex.history), ("implicit", im.history)]; xscale = :log10),
        "hjb_convergence.png")
savefig(plot_capital_paths(im, m), "hjb_capital_path.png")
println("\nwrote hjb_solution.png, hjb_convergence.png, hjb_capital_path.png")
