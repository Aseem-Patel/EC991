# EC991 Week 8: the code guide's figures, from the package's own functions, as PNGs in
# Week-8/Tutorial/ (drawn with Plots, run/plotting.jl):
#   week08_code_guide_jacobian.png      columns of J^{A,r}
#   week08_code_guide_transition.png    the MIT shock, three ways
#   week08_code_guide_nonlinear.png     linear against non-linear
#   week08_code_guide_hjb.png           V, c and s, explicit and implicit
#   week08_code_guide_convergence.png   the HJB residual at each iteration
#   week08_code_guide_path.png          capital over time
# Run from the package folder:
#   julia --project=. run/make_figures.jl
using EC991Week8, LinearAlgebra
BLAS.set_num_threads(1)     # small matrices: threads only add overhead
include("plotting.jl")

tutdir = normpath(joinpath(@__DIR__, "..", ".."))
out(name) = joinpath(tutdir, "week08_code_guide_$name.png")

# Part A
ss = solve_steady_state(Economy())
T = 300
Z = mit_shock_path(T)
J = ssj_jacobians(ss, T)
savefig(plot_jacobian_columns(J.JAr), out("jacobian"))
sh, nw = solve_shooting(ss, Z), solve_newton(ss, Z, J)
dK = linear_irf(J, log.(Z))
savefig(plot_transitions(ss, Z, sh.K, nw.K, dK), out("transition"))
shocks = [(ε, solve_newton(ss, mit_shock_path(T; ε), J).K) for ε in (0.01, 0.05, 0.10)]
savefig(plot_linear_vs_nonlinear(ss, shocks, dK ./ 0.01), out("nonlinear"))

# Part B
m = Growth()
ex, im = hjb_explicit(m), hjb_implicit(m)
savefig(plot_hjb_solution(ex, im, m), out("hjb"))
savefig(plot_convergence([("explicit", ex.history), ("implicit", im.history)]; xscale = :log10), out("convergence"))
savefig(plot_capital_paths(im, m), out("path"))
println("wrote the code guide's figures to $tutdir")
