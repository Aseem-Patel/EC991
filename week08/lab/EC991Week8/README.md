# EC991Week8

Julia code for the week 8 lab: sequence-space Jacobians and continuous-time methods. Part A takes week 7's Aiyagari economy and its MIT shock and solves the transition with the sequence-space Jacobian. The household Jacobians are built two ways, directly (one run of the household block per date) and by the fake news algorithm (one backward pass), and the transition is found three ways: week 7's shooting algorithm, the linear response −H_K⁻¹ H_Z dZ, and a quasi-Newton method that uses the steady state's Jacobian at every step. Part B solves the neoclassical growth model's HJB equation on a grid with the upwind scheme, by the explicit and by the implicit method. `src/EC991Week8.jl` lists the files.

Layout: `src/` holds the model and solvers and never plots, prints or times; `run/` holds scripts that call them, time them, print results and draw figures; `test/` checks the code against known answers; `../week08_lab.jl` is the notebook, and `../week08_code_guide.html` reads each file against the slides.

From this folder:

```
julia --project=. -e "using Pkg; Pkg.instantiate()"   # once
julia --project=. run/ssj.jl                          # Part A: Jacobians, then the MIT shock three ways, timed
julia --project=. run/ssj.jl 100                      # the same with a shorter horizon T
julia --project=. run/hjb_growth.jl                   # Part B: explicit against implicit, timed, on four grids
julia --project=. run/make_figures.jl                 # the figures into ../
julia --project=. -e "using Pkg; Pkg.test()"          # the checks
```

Or from the REPL, started with `julia --project=.` in this folder:

```julia
using EC991Week8
ss = solve_steady_state(Economy())         # Part A
J = ssj_jacobians(ss, 300)
Z = mit_shock_path(300)
dK = linear_irf(J, log.(Z))
nw = solve_newton(ss, Z, J)
m = Growth()                               # Part B
ex, im = hjb_explicit(m), hjb_implicit(m)
ex.iterations, im.iterations
```

Part A defaults: week 7's economy (β = 0.96, γ = 2, ϕ = 0, α = 0.33, δ = 0.05; 7-state Rouwenhorst with ρ = 0.9, σ = 0.1; 300 asset points on [0, 250]), annual. The MIT shock is log Z_1 = 0.01, dying out at ρ_Z = 0.9; transitions last T = 300 years; shooting dampens with ω = 0.2; both solvers stop when max_t |A_t − K_t| < 10⁻⁸.

Part B defaults: γ = 2, α = 0.3, δ = 0.05, ρ = 0.05, A = 1; 1,000 capital points equally spaced from 0.001 k* to 2 k*. The explicit step h is 0.9 Δk / max |s| at the initial guess (the CFL condition); the implicit step is h = 1,000. Both stop when the largest |HJB residual| is below 10⁻⁶.
