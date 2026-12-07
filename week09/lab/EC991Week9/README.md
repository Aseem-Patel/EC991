# EC991Week9

Julia code for the week 9 lab: heterogeneous agents in continuous time. Part A simulates randomness in continuous time: any diffusion dx = μ(x) dt + σ(x) dW by the Euler-Maruyama scheme, Brownian motion (which fans out) and the Ornstein-Uhlenbeck process (which settles), Ornstein-Uhlenbeck's exact step, the Poisson count, and an income state that switches at Poisson rates. Each simulator is checked against the means and variances of the lecture. Part B solves the Huggett model in continuous time: the household's HJB equation with two income states by the upwind scheme and the implicit method, the stationary distribution from A'g = 0, the distribution moved forward in time, and the equilibrium interest rate by bisection. Simulated households check the distribution. A last section lets income follow an Ornstein-Uhlenbeck diffusion on a grid instead of two states, with saving and the density drawn as surfaces. `src/EC991Week9.jl` lists the files.

Layout: `src/` holds the model and solvers and never plots, prints or times; `run/` holds scripts that call them, time them, print results and draw figures; `test/` checks the code against known answers; `../week09_lab.jl` is the notebook, and `../week09_code_guide.html` reads each file against the slides.

From this folder:

```
julia --project=. -e "using Pkg; Pkg.instantiate()"   # once
julia --project=. run/diffusions.jl                   # Part A: simulated moments against the formulas
julia --project=. run/huggett.jl                      # Part B: S(r), r*, the density against simulation, grid sizes
julia --project=. run/make_figures.jl                 # the figures into ../
julia --project=. -e "using Pkg; Pkg.test()"          # the checks
```

Or from the REPL, started with `julia --project=.` in this folder:

```julia
using EC991Week9
t, X = simulate(ornstein_uhlenbeck(θ = 0.5), 3.0; T = 10, paths = 1000)   # Part A
t, j = two_state_path(1.2, 1.2; T = 100)
m = Huggett()                                                             # Part B
sol = solve_hjb(m, 0.03)
g = stationary_density(sol)
asset_supply(sol, g)
eq = solve_equilibrium(m)
eq.r
```

Part A defaults: simulations run to T = 10 with period Δt = 0.01; Ornstein-Uhlenbeck examples use θ = 0.5, σ = 1, x̄ = 0, so the stationary variance is σ²/(2θ) = 1.

Part B defaults: γ = 2, ρ = 0.05, income y = (0.1, 0.2), switching rates λ = (1.2, 1.2), borrowing limit ϕ = 0.15; 1,000 wealth points equally spaced on [−ϕ, 1]. The implicit step is h = 1,000 and the HJB solver stops when the largest |residual| is below 10⁻⁶; the bisection searches r in [0, 0.049] and stops when |S(r)| < 10⁻⁶.
