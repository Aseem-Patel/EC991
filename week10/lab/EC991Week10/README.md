# EC991Week10

Julia code for the week 10 lab: growth through creative destruction. Part A is the lecture's economy with one product line (Aghion and Howitt 1992): prices, wages and profits given the technology, the value of an innovation, research employment from occupational choice by formula and by bisection, the two growth rates, and the planner's allocation. Innovations are simulated as Poisson arrivals with exact waiting times, and each formula of the lecture is checked against simulated histories. Part B has a unit mass of product lines owned by firms (Klette and Kortum 2004): the balanced growth path in closed form, the firm's Bellman equation on a grid of sizes, the firm-size distribution from a linear system, firms followed one by one, and a whole economy of product lines simulated one innovation at a time. `src/EC991Week10.jl` lists the files.

Layout: `src/` holds the models and simulators and never plots, prints or times; `run/` holds scripts that call them, time them, print results and draw figures; `test/` checks the code against known answers; `../week10_klette_kortum.html` derives the model of Part B and is to be read first; `../week10_lab.jl` is the notebook, and `../week10_code_guide.html` reads each file against the slides.

From this folder:

```
julia --project=. -e "using Pkg; Pkg.instantiate()"   # once
julia --project=. run/aghion_howitt.jl                # Part A: the lecture's numbers, formulas against simulation
julia --project=. run/klette_kortum.jl                # Part B: the balanced growth path, firms, the economy of lines
julia --project=. run/make_figures.jl                 # the figures into ../
julia --project=. -e "using Pkg; Pkg.test()"          # the checks
```

Or from the REPL, started with `julia --project=.` in this folder:

```julia
using EC991Week10
m = AghionHowitt()                                    # Part A
research_employment(m)                                # z* = 20
growth_rate(m)                                        # λ z* log γ
N = innovation_counts(m.λ * 20, 100.0)                # innovations in 100 years on 10,000 histories
k = KletteKortum()                                    # Part B
b = solve_bgp(k)
S = simulate_firms(b.z, b.x; n0 = 1, T = 50)          # 10,000 entrants followed for 50 years
e = simulate_economy(k, b; J = 10_000, T = 300)       # an economy of 10,000 product lines
size_shares(e.lines, 5), firm_shares(b.z, b.z_e, 5)
```

Part A defaults, with time in years: L = 100, α = 0.6, γ = 1.5, λ = 0.001, ρ = 0.06, the lecture's example. They give z* = 20, a displacement rate of 0.02 per year, expected log growth of 0.81% per year and a planner's allocation of 70.

Part B defaults, with time in years: L = 1, γ = 1.25, ρ = 0.05, ζ = 20, η = 2, ψ = 2. They give z = 0.05, z_e = 0.035, x = 0.085 and growth of 1.90% per year. The quality step is written γ > 1 in both parts: an innovation multiplies quality by γ.
