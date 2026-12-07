# >>> asset_supply
"""
    asset_supply(sol, g)

S(r) = ∫ a g_1(a) da + ∫ a g_2(a) da, on the grid Δa Σ_i a_i (g_1(a_i) + g_2(a_i)):
the bonds households want to hold at interest rate r. In equilibrium S(r) = 0,
since bonds are in zero net supply.
"""
asset_supply(sol::HJBSolution, g) = sol.Δa * sum(sol.a .* (g[:, 1] .+ g[:, 2]))
# <<< asset_supply

# >>> Equilibrium
"""
The stationary equilibrium: the interest rate r, the household solution at r,
the density g, asset supply S(r) (zero up to the tolerance), and the bisection
history of (r, S(r)) pairs.
"""
struct Equilibrium
    r::Float64
    sol::HJBSolution
    g::Matrix{Float64}
    S::Float64
    history::Vector{Tuple{Float64,Float64}}
end
# <<< Equilibrium

# >>> solve_equilibrium
"""
    solve_equilibrium(m; rmin = 0.0, rmax = 0.049, tol = 1e-6, maxiter = 60)

The bisection method of the lecture: at the midpoint r of [rmin, rmax], solve
the HJB equation, the stationary density and S(r); raise r when S(r) < 0
(households want to borrow on net), lower it when S(r) > 0. Each HJB solve
starts from the previous solution. Stops when |S(r)| < tol. rmax stays below
ρ: at r = ρ households would save without limit.
"""
function solve_equilibrium(m::Huggett; rmin = 0.0, rmax = 0.049, tol = 1e-6, maxiter = 60)
    lo, hi = rmin, rmax
    V = nothing
    history = Tuple{Float64,Float64}[]
    local sol, g, S, r
    for _ in 1:maxiter
        r = (lo + hi) / 2
        sol = solve_hjb(m, r; V0 = V)
        g = stationary_density(sol)
        S = asset_supply(sol, g)
        push!(history, (r, S))
        abs(S) < tol && break
        S < 0 ? (lo = r) : (hi = r)
        V = sol.V
    end
    return Equilibrium(r, sol, g, S, history)
end
# <<< solve_equilibrium
