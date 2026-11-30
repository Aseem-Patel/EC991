# >>> household_backward
"""
    household_backward(R, w, ss)

The households, backwards in time, for given paths of the gross return R_t and
the wage w_t, t = 1, ..., T. After T prices are back at the steady state, so
the policy at T + 1 is the steady state's. For t = T, ..., 1, one EGM step gives
the policy at t from the policy at t + 1, with today's prices and tomorrow's
return (week 7). Returns the policies c[:, :, t] and apol[:, :, t].
"""
function household_backward(R, w, ss::SteadyState)
    (; β, γ, τ) = ss.eco
    (; y, P, N, a) = ss.s
    T = length(R)
    c = zeros(length(a), length(y), T)
    apol = similar(c)
    # tomorrow at T: the steady state
    c′, R′ = ss.c, 1 + ss.r
    for t in T:-1:1
        @views egm_backward!(c[:, :, t], apol[:, :, t], c′, R′, R[t], income(w[t], τ, y, N), a, P, β, γ)
        c′, R′ = view(c, :, :, t), R[t]
    end
    return (; c, apol)
end
# <<< household_backward

# >>> household_forward
"""
    household_forward(apol, ss)

The distribution, forwards in time: λ_1 is the steady state's, and
λ_{t+1} = Q_t' λ_t moves assets by each date's policy (Young's lottery), then
income by P. Returns the capital households bring into each date,
A_t = Σ a λ_t for t = 1, ..., T, and the distributions.
"""
function household_forward(apol, ss::SteadyState)
    (; P, a) = ss.s
    T = size(apol, 3)
    λ = zeros(size(apol))
    λ[:, :, 1] .= ss.λ
    μ = similar(ss.λ)
    for t in 1:T-1
        @views move_assets!(μ, λ[:, :, t], apol[:, :, t], a)
        @views mul!(λ[:, :, t+1], μ, P)
    end
    A = [sum(a .* view(λ, :, :, t)) for t in 1:T]
    return A, λ
end
# <<< household_forward

# >>> household_block
"""
    household_block(R, w, ss)

The household block of the lecture's directed acyclic graph: prices in, assets
out. Paths of R_t and w_t give the path A_t of the capital households bring
into each date. A_1 is fixed by the initial distribution.
"""
household_block(R, w, ss::SteadyState) = first(household_forward(household_backward(R, w, ss).apol, ss))
# <<< household_block

# >>> price_paths
"""
    price_paths(K, Z, ss)

The firm block: r_t = α Z_t (K_t/N)^(α-1) - δ and w_t = (1-α) Z_t (K_t/N)^α at
every date. Returns the paths of R_t = 1 + r_t and w_t.
"""
function price_paths(K, Z, ss::SteadyState)
    (; α, δ) = ss.eco
    pr = prices.(Z, K, ss.s.N, α, δ)
    return first.(pr), last.(pr)
end
# <<< price_paths

# >>> market_clearing
"""
    market_clearing(K, Z, ss)

The lecture's H(Z, K) = A(Z, K) - K: the firm block, then the household block,
then the gap between the capital households bring into each date and the
capital the path K assumed. A transition is a path K with H = 0.
"""
function market_clearing(K, Z, ss::SteadyState)
    R, w = price_paths(K, Z, ss)
    return household_block(R, w, ss) .- K
end
# <<< market_clearing

# >>> solve_shooting
"""
    solve_shooting(ss, Z; ω = 0.2, tol = 1e-8, maxiter = 2_000)

Week 7's method. Guess the path K (the steady state at every date), compute
A(Z, K), and move the guess part of the way towards it,
K ← K + ω (A - K) = ω A + (1 - ω) K, until max_t |A_t - K_t| < tol. Each
iteration is one pass of households backwards and the distribution forwards.
Returns the path, the number of iterations and the distance at each one.
"""
function solve_shooting(ss::SteadyState, Z; ω = 0.2, tol = 1e-8, maxiter = 2_000)
    K = fill(ss.Ea, length(Z))
    history = Float64[]
    for n in 1:maxiter
        H = market_clearing(K, Z, ss)
        push!(history, maximum(abs, H))
        history[end] < tol && return (; K, iterations = n, history)
        K .+= ω .* H
    end
    error("the shooting algorithm did not converge in $maxiter iterations")
end
# <<< solve_shooting

# >>> mit_shock_path
"""
    mit_shock_path(T; ε = 0.01, ρ_Z = 0.9)

Week 7's MIT shock: log Z_1 = ε, then log Z_t = ρ_Z log Z_{t-1}.
"""
mit_shock_path(T; ε = 0.01, ρ_Z = 0.9) = exp.(ε .* ρ_Z .^ (0:T-1))
# <<< mit_shock_path
