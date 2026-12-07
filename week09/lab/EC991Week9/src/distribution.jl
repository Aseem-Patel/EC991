# >>> stationary_density
"""
    stationary_density(sol)

The stationary distribution from the Kolmogorov forward equation on the grid,
A' g = 0 (lecture, Part 5). A' g = 0 has a one-dimensional set of solutions,
since every row of A sums to zero; one equation is replaced by the condition
that the density integrates to one, Δa Σ_i Σ_j g_j(a_i) = 1. Returns g, I x 2
(I x J with J income points), column j the density of wealth among households
with income y_j.
"""
function stationary_density(sol::HJBSolution)
    M = sparse(transpose(sol.A))
    n = size(M, 1)
    M[1, :] .= sol.Δa                  # the normalisation in place of equation 1
    b = zeros(n)
    b[1] = 1.0
    g = M \ b
    return reshape(g, length(sol.a), :)
end
# <<< stationary_density

# >>> kf_step
"""
    kf_step(g, A, Δt)

One step of the time-dependent forward equation, dg/dt = A' g, by the implicit
method: (I - Δt A') g^{n+1} = g^n. Mass is kept, since A' sums to zero down
each column, and the density stays non-negative for any Δt.
"""
function kf_step(g, A, Δt)
    gnew = (I - Δt * sparse(transpose(A))) \ vec(g)
    return reshape(gnew, size(g))
end
# <<< kf_step

# >>> kf_path
"""
    kf_path(sol, g0; Δt = 1.0, steps = 100)

The density moved forward from g0 for `steps` steps of length Δt with the
saving policy and the income switches of sol held fixed. Returns the vector of
densities, g0 first.
"""
function kf_path(sol::HJBSolution, g0; Δt = 1.0, steps = 100)
    path = [copy(g0)]
    for _ in 1:steps
        push!(path, kf_step(path[end], sol.A, Δt))
    end
    return path
end
# <<< kf_path

# >>> simulate_households
"""
    simulate_households(sol, m; N = 10_000, T = 200.0, Δt = 0.05, seed = 1)

The same economy by simulation: N households, each starting at a = 0 in a random
income state, follow the saving policy and switch income at Poisson rates,

    a(t + Δt) = a(t) + s_j(a(t)) Δt,   income leaves y_j with probability λ_j Δt,

with a kept in [-ϕ, amax]. Between grid points a_k and a_{k+1}, saving is read
the upwind way, as in the matrix A: a household moving down uses s_j(a_{k+1}),
one moving up uses s_j(a_k). So a household near the borrowing limit reaches it,
and stays there while its income is low, since s_1(-ϕ) = 0.
Returns wealth and income state at date T, one entry per household.
"""
function simulate_households(sol::HJBSolution, m::Huggett; N = 10_000, T = 200.0, Δt = 0.05, seed = 1)
    rng = Xoshiro(seed)
    a_grid, Δa = sol.a, sol.Δa
    function s(x, j)
        k = clamp(floor(Int, (x - a_grid[1]) / Δa) + 1, 1, length(a_grid) - 1)
        down, up = sol.s[k+1, j], sol.s[k, j]
        return down < 0 ? down : (up > 0 ? up : 0.0)
    end
    a = zeros(N)
    j = rand(rng, 1:2, N)
    for _ in 1:round(Int, T / Δt), n in 1:N
        a[n] = clamp(a[n] + s(a[n], j[n]) * Δt, -m.ϕ, m.amax)
        rand(rng) < m.λ[j[n]] * Δt && (j[n] = 3 - j[n])
    end
    return a, j
end
# <<< simulate_households
