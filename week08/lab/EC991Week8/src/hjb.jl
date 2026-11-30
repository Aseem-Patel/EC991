# >>> Growth
"""
    Growth(; γ, α, δ, ρ, A, I, kmin_share, kmax_share)

The neoclassical growth model in continuous time (lecture, Part 2):

    ρ V(k) = max_c u(c) + V'(k) (F(k) - δ k - c),

with u(c) = c^(1-γ)/(1-γ) and F(k) = A k^α. Defaults: γ = 2, α = 0.3,
δ = 0.05, ρ = 0.05, A = 1. The capital grid has I points, equally spaced
between kmin_share and kmax_share times the steady state k*.
"""
Base.@kwdef struct Growth
    γ::Float64 = 2.0
    α::Float64 = 0.3
    δ::Float64 = 0.05
    ρ::Float64 = 0.05
    A::Float64 = 1.0
    I::Int = 1000
    kmin_share::Float64 = 0.001
    kmax_share::Float64 = 2.0
end
# <<< Growth

# >>> steady_state_capital
"""
    steady_state_capital(m)

Where saving is zero and consumption is flat: F'(k*) = ρ + δ, so
k* = (α A / (ρ + δ))^(1/(1-α)).
"""
steady_state_capital(m::Growth) = (m.α * m.A / (m.ρ + m.δ))^(1 / (1 - m.α))
# <<< steady_state_capital

# >>> capital_grid
"""
    capital_grid(m)

I equally spaced points k_1, ..., k_I with step Δk.
"""
function capital_grid(m::Growth)
    k̄ = steady_state_capital(m)
    k = collect(range(m.kmin_share * k̄, m.kmax_share * k̄; length = m.I))
    return k, k[2] - k[1]
end
# <<< capital_grid

utility(c, γ) = c^(1 - γ) / (1 - γ)

# >>> upwind
"""
    upwind(V, k, Δk, m)

The upwind scheme. The forward and backward differences of V,

    V'_{i,F} = (V_{i+1} - V_i)/Δk,    V'_{i,B} = (V_i - V_{i-1})/Δk,

each give consumption from the first-order condition u'(c) = V', c = (V')^(-1/γ),
and saving s = F(k) - δ k - c. Use the forward difference where saving is
positive, the backward one where it is negative, and zero saving otherwise.
At the two ends of the grid the missing difference is replaced by zero saving,
which keeps k on the grid. A difference below 10^(-10) is raised to it, since
c = (V')^(-1/γ) needs V' > 0. Returns consumption c, saving s, the upwind
derivative dV and the indicators of forward (iF) and backward (iB) points.
"""
function upwind(V, k, Δk, m::Growth)
    (; γ, α, δ, A) = m
    I = length(k)
    y = A .* k .^ α .- δ .* k          # net output: consumption at zero saving
    dVF, dVB = similar(V), similar(V)
    dVF[1:I-1] .= diff(V) ./ Δk
    dVB[2:I] .= diff(V) ./ Δk
    dVF[I] = y[I]^(-γ)
    dVB[1] = y[1]^(-γ)
    # V' > 0 in the solution; a guess can break that, and c = (V')^(-1/γ) needs it
    dVF .= max.(dVF, 1e-10)
    dVB .= max.(dVB, 1e-10)
    sF = y .- dVF .^ (-1 / γ)
    sB = y .- dVB .^ (-1 / γ)
    sF[I], sB[1] = 0.0, 0.0             # exactly zero, not a rounding error away
    iF = sF .> 0
    iB = (sB .< 0) .& .!iF
    dV0 = y .^ (-γ)
    dV = ifelse.(iF, dVF, ifelse.(iB, dVB, dV0))
    c = dV .^ (-1 / γ)
    return (; c, s = y .- c, dV, sF, sB, iF, iB)
end
# <<< upwind

# >>> hjb_residual
"""
    hjb_residual(V, k, Δk, m)

How far V is from solving the HJB equation at each grid point:

    R_i = u(c_i) + V'(k_i) s_i - ρ V_i,

model-implied ρV minus the current guess of ρV, with the upwind policy.
"""
function hjb_residual(V, k, Δk, m::Growth)
    p = upwind(V, k, Δk, m)
    return utility.(p.c, m.γ) .+ p.dV .* p.s .- m.ρ .* V, p
end
# <<< hjb_residual

# >>> initial_guess
"""
    initial_guess(k, m)

The value of keeping capital where it is for ever, consuming net output:
V_i^0 = u(F(k_i) - δ k_i) / ρ.
"""
initial_guess(k, m::Growth) = utility.(m.A .* k .^ m.α .- m.δ .* k, m.γ) ./ m.ρ
# <<< initial_guess

# >>> HJBSolution
"""
A solution of the HJB equation on the grid: capital k, the value V, consumption
c and saving s, the number of iterations, the largest |residual| at each one,
the step size h, and whether the method converged.
"""
struct HJBSolution
    k::Vector{Float64}
    V::Vector{Float64}
    c::Vector{Float64}
    s::Vector{Float64}
    iterations::Int
    history::Vector{Float64}
    h::Float64
    converged::Bool
end
# <<< HJBSolution

# >>> cfl_step
"""
    cfl_step(m; safety = 0.9)

A step size for the explicit method that respects the CFL condition,
h ≤ Δk / max_i |s_i|, with the saving of the initial guess and a safety factor.
"""
function cfl_step(m::Growth; safety = 0.9)
    k, Δk = capital_grid(m)
    p = upwind(initial_guess(k, m), k, Δk, m)
    return safety * Δk / maximum(abs, p.s)
end
# <<< cfl_step

# >>> hjb_explicit
"""
    hjb_explicit(m; h = cfl_step(m), tol = 1e-6, maxiter = 1_000_000)

The explicit method. From the guess V^0, at each iteration n:

  1. the policy from V^n, by the upwind scheme
  2. the HJB residual R_i^n = u(c_i^n) + (V^n)'(k_i) s_i^n - ρ V_i^n
  3. the update V_i^{n+1} = V_i^n + h R_i^n

until max_i |R_i^n| < tol. Stops early, unconverged, if the residual explodes
(above 10^10, or not finite): the sign that h is too large.
"""
function hjb_explicit(m::Growth; h = cfl_step(m), tol = 1e-6, maxiter = 1_000_000)
    k, Δk = capital_grid(m)
    V = initial_guess(k, m)
    history = Float64[]
    for n in 1:maxiter
        R, p = hjb_residual(V, k, Δk, m)
        d = maximum(abs, R)
        push!(history, d)
        if d < tol || !isfinite(d) || d > 1e10
            return HJBSolution(k, V, p.c, p.s, n, history, h, d < tol)
        end
        V .+= h .* R
    end
    R, p = hjb_residual(V, k, Δk, m)
    return HJBSolution(k, V, p.c, p.s, maxiter, history, h, false)
end
# <<< hjb_explicit

# >>> drift_matrix
"""
    drift_matrix(p, Δk)

The sparse matrix A with (A V)_i = V'(k_i) s_i under the upwind scheme. Row i has
X_i = -min(s_{i,B}, 0)/Δk below the diagonal, Z_i = max(s_{i,F}, 0)/Δk above,
and Y_i = -X_i - Z_i on it, so every row sums to zero.
"""
function drift_matrix(p, Δk)
    X = -min.(p.sB, 0) .* p.iB ./ Δk
    Z = max.(p.sF, 0) .* p.iF ./ Δk
    Y = -X .- Z
    I = length(Y)
    return spdiagm(-1 => X[2:I], 0 => Y, 1 => Z[1:I-1])
end
# <<< drift_matrix

# >>> hjb_implicit
"""
    hjb_implicit(m; h = 1_000.0, tol = 1e-6, maxiter = 1_000)

The implicit method. From the guess V^0, at each iteration n:

  1. the policy from V^n: the utility vector u^n and the drift matrix A^n
  2. hold them fixed and use the new values on the right of the HJB update,
     (V^{n+1} - V^n)/h = u^n + A^n V^{n+1} - ρ V^{n+1}
  3. solve [(ρ + 1/h) I - A^n] V^{n+1} = u^n + V^n / h for all new values at once

until the HJB residual of V^n is below tol everywhere.
"""
function hjb_implicit(m::Growth; h = 1_000.0, tol = 1e-6, maxiter = 1_000)
    k, Δk = capital_grid(m)
    V = initial_guess(k, m)
    history = Float64[]
    for n in 1:maxiter
        R, p = hjb_residual(V, k, Δk, m)
        d = maximum(abs, R)
        push!(history, d)
        d < tol && return HJBSolution(k, V, p.c, p.s, n, history, h, true)
        A = drift_matrix(p, Δk)
        B = (m.ρ + 1 / h) * I - A
        V = B \ (utility.(p.c, m.γ) .+ V ./ h)
    end
    R, p = hjb_residual(V, k, Δk, m)
    return HJBSolution(k, V, p.c, p.s, maxiter, history, h, false)
end
# <<< hjb_implicit

# >>> capital_path
"""
    capital_path(sol, k0; t_max = 100.0, dt = 0.05)

The path of capital from k0 under the saving policy, dk/dt = s(k), with s
interpolated linearly between grid points and Euler steps of length dt.
"""
function capital_path(sol::HJBSolution, k0; t_max = 100.0, dt = 0.05)
    s = LinearInterp(sol.k, sol.s)
    t = collect(0.0:dt:t_max)
    k = similar(t)
    k[1] = k0
    for n in 2:length(t)
        k[n] = k[n-1] + dt * s(k[n-1])
    end
    return t, k
end
# <<< capital_path
