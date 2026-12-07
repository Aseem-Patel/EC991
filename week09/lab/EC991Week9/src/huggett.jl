"""
Households who save in a bond and face idiosyncratic income risk: `Huggett`, with
two income states that switch at Poisson rates, and `IncomeDiffusion`, with income
that follows a diffusion on a grid (income_diffusion.jl). Both have the fields γ,
ρ, ϕ, amax and I, and a method `income_grid`.
"""
abstract type Households end

# >>> Huggett
"""
    Huggett(; γ, ρ, y, λ, ϕ, amax, I)

Households in continuous time (lecture, Part 5): wealth a and income y,

    max E_0 ∫ e^(-ρt) u(c_t) dt   s.t.   da_t = (y_t + r a_t - c_t) dt,   a_t ≥ -ϕ,

with u(c) = c^(1-γ)/(1-γ) and income y_t ∈ {y_1, y_2}, which leaves y_1 at rate
λ_1 and y_2 at rate λ_2. Bonds are in zero net supply. Defaults: γ = 2,
ρ = 0.05, y = (0.1, 0.2), λ = (1.2, 1.2), borrowing limit ϕ = 0.15; the wealth
grid has I = 1000 equally spaced points on [-ϕ, amax] with amax = 1.
"""
Base.@kwdef struct Huggett <: Households
    γ::Float64 = 2.0
    ρ::Float64 = 0.05
    y::NTuple{2,Float64} = (0.1, 0.2)
    λ::NTuple{2,Float64} = (1.2, 1.2)
    ϕ::Float64 = 0.15
    amax::Float64 = 1.0
    I::Int = 1000
end
# <<< Huggett

income_grid(m::Huggett) = collect(m.y)

# >>> asset_grid
"""
    asset_grid(m)

I equally spaced wealth points a_1 = -ϕ, ..., a_I = amax, and the step Δa.
"""
function asset_grid(m::Households)
    a = collect(range(-m.ϕ, m.amax; length = m.I))
    return a, a[2] - a[1]
end
# <<< asset_grid

utility(c, γ) = c^(1 - γ) / (1 - γ)

# >>> upwind
"""
    upwind(V, a, Δa, r, m)

The upwind scheme for both income states at once; V is I x 2, column j the
value in state y_j. The forward and backward differences of V,

    V'_{i,F} = (V_{i+1} - V_i)/Δa,    V'_{i,B} = (V_i - V_{i-1})/Δa,

each give consumption from u'(c) = V', c = (V')^(-1/γ), and saving
s = y_j + r a - c. Use the forward difference where saving is positive, the
backward one where it is negative, and zero saving otherwise.

The two ends of the grid need a value for the missing difference:

  - at a_1 = -ϕ, the borrowing limit: V'_{1,B} = u'(y_j - r ϕ), the boundary
    condition of the lecture. It makes s_{1,B} = 0, so no one saves below -ϕ
  - at a_I = amax: V'_{I,F} = u'(y_j + r amax), zero saving, so no one leaves
    the grid. With amax large it never binds

Returns consumption c, saving s, the upwind derivative dV, the two savings sF,
sB, and the indicators of forward (iF) and backward (iB) points, all I x 2.
"""
function upwind(V, a, Δa, r, m::Households)
    (; γ) = m
    I, y = length(a), income_grid(m)
    yy = [y[j] + r * a[i] for i in 1:I, j in eachindex(y)]   # income: consumption at zero saving
    dVF, dVB = similar(V), similar(V)
    dVF[1:I-1, :] .= diff(V; dims = 1) ./ Δa
    dVB[2:I, :] .= diff(V; dims = 1) ./ Δa
    dVF[I, :] .= yy[I, :] .^ (-γ)
    dVB[1, :] .= yy[1, :] .^ (-γ)                      # the borrowing limit
    dVF .= max.(dVF, 1e-10)                            # c = (V')^(-1/γ) needs V' > 0
    dVB .= max.(dVB, 1e-10)
    sF = yy .- dVF .^ (-1 / γ)
    sB = yy .- dVB .^ (-1 / γ)
    sF[I, :] .= 0.0                                    # exactly zero, not a rounding error away
    sB[1, :] .= 0.0
    iF = sF .> 0
    iB = (sB .< 0) .& .!iF
    dV = ifelse.(iF, dVF, ifelse.(iB, dVB, yy .^ (-γ)))
    c = dV .^ (-1 / γ)
    return (; c, s = yy .- c, dV, sF, sB, iF, iB)
end
# <<< upwind

# >>> drift_matrix
"""
    drift_matrix(p, Δa)

The 2I x 2I matrix of the saving terms: (A V) at grid point i in state j is
V'(a_i) s_j(a_i) under the upwind scheme. Within each state, row i has
X_i = -min(s_{i,B}, 0)/Δa below the diagonal, Z_i = max(s_{i,F}, 0)/Δa above,
and -X_i - Z_i on it. The two states are stacked, state 1 first.
"""
function drift_matrix(p, Δa)
    I = size(p.s, 1)
    blocks = map(1:size(p.s, 2)) do j
        X = -min.(p.sB[:, j], 0) .* p.iB[:, j] ./ Δa
        Z = max.(p.sF[:, j], 0) .* p.iF[:, j] ./ Δa
        spdiagm(-1 => X[2:I], 0 => -X .- Z, 1 => Z[1:I-1])
    end
    return blockdiag(blocks...)
end
# <<< drift_matrix

# >>> switching_matrix
"""
    switching_matrix(m)

The 2I x 2I matrix of the income switches, the Poisson terms λ_j (V_k - V_j):

    [ -λ_1 I    λ_1 I ]
    [  λ_2 I   -λ_2 I ]

It links each wealth point in state 1 to the same wealth point in state 2,
I entries away from the diagonal.
"""
function switching_matrix(m::Huggett)
    Id = sparse(1.0I, m.I, m.I)
    λ1, λ2 = m.λ
    return [-λ1*Id λ1*Id; λ2*Id -λ2*Id]
end
# <<< switching_matrix

# >>> transition_matrix
"""
    transition_matrix(p, Δa, m)

A = drift + switching: the discretised HJB is ρ V = u + A V. Every row sums to
zero, its off-diagonal entries are rates of moving to another point, and its
transpose moves the distribution (distribution.jl).
"""
transition_matrix(p, Δa, m::Huggett) = drift_matrix(p, Δa) + switching_matrix(m)
# <<< transition_matrix

# >>> hjb_residual
"""
    hjb_residual(V, a, Δa, r, m)

How far V is from solving the HJB equation at each grid point and state:

    R = u(c) + V' s + λ_j (V_k - V_j) - ρ V,

with the upwind policy. Returns R (I x 2), the policy and the matrix A.
"""
function hjb_residual(V, a, Δa, r, m::Households)
    p = upwind(V, a, Δa, r, m)
    A = transition_matrix(p, Δa, m)
    R = utility.(p.c, m.γ) .+ reshape(A * vec(V), size(V)) .- m.ρ .* V
    return R, p, A
end
# <<< hjb_residual

# >>> initial_guess
"""
    initial_guess(a, r, m)

The value of consuming income for ever: V_j^0(a) = u(y_j + r a) / ρ.
"""
initial_guess(a, r, m::Households) = [utility(y + r * x, m.γ) / m.ρ for x in a, y in income_grid(m)]
# <<< initial_guess

# >>> HJBSolution
"""
A solution of the HJB equation at interest rate r: the grid a, the value V,
consumption c and saving s (each I x 2, column j for income y_j), the matrix A
at the solution, the number of iterations, the largest |residual| at each one,
and whether the method converged.
"""
struct HJBSolution
    r::Float64
    a::Vector{Float64}
    Δa::Float64
    V::Matrix{Float64}
    c::Matrix{Float64}
    s::Matrix{Float64}
    A::SparseMatrixCSC{Float64,Int}
    iterations::Int
    history::Vector{Float64}
    converged::Bool
end
# <<< HJBSolution

# >>> solve_hjb
"""
    solve_hjb(m, r; V0 = nothing, h = 1_000.0, tol = 1e-6, maxiter = 500)

The implicit method of week 8 with two income states. From the guess V^0 (or
V0, for example the solution at a nearby r), at each iteration n:

  1. the policy from V^n: the utility vector u^n and the matrix A^n
  2. solve [(ρ + 1/h) I - A^n] V^{n+1} = u^n + V^n / h for all 2I values at once

until the HJB residual of V^n is below tol everywhere.
"""
function solve_hjb(m::Households, r; V0 = nothing, h = 1_000.0, tol = 1e-6, maxiter = 500)
    a, Δa = asset_grid(m)
    V = V0 === nothing ? initial_guess(a, r, m) : copy(V0)
    history = Float64[]
    for n in 1:maxiter
        R, p, A = hjb_residual(V, a, Δa, r, m)
        d = maximum(abs, R)
        push!(history, d)
        d < tol && return HJBSolution(r, a, Δa, V, p.c, p.s, A, n, history, true)
        B = (m.ρ + 1 / h) * I - A
        V = reshape(B \ (vec(utility.(p.c, m.γ)) .+ vec(V) ./ h), size(V))
    end
    R, p, A = hjb_residual(V, a, Δa, r, m)
    return HJBSolution(r, a, Δa, V, p.c, p.s, A, maxiter, history, false)
end
# <<< solve_hjb
