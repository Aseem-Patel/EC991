# >>> IncomeDiffusion
"""
    IncomeDiffusion(; γ, ρ, z̄, θ, σ, zmin, zmax, J, ϕ, amax, I)

Households as in `Huggett`, but income z follows an Ornstein-Uhlenbeck diffusion
instead of switching between two values (lecture, a continuum of income types):

    dz = θ (z̄ - z) dt + σ dW,

kept in [zmin, zmax] by reflecting barriers. The HJB equation gains the terms of
the income diffusion,

    ρ V(a, z) = max_c u(c) + V_a (z + r a - c) + V_z θ (z̄ - z) + (σ²/2) V_zz.

Defaults: γ = 2, ρ = 0.05, z̄ = 1, θ = 0.3, σ = 0.1, income grid of J = 40 points
on [0.5, 1.5] (about four stationary standard deviations either side of z̄);
wealth grid of I = 100 points on [-ϕ, amax] with ϕ = 0 and amax = 5.
"""
Base.@kwdef struct IncomeDiffusion <: Households
    γ::Float64 = 2.0
    ρ::Float64 = 0.05
    z̄::Float64 = 1.0
    θ::Float64 = 0.3
    σ::Float64 = 0.1
    zmin::Float64 = 0.5
    zmax::Float64 = 1.5
    J::Int = 40
    ϕ::Float64 = 0.0
    amax::Float64 = 5.0
    I::Int = 100
end
# <<< IncomeDiffusion

"""
    income_grid(m::IncomeDiffusion)

J equally spaced income points z_1 = zmin, ..., z_J = zmax.
"""
income_grid(m::IncomeDiffusion) = collect(range(m.zmin, m.zmax; length = m.J))

# >>> income_generator
"""
    income_generator(m)

The J x J matrix Λ of the income diffusion: (Λ V)_j approximates
μ(z_j) V_z + (σ²/2) V_zz at income point j, with μ(z) = θ (z̄ - z).
The drift uses the upwind difference (forward where μ > 0, backward where
μ < 0); the second derivative uses the three-point difference

    V_zz ≈ (V_{j+1} - 2 V_j + V_{j-1}) / Δz².

So row j has a rate of moving down one point, -min(μ_j, 0)/Δz + σ²/(2Δz²),
a rate of moving up one point, max(μ_j, 0)/Δz + σ²/(2Δz²), and minus their sum
on the diagonal. The reflecting barriers, V_z = 0 at zmin and zmax, remove the
move below z_1 and the move above z_J. Every row sums to zero.

With two income points and the rates λ_1, λ_2 in place of these, Λ is the
2 x 2 matrix [-λ_1 λ_1; λ_2 -λ_2] of the Huggett model.
"""
function income_generator(m::IncomeDiffusion)
    z = income_grid(m)
    Δz = z[2] - z[1]
    μ = m.θ .* (m.z̄ .- z)
    down = -min.(μ, 0) ./ Δz .+ m.σ^2 / (2Δz^2)
    up = max.(μ, 0) ./ Δz .+ m.σ^2 / (2Δz^2)
    down[1] = 0.0                                    # reflecting barrier at zmin
    up[end] = 0.0                                    # reflecting barrier at zmax
    return spdiagm(-1 => down[2:end], 0 => -(down .+ up), 1 => up[1:end-1])
end
# <<< income_generator

# >>> transition_matrix_diffusion
"""
    transition_matrix(p, Δa, m::IncomeDiffusion)

A = drift + income moves, now (IJ) x (IJ). Stack V income point by income point,
V = (V_1, ..., V_J), each V_j the I values at income z_j. The saving terms are J
blocks on the diagonal, as before. The income terms are Λ ⊗ I_I: income moves
to a neighbouring point, holding wealth fixed, so they sit I entries away from
the diagonal on either side.
"""
transition_matrix(p, Δa, m::IncomeDiffusion) = drift_matrix(p, Δa) + kron(income_generator(m), sparse(1.0I, m.I, m.I))
# <<< transition_matrix_diffusion

"""
    income_density(m)

The stationary distribution of income alone on the grid, from Λ' π = 0 with
Σ_j π_j = 1: the probability of each income point.
"""
function income_density(m::IncomeDiffusion)
    M = sparse(transpose(income_generator(m)))
    M[1, :] .= 1.0
    b = zeros(m.J)
    b[1] = 1.0
    return M \ b
end
