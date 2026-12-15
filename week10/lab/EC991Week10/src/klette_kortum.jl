# >>> KletteKortum
"""
    KletteKortum(; L = 1, γ = 1.25, ρ = 0.05, ζ = 20, η = 2, ψ = 2)

Klette and Kortum (2004): a unit mass of product lines, and firms that own
several of them. Time is in years.

    L   labour, used in production and in research
    γ   quality step: an innovation on a line multiplies its productivity by γ
    ρ   rate of time preference; with log utility r - g = ρ
    ζ   a firm with n lines needs ζ n z^η researchers to innovate at rate n z
    η   curvature of that research cost, η > 1
    ψ   researchers needed per entrant per year: an entry rate z_e needs ψ z_e

Every line has sales Y. Its producer charges the limit price γ w / A, keeps
the share π = 1 - 1/γ of sales as profit and employs 1/(γ ω) workers, where
ω = w / Y is the wage relative to output.
"""
Base.@kwdef struct KletteKortum
    L::Float64 = 1.0
    γ::Float64 = 1.25
    ρ::Float64 = 0.05
    ζ::Float64 = 20.0
    η::Float64 = 2.0
    ψ::Float64 = 2.0
end
# <<< KletteKortum

# >>> profit_share
"""
    profit_share(m)

π = 1 - 1/γ: profit on one line as a share of its sales. The price is γ times
marginal cost, so cost is the share 1/γ of sales.
"""
profit_share(m::KletteKortum) = 1 - 1 / m.γ
# <<< profit_share

# >>> incumbent_intensity
"""
    incumbent_intensity(m, v, ω)

The innovation rate per line an incumbent chooses when one more line is worth
v (relative to output) and the wage is ω (relative to output). It maximises
z v - ζ ω z^η, so

    v = ζ ω η z^(η-1)    ⟹    z = (v / (ζ ω η))^(1/(η-1)).

The number of lines n does not enter.
"""
incumbent_intensity(m::KletteKortum, v, ω) = (max(v, 0.0) / (m.ζ * ω * m.η))^(1 / (m.η - 1))
# <<< incumbent_intensity

# >>> BGP
"""
The balanced growth path: the wage ω and the value of a line v, both relative
to output; the innovation rate per line of incumbents z, the entry rate z_e,
the rate x = z + z_e at which a line changes hands, and the growth rate
g = x log γ. `labour` is the split of L between production, incumbents'
research and entrants' research.
"""
struct BGP
    ω::Float64
    v::Float64
    z::Float64
    z_e::Float64
    x::Float64
    g::Float64
    labour::@NamedTuple{production::Float64, incumbents::Float64, entrants::Float64}
end
# <<< BGP

# >>> solve_bgp
"""
    solve_bgp(m)

The balanced growth path with positive entry, in four steps:

    labour market     ω = 1 / (L + ρ ψ)
    free entry        v = ψ ω
    incumbents        z = (v / (ζ ω η))^(1/(η-1)) = (ψ / (ζ η))^(1/(η-1))
    value of a line   v (ρ + z_e) = π - ζ ω z^η    ⟹    z_e = π/(ψ ω) - z/η - ρ

Then x = z + z_e and g = x log γ. Throws an error when the formula gives
z_e ≤ 0: at those parameters nobody enters, and this case is not covered here.
"""
function solve_bgp(m::KletteKortum)
    π = profit_share(m)
    ω = 1 / (m.L + m.ρ * m.ψ)
    v = m.ψ * ω
    z = incumbent_intensity(m, v, ω)
    z_e = (π - m.ζ * ω * z^m.η) / v - m.ρ
    z_e > 0 || throw(ArgumentError("no entry at these parameters (z_e = $(round(z_e; digits = 4)) ≤ 0)"))
    x = z + z_e
    labour = (production = 1 / (m.γ * ω), incumbents = m.ζ * z^m.η, entrants = m.ψ * z_e)
    return BGP(ω, v, z, z_e, x, x * log(m.γ), labour)
end
# <<< solve_bgp

# >>> bellman_residual
"""
    bellman_residual(m, b)

The left side less the right side of the Bellman equation per line,

    ρ v = π - x v + z v - ζ ω z^η,

at the balanced growth path b. Zero when b is a solution.
"""
bellman_residual(m::KletteKortum, b::BGP) = m.ρ * b.v - (profit_share(m) - b.x * b.v + b.z * b.v - m.ζ * b.ω * b.z^m.η)
# <<< bellman_residual

# >>> size_distribution
"""
    size_distribution(z, z_e, N)
    firm_mass(z, z_e)
    firm_shares(z, z_e, N)

The stationary firm-size distribution. μ_n is the mass of firms with exactly
n lines, for n = 1, ..., N:

    μ_n = (z_e / z) (1/n) (z / x)^n,    x = z + z_e.

The total mass of firms is Σ μ_n = (z_e / z) log(x / z_e), and the share of
firms with n lines is μ_n over that total. Only the ratio z_e / z matters for
the shares.
"""
size_distribution(z, z_e, N) = [(z_e / z) * (z / (z + z_e))^n / n for n in 1:N]
firm_mass(z, z_e) = (z_e / z) * log((z + z_e) / z_e)
firm_shares(z, z_e, N) = size_distribution(z, z_e, N) ./ firm_mass(z, z_e)
# <<< size_distribution
