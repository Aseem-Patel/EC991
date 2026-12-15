# >>> AghionHowitt
"""
    AghionHowitt(; L = 100, α = 0.6, γ = 1.5, λ = 0.001, ρ = 0.06)

The economy of the lecture, with time in years:

    L   individuals; each works in manufacturing (y) or in research (z), y + z = L
    α   final output is Y = A y^α, with y the number of engines
    γ   quality step: an innovation takes A to γ A
    λ   arrival rate of new designs per researcher, so λ z in total
    ρ   rate of time preference; with linear utility the interest rate is ρ
"""
Base.@kwdef struct AghionHowitt
    L::Float64 = 100.0
    α::Float64 = 0.6
    γ::Float64 = 1.5
    λ::Float64 = 0.001
    ρ::Float64 = 0.06
end
# <<< AghionHowitt

# >>> pricing
"""
    monopoly_price(m, w)
    limit_price(m, w)
    markup(m)
    is_drastic(m)

The incumbent would like to charge the monopoly price w/α. The previous
supplier can still make the old engine at cost w, and one new engine replaces
γ^(1/α) old ones, so the new price cannot exceed the limit price γ^(1/α) w.
The price charged is the lower of the two, and the markup is the price over
the wage:

    markup = min{1/α, γ^(1/α)}.

The innovation is drastic when the limit price does not bind, γ ≥ α^(-α).
"""
monopoly_price(m::AghionHowitt, w) = w / m.α
limit_price(m::AghionHowitt, w) = m.γ^(1 / m.α) * w
markup(m::AghionHowitt) = min(1 / m.α, m.γ^(1 / m.α))
is_drastic(m::AghionHowitt) = m.γ >= m.α^(-m.α)
# <<< pricing

# >>> static_equilibrium
"""
    static_equilibrium(m, A, y)

Prices, the wage and profits when the best design has quality A and y
individuals work in manufacturing. The buyer pays its marginal product for
the y engines, and the incumbent's price is its markup over the wage:

    p = α A y^(α-1),    w = p / markup,    π = (p - w) y,    Y = A y^α.

With a drastic innovation the markup is 1/α, so w = α² A y^(α-1) and
π = (1-α)/α × w y.
"""
function static_equilibrium(m::AghionHowitt, A, y)
    p = m.α * A * y^(m.α - 1)
    w = p / markup(m)
    return (; p, w, π = (p - w) * y, Y = A * y^m.α)
end
# <<< static_equilibrium

# >>> innovation_value
"""
    innovation_value(π, ρ, hazard)

The value of a blueprint that pays π per year until the next innovation,
which arrives at rate `hazard` (λ z in the lecture):

    V = ∫ e^(-ρs) e^(-hazard s) π ds = π / (ρ + hazard).
"""
innovation_value(π, ρ, hazard) = π / (ρ + hazard)
# <<< innovation_value

# >>> research_return
"""
    profit_ratio(m)
    research_return(m, z)

φ is the next incumbent's profit relative to today's manufacturing wage bill,
π_{k+1} = φ w_k (L - z), with φ = (markup - 1) γ; for a drastic innovation
φ = (1-α) γ / α. The expected return to research relative to the wage is

    R(z) = λ V_{k+1} / w_k = λ φ (L - z) / (ρ + λ z).

It falls with z: more researchers mean fewer engines sold (a smaller prize)
and a higher displacement rate λ z (a shorter monopoly).
"""
profit_ratio(m::AghionHowitt) = (markup(m) - 1) * m.γ
research_return(m::AghionHowitt, z) = m.λ * profit_ratio(m) * (m.L - z) / (m.ρ + m.λ * z)
# <<< research_return

# >>> research_employment
"""
    research_employment(m)

Equilibrium research employment from R(z) = 1,

    z* = max{0, (φ L - ρ/λ) / (1 + φ)}.

If R(0) ≤ 1 nobody does research.
"""
research_employment(m::AghionHowitt) = max(0.0, (profit_ratio(m) * m.L - m.ρ / m.λ) / (1 + profit_ratio(m)))
# <<< research_employment

# >>> solve_research
"""
    solve_research(m; tol = 1e-10, maxiter = 200)

The same z* by bisection on R(z) = 1 over [0, L], without the formula. R is
strictly decreasing, so raise z when research pays more than the wage,
R(z) > 1, and lower it otherwise. Returns z* and the history of (z, R(z)).
"""
function solve_research(m::AghionHowitt; tol = 1e-10, maxiter = 200)
    history = Tuple{Float64,Float64}[]
    research_return(m, 0.0) <= 1 && return 0.0, history
    lo, hi = 0.0, m.L
    z = (lo + hi) / 2
    for _ in 1:maxiter
        z = (lo + hi) / 2
        R = research_return(m, z)
        push!(history, (z, R))
        abs(R - 1) < tol && break
        R > 1 ? (lo = z) : (hi = z)
    end
    return z, history
end
# <<< solve_research

# >>> growth_rate
"""
    growth_rate(m, z)
    expected_output_growth(m, z)

Two growth rates with z researchers. Each innovation adds log γ to log output
and arrives at rate λ z, so expected log growth is

    g = λ z log γ.

Each innovation adds the fraction γ - 1 of current output to its level, so
expected output grows at

    λ z (γ - 1) > g.

`growth_rate(m)` uses the equilibrium z*.
"""
growth_rate(m::AghionHowitt, z) = m.λ * z * log(m.γ)
growth_rate(m::AghionHowitt) = growth_rate(m, research_employment(m))
expected_output_growth(m::AghionHowitt, z) = m.λ * z * (m.γ - 1)
# <<< growth_rate

# >>> welfare
"""
    welfare(m, z; A0 = 1)

Expected lifetime utility with a constant number z of researchers,

    U(z) = E ∫ e^(-ρt) A_t (L - z)^α dt = A0 (L - z)^α / (ρ - λ z (γ - 1)).

The numerator is consumption today; the denominator discounts at ρ less the
growth rate of expected consumption. Needs ρ > λ z (γ - 1).
"""
function welfare(m::AghionHowitt, z; A0 = 1.0)
    discount = m.ρ - expected_output_growth(m, z)
    discount > 0 || throw(ArgumentError("welfare is infinite: ρ must exceed λ z (γ - 1)"))
    return A0 * (m.L - z)^m.α / discount
end
# <<< welfare

# >>> planner_research
"""
    planner_research(m)

The planner's research employment, which maximises U(z) on [0, L]:

    z_SP = max{0, (L - α ρ / b) / (1 - α)},    b = λ (γ - 1).

Needs ρ > b L, so that U(z) is finite for every z.
"""
function planner_research(m::AghionHowitt)
    b = m.λ * (m.γ - 1)
    m.ρ > b * m.L || throw(ArgumentError("the planner's problem needs ρ > λ L (γ - 1)"))
    return max(0.0, (m.L - m.α * m.ρ / b) / (1 - m.α))
end
# <<< planner_research
