# >>> waiting_time
"""
    waiting_time(rate, rng)

One draw of the waiting time T until the next arrival of a Poisson process
with arrival rate `rate`. The lecture's survival probability is

    Pr(T > s) = e^(-rate × s).

Evaluated at the random date T itself, e^(-rate × T) is uniform on (0, 1). So
draw a uniform number U and solve U = e^(-rate × T):

    T = -log(U) / rate.

The mean of T is 1/rate.
"""
waiting_time(rate, rng) = -log(rand(rng)) / rate
# <<< waiting_time

# >>> innovation_dates
"""
    innovation_dates(rate, T; seed = 1)

The dates of all innovations in (0, T] on one history: add up independent
waiting times until the sum passes T. No period Δt is needed, and the dates
are exact.
"""
innovation_dates(rate, T; seed = 1) = innovation_dates(rate, T, Xoshiro(seed))
function innovation_dates(rate, T, rng)
    dates = Float64[]
    t = waiting_time(rate, rng)
    while t <= T
        push!(dates, t)
        t += waiting_time(rate, rng)
    end
    return dates
end
# <<< innovation_dates

# >>> innovation_counts
"""
    innovation_counts(rate, T; paths = 10_000, seed = 1)

N_T, the number of innovations by date T, on each of `paths` independent
histories. N_T is Poisson with mean rate × T.
"""
function innovation_counts(rate, T; paths = 10_000, seed = 1)
    rng = Xoshiro(seed)
    return [length(innovation_dates(rate, T, rng)) for _ in 1:paths]
end
# <<< innovation_counts

# >>> count_by
"""
    count_by(dates, t)

N_t on one history: the number of innovation dates at or before t.
"""
count_by(dates, t) = count(<=(t), dates)
# <<< count_by

# >>> discounted_profits
"""
    discounted_profits(π, ρ, hazard; draws = 100_000, seed = 1)

The lecture's value of an innovation, one history at a time. Draw the date T
at which the incumbent is displaced, and discount the profits earned up to T:

    ∫_0^T e^(-ρs) π ds = π (1 - e^(-ρT)) / ρ.

Returns one number per draw. Their average estimates V = π / (ρ + hazard).
"""
function discounted_profits(π, ρ, hazard; draws = 100_000, seed = 1)
    rng = Xoshiro(seed)
    return [π * (1 - exp(-ρ * waiting_time(hazard, rng))) / ρ for _ in 1:draws]
end
# <<< discounted_profits

# >>> discounted_consumption
"""
    discounted_consumption(m, z; A0 = 1, T = 2_000, paths = 20_000, seed = 1)

Lifetime utility ∫ e^(-ρt) C_t dt on each of `paths` histories, with z
researchers at every date. Consumption is A (L - z)^α and is constant between
innovations, so the integral is a sum over the spells between them:

    Σ_k A0 γ^k (L - z)^α (e^(-ρ t_k) - e^(-ρ t_{k+1})) / ρ,

with t_0 = 0 and the horizon cut at T. The average across histories estimates
the planner's U(z).
"""
function discounted_consumption(m::AghionHowitt, z; A0 = 1.0, T = 2_000.0, paths = 20_000, seed = 1)
    rng = Xoshiro(seed)
    c0 = A0 * (m.L - z)^m.α
    U = zeros(paths)
    for p in 1:paths
        start, level = 0.0, c0
        for t in innovation_dates(m.λ * z, T, rng)
            U[p] += level * (exp(-m.ρ * start) - exp(-m.ρ * t)) / m.ρ
            start, level = t, level * m.γ
        end
        U[p] += level * (exp(-m.ρ * start) - exp(-m.ρ * T)) / m.ρ
    end
    return U
end
# <<< discounted_consumption
