# >>> Diffusion
"""
    Diffusion(μ, σ)

A diffusion dx = μ(x) dt + σ(x) dW (lecture, Part 1): μ is the drift, the
expected change per unit of time at level x, and σ the diffusion, so σ(x)^2 is
the variance of the change per unit of time. Both are functions of the level x.
"""
struct Diffusion{F,G}
    μ::F
    σ::G
end
# <<< Diffusion

# >>> examples
"""
    brownian_motion(; μ = 0.0, σ = 1.0)
    ornstein_uhlenbeck(; θ = 1.0, x̄ = 0.0, σ = 1.0)
    geometric_brownian_motion(; μ = 0.05, σ = 0.2)

Three choices of the drift and the diffusion:

    Brownian motion with drift:  μ(x) = μ,          σ(x) = σ
    Ornstein-Uhlenbeck:          μ(x) = θ (x̄ - x),  σ(x) = σ
    geometric Brownian motion:   μ(x) = μ x,        σ(x) = σ x
"""
brownian_motion(; μ = 0.0, σ = 1.0) = Diffusion(x -> μ, x -> σ)
ornstein_uhlenbeck(; θ = 1.0, x̄ = 0.0, σ = 1.0) = Diffusion(x -> θ * (x̄ - x), x -> σ)
geometric_brownian_motion(; μ = 0.05, σ = 0.2) = Diffusion(x -> μ * x, x -> σ * x)
# <<< examples

# >>> simulate
"""
    simulate(d, x0; T = 10.0, Δt = 0.01, paths = 1, seed = 1)

Simulate `paths` independent draws of the diffusion d from x(0) = x0 up to
date T by the Euler-Maruyama scheme, the construction of the lecture applied
period by period:

    x(t + Δt) = x(t) + μ(x(t)) Δt + σ(x(t)) ε_t √Δt,    ε_t ~ N(0, 1).

Returns the dates t (length n + 1, with n = T/Δt) and a matrix X whose column
p is path p, X[k, p] = x(t_k).
"""
function simulate(d::Diffusion, x0; T = 10.0, Δt = 0.01, paths = 1, seed = 1)
    rng = Xoshiro(seed)
    n = round(Int, T / Δt)
    t = collect(range(0, n * Δt; length = n + 1))
    X = zeros(n + 1, paths)
    X[1, :] .= x0
    for p in 1:paths, k in 1:n
        x = X[k, p]
        X[k+1, p] = x + d.μ(x) * Δt + d.σ(x) * sqrt(Δt) * randn(rng)
    end
    return t, X
end
# <<< simulate

# >>> ou_moments
"""
    ou_mean(x0, t; θ, x̄)
    ou_variance(t; θ, σ)

The exact mean and variance of an Ornstein-Uhlenbeck process at date t, given
x(0) = x0:

    E[x(t)]   = x̄ + (x0 - x̄) e^(-θ t)
    Var[x(t)] = σ^2 (1 - e^(-2 θ t)) / (2 θ)  →  σ^2 / (2 θ) as t → ∞,

the variance of the stationary distribution N(x̄, σ^2/(2θ)).
"""
ou_mean(x0, t; θ = 1.0, x̄ = 0.0) = x̄ + (x0 - x̄) * exp(-θ * t)
ou_variance(t; θ = 1.0, σ = 1.0) = σ^2 * (1 - exp(-2θ * t)) / (2θ)
# <<< ou_moments

# >>> simulate_ou_exact
"""
    simulate_ou_exact(x0; θ, x̄, σ, T, Δt, paths, seed)

The Ornstein-Uhlenbeck process simulated without Euler-Maruyama's error: over
a period of length Δt, x(t + Δt) given x(t) is normal with the mean and the
variance above, with t replaced by Δt and x0 by x(t),

    x(t + Δt) = x̄ + (x(t) - x̄) e^(-θ Δt) + σ √((1 - e^(-2θΔt))/(2θ)) ε_t.

With the same seed it uses the same shocks ε_t as `simulate`, so the two can be
compared path by path. It is an AR(1) with autocorrelation e^(-θ Δt); the
lecture's AR(1), which is Euler-Maruyama with Δt = 1, uses 1 - θ Δt instead.
"""
function simulate_ou_exact(x0; θ = 1.0, x̄ = 0.0, σ = 1.0, T = 10.0, Δt = 0.01, paths = 1, seed = 1)
    rng = Xoshiro(seed)
    n = round(Int, T / Δt)
    t = collect(range(0, n * Δt; length = n + 1))
    κ, s = exp(-θ * Δt), sqrt(ou_variance(Δt; θ, σ))      # autocorrelation, shock size
    X = zeros(n + 1, paths)
    X[1, :] .= x0
    for p in 1:paths, k in 1:n
        X[k+1, p] = x̄ + κ * (X[k, p] - x̄) + s * randn(rng)
    end
    return t, X
end
# <<< simulate_ou_exact

# >>> poisson_count
"""
    poisson_count(λ; T = 10.0, Δt = 0.01, paths = 1, seed = 1)

The Poisson count N(t) built as in the lecture: in each period of length Δt an
event arrives with probability λ Δt, independently across periods. Returns the
dates t and a matrix N with N[k, p] the number of events up to t_k on path p.
As Δt → 0, N(t) ~ Poisson(λ t), with mean and variance λ t.
"""
function poisson_count(λ; T = 10.0, Δt = 0.01, paths = 1, seed = 1)
    rng = Xoshiro(seed)
    n = round(Int, T / Δt)
    t = collect(range(0, n * Δt; length = n + 1))
    N = zeros(Int, n + 1, paths)
    for p in 1:paths, k in 1:n
        N[k+1, p] = N[k, p] + (rand(rng) < λ * Δt)
    end
    return t, N
end
# <<< poisson_count

# >>> two_state_path
"""
    two_state_path(λ1, λ2; T = 100.0, Δt = 0.01, start = 1, seed = 1)

A state that switches at Poisson rates: in state 1 the switch to state 2
arrives at rate λ1, in state 2 the switch back at rate λ2. Over a period of
length Δt the state is left with probability λ_j Δt. Returns the dates t and
the state j(t) ∈ {1, 2} at each date.
"""
function two_state_path(λ1, λ2; T = 100.0, Δt = 0.01, start = 1, seed = 1)
    rng = Xoshiro(seed)
    n = round(Int, T / Δt)
    t = collect(range(0, n * Δt; length = n + 1))
    j = zeros(Int, n + 1)
    j[1] = start
    for k in 1:n
        leave = rand(rng) < (j[k] == 1 ? λ1 : λ2) * Δt
        j[k+1] = leave ? 3 - j[k] : j[k]
    end
    return t, j
end
# <<< two_state_path

# >>> time_shares
"""
    time_shares(j)

The share of dates spent in state 1 and in state 2. In the long run these are
λ2/(λ1 + λ2) and λ1/(λ1 + λ2): the mass leaving state 1, λ1 g1, equals the mass
arriving from state 2, λ2 g2.
"""
time_shares(j) = (count(==(1), j) / length(j), count(==(2), j) / length(j))
# <<< time_shares
