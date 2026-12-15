# >>> size_generator
"""
    size_generator(z, x)

The N x N matrix A of a firm's moves between sizes n = 1, ..., N, where z is
the vector of its innovation rates per line at each size and x the rate at
which each of its lines is lost. Row n holds the rates of leaving size n:

    A[n, n+1] = n z_n    it innovates and gains a line
    A[n, n-1] = n x      a rival innovates on one of its lines
    A[n, n]   = -n (z_n + x).

Two rows are special. A firm with one line that loses it exits, so row 1 sums
to -x instead of zero. The grid ends at N, where the firm cannot gain a line.
"""
function size_generator(z::AbstractVector, x)
    N = length(z)
    A = spzeros(N, N)
    for n in 1:N
        gain = n < N ? n * z[n] : 0.0
        n < N && (A[n, n+1] = gain)
        n > 1 && (A[n, n-1] = n * x)
        A[n, n] = -(gain + n * x)
    end
    return A
end
# <<< size_generator

# >>> solve_firm_value
"""
    solve_firm_value(m, ω, x; N = 200, h = 1000.0, tol = 1e-10, maxiter = 100)

The firm's Bellman equation on the grid of sizes n = 1, ..., N, without
assuming that the value is linear in n. With V_n the value of a firm with n
lines relative to output, and V_0 = 0,

    ρ V_n = max_z { n π - ζ ω n z^η + n z (V_{n+1} - V_n) } + n x (V_{n-1} - V_n).

The first-order condition gives the policy z_n from V_{n+1} - V_n. Given the
policy this is the linear system ρ V = u + A V of week 9, with u_n the profit
less the research cost and A the matrix of `size_generator`. The implicit
method iterates on

    ((ρ + 1/h) I - A) V_new = u + V / h.

Returns the values V, the policy z, the matrix A, the number of iterations and
the largest residual of the Bellman equation.
"""
function solve_firm_value(m::KletteKortum, ω, x; N = 200, h = 1000.0, tol = 1e-10, maxiter = 100)
    π = profit_share(m)
    n = 1:N
    V = collect(n) .* π ./ (m.ρ + x)                 # start: lines that are never added to
    z, A = zeros(N), spzeros(N, N)
    iterations, residual = 0, Inf
    for it in 1:maxiter
        z = [k < N ? incumbent_intensity(m, V[k+1] - V[k], ω) : 0.0 for k in n]
        A = size_generator(z, x)
        u = n .* (π .- m.ζ .* ω .* z .^ m.η)
        residual = maximum(abs, u .+ A * V .- m.ρ .* V)
        iterations = it
        residual < tol && break
        V = ((m.ρ + 1 / h) * I - A) \ (u .+ V ./ h)
    end
    return (; V, z, A, iterations, residual)
end
# <<< solve_firm_value

# >>> stationary_sizes
"""
    stationary_sizes(z, z_e, x; N = 200)

The stationary masses μ_1, ..., μ_N from the flows between sizes. Firms leave
and arrive at each size at the rates in A, and entrants arrive at size 1 at
rate z_e, so the masses stop moving when

    0 = A' μ + z_e e_1,

with e_1 = (1, 0, ..., 0). This is week 9's A' g = 0 with an entry term, and
one linear solve.
"""
function stationary_sizes(z, z_e, x; N = 200)
    A = size_generator(fill(z, N), x)
    e1 = [1.0; zeros(N - 1)]
    return -(Matrix(transpose(A)) \ (z_e .* e1))
end
# <<< stationary_sizes

# >>> simulate_firms
"""
    simulate_firms(z, x; n0 = 1, T = 50, firms = 10_000, seed = 1)

Follow `firms` independent firms that each start with n0 lines, for T years.
A firm with n lines gains one at rate n z and loses one at rate n x, so its
next event arrives at rate n (z + x) and is a gain with probability
z / (z + x). A firm that loses its last line has exited and stays at 0.

Returns a (T + 1) x firms matrix: row t + 1 holds the sizes at year t.
"""
function simulate_firms(z, x; n0 = 1, T = 50, firms = 10_000, seed = 1)
    rng = Xoshiro(seed)
    sizes = zeros(Int, T + 1, firms)
    for f in 1:firms
        n, year = n0, 0
        t = waiting_time(n * (z + x), rng)
        while year <= T
            if t > year || n == 0              # year passes before the next event: record
                sizes[year+1, f] = n
                year += 1
                continue
            end
            n += rand(rng) < z / (z + x) ? 1 : -1
            n > 0 && (t += waiting_time(n * (z + x), rng))
        end
    end
    return sizes
end
# <<< simulate_firms

# >>> size_moments
"""
    expected_size(n0, t; z, x)
    size_variance(n0, t; z, x)
    exit_probability(n0, t; z, x)

A firm that starts with n0 lines, t years later. Each line is replaced by one
more at rate z and lost at rate x, independently of the others, so the n0
lines are n0 independent copies of a one-line firm:

    E[n_t]      = n0 e^((z-x) t)
    Var[n_t]    = n0 (z+x)/(x-z) e^(-(x-z) t) (1 - e^(-(x-z) t))
    Pr(n_t = 0) = ( x (1 - e^(-(x-z) t)) / (x - z e^(-(x-z) t)) )^n0.

For a short horizon these are, to first order: growth
n_t/n0 - 1 has mean (z - x) t and variance (z + x) t / n0, and a one-line
firm exits with probability x t. They need x > z, which holds whenever there
is entry.
"""
expected_size(n0, t; z, x) = n0 * exp((z - x) * t)
size_variance(n0, t; z, x) = n0 * (z + x) / (x - z) * exp(-(x - z) * t) * (1 - exp(-(x - z) * t))
exit_probability(n0, t; z, x) = (x * (1 - exp(-(x - z) * t)) / (x - z * exp(-(x - z) * t)))^n0
# <<< size_moments
