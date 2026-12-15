# >>> simulate_economy
"""
    simulate_economy(z, z_e, γ; J = 10_000, T = 300, seed = 1)
    simulate_economy(m, b; J, T, seed)

A Klette-Kortum economy with J product lines, one innovation at a time. Each
line is hit at rate x = z + z_e, so the next innovation anywhere arrives at
rate J x. When it does:

    1. it lands on a line drawn at random; that line climbs one rung
    2. with probability z / x the innovator is an incumbent: the owner of a
       second line drawn at random, so a firm with n lines is n times as
       likely as a firm with one; otherwise it is an entrant, a new firm
    3. the innovator takes the line, and the previous owner loses it and exits
       if it was its last

At date 0 every line belongs to a different firm. Returns, for the years
0, ..., T: log Q_t - log Q_0 = (innovations so far / J) log γ and the number
of firms; for each year the numbers of entrants and exits; the number of lines
of every firm alive at T; and the share of innovations made by incumbents.
"""
function simulate_economy(z, z_e, γ; J = 10_000, T = 300, seed = 1)
    rng = Xoshiro(seed)
    x = z + z_e
    owner = collect(1:J)                       # owner[j]: the firm that produces line j
    lines = ones(Int, J)                       # lines[f]: the number of lines of firm f
    logQ, firms = zeros(T + 1), fill(J, T + 1)
    entry, exit = zeros(Int, T), zeros(Int, T)
    innovations, by_incumbents, alive = 0, 0, J
    t, year = waiting_time(J * x, rng), 1
    while year <= T
        if t > year                            # year passes before the next innovation: record
            logQ[year+1] = innovations / J * log(γ)
            firms[year+1] = alive
            year += 1
            continue
        end
        j = rand(rng, 1:J)                     # step 1: the line that is improved
        if rand(rng) < z / x                   # step 2: who innovates
            f = owner[rand(rng, 1:J)]
            by_incumbents += 1
        else
            push!(lines, 0)
            f = length(lines)
            entry[year] += 1
            alive += 1
        end
        old = owner[j]                         # step 3: the line changes hands
        if f != old
            owner[j] = f
            lines[f] += 1
            lines[old] -= 1
            if lines[old] == 0
                exit[year] += 1
                alive -= 1
            end
        end
        innovations += 1
        t += waiting_time(J * x, rng)
    end
    return (; years = 0:T, logQ, firms, entry, exit, lines = filter(>(0), lines),
            incumbent_share = by_incumbents / max(innovations, 1), J)
end
simulate_economy(m::KletteKortum, b::BGP; kwargs...) = simulate_economy(b.z, b.z_e, m.γ; kwargs...)
# <<< simulate_economy

# >>> size_shares
"""
    size_shares(lines, N)

The share of firms with exactly n lines, for n = 1, ..., N, in a vector that
holds each firm's number of lines.
"""
size_shares(lines, N) = [count(==(n), lines) for n in 1:N] ./ length(lines)
# <<< size_shares
