# >>> jacobian_direct
"""
    jacobian_direct(ss, T; input = :r, h = 1e-4)

The household Jacobian J^{A,r} (or J^{A,w} with `input = :w`) the slow way:
raise the input at one date s by h, run the household block (households
backwards, the distribution forwards), and read off column s,
J[t, s] ≈ (A_t(shocked) - A_t) / h. That is T runs of the household block.
"""
function jacobian_direct(ss::SteadyState, T; input = :r, h = 1e-4)
    R̄, w̄ = fill(1 + ss.r, T), fill(ss.w, T)
    A0 = household_block(R̄, w̄, ss)
    J = zeros(T, T)
    for s in 1:T
        R, w = copy(R̄), copy(w̄)
        input === :r ? (R[s] += h) : (w[s] += h)
        J[:, s] .= (household_block(R, w, ss) .- A0) ./ h
    end
    return J
end
# <<< jacobian_direct

# >>> expectation_step
"""
    expectation_step(E, apol, a, P)

One step of the expectation vectors: if E[i, j] is what a household at (a_i, y_j)
will hold k periods from now, the result is what it will hold k + 1 periods from
now. It chooses apol[i, j], moves by Young's lottery to a_k or a_{k+1}, and draws
y' from P[j, :]:

    E_next[i, j] = Σ_m P[j, m] (p E[k, m] + (1 - p) E[k+1, m]).
"""
function expectation_step(E, apol, a, P)
    PE = E * P'                 # PE[i', j] = Σ_m P[j, m] E[i', m]
    out = similar(E)
    for j in axes(E, 2), i in axes(E, 1)
        k, p = young_weights(apol[i, j], a)
        out[i, j] = p * PE[k, j] + (1 - p) * PE[k+1, j]
    end
    return out
end
# <<< expectation_step

# >>> jacobian_fake_news
"""
    jacobian_fake_news(ss, T; input = :r, h = 1e-4)

The same Jacobian with the fake news algorithm, in four steps:

  1. one backward pass with the input raised by h at the last date T: the policy
     at date T - u is the response to news u periods ahead. From it, the effect
     of that news on today's assets, y_u, and on tomorrow's distribution, D_u
  2. expectation vectors from the steady state alone: E_k, what a household
     will hold k periods from now
  3. the fake news matrix: F[1, s] = y_{s-1}, F[t, s] = E_{t-2} ⋅ D_{s-1}
  4. J[t, s] = F[t, s] + J[t-1, s-1]

Steps 1 to 4 give the response of end-of-period assets; the capital households
bring into t + 1 is end-of-period assets at t, so the result is shifted down one
row, with A_1 fixed. One backward pass instead of T.
"""
function jacobian_fake_news(ss::SteadyState, T; input = :r, h = 1e-4)
    (; β, γ, τ) = ss.eco
    (; y, P, N, a) = ss.s
    R̄, w̄ = 1 + ss.r, ss.w
    n = length(ss.λ)
    # the steady-state policy, from the EGM step the shocked pass uses
    c0, apol0 = similar(ss.c), similar(ss.c)
    egm_backward!(c0, apol0, ss.c, R̄, R̄, income(w̄, τ, y, N), a, P, β, γ)
    μ0 = similar(ss.λ)
    move_assets!(μ0, ss.λ, apol0, a)

    # step 1: one backward pass, news at the last date
    R, w = fill(R̄, T), fill(w̄, T)
    input === :r ? (R[T] += h) : (w[T] += h)
    apol = household_backward(R, w, ss).apol
    yu = zeros(T)
    D = zeros(n, T)
    μ = similar(ss.λ)
    for u in 0:T-1
        g = view(apol, :, :, T - u)
        yu[u+1] = sum((g .- apol0) .* ss.λ) / h
        move_assets!(μ, ss.λ, g, a)
        D[:, u+1] .= vec(((μ .- μ0) * P) ./ h)
    end

    # step 2: expectation vectors
    E = zeros(n, T - 1)
    Ek = copy(apol0)
    E[:, 1] .= vec(Ek)
    for k in 2:T-1
        Ek = expectation_step(Ek, apol0, a, P)
        E[:, k] .= vec(Ek)
    end

    # step 3: the fake news matrix
    F = zeros(T, T)
    F[1, :] .= yu
    F[2:T, :] .= E' * D

    # step 4: add up along the diagonals
    JY = copy(F)
    for s in 2:T, t in 2:T
        JY[t, s] += JY[t-1, s-1]
    end

    # assets brought into t + 1 are end-of-period assets at t
    J = zeros(T, T)
    J[2:T, :] .= JY[1:T-1, :]
    return J
end
# <<< jacobian_fake_news

# >>> SSJ
"""
The sequence-space Jacobians of the economy around its steady state: the two
household Jacobians J^{A,r} and J^{A,w}, and the two Jacobians of H(Z, K) = A - K,
H_K and H_Z (all T × T).
"""
struct SSJ
    JAr::Matrix{Float64}
    JAw::Matrix{Float64}
    HK::Matrix{Float64}
    HZ::Matrix{Float64}
end
# <<< SSJ

# >>> ssj_jacobians
"""
    ssj_jacobians(ss, T; method = :fake_news)

The chain rule through the directed acyclic graph. The firm block is static, so
its Jacobians are diagonal: with k = K/N,

    ∂r_t/∂K_t = α(α-1) Z k^(α-2) / N,    ∂w_t/∂K_t = (1-α) α Z k^(α-1) / N,
    ∂r_t/∂Z_t = α k^(α-1),               ∂w_t/∂Z_t = (1-α) k^α.

Then H_K = J^{A,r} J^{r,K} + J^{A,w} J^{w,K} - I and
H_Z = J^{A,r} J^{r,Z} + J^{A,w} J^{w,Z}. `method = :direct` builds the
household Jacobians the slow way.
"""
function ssj_jacobians(ss::SteadyState, T; method = :fake_news)
    (; α) = ss.eco
    N = ss.s.N
    k = ss.K / N
    jac = method === :direct ? jacobian_direct : jacobian_fake_news
    JAr = jac(ss, T; input = :r)
    JAw = jac(ss, T; input = :w)
    drdK, dwdK = α * (α - 1) * k^(α - 2) / N, (1 - α) * α * k^(α - 1) / N
    drdZ, dwdZ = α * k^(α - 1), (1 - α) * k^α
    HK = drdK .* JAr .+ dwdK .* JAw - I
    HZ = drdZ .* JAr .+ dwdZ .* JAw
    return SSJ(JAr, JAw, HK, HZ)
end
# <<< ssj_jacobians

# >>> linear_irf
"""
    linear_irf(J, dZ)

The first-order response of capital to a path of productivity dZ, from the
implicit function theorem: H_Z dZ + H_K dK = 0, so dK = -H_K^{-1} H_Z dZ.
"""
linear_irf(J::SSJ, dZ) = -(J.HK \ (J.HZ * dZ))
# <<< linear_irf

# >>> solve_newton
"""
    solve_newton(ss, Z, J; tol = 1e-8, maxiter = 50)

The non-linear transition by a quasi-Newton method: the Jacobian is the
steady state's, computed once, and every iteration uses it,
K^{j+1} = K^j - H_K(ss)^{-1} H(Z, K^j), until max_t |H_t| < tol. Each iteration
is one run of the household block, as in shooting; there are far fewer of them.
"""
function solve_newton(ss::SteadyState, Z, J::SSJ; tol = 1e-8, maxiter = 50)
    K = fill(ss.Ea, length(Z))
    HKf = lu(J.HK)
    history = Float64[]
    for n in 1:maxiter
        H = market_clearing(K, Z, ss)
        push!(history, maximum(abs, H))
        history[end] < tol && return (; K, iterations = n, history)
        K .-= HKf \ H
    end
    error("the quasi-Newton method did not converge in $maxiter iterations")
end
# <<< solve_newton
