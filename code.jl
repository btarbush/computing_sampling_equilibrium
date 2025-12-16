# Input: a square matrix M representing the payoffs of the row player in a symmetric two player game.
# Output: a symmetric sampling equilibrium of the game

# Sampling equilibrium was defined in "Games with Procedurally Rational Players" by Osborne & Rubinstein (1998)
# A profile (α,α) in a two-player symmetric game is a symmetric sampling equilibrium
# if the probability with which player i plays action x under α is equal to the probability
# that i finds action x to be the best when i samples each action once and i's opponent
# plays according to α (any ties are weighted by the reciprocal of the number of tied actions)

using NLsolve
using Random, Distributions
using LinearAlgebra

# -----------------------------------------------------------------------------
# Collapse the exponential subset-sum
#   ∑_{S⊆J} (∏_{j∈S} fvals[j]) (∏_{j∉S} Lvals[j]) · 1/(|S|+1)
# into the integral
#   ∫₀¹ ∏_{j∈J} (Lvals[j] + t*fvals[j]) dt
#
# The function below computes that integral by building the polynomial
# ∏ (L + f t) and integrating term-by-term.
function poly_integral(Lvals::AbstractVector{T}, fvals::AbstractVector{T}) where {T<:Number}
    m2 = length(Lvals)
    @assert length(fvals) == m2

    # c[k+1] = coefficient of t^k in the polynomial
    # start with polynomial 1 -> degree 0
    c = fill(zero(T), m2 + 1)
    c[1] = one(T)

    # Multiply in (Lj + Fj * t) for each j
    @inbounds for j in 1:m2
        Lj, Fj = Lvals[j], fvals[j]
        # degree before this step is j-1, update from high to low to avoid overwriting
        for k in (j-1):-1:0
            c[k+2] += c[k+1] * Fj
            c[k+1] *= Lj
        end
    end

    # integrate term-by-term: integral of c[k]*t^(k-1) is c[k]/k
    I = zero(T)
    @inbounds for k in 0:m2
        I += c[k+1] / (k+1)
    end
    return I
end

# -----------------------------------------------------------------------------
# Stable softmax parameterization with gauge fixing (last component = 0).
# Convert reduced vector y_red of length m-1 into a full α on the m-simplex.
function softmax_from_reduced(yred::AbstractVector{T}) where {T}
    m1 = length(yred)
    m = m1 + 1
    # build full y with last entry fixed to zero (gauge)
    y = Vector{T}(undef, m)
    @inbounds for i in 1:m1
        y[i] = yred[i]
    end
    y[m] = zero(T)

    # stable softmax using log-sum-exp trick
    y_max = maximum(y)
    ex = exp.(y .- y_max)
    s = sum(ex)
    return ex ./ s
end

# -----------------------------------------------------------------------------
# residual_on_y!(G, yred, eq_inds, lt_inds, V)
#
# Given reduced variable yred (length m-1), compute the residual vector
# G of length m-1 corresponding to the first m-1 components of
# F(α) = α - w(α), where α = softmax_from_reduced(yred).
#
# eq_inds and lt_inds are precomputed maps:
#   eq_inds[j][z] = indices k where M[j,k] == z
#   lt_inds[j][z] = indices k where M[j,k] <  z
#
# V is a vector of unique values per row: V[i] = unique(M[i,:])
function residual_on_y!(G::AbstractVector{T}, yred::AbstractVector{T},
                        eq_inds, lt_inds, V) where {T}
    # map to full α on the simplex
    α = softmax_from_reduced(yred)

    m = length(α)
    # We'll compute the full F vector, then copy the first m-1 entries into G.
    F = similar(α)

    @inbounds for i in 1:m
        sum_term = zero(T)
        for z in V[i]
            # E_i(z) = sum_{k: M[i,k] == z} α[k]
            Ei = zero(T)
            for k in eq_inds[i][z]
                Ei += α[k]
            end

            # build buffers for j != i (these are of length m-1)
            # allocate here for clarity (could be optimized to reuse buffers)
            Lbuf = Vector{T}(undef, m-1)
            Ebuf = Vector{T}(undef, m-1)
            idx = 0
            for j in 1:m
                if j != i
                    idx += 1
                    # L_j(z) = sum_{k: M[j,k] < z} α[k]
                    Lj = zero(T)
                    for k in lt_inds[j][z]
                        Lj += α[k]
                    end
                    # E_j(z) = sum_{k: M[j,k] == z} α[k]
                    Ej = zero(T)
                    for k in eq_inds[j][z]
                        Ej += α[k]
                    end
                    Lbuf[idx] = Lj
                    Ebuf[idx] = Ej
                end
            end

            # Collapse subset-sum via polynomial integral
            I = poly_integral(Lbuf, Ebuf)
            sum_term += Ei * I
        end
        F[i] = α[i] - sum_term
    end

    # return only the first m-1 equations (gauge fixed)
    m1 = length(G)
    @inbounds for i in 1:m1
        G[i] = F[i]
    end
    return nothing
end

# -----------------------------------------------------------------------------
# solve_alpha_multistart(M; nstarts=10)
#
# Uses NLsolve to find α ∈ simplex solving α = w(α).  The solver runs in
# reduced y-space (dimension m-1) so α is always on the simplex via softmax.
#
# Multiple random restarts (Dirichlet draws) are used to improve the chance
# of finding a good root; the best converged solution (smallest residual)
# is returned.
function solve_alpha_multistart(M::AbstractMatrix{<:Real}; nstarts::Int=10)
    m = size(M, 1)
    @assert size(M, 2) == m "M must be square"

    # --- Precompute index structures ---
    U = unique(vec(M))                       # all unique values in matrix
    eq_inds = [Dict{eltype(M), Vector{Int}}() for _ in 1:m]
    lt_inds = [Dict{eltype(M), Vector{Int}}() for _ in 1:m]
    for j in 1:m
        row = M[j, :]
        for z in U
            eq_inds[j][z] = findall(k -> row[k] == z, 1:m)
            lt_inds[j][z] = findall(k -> row[k] <  z, 1:m)
        end
    end
    V = [unique(M[x, :]) for x in 1:m]       # unique values per row

    # --- NLsolve closure (reduced space) ---
    f_y! = (G, yred) -> residual_on_y!(G, yred, eq_inds, lt_inds, V)

    best_α = nothing
    best_norm = Inf

    # deterministic randomness for reproducibility; remove or change seed as desired
    Random.seed!(1234)

    for trial in 1:nstarts
        # random starting α0 on simplex
        α0 = rand(Dirichlet(m, 1.0))
        # map to reduced y0 by using gauge y_m = 0 -> y_i = log(α_i/α_m)
        y0 = [log(α0[i] / α0[m]) for i in 1:(m - 1)]

        sol = nlsolve(f_y!, y0;
                      method = :trust_region,
                      autodiff = :forward,
                      xtol = 1e-10,
                      ftol = 1e-10,
                      show_trace = false)

        if converged(sol)
            α = softmax_from_reduced(sol.zero)

            # --- CORRECT residual computation (fixed bug) ---
            # residual_on_y! writes an (m-1)-vector; use that to compute norm.
            Gsmall = zeros(eltype(α), m - 1)
            residual_on_y!(Gsmall, sol.zero, eq_inds, lt_inds, V)
            norm_res = norm(Gsmall)

            println("trial $trial converged, residual_norm = $norm_res")

            if norm_res < best_norm
                best_norm = norm_res
                best_α = α
            end
        else
            println("trial $trial did NOT converge")
        end
    end

    if best_α === nothing
        error("No run converged. Try increasing nstarts, adjusting tolerances, or providing a better initial guess.")
    end

    println("Best solution residual (reduced norm) = ", best_norm)
    return best_α
end

# -----------------------------------------------------------------------------
# Example usage
M = [2.0  5.0  8.0;
     1.0  4.0  7.0;
     0.0  3.0  6.0]
α = solve_alpha_multistart(M;nstarts=1)
println("α = ", α)

# The Double or Dozen game
# M = [
#     20  10  10  10  10  10  10  10  10  10;
#     21  18   9   9   9   9   9   9   9   9;
#     20  20  16   8   8   8   8   8   8   8;
#     19  19  19  14   7   7   7   7   7   7;
#     18  18  18  18  12   6   6   6   6   6;
#     17  17  17  17  17  10   5   5   5   5;
#     16  16  16  16  16  16   8   4   4   4;
#     15  15  15  15  15  15  15   6   3   3;
#     14  14  14  14  14  14  14  14   4   2;
#     13  13  13  13  13  13  13  13  13   2
# ]
# α = solve_alpha_multistart(M;nstarts=1)
# println("α = ", α)

# The 11-20 game
# M = [
#     20  20  20  20  20  20  20  20  20  20;
#     39  19  19  19  19  19  19  19  19  19;
#     18  38  18  18  18  18  18  18  18  18;
#     17  17  37  17  17  17  17  17  17  17;
#     16  16  16  36  16  16  16  16  16  16;
#     15  15  15  15  35  15  15  15  15  15;
#     14  14  14  14  14  34  14  14  14  14;
#     13  13  13  13  13  13  33  13  13  13;
#     12  12  12  12  12  12  12  32  12  12;
#     11  11  11  11  11  11  11  11  31  11
# ]
# α = solve_alpha_multistart(M;nstarts=1)
# println("α = ", α)

# The 10-action Traveler's Dilemma
# M = [
#     11   8   7  6  5  4  3  2  1  0;
#     12  10   7  6  5  4  3  2  1  0;
#     11  11   9  6  5  4  3  2  1  0;
#     10  10  10  8  5  4  3  2  1  0;
#      9   9   9  9  7  4  3  2  1  0;
#      8   8   8  8  8  6  3  2  1  0;
#      7   7   7  7  7  7  5  2  1  0;
#      6   6   6  6  6  6  6  4  1  0;
#      5   5   5  5  5  5  5  5  3  0;
#      4   4   4  4  4  4  4  4  4  2
# ]
# α = solve_alpha_multistart(M;nstarts=1)
# println("α = ", α)

# The Halving game
# M = [
#     10  10  10  10  10   0  10  10  10  4;
#     9   9   9   9   9   9   0   9   9  4;
#     8   8   8   8   8   8   0   8   8  4;
#     7   7   7   7   7   7   7   0   7  4;
#     6   6   6   6   6   6   6   0   6  4;
#     11   5   5   5   5   5   5   5   0  5;
#     4  11  11   4   4   4   4   4   0  4;
#     3   3   3  11  11   3   3   3   3  0;
#     2   2   2   2   2  11  11   2   2  0;
#     1   1   1   1   1   1   1  11  11  1
# ]
# α = solve_alpha_multistart(M;nstarts=1)
# println("α = ", α)
