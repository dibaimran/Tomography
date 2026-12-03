const BASIS_CODE = Dict(:X => 0x01, :Y => 0x02, :Z => 0x03, 'X' => 0x01, 'Y' => 0x02, 'Z' => 0x03)

function pauli_string(nqubits::Integer, ops::Pair...)
    s = fill('I', nqubits)
    for (q, P) in ops
        1 <= q <= nqubits || throw(ArgumentError("qubit index $q out of bounds"))
        s[q] = only(string(P))
    end
    return String(s)
end

function _support(P::AbstractString, n::Integer)
    length(P) == n || throw(ArgumentError("Pauli string \"$P\" has length $(length(P)), expected $n"))
    qs = Int[]
    cs = UInt8[]
    for (q, c) in enumerate(P)
        c == 'I' && continue
        haskey(BASIS_CODE, c) || throw(ArgumentError("invalid letter $c in \"$P\""))
        push!(qs, q)
        push!(cs, BASIS_CODE[c])
    end
    return qs, cs
end

# A shot gives 3^w times the product of its outcomes on the support of P when all w bases match P, else 0.
# This is tr(P ρ̂) for the snapshot ρ̂ that inverse_channel builds.
function shadow_scores(bases::AbstractMatrix, outcomes::AbstractMatrix, paulis::AbstractVector{<:AbstractString})
    size(bases) == size(outcomes) || throw(DimensionMismatch("bases and outcomes must have the same size"))
    B = map(b -> BASIS_CODE[b], bases)
    shots, n = size(B)
    sup = [_support(P, n) for P in paulis]
    S = zeros(Float64, shots, length(paulis))
    Threads.@threads for k in eachindex(sup)
        qs, cs = sup[k]
        w = 3.0^length(qs)
        @inbounds for s in 1:shots
            v = w
            for j in eachindex(qs)
                if B[s, qs[j]] != cs[j]
                    v = 0.0
                    break
                end
                v *= outcomes[s, qs[j]]
            end
            S[s, k] = v
        end
    end
    return S
end

function median_of_means(scores::AbstractMatrix, ngroups::Integer)
    1 <= ngroups <= size(scores, 1) || throw(ArgumentError("Choose between 1 and $(size(scores, 1)) groups."))
    return [median(mean(view(scores, g:ngroups:size(scores, 1), k)) for g in 1:ngroups) for k in axes(scores, 2)]
end
median_of_means(scores::AbstractVector, ngroups::Integer) = only(median_of_means(reshape(scores, :, 1), ngroups))

estimate_paulis(bases, outcomes, paulis::AbstractVector{<:AbstractString}; ngroups::Integer = 1) =
    median_of_means(shadow_scores(bases, outcomes, paulis), ngroups)

LinearPrediction(paulis::AbstractVector{<:AbstractString}, data::NamedTuple{(:bases, :outcomes)}, ngroups::Integer) =
    estimate_paulis(data.bases, data.outcomes, paulis; ngroups)

# rotate qubit q so that the +1 eigenstate of X (code 1) or Y (code 2) becomes |0>
function _rotate!(v::AbstractVector{ComplexF64}, q::Integer, code::UInt8)
    code == 0x03 && return v
    st = 1 << (q - 1)
    r = 1 / sqrt(2)
    @inbounds for blk in 0:(2st):(length(v) - 1), i in (blk + 1):(blk + st)
        a0, a1 = v[i], v[i + st]
        if code == 0x01
            v[i], v[i + st] = (a0 + a1) * r, (a0 - a1) * r
        else
            v[i], v[i + st] = (a0 - im * a1) * r, (a0 + im * a1) * r
        end
    end
    return v
end

# measure qubits 1, 2, ... in turn, each from its probability given the earlier outcomes
function _shot!(out, v, pr, ψ, codes, u)
    copyto!(v, ψ)
    n = length(codes)
    for q in 1:n
        _rotate!(v, q, codes[q])
    end
    len = length(v)
    @inbounds for k in 1:len
        pr[k] = abs2(v[k])
    end
    @inbounds for q in 1:n
        p0 = p1 = 0.0
        for k in 1:2:len
            p0 += pr[k]
            p1 += pr[k + 1]
        end
        bit = u[q] < p0 / (p0 + p1) ? 0 : 1
        out[q] = bit == 0 ? 1 : -1
        len >>= 1
        for k in 1:len
            pr[k] = pr[2k - 1 + bit]
        end
    end
    return out
end

function sample_local_paulis(ψ::AbstractVector, nqubits::Integer, shots::Integer; rng::AbstractRNG = Random.default_rng())
    nqubits > 0 || throw(ArgumentError("Number of qubits must be positive."))
    shots > 0 || throw(ArgumentError("Number of shots must be positive."))
    bases = rand(rng, [:X, :Y, :Z], shots, nqubits)
    return (bases = bases, outcomes = measure_state_vector(ψ, bases; rng))
end

function measure_state_vector(ψ::AbstractVector, bases::AbstractMatrix; rng::AbstractRNG = Random.default_rng())
    shots, nqubits = size(bases)
    length(ψ) == 2^nqubits || throw(DimensionMismatch("state has length $(length(ψ)), expected 2^$nqubits"))
    # same order of random numbers as the original loop, so a seed gives the same outcomes
    u = Matrix{Float64}(undef, nqubits, shots)
    for s in 1:shots, q in 1:nqubits
        u[q, s] = rand(rng)
    end
    codes = permutedims(map(x -> BASIS_CODE[x], bases))
    out = Matrix{Int}(undef, nqubits, shots)
    ψc = Vector{ComplexF64}(ψ)
    chunks = collect(Iterators.partition(1:shots, cld(shots, Threads.nthreads())))
    Threads.@threads for ch in chunks
        v = similar(ψc)
        pr = Vector{Float64}(undef, length(ψc))
        for s in ch
            _shot!(view(out, :, s), v, pr, ψc, view(codes, :, s), view(u, :, s))
        end
    end
    return permutedims(out)
end
