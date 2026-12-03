module TomographyITensorsExt

using Tomography
using Tomography: PauliModel, MPSBackend, nsites, snake_order, initial_bits, BASIS_CODE
using ITensors, ITensorMPS
using LinearAlgebra, Random, StableRNGs

struct MPSState
    model::PauliModel
    psi::MPS
    order::Vector{Int}
    pos::Vector{Int}
    tensors::Vector{Array{ComplexF64,3}}
    info::Dict{String,Any}
end

const PAULI = Dict('I' => ComplexF64[1 0; 0 1], 'X' => ComplexF64[0 1; 1 0], 'Y' => ComplexF64[0 -im; im 0],
                   'Z' => ComplexF64[1 0; 0 -1])

mutable struct TruncationObserver
    total::Float64
    max::Float64
end
function ITensorMPS.update_observer!(o::TruncationObserver; spec = nothing, kwargs...)
    if spec !== nothing
        o.total += spec.truncerr
        o.max = max(o.max, spec.truncerr)
    end
    return o
end

function model_mpo(m::PauliModel, sites, pos)
    os = OpSum()
    for (P, c) in m.terms
        args = Any[]
        for (q, ch) in enumerate(P)
            ch == 'I' && continue
            push!(args, string(ch), pos[q])
        end
        os += (c, args...)
    end
    return MPO(os, sites)
end

# one gate exp(-iτ Σ c P) per set of sites; apply() inserts swaps for sites that are far apart on the chain
function trotter_gates(m::PauliModel, sites, pos, τ)
    groups = Dict{Vector{Int},Matrix{ComplexF64}}()
    for (P, c) in m.terms
        S = sort([pos[q] for q in eachindex(P) if P[q] != 'I'])
        letter = Dict(pos[q] => P[q] for q in eachindex(P) if P[q] != 'I')
        M = reduce(kron, [PAULI[letter[p]] for p in reverse(S)])
        groups[S] = get(groups, S, zeros(ComplexF64, size(M))) + c * M
    end
    return [ITensor(reshape(exp(-im * τ * Hermitian(Hs)), ntuple(_ -> 2, 2length(S))), [sites[p]' for p in S]...,
                    [sites[p] for p in S]...) for (S, Hs) in sort!(collect(groups); by = first)]
end

function _tensors(psi::MPS)
    psi = orthogonalize(psi, 1)
    n = length(psi)
    out = Vector{Array{ComplexF64,3}}(undef, n)
    for j in 1:n
        s = siteind(psi, j)
        l = j > 1 ? linkind(psi, j - 1) : nothing
        r = j < n ? linkind(psi, j) : nothing
        A = Array{ComplexF64}(array(psi[j], filter(!isnothing, [l, s, r])...))
        out[j] = reshape(A, l === nothing ? 1 : dim(l), dim(s), r === nothing ? 1 : dim(r))
    end
    return out
end

function Tomography.prepare_state(m::PauliModel, params::NamedTuple, b::MPSBackend)
    n = nsites(m)
    order = snake_order(m.Lx, m.Ly)
    pos = invperm(order)
    sites = siteinds("Qubit", n)
    H = model_mpo(m, sites, pos)
    info = Dict{String,Any}("mpo_maxdim" => maxlinkdim(H), "backend" => b)
    obs = TruncationObserver(0.0, 0.0)
    elapsed = @elapsed if get(params, :ground, false)
        psi0 = random_mps(StableRNG(1), ComplexF64, sites; linkdims = 4)
        dims = [min(b.maxdim, d) for d in (10, 20, 50, 100, 200, b.maxdim)]
        E, psi = dmrg(H, psi0; nsweeps = b.nsweeps, maxdim = dims, cutoff = b.cutoff, outputlevel = 0)
        info["energy"] = E
        info["energy_variance"] = real(inner(H, psi, H, psi)) - E^2
    else
        bits = initial_bits(m, get(params, :initial, :zeros))
        psi = MPS(ComplexF64, sites, [string(bits[order[p]]) for p in 1:n])
        t = params.t
        nsteps = max(1, round(Int, t / b.time_step))
        dt = t / nsteps
        if b.method == :tdvp
            for _ in 1:nsteps
                # without this, TDVP cannot build correlations between far-apart sites from a product state
                b.expand && (psi = expand(psi, H; alg = "global_krylov", cutoff = b.cutoff))
                psi = tdvp(H, -im * dt, psi; nsteps = 1, maxdim = b.maxdim, cutoff = b.cutoff, nsite = 2, normalize = true,
                           outputlevel = 0, (observer!) = obs)
            end
        elseif b.method == :trotter
            g = trotter_gates(m, sites, pos, dt / 2)
            step = [g; reverse(g)]
            for _ in 1:nsteps
                psi = apply(step, psi; maxdim = b.maxdim, cutoff = b.cutoff)
                w = 1 - norm(psi)^2
                obs.total += max(w, 0.0)
                obs.max = max(obs.max, w)
                normalize!(psi)
            end
        else
            throw(ArgumentError("method must be :trotter or :tdvp"))
        end
    end
    normalize!(psi)
    info["seconds"] = elapsed
    info["maxlinkdim"] = maxlinkdim(psi)
    info["truncerr_total"] = obs.total
    info["truncerr_max"] = obs.max
    return MPSState(m, psi, order, pos, _tensors(psi), info)
end

# rows: the two outcome states of each basis
const BRAS = Dict(0x01 => [1 1; 1 -1] / sqrt(2), 0x02 => [1 -im; 1 im] / sqrt(2), 0x03 => ComplexF64[1 0; 0 1])

Tomography.nsites(s::MPSState) = nsites(s.model)

function Tomography.measure_in_bases(s::MPSState, bases::AbstractMatrix, rng::AbstractRNG)
    n = nsites(s.model)
    shots = size(bases, 1)
    size(bases, 2) == n || throw(DimensionMismatch("bases have $(size(bases, 2)) columns for $n sites"))
    u = Matrix{Float64}(undef, n, shots)
    for k in 1:shots, p in 1:n
        u[p, k] = rand(rng)
    end
    outcomes = Matrix{Int}(undef, shots, n)
    chunks = collect(Iterators.partition(1:shots, cld(shots, Threads.nthreads())))
    Threads.@threads for ch in chunks
        w = [zeros(ComplexF64, size(A, 3)) for A in s.tensors, _ in 1:2]
        for k in ch
            v = ones(ComplexF64, 1)
            for p in 1:n
                A = s.tensors[p]
                q = s.order[p]
                M = BRAS[BASIS_CODE[bases[k, q]]]
                w0, w1 = w[p, 1], w[p, 2]
                fill!(w0, 0); fill!(w1, 0)
                for sidx in 1:2
                    vA = transpose(transpose(v) * view(A, :, sidx, :))
                    w0 .+= M[1, sidx] .* vA
                    w1 .+= M[2, sidx] .* vA
                end
                p0, p1 = sum(abs2, w0), sum(abs2, w1)
                if u[p, k] < p0 / (p0 + p1)
                    outcomes[k, q] = 1
                    v = w0 ./ sqrt(p0)
                else
                    outcomes[k, q] = -1
                    v = w1 ./ sqrt(p1)
                end
            end
        end
    end
    return outcomes
end

function Tomography.exact_expectation(s::MPSState, P::AbstractString)
    length(P) == nsites(s.model) || throw(ArgumentError("Pauli string of length $(length(P)) on $(nsites(s.model)) sites"))
    last = maximum((s.pos[q] for q in eachindex(P) if P[q] != 'I'); init = 0)
    last == 0 && return 1.0
    L = ones(ComplexF64, 1, 1)
    for p in 1:last
        A = s.tensors[p]
        O = PAULI[P[s.order[p]]]
        Lnew = zeros(ComplexF64, size(A, 3), size(A, 3))
        for a in 1:2, b in 1:2
            O[a, b] == 0 && continue
            Lnew .+= O[a, b] .* (view(A, :, a, :)' * L * view(A, :, b, :))
        end
        L = Lnew
    end
    return real(tr(L))
end

function Tomography.state_vector(s::MPSState)
    n = nsites(s.model)
    return ITensors.@disable_warn_order begin
        T = prod(s.psi[p] for p in 1:n)
        vec(Array{ComplexF64}(array(T, [siteind(s.psi, s.pos[q]) for q in 1:n]...)))
    end
end

Tomography.run_info(s::MPSState) = s.info

end
