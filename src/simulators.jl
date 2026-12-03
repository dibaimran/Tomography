# Sites are numbered row by row, site(x, y) = (y - 1) * Lx + x, like the qubits in the 3x3 script.
struct PauliModel
    Lx::Int
    Ly::Int
    terms::Vector{Pair{String,Float64}}
    name::String
    function PauliModel(Lx, Ly, terms, name = "model")
        n = Lx * Ly
        for (P, _) in terms
            length(P) == n && all(in("IXYZ"), P) || throw(ArgumentError("term \"$P\" is not a Pauli string on $n sites"))
        end
        return new(Lx, Ly, [String(P) => Float64(c) for (P, c) in terms], String(name))
    end
end

nsites(m::PauliModel) = m.Lx * m.Ly
site(x, y, Lx) = (y - 1) * Lx + x

# H1 to H5 as written in Estimator_Simulation.jl
function example_model(name::AbstractString)
    t(ops...) = pauli_string(9, ops...)
    terms = Dict(
        "H1" => [t(1 => :X, 2 => :X) => 1.0, t(3 => :Z, 5 => :Z, 7 => :Z) => 1.0, t(3 => :X, 4 => :X) => -1.0],
        "H2" => [t(1 => :X, 3 => :X, 4 => :X) => 1.0, t(2 => :Z, 3 => :Z, 7 => :Z) => 1.0, t(1 => :Z, 2 => :X, 8 => :X) => -1.0],
        "H3" => [t(1 => :Z, 2 => :Z, 3 => :Z) => 1.0, t(4 => :X, 5 => :Z, 6 => :X) => 1.0, t(1 => :X, 2 => :X, 9 => :X) => -1.0],
        "H4" => [t(1 => :X, 5 => :X, 6 => :X) => 1.0, t(6 => :Z, 7 => :Z, 8 => :Z) => -1.0, t(2 => :X, 3 => :X, 4 => :X) => 1.0],
        "H5" => [t(2 => :X, 5 => :X, 7 => :X) => 1.0, t(1 => :Z, 2 => :Z, 3 => :Z) => 1.0, t(8 => :X, 9 => :X, 7 => :Z) => 1.0])
    haskey(terms, name) || throw(ArgumentError("unknown model $name; use H1 … H5"))
    return PauliModel(3, 3, terms[name], name)
end

function _bonds(Lx, Ly; periodic = false)
    out = Tuple{Int,Int}[]
    for y in 1:Ly, x in 1:Lx
        (x < Lx || (periodic && Lx > 2)) && push!(out, (site(x, y, Lx), site(mod1(x + 1, Lx), y, Lx)))
        (y < Ly || (periodic && Ly > 2)) && push!(out, (site(x, y, Lx), site(x, mod1(y + 1, Ly), Lx)))
    end
    return out
end

function tfim_model(Lx, Ly; J = 1.0, h = 1.0, periodic = false)
    n = Lx * Ly
    terms = [pauli_string(n, i => :Z, j => :Z) => -J for (i, j) in _bonds(Lx, Ly; periodic)]
    append!(terms, [pauli_string(n, i => :X) => -h for i in 1:n])
    return PauliModel(Lx, Ly, terms, "tfim(J=$J,h=$h)")
end

function heisenberg_model(Lx, Ly; J = 1.0, periodic = false)
    n = Lx * Ly
    terms = [pauli_string(n, i => P, j => P) => J for (i, j) in _bonds(Lx, Ly; periodic) for P in (:X, :Y, :Z)]
    return PauliModel(Lx, Ly, terms, "heisenberg(J=$J)")
end

# MPS chain order: row 1 left to right, row 2 right to left, ...
snake_order(Lx, Ly) = [site(isodd(y) ? x : Lx + 1 - x, y, Lx) for y in 1:Ly for x in 1:Lx]

function initial_bits(m::PauliModel, initial::Symbol)
    initial == :zeros && return zeros(Int, nsites(m))
    initial == :neel && return [isodd(x + y) ? 1 : 0 for y in 1:m.Ly for x in 1:m.Lx]
    throw(ArgumentError("initial state must be :zeros or :neel"))
end

abstract type Backend end

Base.@kwdef struct ExactBackend <: Backend
    krylovdim::Int = 30
    tol::Float64 = 1e-12
end

Base.@kwdef struct MPSBackend <: Backend
    method::Symbol = :trotter
    maxdim::Int = 256
    cutoff::Float64 = 1e-10
    time_step::Float64 = 0.025
    expand::Bool = true
    nsweeps::Int = 10
end

struct ExactState
    model::PauliModel
    ψ::Vector{ComplexF64}
end

function prepare_state end
function random_pauli_measurements(state, shots::Integer, rng::AbstractRNG)
    bases = rand(rng, [:X, :Y, :Z], shots, nsites(state))
    return (bases = bases, outcomes = measure_in_bases(state, bases, rng))
end

function measure_in_bases end
function exact_expectation end
run_info(::ExactState) = Dict{String,Any}()
function state_vector end

# P|k> = i^(number of Y) (-1)^popcount(z & k) |k xor x>
function _masks(P::AbstractString)
    x = z = UInt64(0)
    ny = 0
    for (q, c) in enumerate(P)
        bit = UInt64(1) << (q - 1)
        c in "XY" && (x |= bit)
        c in "ZY" && (z |= bit)
        c == 'Y' && (ny += 1)
    end
    return x, z, (1.0im)^ny
end

# H without a matrix: the diagonal part is stored once, the rest grouped by which bits get flipped
struct PauliSumOperator
    diag::Vector{Float64}
    groups::Vector{Tuple{UInt64,Vector{Tuple{UInt64,ComplexF64}}}}
end

function PauliSumOperator(m::PauliModel)
    n = nsites(m)
    diag = zeros(Float64, 2^n)
    byx = Dict{UInt64,Vector{Tuple{UInt64,ComplexF64}}}()
    for (P, c) in m.terms
        x, z, ph = _masks(P)
        if x == 0
            Threads.@threads for k in 0:(2^n - 1)
                @inbounds diag[k + 1] += isodd(count_ones(z & UInt64(k))) ? -c : c
            end
        else
            push!(get!(byx, x, Tuple{UInt64,ComplexF64}[]), (z, ph * c))
        end
    end
    return PauliSumOperator(diag, [(x, zs) for (x, zs) in sort!(collect(byx); by = first)])
end

function apply_model!(out::AbstractVector{ComplexF64}, H::PauliSumOperator, v::AbstractVector{ComplexF64})
    out .= H.diag .* v
    for (x, zs) in H.groups
        Threads.@threads for k in 0:(length(v) - 1)
            a = zero(ComplexF64)
            @inbounds for (z, c) in zs
                a += isodd(count_ones(z & UInt64(k))) ? -c : c
            end
            @inbounds out[(k ⊻ x) + 1] += a * v[k + 1]
        end
    end
    return out
end

function pauli_expectation(ψ::AbstractVector, P::AbstractString)
    x, z, ph = _masks(P)
    acc = zero(ComplexF64)
    @inbounds for k in 0:(length(ψ) - 1)
        acc += conj(ψ[(k ⊻ x) + 1]) * (isodd(count_ones(z & UInt64(k))) ? -ph : ph) * ψ[k + 1]
    end
    return real(acc)
end

function product_state_vector(bits::AbstractVector{<:Integer})
    ψ = zeros(ComplexF64, 2^length(bits))
    ψ[1 + sum(b << (q - 1) for (q, b) in enumerate(bits); init = 0)] = 1
    return ψ
end

function prepare_state(m::PauliModel, params::NamedTuple, b::ExactBackend)
    n = nsites(m)
    n <= 30 || throw(ArgumentError("$n qubits is too many for the exact backend"))
    op = PauliSumOperator(m)
    H(v) = apply_model!(similar(v), op, v)
    if get(params, :ground, false)
        v0 = normalize!(randn(StableRNGs.StableRNG(1), ComplexF64, 2^n))
        _, vecs, info = KrylovKit.eigsolve(H, v0, 1, :SR; ishermitian = true, krylovdim = b.krylovdim, tol = b.tol)
        info.converged >= 1 || @warn "ground state not converged" info
        return ExactState(m, normalize!(vecs[1]))
    end
    ψ0 = product_state_vector(initial_bits(m, get(params, :initial, :zeros)))
    t = params.t
    t == 0 && return ExactState(m, ψ0)
    ψ, info = KrylovKit.exponentiate(H, -im * t, ψ0; ishermitian = true, krylovdim = b.krylovdim, tol = b.tol)
    info.converged == 1 || @warn "time evolution not converged" info
    return ExactState(m, ψ)
end

measure_in_bases(s::ExactState, bases::AbstractMatrix, rng::AbstractRNG) = measure_state_vector(s.ψ, bases; rng)
exact_expectation(s::ExactState, P::AbstractString) = pauli_expectation(s.ψ, P)
state_vector(s::ExactState) = s.ψ
nsites(s::ExactState) = nsites(s.model)
