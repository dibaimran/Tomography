function pauli_on_qubit(P, i, b, nqubits)
    1 <= i <= nqubits || throw(ArgumentError("qubit index out of bounds"))
    identity_I = identityoperator(b)
    return tensor((q == i ? P : identity_I for q in 1:nqubits)...)
end

function make_hamiltonian(terms, coefficients)
    isempty(terms) && error("Provide at least one Hamiltonian term.")
    length(terms) == length(coefficients) || error("Each term must have a coefficient.")
    H = 0 * terms[1]
    for i in eachindex(terms)
        H += coefficients[i] * terms[i]
    end
    return H
end

evolve_system(ψ0, H, times; kwargs...) = timeevolution.schroedinger(times, ψ0, H; kwargs...)

function measure_paulis(ψ, observables, shots; rng::AbstractRNG = Random.default_rng())
    results = Vector{Int}[]
    for P in observables
        p_plus = (1 + real(expect(P, ψ))) / 2
        push!(results, [rand(rng) < p_plus ? 1 : -1 for _ in 1:shots])
    end
    return results
end

randomized_measurements(ψ, base, nqubits, shots; rng::AbstractRNG = Random.default_rng()) =
    sample_local_paulis(ψ.data, nqubits, shots; rng)

function inverse_channel(bases, outcomes, base)
    length(bases) == length(outcomes) || throw(ArgumentError("Bases and outcomes must have the same length."))
    shots, nqubits = size(bases)
    I_local = identityoperator(base)
    σs = Dict(:X => sigmax(base), :Y => sigmay(base), :Z => sigmaz(base))
    function factor(s, q)
        basis, outcome = bases[s, q], outcomes[s, q]
        basis in (:X, :Y, :Z) || throw(ArgumentError("Invalid basis. Must be :X, :Y, or :Z."))
        outcome in (-1, 1) || throw(ArgumentError("Invalid outcome. Must be -1 or 1."))
        return (I_local + 3 * outcome * σs[basis]) / 2
    end
    return [tensor((factor(s, q) for q in 1:nqubits)...) for s in 1:shots]
end

function estimator(snapshots, observables)
    isempty(snapshots) && throw(ArgumentError("At least one snapshot is required."))
    return [mean(real(tr(O * snapshot)) for snapshot in snapshots) for O in observables]
end

function LinearPrediction(observables, snapshots, ngroups)
    1 <= ngroups <= length(snapshots) || throw(ArgumentError("Choose between 1 and length(snapshots) groups."))
    group_means = zeros(ngroups, length(observables))
    for g in 1:ngroups
        group_means[g, :] = estimator(snapshots[g:ngroups:end], observables)
    end
    return [median(group_means[:, i]) for i in 1:length(observables)]
end
