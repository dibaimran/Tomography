using QuantumOptics
using Statistics
using Plots 
using Random


# 1. Define the lattice
# 3x3 grid
# Total number of qubits = 9

N = 3
nqubits = 9

# 2. Define the quantum system
# Basis for a single qubit
b = SpinBasis(1//2)
grid = [spinup(b) for i in 1:N, j in 1:N]

# Initial state |000000000⟩
ψ0 = tensor([grid[i,j] for i in 1:N for j in 1:N]...)

# Composite basis for all 9 qubits
q0 = basis(ψ0)

#this function takes a Pauli operator P, a qubit index i, the basis b, and the total number of qubits nqubits,
# and returns the tensor product of P on qubit i and identity operators on all other qubits.
function pauli_on_qubit(P, i, b, nqubits) # Place P on qubit i of the full system.
    1 <= i <= nqubits || throw(ArgumentError("qubit index out of bounds")) # Reject invalid qubit indices.
    operators = []
    identity_I = identityoperator(b)
    for q in 1:nqubits
        if q == i
            push!(operators, P)
        else
            push!(operators, identity_I)
        end
    end
    return tensor(operators...)# Build the tensor product without assigning mixed operator types into a vector.
end


# 5. Hamiltonian:generate the time evolution
#the format is H = aX + bY + cZ on every qubit
#example for H = Z1Z2-0.3X2, the terms and coefficients (parameters) are the follows
# terms = [puali_on_qubit(Z,1,b,9),puali_on_qubit(Z,2,b,9)]
#coefficents = [1,-0.3]

function make_hamiltonian(terms, coefficients)

    if isempty(terms)
        error("Provide at least one Hamiltonian term.")
    end
    if length(terms) != length(coefficients)
        error("Each term must have a coefficient.")
    end
    H = 0 * terms[1]
    for i in eachindex(terms)
        H += coefficients[i] * terms[i]
    end

    return H
end


# 6. Time evolution 
function evolve_system(ψ0, H, times)
    tout, states = timeevolution.schroedinger(times, ψ0, H)
    return tout, states
end


# 7. final interest measurements

using QuantumOptics
using Random

# the observables should be fed into the code with the following format
# IIIXXXIII 
#can be done by calling the function pauli_on_qubit()
function measure_paulis(ψ, observables, shots)
    results = Vector{Int}[]
    for P in observables

        # Compute the probability of outcome
        expectation = real(expect(P, ψ))
        p_plus = (1 + expectation) / 2
        #assert instead of clam
        # Store individual measurement outcomes
        outcomes = Int[]
        for _ in 1:shots

            if rand() < p_plus
                push!(outcomes, 1)
            else
                push!(outcomes, -1)
            end
        end
        push!(results, outcomes)
    end
    return results
end
 

#A seperate function for randomized measurements and classical shadows where we input the state ψ, the basis, number of qubits, and how many shots
#this functon will randomly select a basis for each qubit and measure the state in that basis
#the return value is a matrix of size(shots, nqubits) where each row in a meaurement shot and each column is a qubit 
function randomized_measurements(ψ, base, nqubits, shots)
    
    nqubits > 0 || throw(ArgumentError("Number of qubits must be positive."))
    shots > 0 || throw(ArgumentError("Number of shots must be positive."))
    #random number generator for reproducibility
    rng = Random.default_rng()

    #randomly select a basis for each qubit 
    bases = rand(rng, [:X, :Y, :Z], shots,nqubits)
    outcomes = zeros(Int, shots, nqubits)
    identity = identityoperator(base)

    #

    for shots in 1:shots # We process each independent measurement shot.
        collapsed_state = ψ # start the shot with a fresh copy of the state

        for q in 1:nqubits # We measure each qubit in the uniformly random selected basis. 
            b = bases[shots, q]  #measurement basis for the current qubit
        
            σ = b == :X ? sigmax(base) : b == :Y ? sigmay(base) : sigmaz(base)

            plus_local = 0.5 * (identity + σ) #project the outcome onto the +1 eigenstate of the selected Pauli operator
            plus_operator = pauli_on_qubit(plus_local, q, base, nqubits) #using the pauli_on_qubit function to create the operator for the specific qubit
            plus_state = plus_operator * collapsed_state
            p_plus = norm(plus_state)^2

            if rand(rng) < p_plus # randomly select the outcome based on the probability of measuring +1
                outcomes[shots, q] = 1
                collapsed_state = plus_state / sqrt(p_plus) # normalize the state after measurement
            else #store -1 otherwise
                outcomes[shots, q] = -1
                minus_local = 0.5 * (identity - σ) #project the outcome onto the -1 eigenstate of the selected Pauli operator
                minus_operator = pauli_on_qubit(minus_local, q, base, nqubits)
                minus_state = minus_operator * collapsed_state
                p_minus = norm(minus_state)^2
                collapsed_state = minus_state / sqrt(p_minus) # normalize the state after measurement
            end
        end    
    end
    return (bases = bases, outcomes = outcomes)      
end

#This function takes the bases and outcomes from the randomized measurements and constructs the local reverse-channel factors for each shot. 
#The output is a vector of operators, where each operator corresponds to a single shot's reverse-channel factor.
function inverse_channel(bases, outcomes, base)
    length(bases) == length(outcomes) || throw(ArgumentError("Bases and outcomes must have the same length."))
    shots, nqubits = size(bases) # we wanna perform the same number of shots as the randomized measurements
    snapshots = [] # Store the local reverse-channel factors for each shot.
    I_local = identityoperator(base)

    for shots in 1:shots # We process each independent measurement shot.
        factors = [] # Store the local factors for the current shot.
        for q in 1:nqubits
            basis = bases[shots, q]
            outcome = outcomes[shots, q]
            basis in (:X, :Y, :Z) || throw(ArgumentError("Invalid basis. Must be :X, :Y, or :Z.") )
            outcome in (-1, 1) || throw(ArgumentError("Invalid outcome. Must be -1 or 1."))

            σ = basis == :X ? sigmax(base) : basis == :Y ? sigmay(base) : sigmaz(base)
            factor = (I_local + 3 * outcome * σ) / 2#inverse operator for the classical shadow
            push!(factors, factor)
        end
        push!(snapshots, tensor(factors...)) #tensor product of all factors to get the snapshot for the shot    
    end 
    return snapshots
end 


#this function takes the snapshots and the observables and constructs an estimator for the expectation value of the observable.
function estimator(snapshots, observables)
    #TODO
    isempty(snapshots) && throw(ArgumentError("At least one snapshot is required."))

    estimates = []
    for O in observables
        scores = [real(tr(O * snapshot)) for snapshot in snapshots]
        push!(estimates, mean(scores))
    end
    return estimates

end    

function LinearPrediction(observables, snapshots, ngroups)
    #TODO
    #ngroups must be 
    1 <= ngroups <= length(snapshots) ||
        throw(ArgumentError("Choose between 1 and length(snapshots) groups."))
    group_means = zeros(ngroups, length(observables)) #we will store the mean of each group for each observable

    for g in 1:ngroups
        group = snapshots[g:ngroups:end] # Split the snapshots into ngroups groups.
        group_means[g, :] = estimator(group, observables) #compute the mean of each group for each observable
    end 
    return [median(group_means[:, i]) for i in 1:length(observables)]
end 

##example below demonstrates how the hamiltonian operator evolves the state over time

# Combine the first shot's factors into one full-system operator.
T = 0:0.1:5


# Define individual Pauli operators
# Run the example H = X₁X₂ + Z₃Z₅Z₇ - X₃X₄.
T = 0:0.1:5
X1 = pauli_on_qubit(sigmax(b), 1, b, nqubits)
X2 = pauli_on_qubit(sigmax(b), 2, b, nqubits)
X3 = pauli_on_qubit(sigmax(b), 3, b, nqubits)
X4 = pauli_on_qubit(sigmax(b), 4, b, nqubits)
X5 = pauli_on_qubit(sigmax(b), 5, b, nqubits)
X6 = pauli_on_qubit(sigmax(b), 6, b, nqubits)
X7 = pauli_on_qubit(sigmax(b), 7, b, nqubits)
X8 = pauli_on_qubit(sigmax(b), 8, b, nqubits)
X9 = pauli_on_qubit(sigmax(b), 9, b, nqubits)
Z1 = pauli_on_qubit(sigmaz(b), 1, b, nqubits)
Z2 = pauli_on_qubit(sigmaz(b), 2, b, nqubits)
Z3 = pauli_on_qubit(sigmaz(b), 3, b, nqubits)
Z4 = pauli_on_qubit(sigmaz(b), 4, b, nqubits)
Z5 = pauli_on_qubit(sigmaz(b), 5, b, nqubits)
Z6 = pauli_on_qubit(sigmaz(b), 6, b, nqubits)
Z7 = pauli_on_qubit(sigmaz(b), 7, b, nqubits)
Z8 = pauli_on_qubit(sigmaz(b), 8, b, nqubits)
Z9 = pauli_on_qubit(sigmaz(b), 9, b, nqubits)

term1 = X1 * X2
term2 = Z3 * Z5 * Z7
term3 = X3 * X4
H1 = make_hamiltonian([term1, term2, term3], [1.0, 1.0, -1.0])
timesouts, states = evolve_system(ψ0, H1, T)
measure_observables1 = [term3] #we will measure the expectation value of X3X4 after the evolution

data = randomized_measurements(states[end], b, nqubits, 1000) # Measure the final evolved state.
snapshots = inverse_channel(data.bases, data.outcomes, b) # Build local reverse-channel factors for every shot.

prediction = LinearPrediction(measure_observables1, snapshots, 5) # Use 5 groups for the linear prediction.
exact = real(expect(measure_observables1[1], states[end]))
println("Measurement bases: ", data.bases[1, :])
println("Shadow estimate: ", prediction)
println("Exact expectation: ", exact)

println("")
println("--------------------")
println("")

#H2 = X2X3X4 + Z2Z3Z7 - Z1X2X8
H2 = make_hamiltonian([X1 * X3 * X4, Z2*Z3*Z7, Z1*X2*X8], [1.0, 1.0,- 1.0])
#H3 = Z1Z2Z3 + X4Z5X6 - X1X2X9
H3 = make_hamiltonian([Z1 * Z2 * Z3, X4 * Z5 * X6, X1 * X2 * X9], [1.0, 1.0, -1.0])
#H4 = X1X5X6 - Z6Z7Z8 + X2X3X4
H4 = make_hamiltonian([X1 * X5 * X6, Z6 * Z7 * Z8, X2 * X3 * X4], [1.0, -1.0, 1.0])
#H5 = X2X5X7 + Z1Z2Z3 + X8X9Z7
H5 = make_hamiltonian([X2 * X5 * X7, Z1 * Z2 * Z3, X8 * X9 * Z7], [1.0, 1.0, 1.0])

timeouts_H2, states_H2  = evolve_system(ψ0, H2, T)
timeouts_H3, states_H3  = evolve_system(ψ0, H3, T)
timeouts_H4, states_H4  = evolve_system(ψ0, H4, T)
timeouts_H5, states_H5  = evolve_system(ψ0, H5, T)

measure_observables2 = [X1 * X3 * X4] #we will measure the expectation value of X1X2X3 after the evolution
data_H2 = randomized_measurements(states_H2[end], b, nqubits, 1000) # Measure the final evolved state.
snapshots_H2 = inverse_channel(data_H2.bases, data_H2.outcomes, b) # Build local reverse-channel factors for every shot.
prediction_H2 = LinearPrediction(measure_observables2, snapshots_H2, 5) # Use 5 groups for the linear prediction.
exact_H2 = real(expect(measure_observables2[1], states_H2[end]))
println("")
println("Shadow estimate: ", prediction_H2)
println("Exact expectation: ", exact_H2)

measure_observable3 = [X4*Z5*X6] #we will measure the expectation value of Z1Z2Z3 after the evolution
data_H3 = randomized_measurements(states_H3[end], b, nqubits, 1000) # Measure the final evolved state.
snapshots_H3 = inverse_channel(data_H3.bases, data_H3.outcomes, b) # Build local reverse-channel factors for every shot.
prediction_H3 = LinearPrediction(measure_observable3, snapshots_H3, 5) # Use 5 groups for the linear prediction.
exact_H3 = real(expect(measure_observable3[1], states_H3[end]))
println("")
println("Shadow estimate: ", prediction_H3)
println("Exact expectation: ", exact_H3)
println("---------------------")
println("Now we will show the classical shadow method on a GHZ state.")

ψ_ones = tensor([spindown(b) for _ in 1:nqubits]...)
ψ_ghz = (ψ0 + ψ_ones) / sqrt(2) #


#the observable we wanna to measure is 
X_all = tensor([sigmax(b) for _ in 1:nqubits]...)
data2= randomized_measurements(ψ_ghz, b, nqubits,10) # Measure the GHZ state.
snapshots2= inverse_channel(data2.bases, data2.outcomes, b)
estimates = LinearPrediction([X_all], snapshots2, 5) # Use 5 groups for the linear prediction.
println("Shadow estimate: ", estimates)
println("Exact expectation: ", real(expect(X_all, ψ_ghz)))

#we plot the expectation value of the observable X_all as a function of the number of shots
# Set the largest shot count and the number of groups for median-of-means.
max_shots = 20000
n_groups = 5

# Collect randomized measurements of the evolved state just once.
data = randomized_measurements(states[end], b, nqubits, max_shots)

# Compute the exact expectation of X₃X₄ for comparison.
exact = real(expect(term3, states[end]))

# For X₃X₄, a shot contributes 9 times the outcome product
# when qubits 3 and 4 were both measured in the X basis; otherwise it contributes 0.
shadow_scores = zeros(Float64, max_shots)
for shot in 1:max_shots
    if data.bases[shot, 3] == :X && data.bases[shot, 4] == :X
        shadow_scores[shot] = 9 * data.outcomes[shot, 3] * data.outcomes[shot, 4]
    end
end

# Evaluate the estimate at increasing shot counts.
# Counts are multiples of n_groups so each group has the same number of shots.
shot_counts = collect(50:50:max_shots)
shadow_estimates = Float64[]

for nshots in shot_counts
    # Match LinearPrediction's interleaved grouping of the shot scores.
    group_means = [
        mean(shadow_scores[group:n_groups:nshots])
        for group in 1:n_groups
    ]
    push!(shadow_estimates, median(group_means))
end

# Epsilon is the absolute difference between the shadow estimate and exact value.
epsilon = abs.(shadow_estimates .- exact)

# Plot how the absolute error changes as more shots are used.
plot(
    shot_counts,
    epsilon;
    marker = :none,
    linestyle = :solid,
    linewidth = 2,
    xlabel = "Number of shots",
    ylabel = "error ε",
    title = "Classical-shadow error vs. number of shots",
    label = "|shadow estimate − exact expectation|",
)

# Calculate direct shadow scores for H2's current observable, X₁X₃X₄.
data_H2_plot = randomized_measurements(states_H2[end], b, nqubits, max_shots)
shadow_scores_H2 = zeros(Float64, max_shots)

for shot in 1:max_shots
    if data_H2_plot.bases[shot, 1] == :X &&
       data_H2_plot.bases[shot, 3] == :X &&
       data_H2_plot.bases[shot, 4] == :X
        shadow_scores_H2[shot] =
            27 * data_H2_plot.outcomes[shot, 1] *
                 data_H2_plot.outcomes[shot, 3] *
                 data_H2_plot.outcomes[shot, 4]
    end
end

# Calculate direct shadow scores for H3's observable, X₄Z₅X₆.
data_H3_plot = randomized_measurements(states_H3[end], b, nqubits, max_shots)
shadow_scores_H3 = zeros(Float64, max_shots)

for shot in 1:max_shots
    if data_H3_plot.bases[shot, 4] == :X &&
       data_H3_plot.bases[shot, 5] == :Z &&
       data_H3_plot.bases[shot, 6] == :X
        shadow_scores_H3[shot] =
            27 * data_H3_plot.outcomes[shot, 4] *
                 data_H3_plot.outcomes[shot, 5] *
                 data_H3_plot.outcomes[shot, 6]
    end
end

# Compute H2's median-of-means estimates and absolute errors.
exact_H2_plot = real(expect(measure_observables2[1], states_H2[end]))
shadow_estimates_H2 = Float64[]

for nshots in shot_counts
    group_means_H2 = [
        mean(shadow_scores_H2[group:n_groups:nshots])
        for group in 1:n_groups
    ]
    push!(shadow_estimates_H2, median(group_means_H2))
end

epsilon_H2 = abs.(shadow_estimates_H2 .- exact_H2_plot)

# Compute H3's median-of-means estimates and absolute errors.
exact_H3_plot = real(expect(measure_observable3[1], states_H3[end]))
shadow_estimates_H3 = Float64[]

for nshots in shot_counts
    group_means_H3 = [
        mean(shadow_scores_H3[group:n_groups:nshots])
        for group in 1:n_groups
    ]
    push!(shadow_estimates_H3, median(group_means_H3))
end

epsilon_H3 = abs.(shadow_estimates_H3 .- exact_H3_plot)

# Plot the existing H1 error curve and add H2 and H3.
p = plot(
    shot_counts,
    epsilon;
    marker = :none,
    linewidth = 2,
    grid = true,
    xlabel = "Number of shots",
    ylabel = "Error ε",
    title = "Classical-shadow error vs. number of shots",
    label = "Hamiltonian 1: observable X₃X₄",
)

plot!(p, shot_counts, epsilon_H2; marker = :none, linewidth = 2, label = "Hamiltonian 2: observable X₁X₃X₄")
plot!(p, shot_counts, epsilon_H3; marker = :none, linewidth = 2, label = "Hamiltonian 3: observable X₄Z₅X₆")

display(p)

