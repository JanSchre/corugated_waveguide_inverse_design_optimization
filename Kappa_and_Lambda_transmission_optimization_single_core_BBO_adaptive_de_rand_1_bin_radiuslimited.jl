using Dates, DifferentialEquations, Plots, LinearAlgebra, BenchmarkTools, DSP, FFTW, Interpolations,CSV ,DataFrames
using Optimization, OptimizationBBO, LsqFit

# Define the path to the folder where all plots will be saved
# local path
plots_folder_path = "D:/Documents/CFEL/Masterthesis/Local Code/Plots/optimization intermediat steps/eliminating_phase_jumps_test/"
# remote path
# plots_folder_path = "/home/schreibj/Documents/corugated_waveguide_simulation/D/Documents/CFEL/Masterthesis/Local Code/Plots/optimization intermediat steps/unwrapping_error_test"
# quadratic_phase_optim_flat_amp_target_6000s_close_initial_conditions_26.07.24

# Function to ensure the plots folder exists, creates it if it doesn't
function ensure_plots_folder_exists(path)
    if !isdir(path)
        mkpath(path)
    end
end

# Ensure the plots folder exists
ensure_plots_folder_exists(plots_folder_path)

# Get the current date and time
now = Dates.now()
const timestamp = Dates.format(now, "yyyy-mm-dd_HH-MM-SS")

# Define the maximum time for the optimization
const max_time_optim = 100 # seconds
# Define the number of points in the optimization grid
const npts = 20

# Range of detunings to covers
const δ₀ = collect(-3:0.005:3) # Detuning (normalized units) 

# Length of the waveguide
const L = 20.0

# Define a global arrays for the objective function values 
global objective_function_values_diff_to_amplitude_target = []
global objective_function_values_diff_to_phase_target = []
global objective_function_values_smoothness_condition = []
# Define global arrays for amplitude and phase values for reflection and transmission for extraction
global reflection_amplitude_and_phase_array = [[], []]
global transmission_amplitude_and_phase_array = [[], []]


# Inintial conditions
u0 = Array{ComplexF64,2}(undef, (size(collect(-3:0.005:3), 1), 2))
# For benchmarking:
# u0 = Array{ComplexF64,2}(undef, (size(collect(LinRange(-3,3,2000)), 1), 2))
u0[:, 1] .= 0.0
u0[:, 2] .= 1.0

## Amplitude_target
## Flat band
amplitude_target = abs.(collect(-3:0.005:3)) .< 3.1
## One bandgap
# amplitude_target = abs.(collect(-3:0.005:3)) .< 1.0
## Two bandgaps
# amplitude_target = (abs.(δ₀ .- 1) .< 0.5) .| (abs.(δ₀ .+ 1) .< 0.5) # two bandgaps # try to make a own guess. # make connection to Haus 2 kappa guess for inf grating
## Three bandgaps
# amplitude_target = (abs.(δ₀ .- 1) .< 0.5) .| (abs.(δ₀ .+ 1) .< 0.5) .| (abs.(δ₀ .+ 2.5) .< 0.5) .| (abs.(δ₀ .- 2.5) .< 0.5) # four bandgaps
# amplitude_target = abs.(δ).^2 # Aplitude cant be > 1 as it is normalized...

## Phase_target
## quadratic phase
phase_target = 5*δ₀.^2


function coupled_mode_equations!(du::Array{ComplexF64,2}, u::Array{ComplexF64,2}, params, z)
    # Unpack parameters
    κ, Δ, δ₀ = params
    κ = κ(z)        # Evaluate the coupling coefficient for the current position
    δ = δ₀ .- Δ(z)   # Compute detuning 

    dA = @view du[:, 1]
    dB = @view du[:, 2]
    A = @view u[:, 1]
    B = @view u[:, 2]

    # Compute RHS of the coupled mode equations
    @. dA = -1im * δ * A + κ * B
    @. dB = 1im * δ * B + conj(κ) * A
end

function eliminate_jumps(data::Vector{Float64}, threshold::Float64)
    n = length(data)
    corrected_data = copy(data)  # Create a copy of the data to modify
    jump_adjustments = Float64[]  # Array to store the size of adjustments

    # Calculate differences and identify jumps
    for i in 2:n
        delta = corrected_data[i] - corrected_data[i-1]
        if abs(delta) > threshold
            push!(jump_adjustments, delta)  # Store the delta that exceeds the threshold
        else
            push!(jump_adjustments, 0.0)  # No adjustment needed
        end
    end

    # Apply adjustments for detected jumps
    for i in 2:n
        if jump_adjustments[i-1] != 0  # Check if there was a jump
            adjustment = jump_adjustments[i-1]
            # Decide direction of the adjustment
            if adjustment > threshold
                corrected_data[i:end] .-= adjustment
            elseif adjustment < -threshold
                corrected_data[i:end] .+= -adjustment
            end
        end
    end

    return corrected_data
end

function eliminate_jumps_2d(data::Array{Float64, 2}, threshold::Float64 = 2.5, dim::Int = 2)
    n1, n2 = size(data)
    corrected_data = copy(data)  # Create a copy of the data to modify

    if dim == 1  # Eliminate jumps along rows
        for j in 1:n2
            corrected_data[:, j] = eliminate_jumps(collect(data[:, j]), threshold)
        end
    elseif dim == 2  # Eliminate jumps along columns
        for i in 1:n1
            corrected_data[i, :] = eliminate_jumps(collect(data[i, :]), threshold)
        end
    else
        error("Dimension must be 1 (rows) or 2 (columns)")
    end

    return corrected_data
end

function max_consecutive_difference(arr::AbstractVector)
    # Ensure the array has at least two elements
    if length(arr) < 2
        throw(ArgumentError("Array must have at least two elements"))
    end

    # Calculate the differences between consecutive elements
    differences = diff(arr)

    # Find and return the maximum difference
    return maximum(abs.(differences))
end

function eval_reflection(u, p)
    δ₀ = p
    # npts = 192
    # Defining interpolation functions for κ and Λ
    κ = scale(interpolate(u[1:npts], BSpline(Linear())), range(0, L, length=npts))
    Δ = scale(interpolate(u[npts+1:end], BSpline(Linear())), range(0, L, length=npts))
    
    z_intermediate = collect(LinRange(0, L, npts))
    κ_intermediate = κ(z_intermediate)
    Δ_intermediate = Δ(z_intermediate)
    # δ_intermediate = δ₀_intermediate .- Δ_intermediate
    
    # Create the ODE problem
    params = (κ, Δ, δ₀)
    prob_coupled_modes = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)

    # Only evaluate the solution a 0 and L (we only need the initial and final values)
    sol_coupled_modes = solve(prob_coupled_modes, RK4(), reltol=1e-4, abstol=1e-4, saveat=prob_coupled_modes.tspan)

    # Transmission and reflection coefficients
    r = sol_coupled_modes.u[end][:, 1] ./ sol_coupled_modes.u[end][:, 2]

    # return r, t, κ_intermediate, Δ_intermediate, δ_intermediate, δ₀_intermediate, z_intermediate
    return r, κ_intermediate, Δ_intermediate
end

function eval_transmission(u, p)
    δ₀ = p

    # Defining interpolation functions for κ and Λ
    κ = scale(interpolate(u[1:npts], BSpline(Linear())), range(0, L, length=npts))
    Δ = scale(interpolate(u[npts+1:end], BSpline(Linear())), range(0, L, length=npts))
    
    z_intermediate = collect(LinRange(0, L, npts))
    κ_intermediate = κ(z_intermediate)
    Δ_intermediate = Δ(z_intermediate)
    
    # Create the ODE problem
    params = (κ, Δ, δ₀)
    prob_coupled_modes = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), params)

    # Only evaluate the solution a 0 and L (we only need the initial and final values)
    sol_coupled_modes = solve(prob_coupled_modes, RK4(), reltol=1e-4, abstol=1e-4, saveat=prob_coupled_modes.tspan)

    # Transmission and reflection coefficients
    t = sol_coupled_modes.u[1][:, 2] ./ sol_coupled_modes.u[end][:, 2] # In case of doubt test sol_coupled_modes.u[1][:, 1] ./ sol_coupled_modes.u[end][:, 2] but maybe already correct. Test it! 

    # return r, t, κ_intermediate, Δ_intermediate, δ_intermediate, δ₀_intermediate, z_intermediate
    return t, κ_intermediate, Δ_intermediate
end

function get_A_and_B(p)

    number_of_gridpoints_in_z_for_heatmap = 999 # Defines z dimension of A and B needs to equal size(z_values) - 1
    δ₀ = collect(LinRange(-L,L,1000)) # Defines δ dimension of A and B in the heatmap

    u0 = Array{ComplexF64, 2}(undef, (length(δ₀), 2))
    u0[:, 1] .= 0.0
    u0[:, 2] .= 1.0

    # prob = ODEProblem(coupled_mode_equations!, u0, (0, L), p)
    prob_coupled_modes_all_z = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), p)
    sol_coupled_modes_all_z = solve(prob_coupled_modes_all_z, RK4(), reltol=1e-6, abstol=1e-6, saveat=L/number_of_gridpoints_in_z_for_heatmap)

    u = sol_coupled_modes_all_z.u
    u = cat(u..., dims=3)
    A = u[:,1,:]./u[:,2,end]
    B = u[:,2,:]./u[:,2,end]

    return A, B
end

# Define the objective functions enforcing smoothness in the optimization problem  
function derivative_smoothness(x::Vector)
    dx = diff(x)  # Calculate the discrete derivative
    return mean(abs.(dx))  # Return the mean absolute derivative as a smoothness measure
end

function curvature_smoothness(x::Vector)
    first_derivative = diff(x)  # First discrete derivative
    second_derivative = diff(first_derivative)  # Second discrete derivative by applying diff again
    return mean(abs.(second_derivative))  # Return the mean absolute second derivative
end

function variation_coefficient(x::Vector)
    dx = diff(x)
    return std(dx) / mean(dx)
end

using FFTW  # Fast Fourier Transform library

function spectral_smoothness(x::Vector)
    X = fft(x)  # Compute the FFT
    spectrum = abs.(X)  # Get the magnitude spectrum
    return sum(spectrum) / length(spectrum)  # Return the average magnitude as a measure of smoothness
end

using Polynomials

function fitting_error_smoothness(x::Vector)
    p = fit(1:length(x), x, 3)  # Fit a 3rd degree polynomial
    x_fit = map(val -> polyval(p, val), 1:length(x))  # Evaluate the polynomial
    return mean(abs.(x - x_fit))  # Return the mean absolute error
end

# Function to approximate the second derivative
function approximate_second_derivative(spline, x::Vector, h=0.01)
    return [(spline(xi + h) - 2 * spline(xi) + spline(xi - h)) / h^2 for xi in x[2:end-1]]
end

# Cost function to penalize negative values and large changes in the slope
function combined_cost_function(spline, x::Vector, penalize_negative_values::Bool)
    # Calculate second derivatives
    second_derivatives = approximate_second_derivative(spline, x::Vector)

    # Smoothness cost (sum of squares of second derivatives)
    smoothness_cost = sum(second_derivatives .^ 2)
    negative_penalty = 0.0

    if penalize_negative_values
        # Penalty for negative values
        negative_penalty = sum([max(0, -spline(xi)) ^ 2 for xi in x])  # Squaring the negative part
    end

    # Combine costs with weighting factors as needed
    return smoothness_cost + negative_penalty
end

i = 0

function objective_reflection(u, p)

    """
    Objective function for the optimization problem for the reflection
        
        u: Array - Optimization variables
        p: Array - Problem parameters
        """
    r, κ_intermediate, Δ_intermediate = eval_reflection(u, p)
    println("r: ", r)   
    global i += 1
    
    #Define weights for the cost functions
    w_kappa = 1
    w_amp_diff = 1
    w_phase_diff = 0.05
    w_smooth = 100 #8 #10 #0.25

    sampled_x = collect(-3:0.005:3)  #tilted_x[sample_indices]
    sampled_y = eliminate_jumps(angle.(r)) #tilted_y[sample_indices]
   
    # Initial parameter guesses
    p0 = [3, 0.0, 0.0, 0.0]

    lower_p_bounds = [3, 0, -Inf, -1]
    upper_p_bounds = [3, 0, Inf, 1]

    # Perform the fit
    fit = curve_fit(tilted_parabola_model, sampled_x, sampled_y, p0, lower = lower_p_bounds, upper = upper_p_bounds)
    fitted_params = coef(fit)

    # Sample the fitted fitted parabola at the same x-values as the original unwrapped phase values
    x = collect(-3:0.005:3)

    # Define the fitted tilted parabola using the fitted parameters
    fitted_phase_target = tilted_parabola_model(x, fitted_params)

    # Objective function difference to target amplitude
    objective_function_value_diff_to_amplitude_target = sum(abs2.(abs2.(r) .- amplitude_target))
    
    # Calculate the difference between the current unwrapped phase without tilt (removed via fitting) and offset and the target phase
    objective_function_value_diff_to_phase_target = sum(abs2.(eliminate_jumps(angle.(r)) .- fitted_phase_target))
    
    # Objective function smoothness condition
    # smoothness condition V1 w2 ~ 0.25
    # objective_function_value_smoothness_condition = sum(abs2.(diff(κ_intermediate))) + sum(abs2.(diff(Δ_intermediate)))
    # smoothness condition V2 w2 ~ 10
    # objective_function_value_smoothness_condition = derivative_smoothness(κ_intermediate) + derivative_smoothness(Δ_intermediate)
    # # smoothness condition V3 w2 ~ 8
    objective_function_value_smoothness_condition = w_kappa * curvature_smoothness(κ_intermediate) + curvature_smoothness(Δ_intermediate)
    # # smoothness condition V4 
    # objective_function_value_smoothness_condition = variation_coefficient(κ_intermediate) + variation_coefficient(Δ_intermediate)
    # # smoothness condition V5
    # objective_function_value_smoothness_condition = derivative_smoothness(κ_intermediate) + derivative_smoothness(Δ_intermediate)
    # # smoothness condition V6 
    # κ_spline = scale(interpolate(κ_intermediate, BSpline(Cubic(Line(OnGrid())))), LinRange(0, L, npts)) 
    # Δ_spline = scale(interpolate(Δ_intermediate, BSpline(Cubic(Line(OnGrid())))), LinRange(0, L, npts))
    # objective_function_value_smoothness_condition = 1*combined_cost_function(κ_spline, collect(LinRange(0, L, npts)), true) + combined_cost_function(Δ_spline, collect(LinRange(0, L, npts)), false)
    
    push!(objective_function_values_diff_to_amplitude_target, objective_function_value_diff_to_amplitude_target)
    push!(objective_function_values_diff_to_phase_target, objective_function_value_diff_to_phase_target)
    push!(objective_function_values_smoothness_condition, objective_function_value_smoothness_condition)
    
    
    # Plot intermediate steps of the optimization
    if i % 100 == 0

        println("Maximum consecutive difference angle.(r): ", max_consecutive_difference(angle.(r)))  
        println("Maximum consecutive difference unwrap(angle.(r)): ", max_consecutive_difference(unwrap(angle.(r))))
        println("Maximum consecutive difference eliminate_jumps(angle.(r)): ", max_consecutive_difference(eliminate_jumps(angle.(r))))    

        # Plot the original phase
        # plt6 = plot(collect(-3:0.005:3), angle.(t), title="Original Phase", xlabel="Index", ylabel="Phase")
        # # Plot the unwrapped phase
        # plot!(collect(-3:0.005:3), eliminate_jumps(angle.(t)), title="Unwrapped Phase", xlabel="Index", ylabel="Phase")
        # display(plt6)

        eliminated_jumps_phase_reflection = eliminate_jumps(angle.(r))

        # print individual plots
        p1 = plot(collect(-3:0.005:3), abs2.(r) .- amplitude_target, label="Difference", legend=:outertop, title="CorruWaveOptim (BBO)  - Iter $i", xlabel="δ", ylabel="Amplitude")
        plot!(collect(-3:0.005:3), abs2.(r), label="current reflection", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.005:3), amplitude_target, label="amp target reflection", marker=:circle, linestyle=:dash)
        p2 = plot(collect(-3:0.005:3), eliminated_jumps_phase_reflection .- fitted_phase_target, label="Difference", legend=:outertop, xlabel="δ", ylabel="Phase")
        plot!(collect(-3:0.005:3), eliminated_jumps_phase_reflection, label="current reflection", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.005:3), fitted_phase_target, label="phase target reflection", marker=:circle, linestyle=:dash)
        p3 = plot(LinRange(0,L,npts), κ_intermediate, xlabel="z", ylabel="κ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized coupling coefficient κ(z)")
        p4 = plot(LinRange(0,L,npts), Δ_intermediate, xlabel="z", ylabel="Δ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized Δ(z)")
        p5 = plot(objective_function_values_diff_to_amplitude_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to amp target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        p6 = plot(objective_function_values_diff_to_phase_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to phase target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        p7 = plot(objective_function_values_smoothness_condition, xlabel="Iteration", ylabel="cost", title="Cost function: smoothness condition", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        p8 = plot(collect(-3:0.005:3), angle.(r), label="Original", title="n_sample_p = $(length(angle.(r))), Threshold = 2.5", xlabel="Index", ylabel="Value")
        plot!(collect(-3:0.005:3), eliminated_jumps_phase_reflection, label="Eliminated Jumps")
        plot!(collect(-3:0.005:3), unwrap(data), label="Built in Julia Unwrap")

        # print parabola fit params 
        println("Fitted parameters: a=$(fitted_params[1]), b=$(fitted_params[2]), c=$(fitted_params[3]), theta=$(fitted_params[4])")

        # save amplitude and phase values for reflection
        reflection_amplitude_and_phase_array[1] = abs2.(r)
        reflection_amplitude_and_phase_array[2] = eliminate_jumps(angle.(r))

        # Combine the plots into one figure with a 3x1 layout
        intermediate_plot_combined = plot(p1, p2, p3, p4, p5, p6, p7, p8, layout=(4, 2),  size=(2000, 2000)) #2000
        savefig(plots_folder_path * "optimization_intermediat_step_reflection_$i.png")
        display(intermediate_plot_combined)
    end


    # Cost function maybe pearson correlation instead of abs2 eucledian distance
    return w_amp_diff*objective_function_value_diff_to_amplitude_target + w_smooth*objective_function_value_smoothness_condition + w_phase_diff*objective_function_value_diff_to_phase_target  
end

# Define a type for the tilted_parabola_model
# struct TiltedParabolaModel
# end


# function TiltedParabolaModel()
#     return TiltedParabolaModel()
# end

function tilted_parabola_model(x, p)
    a, b, c, theta = p
    y = a * x.^2 .+ b * x .+ c
    rotation_matrix = [cos(theta) -sin(theta); sin(theta) cos(theta)]
    coords = [x y]'
    tilted_coords = rotation_matrix * coords
    return tilted_coords[2, :]  # Return the y-coordinates after rotation
end

function objective_transmission(u, p)

    """
    Objective function for the optimization problem for the transmission
        
        u: Array - Optimization variables
        p: Array - Problem parameters
        """
    t, κ_intermediate, Δ_intermediate = eval_transmission(u, p)
    global i += 1
    
    #Define weights for the cost functions
    w_kappa = 1
    w_amp_diff = 1
    w_phase_diff = 0.05
    w_smooth = 100 #8 #10 #0.25

    sampled_x = collect(-3:0.005:3)  #tilted_x[sample_indices]
    sampled_y = eliminate_jumps(angle.(t)) #tilted_y[sample_indices]
   
    # Initial parameter guesses
    p0 = [3, 0.0, 0.0, 0.0]

    lower_p_bounds = [3, 0, -Inf, -1]
    upper_p_bounds = [3, 0, Inf, 1]

    # Perform the fit
    fit = curve_fit(tilted_parabola_model, sampled_x, sampled_y, p0, lower = lower_p_bounds, upper = upper_p_bounds)
    fitted_params = coef(fit)

    # Sample the fitted fitted parabola at the same x-values as the original unwrapped phase values
    x = collect(-3:0.005:3)

    # Define the fitted tilted parabola using the fitted parameters
    fitted_phase_target = tilted_parabola_model(x, fitted_params)

    # Objective function difference to target amplitude
    objective_function_value_diff_to_amplitude_target = sum(abs2.(abs2.(t) .- amplitude_target))
    
    # Calculate the difference between the current unwrapped phase without tilt (removed via fitting) and offset and the target phase
    objective_function_value_diff_to_phase_target = sum(abs2.(eliminate_jumps(angle.(t)) .- fitted_phase_target))
    
    # Objective function smoothness condition
    # smoothness condition V1 w2 ~ 0.25
    # objective_function_value_smoothness_condition = sum(abs2.(diff(κ_intermediate))) + sum(abs2.(diff(Δ_intermediate)))
    # smoothness condition V2 w2 ~ 10
    # objective_function_value_smoothness_condition = derivative_smoothness(κ_intermediate) + derivative_smoothness(Δ_intermediate)
    # # smoothness condition V3 w2 ~ 8
    objective_function_value_smoothness_condition = w_kappa * curvature_smoothness(κ_intermediate) + curvature_smoothness(Δ_intermediate)
    # # smoothness condition V4 
    # objective_function_value_smoothness_condition = variation_coefficient(κ_intermediate) + variation_coefficient(Δ_intermediate)
    # # smoothness condition V5
    # objective_function_value_smoothness_condition = derivative_smoothness(κ_intermediate) + derivative_smoothness(Δ_intermediate)
    # # smoothness condition V6 
    # κ_spline = scale(interpolate(κ_intermediate, BSpline(Cubic(Line(OnGrid())))), LinRange(0, L, npts)) 
    # Δ_spline = scale(interpolate(Δ_intermediate, BSpline(Cubic(Line(OnGrid())))), LinRange(0, L, npts))
    # objective_function_value_smoothness_condition = 1*combined_cost_function(κ_spline, collect(LinRange(0, L, npts)), true) + combined_cost_function(Δ_spline, collect(LinRange(0, L, npts)), false)
    
    push!(objective_function_values_diff_to_amplitude_target, objective_function_value_diff_to_amplitude_target)
    push!(objective_function_values_diff_to_phase_target, objective_function_value_diff_to_phase_target)
    push!(objective_function_values_smoothness_condition, objective_function_value_smoothness_condition)
    
    
    # Plot intermediate steps of the optimization
    if i % 1000 == 0

        println("Maximum consecutive difference angle.(t): ", max_consecutive_difference(angle.(t)))  
        println("Maximum consecutive difference unwrap(angle.(t)): ", max_consecutive_difference(unwrap(angle.(t))))
        println("Maximum consecutive difference eliminate_jumps(angle.(t)): ", max_consecutive_difference(eliminate_jumps(angle.(t))))    

        # Plot the original phase
        # plt6 = plot(collect(-3:0.005:3), angle.(t), title="Original Phase", xlabel="Index", ylabel="Phase")
        # # Plot the unwrapped phase
        # plot!(collect(-3:0.005:3), eliminate_jumps(angle.(t)), title="Unwrapped Phase", xlabel="Index", ylabel="Phase")
        # display(plt6)

        # print individual plots
        p1 = plot(collect(-3:0.005:3), abs2.(t) .- amplitude_target, label="Difference", legend=:outertop, title="CorruWaveOptim (BBO)  - Iter $i", xlabel="δ", ylabel="Amplitude")
        plot!(collect(-3:0.005:3), abs2.(t), label="current transmission", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.005:3), amplitude_target, label="amp target transmission", marker=:circle, linestyle=:dash)
        p2 = plot(collect(-3:0.005:3), eliminate_jumps(angle.(t)) .- fitted_phase_target, label="Difference", legend=:outertop, xlabel="δ", ylabel="Phase")
        plot!(collect(-3:0.005:3), eliminate_jumps(angle.(t)), label="current transmission", marker=:diamond, linestyle=:dot)
        plot!(collect(-3:0.005:3), fitted_phase_target, label="phase target transmission", marker=:circle, linestyle=:dash)
        p3 = plot(LinRange(0,L,npts), κ_intermediate, xlabel="z", ylabel="κ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized coupling coefficient κ(z)")
        p4 = plot(LinRange(0,L,npts), Δ_intermediate, xlabel="z", ylabel="Δ(z)", marker=:cross, linestyle=:dot, legend=:outertop, label="Optimized Δ(z)")
        p5 = plot(objective_function_values_diff_to_amplitude_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to amp target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        p6 = plot(objective_function_values_diff_to_phase_target, xlabel="Iteration", ylabel="cost", title="Cost function: difference to phase target", legend=false, marker=:circle, markersize=1, linestyle=:dot)
        p7 = plot(objective_function_values_smoothness_condition, xlabel="Iteration", ylabel="cost", title="Cost function: smoothness condition", legend=false, marker=:circle, markersize=1, linestyle=:dot)

        # print parabola fit params 
        println("Fitted parameters: a=$(fitted_params[1]), b=$(fitted_params[2]), c=$(fitted_params[3]), theta=$(fitted_params[4])")

        # save amplitude and phase values for transmission
        transmission_amplitude_and_phase_array[1] = abs2.(t)
        transmission_amplitude_and_phase_array[2] = eliminate_jumps(angle.(t))

        # Combine the plots into one figure with a 3x1 layout
        intermediate_plot_combined = plot(p1, p2, p3, p4, p5, p6, p7, layout=(4, 2),  size=(2000, 2000)) #2000
        savefig(plots_folder_path * "optimization_intermediat_step_reflection_$i.png")
        display(intermediate_plot_combined)
    end


    # Cost function maybe pearson correlation instead of abs2 eucledian distance
    return w_amp_diff*objective_function_value_diff_to_amplitude_target + w_smooth*objective_function_value_smoothness_condition + w_phase_diff*objective_function_value_diff_to_phase_target  
end


function plot_heatmap_over_z_and_δ_for_transmission_and_reflection(p) # B is the transmitted mode A the reflected mode
    A, B = get_A_and_B(p)
    # println("A: ", A)
    println("Shape of the matrix A: ", size(A))


    number_of_gridpoints_in_z_for_heatmap = 1000
    z_values = collect(LinRange(0, L, number_of_gridpoints_in_z_for_heatmap))
    
    # Unpack parameters
    κ, Δ, δ₀ = p
    κ = κ(z_values)        # Evaluate the coupling coefficient for the current position
    Δ = Δ(z_values)        # Compute detuning

    δ = δ₀ .- Δ   # Compute detuning

    #Amplitude
    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), abs2.(A), ylabel="δ", xlabel="z", title="Reflection |A|^2")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_reflection_amplitude_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), log.(abs2.(A)), ylabel="δ", xlabel="z", title="Reflection Log(|A|^2)")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_reflection_log_amplitude_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), abs2.(B), ylabel="δ", xlabel="z", title="Transmission |B|^2")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_transmisson_amplitude_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), log.(abs2.(B)), ylabel="δ", xlabel="z", title="Transmission Log(|B|^2)")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_transmisson_log_amplitude_$timestamp.png")
    display(plt)

    #Phase
    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), angle.(A), ylabel="δ", xlabel="z", title="Reflection Φ_A")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_reflection_phase_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), angle.(B), ylabel="δ", xlabel="z", title="Transmission Φ_B")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_transmisson_phase_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), eliminate_jumps_2d(angle.(reshape(A, size(A))), 2.5, 2), ylabel="δ", xlabel="z", title="Unwrapped Reflection Φ_A")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_reflection_phase_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(z_values), sort!(real.(δ₀)), eliminate_jumps_2d(angle.(reshape(B, size(B))), 2.5, 2), ylabel="δ", xlabel="z", title="Unwrapped Transmission Φ_B")
    savefig(plots_folder_path * "optimization_heatmap_over_z_and_δ_for_transmisson_phase_$timestamp.png")
    display(plt)
    # corrected_data_2d_columns = eliminate_jumps(data_2d, 1.0; dim=2)
end


# The optimization variable(s)
# Initial guess for corrugation profile
# xκ = 0.5*ones(npts)
xκ = zeros(npts)
xΔ = zeros(npts) 
npts_half = Int(npts*0.5)
# xΔ[1:npts_half-5] .= 1.0
# xΔ[npts_half-5+1:npts_half+1+5-1] .= 1.0
# xΔ[npts_half+1+5:end] .= -1.0
# xΔ[1:npts_half] .= 1.0
# xΔ[npts_half+1:end] .= -1.0
x0 = vcat(xκ, xΔ)

# Problem parameters (i.e. constant, the algo does not touch these values)
p = δ₀

# Coupling definition: look it up. between 0 and inf
# Define bounds
lb = Array{Float64}(undef, 1, length(xκ) + length(xΔ))
ub = Array{Float64}(undef, 1, length(xκ) + length(xΔ))
# Bounds for xκ
lb[1:length(xκ)] .= 0.0
ub[1:length(xκ)] .= 2.0
# Bounds for xΔ
lb[length(xκ)+1:end] .= -3
ub[length(xκ)+1:end] .= 3

# Sovle optimization problem
prob_optim = OptimizationProblem(objective_reflection, x0, p, lb=lb, ub=ub)
# prob_optim = OptimizationProblem(objective_transmission, x0, p, lb=lb, ub=ub)
sol_optim = solve(prob_optim, BBO_adaptive_de_rand_1_bin_radiuslimited(), maxtime=max_time_optim)


# Extracting the optimized κ and Λ
κ = scale(interpolate(sol_optim.u[1:npts], BSpline(Linear())), range(0, L, length=npts))
Δ = scale(interpolate(sol_optim.u[npts+1:end], BSpline(Linear())), range(0, L, length=npts))

# End evaluation plots for the optimized solution in amplitude and phase
# Reflection spectrum - amplitude
h = plot(collect(-3:0.005:3), amplitude_target, label="Amp target", xlabel="δ", ylabel="Amplitude", marker=:circle, title="Optimized amplitude reflection spectrum", linestyle=:dash)
plot!(collect(-3:0.005:3), abs2.(eval_reflection(x0, p)[1]), label="Initial guess")
plot!(collect(-3:0.005:3), abs2.(eval_reflection(sol_optim.u, p)[1]), label="Optimized", marker=:diamond, linestyle=:dot)
savefig(plots_folder_path * "optimization_amplitude_target_reflection_$timestamp.png")
display(h)

# Reflection spectrum - phase
h = plot(collect(-3:0.005:3), phase_target, label="Phase target", xlabel="δ", ylabel="Phase", marker=:circle, title="Optimized phase reflection spectrum", linestyle=:dash)
plot!(collect(-3:0.005:3), eliminate_jumps(angle.(eval_reflection(x0, p)[1])), label="Initial guess")
plot!(collect(-3:0.005:3), eliminate_jumps(angle.(eval_reflection(sol_optim.u, p)[1])), label="Optimized", marker=:diamond, linestyle=:dot)
savefig(plots_folder_path * "optimization_phase_target_reflection_$timestamp.png")
display(h)

# Transmission spectrum - amplitude
h = plot(collect(-3:0.005:3), amplitude_target, label="Amp target", xlabel="δ", ylabel="Amplitude", marker=:circle, title="Optimized amplitude transmission spectrum",  linestyle=:dash)
plot!(collect(-3:0.005:3), abs2.(eval_transmission(x0, p)[1]), label="Initial guess")
plot!(collect(-3:0.005:3), abs2.(eval_transmission(sol_optim.u, p)[1]), label="Optimized", marker=:diamond, linestyle=:dot)
savefig(plots_folder_path * "optimization_amplitude_target_transmission_$timestamp.png")
display(h)


# Transmission spectrum - phase
h = plot(collect(-3:0.005:3), phase_target, label="Phase target", xlabel="δ", ylabel="Phase", marker=:circle, title="Optimized phase transmission spectrum",  linestyle=:dash)
plot!(collect(-3:0.005:3), eliminate_jumps(angle.(eval_transmission(x0, p)[1])), label="Initial guess")
plot!(collect(-3:0.005:3), eliminate_jumps(angle.(eval_transmission(sol_optim.u, p)[1])), label="Optimized", marker=:diamond, linestyle=:dot)
savefig(plots_folder_path * "optimization_phase_target_transmission_$timestamp.png")
display(h)


# Plot actual points we are optimizing on into the results to avoid interpolation errors
# Plotting κ - Coupling coefficient as function of the position  
h = plot(0:0.005:L, κ(0:0.005:L), xlabel="z", ylabel="κ(z)", marker=:cross, linestyle=:dot, label="Optimized coupling coefficient κ(z)")
display(h)

# Plotting Δ 
h = plot(0:0.005:L, Δ(0:0.005:L), xlabel="z", ylabel="Δ(z)", marker=:cross, linestyle=:dot, label="Optimized Δ(z)")
display(h)

# Plotting heatmap over z and δ for phase and amplitude of mode A and B (reflection and transmission)
# params = κ(0:0.005:L), Δ(0:0.005:L), δ₀
# z = collect(LinRange(0, L, 121))
const δ₀_heatmap = collect(LinRange(-3,3,1000))
params = (κ, Δ, δ₀_heatmap)
plot_heatmap_over_z_and_δ_for_transmission_and_reflection(params)

# Save and extract amplitude and phase arrays
# Final save of amplitude and phase values for reflection and transmission
transmission_amplitude_and_phase_array[1] = abs2.(eval_transmission(sol_optim.u, p)[1])
transmission_amplitude_and_phase_array[2] = eliminate_jumps(angle.(eval_transmission(sol_optim.u, p)[1]))
reflection_amplitude_and_phase_array[1] = abs2.(eval_reflection(sol_optim.u, p)[1])
reflection_amplitude_and_phase_array[2] = eliminate_jumps(angle.(eval_reflection(sol_optim.u, p)[1]))

# Create a DataFrames from the arrays
df1 = DataFrame(
    amplitude_reflection = reflection_amplitude_and_phase_array[1],
    phase_reflection = reflection_amplitude_and_phase_array[2],
    amplitude_transmission = transmission_amplitude_and_phase_array[1],
    phase_transmission = transmission_amplitude_and_phase_array[2]
)
df2 = DataFrame(
    objective_function_values_diff_to_amplitude_target = objective_function_values_diff_to_amplitude_target,
    objective_function_values_diff_to_phase_target = objective_function_values_diff_to_phase_target,
    objective_function_values_smoothness_condition = objective_function_values_smoothness_condition,
)

# Define the file path
file_path_amp_and_phase_results = joinpath(plots_folder_path, "results_reflection_and_transmission_amplitude_and_phase.csv")
file_path_objective_function_values = joinpath(plots_folder_path, "results_objective_function_values.csv")
CSV.write(file_path_amp_and_phase_results, df1)
CSV.write(file_path_objective_function_values, df2)

# Save the script and the last values of the arrays to a .txt file
# Step 1: Read the entire script file
script_filename = "Kappa_and_Lambda_transmission_optimization_single_core_BBO_adaptive_de_rand_1_bin_radiuslimited.jl"
script_content = read(script_filename, String)

# Step 2: Access the last elements of the arrays
last_value_diff_to_amplitude_target = objective_function_values_diff_to_amplitude_target[end]
last_value_diff_to_phase_target = objective_function_values_diff_to_phase_target[end]
last_value_smoothness_condition = objective_function_values_smoothness_condition[end]
println()
println("Last value of objective_function_values_diff_to_amplitude_target: $last_value_diff_to_amplitude_target\n")
println("Last value of objective_function_values_diff_to_phase_target: $last_value_diff_to_phase_target\n")
println("Last value of objective_function_values_smoothness_condition: $last_value_smoothness_condition\n")

# Step 3: Write to a .txt file
output_filename = joinpath(plots_folder_path, "script_and_last_values.txt")

open(output_filename, "w") do file
    # Write the script content
    write(file, script_content)
    
    # Append the last values of the arrays
    write(file, "\n\n# Last values of the arrays\n")
    write(file, "Last value of objective_function_values_diff_to_amplitude_target: $last_value_diff_to_amplitude_target\n")
    write(file, "Last value of objective_function_values_smoothness_condition: $last_value_smoothness_condition\n")
end

println("Script and last values saved to $output_filename")

r = [0.9298049831823982 + 0.3539377748425317im, 0.940310569756133 + 0.3255452502895236im, 0.9501885168260988 + 0.295818708470697im, 0.9594320993370581 + 0.26442392544430726im, 0.9679903820110866 + 0.230977396616911im, 0.9757582343635418 + 0.19502922178750154im, 0.9825591281316524 + 0.15604192880686807im, 0.988117452132432 + 0.1133638006769551im, 0.9920147764560867 + 0.0661951238932697im, 0.993620671448293 + 0.013545963215472143im, 0.9919821525179904 - 0.045814700560080364im, 0.9856445187590556 - 0.11341454800227767im, 0.972356854970959 - 0.19112277670417305im, 0.9485828665654574 - 0.2811383187946066im, 0.9086885573896019 - 0.3857972146645366im, 0.8436280285878933 - 0.5068789334338707im, 0.739008030542205 - 0.6436248176888328im, 0.5730638395862052 - 0.7877163042591232im, 0.3179166494462019 - 0.9122975451777874im, -0.04460202706032796 - 0.9550921293444132im, -0.47513543753395265 - 0.8183559814409688im, -0.8285099526806622 - 0.4463037065805556im, -0.9420420374230551 + 0.05540061037638265im, -0.8148677641831283 + 0.49193182610832803im, -0.5742636059331907 + 0.7706931926169082im, -0.32532666171784486 + 0.9127389532706642im, -0.11068716234626844 + 0.9686349825523031im, 0.0627842498860327 + 0.9772483967640075im, 0.20052135487790407 + 0.9616810943048619im, 0.3101504872247922 + 0.9344501276227138im, 0.39837296390621 + 0.9020893362543534im, 0.47039775718251575 + 0.8679286898420427im, 0.530113200837229 + 0.833601248142011im, 0.5803941363594821 + 0.7998331462574655im, 0.6233752736625618 + 0.7668527486396952im, 0.6606596650130572 + 0.7345978840820923im, 0.6934689804782256 + 0.7028113062787511im, 0.7227484247981009 + 0.6710661169602473im, 0.7492354329269114 + 0.6387333085253952im, 0.7734920481705213 + 0.6048775592692852im, 0.7958791510516896 + 0.5680280233633617im, 0.8163836812797214 + 0.5256840665175057im, 0.8339557071715179 + 0.47319227292077864im, 0.843853004045758 + 0.40106903180378467im, 0.8251381018918629 + 0.28964790833757587im, 0.6777989774249412 + 0.12926009306320582im, 0.2904601278582222 + 0.2724735184920638im, 0.41082130506316533 + 0.6439356533899135im, 0.6036882904093844 + 0.6807410501264014im, 0.701393043605741 + 0.6495943026282999im, 0.7561215131034824 + 0.6149665591116323im, 0.7914290878751534 + 0.5841853610101255im, 0.8167387832417872 + 0.5571442098906009im, 0.8362860248427809 + 0.5329622753882239im, 0.852205050296907 + 0.5108885990466812im, 0.865676386805378 + 0.4903710349012508im, 0.8774037096465221 + 0.47101005319127787im, 0.8878326031358603 + 0.4525114974349617im, 0.8972595353701537 + 0.43465250828624946im, 0.9058899748359684 + 0.4172585421548272im, 0.9138711931910549 + 0.400187952884878im, 0.9213116773100066 + 0.3833214684802638im, 0.9282930756453485 + 0.36655479851670764im, 0.9348777836840589 + 0.3497932387321697im, 0.9411138693083149 + 0.33294753929156334im, 0.9470383034203305 + 0.31593054868537246im, 0.9526790569773562 + 0.29865429279701544im, 0.9580563919046139 + 0.28102723402788793im, 0.9631835294606956 + 0.26295149941640883im, 0.9680667823859889 + 0.24431988075246655im, 0.9727051613386356 + 0.225012398668245im, 0.9770893944096127 + 0.2048921866096572im, 0.9812002156132296 + 0.18380038496296364im, 0.9850056661426906 + 0.1615496306633172im, 0.9884569844884964 + 0.13791556634139296im, 0.9914823946646202 + 0.11262554756678796im, 0.9939776588499235 + 0.08534335203012247im, 0.9957914999106988 + 0.05564811851786422im, 0.996702649341925 + 0.023004852142662263im, 0.9963827996589275 - 0.013277549870903689im, 0.9943350309442731 - 0.05410691792533401im, 0.9897879686574922 - 0.1006963617955496im, 0.9815067128260061 - 0.15469406364837285im, 0.9674400725529176 - 0.21837041640023178im, 0.9440297178624032 - 0.294869070525122im, 0.9047854044811957 - 0.3884575556586444im, 0.8371999723551599 - 0.5043690694741458im, 0.7159124550029671 - 0.6462779239167593im, 0.48892578383111346 - 0.8026807338709719im, 0.06830375727616783 - 0.8891511669967422im, -0.5326407050619816 - 0.6169150254699894im, -0.7550473297068485 + 0.18189647601425554im, -0.3158297662169378 + 0.7627104128763809im, 0.16777166509780786 + 0.8645678201779811im, 0.4777681884446174 + 0.7796449609490138im, 0.6636138291170222 + 0.655990296268805im, 0.7792799339042294 + 0.5314405216301251im, 0.8545634694610316 + 0.41049004720384885im, 0.9039648126378947 + 0.28849356138223853im, 0.9327704932558306 + 0.15723005339353996im, 0.9381333847770319 + 0.005049689547997308im, 0.9039857178166701 - 0.18446752619456763im, 0.7824234743188885 - 0.4294331898453671im, 0.44701531336470424 - 0.704832885795146im, -0.2656415726688948 - 0.7049525348416207im, -0.7686101742247863 + 0.07991608157367172im, -0.421513743307507 + 0.770310273856069im, 0.021860320954997323 + 0.9394462162603163im, 0.30660960084115557 + 0.9175472562851655im, 0.4809719713988994 + 0.8545709959432436im, 0.5933927105048654 + 0.7893854856059933im, 0.6703635735058807 + 0.7305202298418689im, 0.7258876861868495 + 0.6789006852700212im, 0.7676958192755955 + 0.6336709780934329im, 0.8002954485388613 + 0.5937118396545544im, 0.8264531872061796 + 0.5580191905204922im, 0.8479456113949578 + 0.5257707271653415im, 0.8659589248902488 + 0.4963102317354845im, 0.8813121833329578 + 0.469115399254266im, 0.8945875433049362 + 0.4437673503719527im, 0.9062092760808288 + 0.41992581077336094im, 0.9164933743768547 + 0.39730985616284487im, 0.9256796499559724 + 0.37568315040576794im, 0.9339530545746233 + 0.35484255730026654im, 0.9414581630307404 + 0.3346091898771864im, 0.9483091904131283 + 0.31482116145321337im, 0.9545970064223532 + 0.29532746185335285im, 0.9603940632510255 + 0.27598249051377205im, 0.9657578116071217 + 0.2566408380347665im, 0.9707329529143343 + 0.23715192155071665im, 0.9753527107438273 + 0.21735404457802351im, 0.9796391640865946 + 0.19706735844454243im, 0.9836025367735459 + 0.17608502753991634im, 0.9872391423746129 + 0.15416160230147255im, 0.9905273816676352 + 0.13099710576529658im, 0.9934206696352365 + 0.10621450325204189im, 0.9958352105053193 + 0.07932679446791407im, 0.9976286760811212 + 0.049687457374763426im, 0.998562031678791 + 0.01641343395965804im, 0.9982285260348487 - 0.02173863431027242im, 0.9959149788314372 - 0.06657859310397844im, 0.9903139922673692 - 0.12083955471995304im, 0.9788812825930386 - 0.1888182286235728im, 0.9562654640164043 - 0.2775508880564265im, 0.9100288663572982 - 0.3988895552528844im, 0.807427593233533 - 0.571851066112737im, 0.550446002912255 - 0.810678086582156im, -0.1293945063944108 - 0.9481441777678709im, -0.9344713533279342 - 0.03202997416584874im, -0.2946620572338402 + 0.9152849339344038im, 0.3169386761800833 + 0.9289557193464507im, 0.5984919517933596 + 0.7883950783353629im, 0.7369984582099188 + 0.6663969334520782im, 0.8141963961822948 + 0.5729272974641679im, 0.8618234479214176 + 0.5006813023023015im, 0.8935624746753864 + 0.4431427847350059im, 0.9159960115804191 + 0.39586200369058006im, 0.9325933695024146 + 0.3558896058911367im, 0.9453226004448286 + 0.32123979644414563im, 0.9553683863307073 + 0.2905383889049425im, 0.963479021598947 + 0.2628049922601518im, 0.9701459587324062 + 0.2373176941504374im, 0.9757021229973415 + 0.21352699112426918im, 0.9803782984858016 + 0.19099918083369397im, 0.9843366416815889 + 0.16937746339152912im, 0.9876910279074127 + 0.14835353446870958im, 0.9905193264259785 + 0.12764491019677313im, 0.992870240219688 + 0.10697438792764523im, 0.9947658365940902 + 0.0860482437692873im, 0.9961996569391586 + 0.06452893973307143im, 0.997128714722109 + 0.04199569434981441im, 0.9974547277698341 + 0.017880671460632984im, 0.9969829662556939 - 0.00864440194628995im, 0.9953281660483561 - 0.038888207538837496im, 0.991677885891944 - 0.0751094064598895im, 0.9841058210109902 - 0.12164124277736375im, 0.9671199117776405 - 0.18800691316097728im, 0.9196271578090218 - 0.29916135373949004im, 0.704958831494509 - 0.5227678587334197im, -0.16736514622855142 + 0.1777007073542184im, 0.7933670030283457 + 0.43079326370309595im, 0.9445860974206982 + 0.2199630232034771im, 0.9788392198172192 + 0.11345829143544464im, 0.9901546853988392 + 0.04566490870139137im, 0.9939622067987596 - 0.005570644103515706im, 0.9942922691108532 - 0.04898016395053687im, 0.9924468836390702 - 0.0887606921813931im, 0.9888197063010079 - 0.12731524612749284im, 0.9833938027387733 - 0.1662746823405369im, 0.9758830230336722 - 0.20695090265786398im, 0.965740089529791 - 0.2505781059029113im, 0.952083147561144 - 0.29847221858022244im, 0.9335331265868902 - 0.3521624909888463im, 0.9079114169636876 - 0.41351560360334516im, 0.8716845712853702 - 0.48483963461980056im, 0.8189223513342403 - 0.568875810849356im, 0.7392986350526809 - 0.6683328362193428im, 0.6142756467420221 - 0.7837701187056537im, 0.41060256516527593 - 0.9058187678055521im, 0.07550804808678589 - 0.989681935681739im, -0.4260280949977858 - 0.8934910814294076im, -0.9111102776486278 - 0.38164912341784957im, -0.9009564271597216 + 0.4078836609668118im, -0.43676045714096773 + 0.8910486025890817im, 0.025319323529503498 + 0.9948218531366869im, 0.3396348636035434 + 0.9372445708458469im, 0.537978995065569 + 0.8404756864196562im, 0.6649368216084163 + 0.7449232881585898im, 0.7492452347497098 + 0.6606490898212553im, 0.8074559612548293 + 0.588513426805499im, 0.8490959326370333 + 0.5269864145343948im, 0.8798098008377369 + 0.4741895909687631im, 0.9030641452292121 + 0.4284515462610644im, 0.9210648420196098 + 0.3884110792713529im, 0.935262335361319 + 0.35299164253652404im, 0.9466389067755131 + 0.32134804554410507im, 0.9558775043990754 + 0.2928153007090055im, 0.9634641710276722 + 0.2668667572348849im, 0.9697520468557148 + 0.24308169492798554im, 0.9750024520247998 + 0.2211207430508542im, 0.9794119035866726 + 0.20070731451552734im, 0.9831302671724844 + 0.1816135174265876im, 0.9862731742456061 + 0.1636493363596806im, 0.9889306257244971 + 0.14665414741451918im, 0.9911729645097359 + 0.13048981111200048im, 0.993054910253306 + 0.11503465481694956im, 0.9946179508401977 + 0.10017755807770606im, 0.9958908830283125 + 0.08581093140939838im, 0.9968872348656542 + 0.07182016176850156im, 0.9975951008325452 + 0.0580636000242004im, 0.997942508544345 + 0.04432617024665748im, 0.9976586254689379 + 0.03019128099364106im, 0.9954911531874823 + 0.01466556133658453im, 0.9823912755444116 - 0.0016679552287054396im, 0.981552821763264 + 0.01725145589082446im, 0.9960764144377254 + 0.0011461111349008785im, 0.9984525283669113 - 0.013870258001391751im, 0.9989163726672152 - 0.026881239250898328im, 0.9988162820615665 - 0.038996087923218216im, 0.9984420702380563 - 0.05064654220881732im, 0.9978829488122143 - 0.06203104383132294im, 0.9971725274265136 - 0.0732591217268194im, 0.9963244725075785 - 0.08440137383660079im, 0.9953436715039452 - 0.09550949889626274im, 0.9942303407134016 - 0.10662541534912837im, 0.9929816974262795 - 0.11778589585946254im, 0.991592661226912 - 0.12902517711029307im, 0.9900561136606039 - 0.14037659008636194im, 0.9883629256918571 - 0.15187369678138432im, 0.9865018394274417 - 0.1635511787904201im, 0.9844592377078645 - 0.17544561290906427im, 0.9822188092161802 - 0.1875962160421532im, 0.9797611013898483 - 0.2000456163074217im, 0.9770629417425779 - 0.21284069596497224im, 0.9740966967743863 - 0.22603354868158673im, 0.9708293242497085 - 0.23968259592983293im, 0.9672211572477366 - 0.25385391396097734im, 0.9632243346490179 - 0.26862283364614875im, 0.9587807593181518 - 0.284075891042422im, 0.9538194172858359 - 0.30031322779683567im, 0.9482528212225819 - 0.31745156888412823im, 0.9419722376497871 - 0.3356279424844218im, 0.934841200788824 - 0.35500435497456634im, 0.9266865759350181 - 0.37577369437758423im, 0.9172860606003073 - 0.39816720708236164im, 0.906350415635031 - 0.42246396700203415im, 0.8934977509449162 - 0.4490028069990453im, 0.8782155858813192 - 0.4781971371712422im, 0.8598036842450001 - 0.5105527493240379im, 0.8372859485726707 - 0.5466876410855733im, 0.8092713093362734 - 0.5873499317543378im, 0.7737285011432281 - 0.6334221421516182im, 0.7276123026692134 - 0.6858797853916125im, 0.6662300570980153 - 0.7456186920590033im, 0.5821575925515476 - 0.8129216531537423im, 0.46342648438026046 - 0.8859412976144709im, 0.29086291282988413 - 0.9565076265859546im, 0.036323610789485206 - 0.9989725430631579im, -0.32643915991523215 - 0.9446208890853354im, -0.7552162290368633 - 0.6541792833112173im, -0.9984194082259157 - 0.030292365312440665im, -0.7645872389197331 + 0.6426983545737327im, -0.2546586712559853 + 0.9659826667926812im, 0.187114203725245 + 0.9815017000567207im, 0.4791112982603641 + 0.8769773349828249im, 0.6599939958667211 + 0.7504708946761002im, 0.7728432468874387 + 0.6336966127875219im, 0.8452852177373604 + 0.5332054573934144im, 0.8933281387726627 + 0.44788030883924285im, 0.926222667730883 + 0.3745455600779556im, 0.9494741107522363 + 0.3088898843980085im, 0.9660825918845489 + 0.2409504472426385im, 0.8634576669519766 + 0.04493701114652026im, 0.9655999089103721 + 0.2396143986981112im, 0.982378848053548 + 0.18186309210740456im, 0.9892539042401651 + 0.14390434175663544im, 0.9934588939099278 + 0.11280292509838705im, 0.996232013749539 + 0.08572990134544682im, 0.9980532405720219 + 0.061532042468834355im, 0.9991834908087296 + 0.03956945845335735im, 0.9997888225575994 + 0.019422364533361967im, 0.9999838123288162 + 0.0007880241537253715im, 0.9998512441052121 - 0.016564568208326174im, 0.9994526981014672 - 0.03281814131495178im, 0.9988349052673997 - 0.04812083628357135im, 0.9980338450298613 - 0.06259493251252113im, 0.997077519664947 - 0.076342779876679im, 0.995987898518071 - 0.089451026989321im, 0.9947823155975867 - 0.10199374318020935im, 0.9934744940664505 - 0.11403478654720459im, 0.992075308943145 - 0.1256296385026619im, 0.9905933620200772 - 0.13682684950946566im, 0.9890354195982741 - 0.14766919477922386im, 0.9874067484089338 - 0.15819460953824685im, 0.9857113748954108 - 0.1684369542121987im, 0.9839522860366832 - 0.17842664675372774im, 0.9821315850003873 - 0.18819119014648003im, 0.9802506114286329 - 0.19775561653952436im, 0.97831003363726 - 0.20714286466939386im, 0.9763099181547296 - 0.21637410367693719im, 0.9742497806416585 - 0.22546901376739042im, 0.9721286211793541 - 0.23444603215288157im, 0.9699449460994525 - 0.24332257118970743im, 0.9676967778780554 - 0.2521152144604787im, 0.9653816540860478 - 0.2608398956701294im, 0.9629966159342439 - 0.26951206456502164im, 0.9605381865475201 - 0.2781468436036092im, 0.9580023387210744 - 0.2867591787755481im, 0.9553844515320564 - 0.29536398776399353im, 0.952679254779616 - 0.3039763085611772im, 0.949880759783478 - 0.31261145167511734im, 0.9469821745603316 - 0.32128515920680356im, 0.943975800788689 - 0.3300137743398668im, 0.9408529092290988 - 0.33881442518310056im, 0.9376035893397641 - 0.34770522746234345im, 0.934216567654565 - 0.35670551130409445im, 0.9306789879867479 - 0.3658360783324757im, 0.9269761445722469 - 0.3751194965731938im, 0.9230911567139928 - 0.3845804423024959im, 0.9190045701131451 - 0.3942461001026396im, 0.9146938655665631 - 0.40414663513097104im, 0.9101328496336422 - 0.4143157551695117im, 0.9052908935997876 - 0.42479138465424543im, 0.9001319756716503 - 0.4356164789364769im, 0.8946134654807353 - 0.4468400149726408im, 0.888684567631674 - 0.458518205107181im, 0.8822843091582665 - 0.47071599445509565im, 0.8753389096549427 - 0.4835089207337477im, 0.8677583052093465 - 0.4969854397009828im, 0.8594314964348084 - 0.5112498514487851im, 0.850220238050672 - 0.5264260047435679im, 0.8399503514794708 - 0.5426620102267528im, 0.828399570364594 - 0.5601362587656259im, 0.815280231250378 - 0.5790651133069361im, 0.8002141379007975 - 0.5997127008780218im, 0.7826952675970374 - 0.6224032160946403im, 0.7620331102356716 - 0.6475358973758922im, 0.7372642994645131 - 0.6756019279875319im, 0.7070107687946627 - 0.7071998271133789im, 0.669244834761921 - 0.7430384142233024im, 0.6208870038603453 - 0.7838957308219718im, 0.5570942406598542 - 0.8304438118838636im, 0.4699657698924249 - 0.8826775274963103im, 0.34617977493849056 - 0.9381585292287096im, 0.16300890706721002 - 0.9866106156446367im, -0.11548755675464165 - 0.9932865716731786im, -0.5208806334328637 - 0.8535858912277888im, -0.9377646090821024 - 0.34709984317642884im, -0.8612429505378127 + 0.5080483868744538im, -0.19575715411389374 + 0.9805884413420349im, 0.3849553007816994 + 0.9228872881069065im, 0.6991259503995323 + 0.7149552160985874im, 0.8533046572458193 + 0.5213688436589635im, 0.9296214406426537 + 0.3684673990880318im, 0.9680884420325135 + 0.250549917232745im, 0.9873301104402031 + 0.15859933863829864im, 0.9963306920006105 + 0.0854529378131879im, 0.9996504962712742 + 0.026028437536385493im, 0.9997202952556103 - 0.023209682283779606im, 0.9978919213584301 - 0.06473922509224705im, 0.9949440849425446 - 0.10032530551072781im, 0.9913381010244853 - 0.13124934954436365im, 0.9873530186272943 - 0.15845964387725922im, 0.9831598143742022 - 0.1826712474168427im, 0.9788633980759709 - 0.20443359165676828im, 0.9745267652006502 - 0.22417768852995462im, 0.9701843611838668 - 0.24225133401812302im, 0.9658469784557716 - 0.25895043533702977im, 0.961492952852057 - 0.2745628910904524im, 0.9570007213510621 - 0.2894990600203176im, 0.9513725418011806 - 0.3052478509243207im, 0.9476450788781164 - 0.2995725159380553im, 0.9464044089911187 - 0.3220835456183411im, 0.9422538950823786 - 0.33463867031879185im, 0.9382568273091526 - 0.3458216018957541im, 0.9343524969979242 - 0.3562845857109087im, 0.9305120549915358 - 0.3662201224579964im, 0.9267203032159456 - 0.3757238736268919im, 0.922967394921084 - 0.3848579217197316im, 0.9192459058546907 - 0.39366856314378196im, 0.9155496656507239 - 0.40219297565178574im, 0.9118732312092243 - 0.4104622903954786im, 0.908211621883409 - 0.418503252549724im, 0.9045601716628985 - 0.42633923768969517im, 0.9009144376225835 - 0.4339909354829574im, 0.8972701370650946 - 0.4414768430161217im, 0.893623099968156 - 0.4488136395934312im, 0.8899692298289515 - 0.4560164825620469im, 0.8863044691204076 - 0.46309924766994054im, 0.8826247671423739 - 0.470074728887378im, 0.8789260488604324 - 0.4769548077392061im, 0.875204183747028 - 0.4837505992530895im, 0.8714549538535374 - 0.49047257976902076im, 0.8676740204378344 - 0.49713070063235537im, 0.8638568884957941 - 0.5037344909637947im, 0.8599988685201597 - 0.5102931521275876im, 0.8560950347471208 - 0.5168156461226752im, 0.852140179053477 - 0.5233107798515773im, 0.848128759534268 - 0.5297872870486079im, 0.844054842617537 - 0.5362539095544528im, 0.8399120373512318 - 0.5427194795983642im, 0.8356934202151469 - 0.549193004788144im, 0.8313914484513171 - 0.5556837576126896im, 0.8269978594459046 - 0.5622013714377514im, 0.8225035531014382 - 0.5687559452334671im, 0.8178984533632515 - 0.5753581596291134im, 0.8131713440395563 - 0.5820194073714245im, 0.8083096726771268 - 0.5887519419040833im, 0.803299314361258 - 0.5955690486400207im, 0.7981242846305109 - 0.602485244640653im, 0.7927663867623495 - 0.6095165139554928im, 0.7872047726098307 - 0.616680587959924im, 0.7814153861554084 - 0.6239972828270473im, 0.7753702410241835 - 0.6314889098144162im, 0.7690364477361541 - 0.6391807774486168im, 0.762374827685963 - 0.6471018024020329im, 0.7553377518822472 - 0.6552852090148621im, 0.747865267944041 - 0.6637690694346848im, 0.7398767075750704 - 0.6725950404635223im, 0.7312490877878528 - 0.6817936065906224im, 0.7217904372616163 - 0.691261914925443im, 0.7119451565729025 - 0.7005537035593445im, 0.7020090411153053 - 0.7112866715934416im, 0.6903874427141137 - 0.7230414684277462im, 0.6773082055527875 - 0.7354739620484116im, 0.6626249560820257 - 0.7488007093240459im, 0.6459818682907004 - 0.7632398971704344im, 0.6268738797423463 - 0.7790288843120362im, 0.6046026404204277 - 0.7964474279176404im, 0.578184688791339 - 0.8158326731159693im, 0.5461961836511318 - 0.8375867055506213im, 0.5065063360170117 - 0.8621649939157906im, 0.45580094865527865 - 0.8900063651710122im, 0.3886901621577381 - 0.9212846465131241im, 0.29595805275645287 - 0.9551019229552864im, 0.16102314114365887 - 0.9868246326167139im, -0.046848178416042156 - 0.998723349954827im, -0.3789359171605447 - 0.9251162791676453im, -0.8403358980445056 - 0.5411711308572781im, -0.8924176342457688 + 0.449681514748091im, 0.052186754129585074 + 0.9981056879130343im, 0.7202903845892941 + 0.6932603285858824im, 0.9393645549062806 + 0.34246169433963014im, 0.9945416585488608 + 0.10342226807834985im, 0.9984059201855578 - 0.05530725286671461im, 0.9862095363989578 - 0.16522779102975113im, 0.9694770315079401 - 0.2450423462015435im, 0.9521744443180996 - 0.30546587442906903im, 0.9356606116124742 - 0.35283735087298357im, 0.9203386007673714 - 0.39107320429743986im, 0.9062523375256949 - 0.4226966875081519im, 0.8933153682749116 - 0.4493955811207377im, 0.8814016028802821 - 0.472336502952841im, 0.870381304643865 - 0.49234927463772765im, 0.8601345253087452 - 0.5100391922717199im, 0.8505550736645258 - 0.5258577879676424im, 0.8415505051939153 - 0.5401488984256667im, 0.8330404070886221 - 0.5531796863469274im, 0.8249537274521993 - 0.5651624962641846im, 0.8172247967086739 - 0.5762716986786425im, 0.8097856520193337 - 0.5866600209425159im, 0.8025441820184362 - 0.5964849596469662im, 0.7952840789858309 - 0.6059963831233008im, 0.7865693541171834 - 0.6162005196611952im, 0.7866677700548346 - 0.6132486637916776im, 0.7787445239085478 - 0.6270829547739731im, 0.7722228130371268 - 0.6352755297468555im, 0.7661251720235424 - 0.6426575349806843im, 0.7602469010931591 - 0.6496160158088649im, 0.7545210032970003 - 0.6562648940381809im, 0.7489144724592265 - 0.6626594938155211im, 0.7434065295761704 - 0.6688348962502488im, 0.7379820311786724 - 0.6748168079503745im, 0.7326289432345989 - 0.6806256190214617im, 0.7273371912889552 - 0.6862782499487636im, 0.7220980604773606 - 0.691789131895857im, 0.7169038451672973 - 0.6971707942873915im, 0.7117476243761386 - 0.7024342519494602im, 0.7066231064095608 - 0.7075892791899312im, 0.7015245145960473 - 0.7126446145164997im, 0.6964464990562557 - 0.717608119736132im, 0.6913840658896472 - 0.7224869073134597im, 0.6863325185415801 - 0.72728744463514im, 0.6812874079873185 - 0.7320156408758304im, 0.6762444894590688 - 0.7366769204002306im, 0.6711996841038339 - 0.7412762855307293im, 0.6661490443769774 - 0.7458183707857406im, 0.66108872224729 - 0.7503074902001796im, 0.6560149394692224 - 0.7547476789921477im, 0.6509239592983996 - 0.7591427305886991im, 0.6458120591064204 - 0.7634962298380993im, 0.6406755034016267 - 0.7678115830968636im, 0.6355105167908516 - 0.7720920457745135im, 0.6303132564272271 - 0.7763407478390064im, 0.625079783483146 - 0.7805607177254299im, 0.6198060331663446 - 0.7847549050459073im, 0.6144877827605667 - 0.7889262024669997im, 0.6091206171193831 - 0.7930774671004305im, 0.6036998909703869 - 0.7972115417425095im, 0.5982206872942574 - 0.801331276296664im, 0.592677770924888 - 0.8054395497217474im, 0.5870655363674286 - 0.8095392928666666im, 0.5813779486433642 - 0.8136335125799561im, 0.5756084757360828 - 0.8177253175224198im, 0.5697500109141534 - 0.8218179461634745im, 0.5637947828362269 - 0.8259147975095478im, 0.5577342508691499 - 0.8300194651987173im, 0.5515589824504804 - 0.8341357757034047im, 0.5452585085591358 - 0.8382678315170685im, 0.5388211523709138 - 0.8424200603674088im, 0.5322338248977756 - 0.8465972717049594im, 0.5254817797433282 - 0.850804721971271im, 0.5185483169167485 - 0.8550481904663207im, 0.5114144227447632 - 0.8593340680236615im, 0.5040583290400477 - 0.8636694611795728im, 0.4964549694448338 - 0.8680623151060145im, 0.4885753037227315 - 0.8725215592828398im, 0.4803854709189985 - 0.877057280724003im, 0.47184571856384 - 0.8816809305424822im, 0.46290903567276714 - 0.8864055707027255im, 0.45351938948328707 - 0.891246168858686im, 0.44360942543867216 - 0.8962199499511513im, 0.4330974302206442 - 0.9013468131767464im, 0.42188326790281033 - 0.9066498208619935im, 0.4098428618692587 - 0.9121557592397611im, 0.39682058024532524 - 0.9178957550950964im, 0.382618538785435 - 0.9239058962225865im, 0.3669812710891195 - 0.9302277253523062im, 0.34957326431484653 - 0.9369083082949009im, 0.3299452021256048 - 0.9439992092197131im, 0.3074817716189849 - 0.9515528873660456im, 0.2813182982950241 - 0.959613147443445im, 0.2502025267691661 - 0.9681917576868282im, 0.2122553691039273 - 0.9772118896618047im, 0.16453566575315703 - 0.9863679077144009im, 0.1022021554964793 - 0.9947590017185742im, 0.01679666315134973 - 0.9998518063847964im, -0.10747480043656703 - 0.994195886894232im, -0.30170674294884536 - 0.9533776607486162im, -0.6206315051716013 - 0.7840413231927977im, -0.9927257926741768 - 0.11939576074213155im, -0.1667904794492201 + 0.9857965234490613im, 0.894298428186667 + 0.4472244002359313im, 0.9926487545674995 - 0.12056506131357451im, 0.9177831763226333 - 0.3969960063991154im, 0.8395300744947862 - 0.5432693427228801im, 0.7760605195148534 - 0.6306291780972062im, 0.7257000516191543 - 0.6879887982870888im, 0.685104375760017 - 0.7284261069126254im, 0.6516270699606095 - 0.7585226015586123im, 0.6233928821588794 - 0.7818927154248914im, 0.5990903975090983 - 0.8006653568682777im, 0.5777916224461137 - 0.8161674888943679im, 0.5588270383654462 - 0.8292656578570622im, 0.5417027470208238 - 0.840548431313556im, 0.5260448861753062 - 0.8504297031630373im, 0.5115597890944206 - 0.8592107068340852im, 0.49799829090371267 - 0.8671207083480142im, 0.48509611383346896 - 0.8743509423121113im, 0.47230332260603264 - 0.8811024550715008im, 0.45334037539523175 - 0.8846097687318683im, 0.4546783548715056 - 0.8899966315319846im, 0.44300525133875374 - 0.896393954376704im, 0.4325573388172548 - 0.9015573536655535im, 0.42262859945152764 - 0.9062775408913635im, 0.4130465907919361 - 0.910694599463055im, 0.4037326721134507 - 0.9148668885081087im, 0.3946378087324532 - 0.9188296221881592im, 0.38572623135015366 - 0.92260798841179im, 0.3769696495293351 - 0.9262215302147283im, 0.36834466684542994 - 0.9296860634376869im, 0.3598314053314619 - 0.9330146979751545im, 0.35141267028059064 - 0.9362184634331394im, 0.343073391627899 - 0.9393067313635696im, 0.334800223491787 - 0.9422875194875799im, 0.32658124257748194 - 0.9451677208202837im, 0.31840571283899577 - 0.9479532815824511im, 0.31026389698290496 - 0.950649342360394im, 0.3021469024471503 - 0.9532603518799513im, 0.2940465535283149 - 0.9557901597895955im, 0.2859552837913382 - 0.9582420930013148im, 0.2778660444743162 - 0.9606190189278154im, 0.2697722256595876 - 0.9629233981262734im, 0.2616675877183484 - 0.9651573282713222im, 0.25354620106308856 - 0.96732258095101im, 0.24540239262834115 - 0.9694206324585564im, 0.23723069778810835 - 0.9714526895077509im, 0.22902581663541477 - 0.9734197106093119im, 0.22078257371402574 - 0.9753224236948119im, 0.21249588041695672 - 0.977161340453547im, 0.20416069935961506 - 0.9789367677484301im, 0.19577201010325915 - 0.980648816394038im, 0.18732477565110284 - 0.9822974075090483im, 0.1788139091675985 - 0.9838822765930577im, 0.17023424038286478 - 0.9854029754213836im, 0.16158048113976203 - 0.9868588717985425im, 0.15284718952064025 - 0.9882491471594358im, 0.14402873195364393 - 0.9895727919548211im, 0.13511924264297698 - 0.9908285987022005im, 0.12611257959128117 - 0.9920151525224727im, 0.11700227638170677 - 0.9931308189138864im, 0.1077814887575185 - 0.9941737284347437im, 0.09844293487170724 - 0.9951417578709734im, 0.08897882786945983 - 0.9960325073489973im, 0.07938079920109836 - 0.996843272711767im, 0.06963981072717088 - 0.9975710122977846im, 0.059746053250685736 - 0.9982123070379888im, 0.04968882856724184 - 0.998763312498105im, 0.03945641142593774 - 0.9992197011236332im, 0.029035886893548152 - 0.9995765924622558im, 0.018412957444680515 - 0.9998284685043173im, 0.007571712569258217 - 0.9999690704401054im, -0.003505648332702479 - 0.9999912720035935im, -0.01483915169117589 - 0.9998869230420088im, -0.02645145968320064 - 0.9996466548531204im, -0.03836837478711873 - 0.9992596359230447im, -0.05061946618998339 - 0.9987132626109598im, -0.06323885465532839 - 0.9979927635083979im, -0.07626620568079318 - 0.99708068779298im, -0.08974799964922689 - 0.9959562355536806im, -0.1037391750218763 - 0.9945943696311016im, -0.11830528088199677 - 0.9929646204663337im, -0.13352533545470022 - 0.9910294518866646im, -0.14949567933030292 - 0.9887419865565026im, -0.16633525569989502 - 0.9860427771449127im, -0.18419297889130226 - 0.9828551206788415im, -0.20325822688914155 - 0.9790780881044995im, -0.22377612273157432 - 0.9745758597770501im, -0.24607035963887997 - 0.969160878106995im, -0.27057827689765573 - 0.962566233055207im, -0.2979065201238501 - 0.9543984153206758im, -0.32892262776319964 - 0.9440522923377588im, -0.36491199269134145 - 0.9305485904459408im, -0.4078591177276531 - 0.9121996565793827im, -0.46097467461795466 - 0.8858568552832986im, -0.52971319106026 - 0.8450101625430305im, -0.6236261320627695 - 0.7742255897890914im, -0.7574748609962024 - 0.629494854918006im, -0.914068853311724 - 0.2557918992160637im, -0.44830925022312257 + 0.6482360234539841im, 0.7827453545463686 - 0.07050583342498075im, 0.504906342792267 - 0.747668009938887im, 0.2459789530123432 - 0.9097635684991687im, 0.08785643541348898 - 0.9569607810151208im, -0.02034380071041872 - 0.9722720216220587im, -0.10388455779233342 - 0.9750117390301133im, -0.1743260010324873 - 0.9705961635552194im, -0.23751506487441487 - 0.9609606248565022im, -0.29708821247949085 - 0.9468140011096189im, -0.3558168318978669 - 0.928038055930829im, -0.41615368485819487 - 0.9036997322132685im, -0.4805482731105171 - 0.8718573353799263im, -0.5516891237513859 - 0.8290404057057696im, -0.6326402690501979 - 0.7691022064532664im, -0.7265357163209489 - 0.6807461138336088im, -0.834350584592906 - 0.5421109484874639im, -0.9443620917201018 - 0.3094248973136896im, -0.9867824264709889 + 0.09667605076484963im, -0.6921306234752419 + 0.705434783296702im, 0.2545732621492606 + 0.9542919982143447im, 0.946429738962183 + 0.297965714473659im, 0.9360640206653997 - 0.3406033805009123im, 0.7390694398676028 - 0.6706522620154012im, 0.5556640011891663 - 0.8300615027955671im, 0.41111090580463394 - 0.910845664986576im, 0.2985667813355926 - 0.9539352014702958im, 0.20918305494458853 - 0.9775775391103205im, 0.13632661453172537 - 0.9904562000782443im, 0.07542916111089053 - 0.9970007647221956im, 0.023366326840301162 - 0.9996144143365598im, -0.02202980181923964 - 0.9996707081035836im, -0.06229460858225328 - 0.997989560612804im, -0.09853898157646873 - 0.9950782864469275im, -0.13158324018606768 - 0.9912601281621368im, -0.16204463970430885 - 0.9867459337180529im, -0.19039563939793397 - 0.9816757214426286im, -0.21700348045260687 - 0.97614361937972im, -0.24215759485592703 - 0.9702132835928063im, -0.26608893800866346 - 0.9639276848834691im, -0.2889838596940661 - 0.9573154674514804im, -0.3109942147269092 - 0.9503951666589533im, -0.33224484054190684 - 0.9431780586890146im, -0.35283916170313134 - 0.9356701176729432im, -0.372863442193322 - 0.9278733795636835im, -0.3923900480129082 - 0.9197869049487117im, -0.411479976091461 - 0.9114074665282066im, -0.4301848327470361 - 0.902730044905697im, -0.4485483945088461 - 0.8937481892122532im, -0.46660784871208005 - 0.8844542813045193im, -0.4843947860955141 - 0.8748397304406934im, -0.5019359995160334 - 0.8648951173454111im, -0.5192541297141793 - 0.8546103011027094im, -0.5363681893772534 - 0.8439744985206062im, -0.553293989557833 - 0.8329763429420455im, -0.5700444871248618 - 0.8216039275717728im, -0.586630067866394 - 0.8098448370022278im, -0.6030587767838935 - 0.7976861695839675im, -0.6193365047731836 - 0.7851145524746379im, -0.6354671391029266 - 0.7721161505188584im, -0.6514526837564861 - 0.7586766694745538im, -0.6672933547166867 - 0.7447813534191745im, -0.6829876546004023 - 0.7304149753270374im, -0.6985324306828001 - 0.7155618186361474im, -0.7139229203271215 - 0.700205645837612im, -0.7291527882624746 - 0.6843296472251911im, -0.7442141612569986 - 0.6679163580076412im, -0.759097667971478 - 0.6509475231958132im, -0.7737924960576654 - 0.6334038732988791im, -0.7882864867527432 - 0.6152647418097651im, -0.8025663033069683 - 0.5965073890607191im, -0.8166177425055405 - 0.5771057499237023im, -0.8304263293444168 - 0.5570279692290729im, -0.843978495101928 - 0.5362311480261239im, -0.8572640131747475 - 0.5146488721266507im, -0.8702811645445792 - 0.4921567924638815im, -0.8830459164713222 - 0.46845362852438266im, -0.8955549287933461 - 0.4424606631670272im, -0.9040494401338862 - 0.40593382332887396im, -0.9037938240601551 - 0.4110570690176845im, -0.9237963598282837 - 0.3800781601121835im, -0.9356083924869638 - 0.3518647759201608im, -0.9458594188945542 - 0.32389000208043467im, -0.9551923189275622 - 0.29550697724558783im, -0.9637296776621257 - 0.26650559898734466im, -0.9714814829611232 - 0.23679590721690372im, -0.9784201842366154 - 0.20633231394842094im, -0.9845014044355482 - 0.1750896053608423im, -0.9896711675236226 - 0.14305382488633148im, -0.9938688281042705 - 0.1102183715698957im, -0.9970283720350523 - 0.07658219505101678im, -0.9990790071705695 - 0.04214890969309153im, -0.9999453955128006 - 0.006926317359376354im, -0.9995476610272052 + 0.029073920585771927im, -0.997801206073088 + 0.06583662795312857im, -0.9946163039708883 + 0.10334361996297081im, -0.9898973700209708 + 0.1415745419630744im, -0.983541721421307 + 0.18050828716777836im, -0.9754374813643137 + 0.2201253917376229im, -0.9654599950387598 + 0.26041209855916936im, -0.9534655560892562 + 0.30136736258323576im, -0.9392800404932831 + 0.34301528584653723im, -0.9226773151639834 + 0.38542818746790414im, -0.9033355129829258 + 0.4287721204695748im, -0.8807404678146669 + 0.4734044934773889im, -0.853945286031395 + 0.5201087063152711im, -0.820858435581031 + 0.5707566287286236im, -0.77547580551924 + 0.6306974457255884im, -0.6899376770664151 + 0.7219569887790915im, 0.15627009797112398 + 0.9425909467045421im, -0.8785237553148608 + 0.47248044351568885im, -0.7808289165899552 + 0.6239579920972463im, -0.7225911851835044 + 0.6909910125116915im, -0.6729834062867845 + 0.7395182798296018im, -0.6255100273969896 + 0.7801362740911516im, -0.5780415672044793 + 0.8159567973919556im, -0.5297193573037959 + 0.8481387531976528im, -0.48017370515683694 + 0.8771490311125688im, -0.42926286282459347 + 0.9031615199274832im, -0.3769684601999446 + 0.9262122546760091im, -0.3233476170054285 + 0.9462693741823885im, -0.2685084387779094 + 0.9632685840720031im, -0.21259609677493352 + 0.97713298981514im, -0.1557840190422951 + 0.9877851550119747im, -0.09826765677652784 + 0.9951549467157996im, -0.04025958101083331 + 0.9991848917472933im, 0.018014722374929456 + 0.9998339217812043im, 0.07632068039633322 + 0.9970799733338022im, 0.13441823785563536 + 0.99092170101672im, 0.19206530064421407 + 0.9813794560107845im, 0.24902102563347925 + 0.9684956280727609im, 0.3050489355913612 + 0.9523344241013214im, 0.3599198223712453 + 0.9329811463597943im, 0.4134143960353743 + 0.9105410315767576im, 0.46532563857118464 + 0.8851377140108512im, 0.5154608263904471 + 0.8569113785465466im, 0.5636431943402073 + 0.8260166723752641im, 0.6097132242741033 + 0.7926204448711545im, 0.6535295523106044 + 0.7568993844196811im, 0.6949694998900806 + 0.7190376180663519im, 0.7339292439474833 + 0.6792243350356867im, 0.7703236504195677 + 0.6376514887131524im, 0.8040858025466057 + 0.5945116239794777im, 0.8351662608084268 + 0.5499958682854316im, 0.8635320947964951 + 0.5042921160099931im, 0.8891657289334249 + 0.4575834268797386im, 0.9120636438715221 + 0.4100466509098705im, 0.9322349738643421 + 0.3618512847504582im, 0.9497000376832713 + 0.3131585576987029im, 0.9644888370348528 + 0.26412074010062025im, 0.9766395522093548 + 0.21488066247239276im, 0.9861970601218049 + 0.16557143041666827im, 0.993211495225259 + 0.1163163182372766im, 0.9977368691758802 + 0.06722882297426935im, 0.9998297607615219 + 0.018412860274986245im, 0.9995480835807836 - 0.030036916041073114im, 0.9969499353500625 - 0.07803468780239199im, 0.9920925295624452 - 0.12550295520517205im, 0.9850312075369062 - 0.172371941988244im, 0.9758185266718318 - 0.21857893435418907im, 0.964503418931141 - 0.26406756242497215im, 0.9511304122141372 - 0.308787030325841im, 0.9357389062583069 - 0.35269129812657807im, 0.9183624940672566 - 0.3957382158338212im, 0.8990283195212737 - 0.43788860639620825im, 0.8777564618059255 - 0.47910529120592055im, 0.8545593375950035 - 0.5193520477796887im, 0.8294411125842307 - 0.5585924850767399im, 0.8023971150644965 - 0.596788817127399im, 0.7734132458694398 - 0.6339005101392439im, 0.7424653814198651 - 0.6698827718168967im, 0.709518769995232 - 0.7046848440374521im, 0.6745274261928147 - 0.7382480509878704im, 0.6374335353625527 - 0.7705035440775232im, 0.5981668894408513 - 0.8013696720471973im, 0.556644389188851 - 0.830748889361927im, 0.5127696669601042 - 0.8585240979056387im, 0.4664329109899893 - 0.8845542960403339im, 0.41751100986816847 - 0.9086693854135471im, 0.3658681885129987 - 0.9306639602586709im, 0.31135738029000753 - 0.9502898781876932im, 0.25382268148537085 - 0.9672473893748222im, 0.19310337404393732 - 0.9811745895212522im, 0.12904019274279407 - 0.991634973290796im, 0.06148476851917232 - 0.9981029196933616im, -0.009686483914145866 - 0.9999470731106217im, -0.08455233622912219 - 0.9964118473813443im, -0.16311835254419638 - 0.9865977589409926im, -0.2452773199626017 - 0.969442111655184im, -0.33075512715741395 - 0.9437028823566228im, -0.419038381424852 - 0.9079507094593955im, -0.5092803642872991 - 0.8605768949455904im, -0.600183608773378 - 0.7998294214512672im, -0.6898615996602753 - 0.7238939406761061im, -0.7756904373339516 - 0.6310414573382257im, -0.8541753837578585 - 0.519866382823892im, -0.920877410722585 - 0.38963270442672915im, -0.9704676200829228 - 0.2407245328979191im, -0.9969907949226701 - 0.07515209058587721im, -0.9943982225241024 + 0.10300691524532726im, -0.9573108082232172 + 0.28743436830846486im, -0.8817025485478442 + 0.4699410940099626im, -0.7642573530478126 + 0.6417404498526659im, -0.59148984252365 + 0.7963030426255517im, -0.1840856519628662 + 0.529925690964544im, -0.378484706742885 + 0.9153578078034696im, -0.16433479565123862 + 0.9840572140485813im, 0.02752861129381773 + 0.99861448691496im, 0.2030864731858023 + 0.9785976567904165im, 0.3602792750181299 + 0.9324771557238304im, 0.49741410924890966 + 0.8672474322792684im, 0.6141358773959618 + 0.7889924013603634im, 0.7112436005192109 + 0.7027723410078858im, 0.7902932604300889 + 0.6125761160957388im, 0.853230087468851 + 0.5213929472289671im, 0.9021152578212033 + 0.43135639775233364im, 0.9389490440839023 + 0.34391214635513007im, 0.9655710515425515 + 0.2599784590150779im, 0.9836145431734338 + 0.18008428041503674im, 0.9944951934053844 + 0.10448045258024004im, 0.9994197435573472 + 0.03322531022774894im, 0.9994047669733723 - 0.03375161813951352im, 0.995299402661214 - 0.09660345882000979im, 0.9878084637902398 - 0.15553334525981752im, 0.9775139842875732 - 0.210771884122661im, 0.9648942788450758 - 0.2625620699433021im, 0.9503401639184424 - 0.31114965046886295im, 0.9341682658613656 - 0.356777517218576im, 0.9166314161143211 - 0.39968318475221465im, 0.8979260366227778 - 0.4400988705287619im, 0.8781961207714737 - 0.47825417423277683im, 0.8575327764926841 - 0.5143820324682115im, 0.8359669363481934 - 0.5487298220503948im, 0.8134497277761811 - 0.5815800205893503im, 0.7898071646220126 - 0.6132909850417604im, 0.7646335761766702 - 0.6443853894186109im, 0.7370143046565605 - 0.6757684002405943im, 0.7046630687064304 - 0.709372330228575im, 0.660293135779995 - 0.7506703600435067im, 0.5634054119679136 - 0.8249795946097757im, 0.49850336147202284 + 0.7848764929054591im, 0.7674249886747108 - 0.6401106878976734im, 0.6972017822170703 - 0.7166462524990478im, 0.6576330186712961 - 0.7532460044073259im, 0.626742193345309 - 0.7791789791903927im, 0.5995103937370971 - 0.800338784358652im, 0.5741769745054517 - 0.8187130444858246im, 0.5499671641728155 - 0.8351738229643123im, 0.5264876175775689 - 0.8501738586286449im, 0.503517688000563 - 0.8639782674811727im, 0.4809240202505615 - 0.8767571809084974im, 0.4586211341041101 - 0.8886279030636951im, 0.4365515163137846 - 0.8996760585483913im, 0.4146748350744846 - 0.9099670471476694im, 0.39296175962841356 - 0.9195526494941977im, 0.37139025275112353 - 0.9284750421422617im, 0.3499432604816419 - 0.936769350807465im, 0.3286072257316309 - 0.9444653394204701im, 0.30737110560938957 - 0.9515885672861636im, 0.28622570644649536 - 0.9581612070413071im, 0.26516322469254083 - 0.9642026393331461im, 0.24417692440677582 - 0.9697298962592105im, 0.22326090730357787 - 0.974757999657154im, 0.20240994669573042 - 0.9793002245145153im, 0.18161936630598252 - 0.9833683078600418im, 0.16088495107800221 - 0.9869726171377569im, 0.14020288114183807 - 0.9901222878892444im, 0.11956968276595653 - 0.992825337771304im, 0.09898219193891077 - 0.995088762024789im, 0.07843752746742069 - 0.9969186141816668im, 0.05793307134384966 - 0.9983200748582465im, 0.03746645474708525 - 0.9992975108084486im, 0.01703554847691382 - 0.9998545259201724im, -0.0033615430631916314 - 0.9999940054754431im, -0.023726484990462607 - 0.9997181547241258im, -0.044060712660850126 - 0.9990285326160314im, -0.0643654303414113 - 0.9979260813794057im, -0.08464160810336276 - 0.9964111525126154im, -0.1048899771305777 - 0.9944835296613206im, -0.1251110235834888 - 0.9921424487790927im, -0.14530498111605478 - 0.9893866159105948im, -0.16547182211029082 - 0.9862142228895997im, -0.18561124766672055 - 0.9826229612067164im, -0.2057226763680977 - 0.9786100342717644im, -0.22580523181673728 - 0.9741721682718077im, -0.24585772893171906 - 0.9693056218068902im, -0.26587865898052837 - 0.9640061944705416im, -0.28586617330963615 - 0.9582692345305999im, -0.30581806572996023 - 0.952089645857205im, -0.3257317535055199 - 0.9454618942387099im, -0.34560425688695273 - 0.9383800132222513im, -0.3654321771254636 - 0.9308376096137215im, -0.3852116728974173 - 0.9228278687716339im, -0.4049384350648071 - 0.9143435598307416im, -0.4246076596924033 - 0.9053770409940801im, -0.4442140192384296 - 0.8959202650363671im, -0.463751631832045 - 0.8859647851671429im, -0.4832140285480079 - 0.8755017614087248im, -0.5025941185863779 - 0.8645219676517705im, -0.5218841522634117 - 0.8530157995598545im, -0.5410756817186839 - 0.8409732835038831im, -0.5601595192432974 - 0.8283840867170051im, -0.5791256931347131 - 0.8152375288707698im, -0.5979634009856074 - 0.8015225952830631im, -0.6166609603170972 - 0.7872279519773223im, -0.6352057564710791 - 0.7723419628197973im, -0.6535841876821891 - 0.7568527089661534im, -0.671781607257209 - 0.7407480108488282im, -0.6897822627985745 - 0.7240154529303116im, -0.707569232418917 - 0.7066424114317409im, -0.7251243579049771 - 0.6886160852169865im, -0.7424281748012841 - 0.6699235299637546im, -0.7594598393956091 - 0.6505516956770641im, -0.7761970525978754 - 0.6304874674848401im, -0.7926159807090641 - 0.6097177094833703im, -0.8086911730725533 - 0.5882293111466255im, -0.8243954765800864 - 0.5660092354407669im, -0.8396999469571841 - 0.5430445672365068im, -0.8545737566600794 - 0.5193225598001694im, -0.8689840990484264 - 0.4948306759315641im, -0.8828960882055767 - 0.46955661848267455im, -0.8962726532764174 - 0.44348834217330085im, -0.9090744253338463 - 0.41661403420804977im, -0.9212596133025682 - 0.38892204413740755im, -0.9327838628678159 - 0.3604007318088547im, -0.9436000876197483 - 0.3310381826414055im, -0.9536582530024726 - 0.30082170515035317im, -0.9629050768667874 - 0.2697369632732476im, -0.9712835764336728 - 0.23776647745966548im, -0.9787323184685237 - 0.20488699100555816im, -0.9851840613692319 - 0.17106469252197676im, -0.9905630567550763 - 0.1362461272437167im, -0.9947791072276223 - 0.10033972857565344im, -0.9977127600076818 - 0.06317477194718292im, -0.999171954997774 - 0.024398221326172444im, -0.9987323586904365 + 0.016833788359897715im, -0.994889484690721 + 0.06305117997235707im, -0.9758884473439841 + 0.1249457991544045im, -0.8862171355036572 + 0.05242527601358088im, -0.9804301561672975 + 0.11725434360321768im, -0.979863464760778 + 0.17411262808033234im, -0.972156363255807 + 0.2217803009274933im, -0.9614783591251878 + 0.26696265656193546im, -0.9483088935486168 + 0.3114505413648159im, -0.9325796620370018 + 0.35597498267193317im, -0.913992322212627 + 0.40101680835838843im, -0.8919641187998844 + 0.4471327811720018im, -0.8652978665657329 + 0.49530874840157346im, -0.8310318501179281 + 0.5478002075183478im, -0.7790894622384309 + 0.6111411537516533im, -0.6426285395052479 + 0.7090771129971603im, -0.7181229310427688 + 0.06023641137870065im, -0.8323602283190726 + 0.5273816256122642im, -0.7753753847590926 + 0.6249275115824872im, -0.7280921673842594 + 0.6828066093522847im, -0.6835160254580321 + 0.7285694179877912im, -0.6390879704970013 + 0.7683360967241523im, -0.5937773981666744 + 0.8041206966318959im, -0.5471277766643187 + 0.8367032744521334im, -0.4989397390012098 + 0.8663897674328869im, -0.44914813489358724 + 0.8932739852067104im, -0.39776784582368235 + 0.9173455406501256im, -0.3448673029351058 + 0.9385407036811148im, -0.2905542958783188 + 0.95676917668825im, -0.23496762292385867 + 0.971929642950279im, -0.1782716373363348 + 0.9839196264021851im, -0.120652249112106 + 0.9926422400972772im, -0.06231363994495453 + 0.9980110932414767im, -0.003475297574104229 + 0.999954007799112im, 0.05563083906308418 + 0.9984158863781448im, 0.11476322769240632 + 0.993360912521879im, 0.17367360479412466 + 0.9847741797164228im, 0.2321099040580056 + 0.9726628012910605im, 0.2898191883826143 + 0.9570565321117498im, 0.3465505568816368 + 0.9380079249518358im, 0.40205797922520414 + 0.9155920441783563im, 0.45610300555623584 + 0.8899057635579244im, 0.5084573001882369 + 0.8610666813685238im, 0.558904950562349 + 0.829211693089348im, 0.6072445088623902 + 0.7944952686551336im, 0.6532907316263218 + 0.7570874868469003im, 0.6968759920243148 + 0.7171718833411668im, 0.7378513495793244 + 0.6749431709649768im, 0.7760872723971082 + 0.6306048906999036im, 0.8114740169126593 + 0.5843670500012658im, 0.8439216792895814 + 0.536443801234397im, 0.8733599405626509 + 0.4870512077627598im, 0.8997375341327353 + 0.4364051388013961im, 0.9230214691558979 + 0.38471932695484656im, 0.943196046668912 + 0.33220361477351873im, 0.9602617070060132 + 0.27906240904627927im, 0.974233747309232 + 0.22549335421533193im, 0.9851409468960678 + 0.17168622951256482im, 0.9930241361408554 + 0.11782206836986664im, 0.9979347415863395 + 0.06407249348153515im, 0.9999333364677373 + 0.010599256664297181im, 0.9990882219302563 - 0.042446030615271226im, 0.9954740601572963 - 0.09492199252503196im, 0.9891705765771096 - 0.1466974279309887im, 0.9802613444243843 - 0.19765111192674253im, 0.9688326613107717 - 0.2476714785707848im, 0.9549725241836694 - 0.2966562030792794im, 0.9387697061752004 - 0.34451170079124976im, 0.9203129363875704 - 0.39115255896300266im, 0.899690181630436 - 0.4365009159576997im, 0.8769880275078569 - 0.4804858007597046im, 0.8522911550216825 - 0.5230424440347732im, 0.8256819079823138 - 0.5641115702345784im, 0.7972399459586157 - 0.603638678553355im, 0.7670419772171343 - 0.6415733189181007im, 0.7351615660569213 - 0.677868367653551im, 0.7016690091033274 - 0.7124793060200934im, 0.6666312754471416 - 0.745363503479172im, 0.6301120059744786 - 0.7764795062903914im, 0.5921715678008651 - 0.8057863308742608im, 0.5528671603783291 - 0.8332427602629859im, 0.5122529705684769 - 0.85880664088027im, 0.4703803747537442 - 0.8824341758012976im, 0.4272981868819782 - 0.9040792094960429im, 0.3830529521989775 - 0.9236924977863623im, 0.3376892873143302 - 0.941220955261383im, 0.2912502681653566 - 0.9566068705749388im, 0.24377786839236842 - 0.9697870777239307im, 0.1953134516187238 - 0.9806920683370045im, 0.14589832214999063 - 0.989245025841346im, 0.09557433968496551 - 0.9953607566123908im, 0.044384604802380434 - 0.9989444850879929im, -0.007625776682076793 - 0.9998904681996241im, -0.060408840771685346 - 0.9980803675820189im, -0.11391281187530462 - 0.9933812931346665im, -0.16808103384598036 - 0.9856433942947224im, -0.22285076522535605 - 0.9746968188620695im, -0.2781518094774187 - 0.9603477719177493im, -0.33390493461786186 - 0.9423732700066565im, -0.390020005644737 - 0.9205139650929213im, -0.44639369279605123 - 0.8944640500570811im, -0.502906497897228 - 0.8638566454900208im, -0.5594185926181172 - 0.8282420040663839im, -0.6157634344206463 - 0.7870539578572311im, -0.6717369591352957 - 0.7395564664085976im, -0.7270774461309875 - 0.6847551651669368im, -0.781424520438036 - 0.6212445442135578im, -0.8342283006073475 - 0.5469303975525298im, -0.8845295916517825 - 0.45849538968292003im, -0.930371736489916 - 0.350297310717993im, -0.9670168759940785 - 0.21191913857647524im, -0.9805734665010404 - 0.022370546616211007im, -0.9198292695396596 + 0.2622222017721967im, -0.5473808482738847 + 0.6778806282936795im, 0.5670688279075976 + 0.30934316432206294im, 0.060795774886743585 - 0.806448755336791im, -0.5397038897224775 - 0.7433683814950294im, -0.7833737818557236 - 0.5452953432354198im, -0.8964510121799524 - 0.36892872301488067im, -0.9530112729022651 - 0.2145542592061533im, -0.9781917113629475 - 0.07466184557782679im, -0.9819342387843091 + 0.055560847101042636im, -0.9686369008651757 + 0.17863904528185784im, -0.9403991261496464 + 0.29565388723697633im, -0.8982918470539653 + 0.40677766062321397im, -0.8429186606890905 + 0.5115859400116033im, -0.7746847422171996 + 0.6092425764834469im, -0.6939260727010179 + 0.6986101836229437im, -0.6009576234772733 + 0.77830770459523im, -0.4960608489496751 + 0.8467139411948359im, -0.3794120031967467 + 0.9018913813325539im, -0.25094108492214506 + 0.9413628162420897im, -0.11010685453342074 + 0.9615789282275664im, 0.04439235063882391 + 0.9566684528116136im, 0.21468568501663296 + 0.9153497149226072im, 0.40159571292491225 + 0.81270326924082im, 0.5871110567422835 + 0.5880302631197526im, 0.618039288460142 + 0.12280271952662161im, -0.03370919209523658 - 0.2683180944621906im, -0.5323152340377086 + 0.34889592161069627im, -0.30341819617567545 + 0.7964928841563453im, -0.029345923725462398 + 0.9274405794825702im, 0.18212041904736037 + 0.9416657503969557im, 0.3452046726659161 + 0.9110912760936063im, 0.47523444610007 + 0.8600574996941258im, 0.5815573175277791 + 0.7982197057302846im, 0.6697514779143654 + 0.7301325528090239im, 0.7433197119607243 + 0.6583141681084123im, 0.8046134588536132 + 0.5843532581204053im, 0.8553214901177965 + 0.5093555458920683im, 0.8967333617832368 + 0.43414229478014116im, 0.9298856117449035 + 0.3593472743833976im, 0.9556453021819041 + 0.2854689657724268im, 0.9747591431333402 + 0.21290172111930775im, 0.9878832471107524 + 0.14195637645379722im, 0.9956017703130153 + 0.07287518930742168im, 0.9984390794434791 + 0.00584345371453426im, 0.9968680992793676 - 0.059001026899067215im, 0.9913163798065691 - 0.12155998891206703im, 0.9821707808321419 - 0.18176793303999442im, 0.9697812987444567 - 0.2395863125944934im, 0.9544643408897641 - 0.2949985417171478im, 0.9365056239906756 - 0.3480057148785254im, 0.9161627973637572 - 0.3986229481348941im, 0.8936678478116356 - 0.44687626435265865im, 0.8692293181120759 - 0.49279995289782647im, 0.8430343572712969 - 0.5364343410388136im, 0.8152506134781147 - 0.5778239203489084im, 0.7860279771657193 - 0.6170157770237717im, 0.7555001800604779 - 0.6540582803181818im, 0.7237862555623723 - 0.6889999882265027im, 0.6909918656674889 - 0.72188873402494im, 0.6572104995705617 - 0.7527708612999617im, 0.6225245488832518 - 0.781690578552083im, 0.5870062639629559 - 0.8086894073370032im, 0.5507185950980197 - 0.8338057001336459im, 0.5137159211811586 - 0.8570742056425168im, 0.4760446669566462 - 0.8785256599208725im, 0.43774380785460365 - 0.8981863815057737im, 0.39884525868766285 - 0.9160778472369538im, 0.3593741388729699 - 0.9322162225210334im, 0.31934890204656635 - 0.9466118147434809im, 0.2787813115011153 - 0.9592684106099728im, 0.23767623412666333 - 0.970182446100865im, 0.1960312134668515 - 0.9793419394296164im, 0.1538357656239594 - 0.9867250896781469im, 0.11107031780337798 - 0.9922984013854772im, 0.06770467486301202 - 0.9960141295734697im, 0.023695849099816584 - 0.997806735708284im, -0.02101498534877713 - 0.9975878771620478im, -0.06650676193119394 - 0.995239174753235im, -0.11288452753354802 - 0.9906015297903191im, -0.16028794201301994 - 0.9834589310927108im, -0.20890338598238445 - 0.9735131808899422im, -0.25898128151252464 - 0.9603431075989812im, -0.3108607802737721 - 0.9433361705825747im, -0.36500409813471973 - 0.9215685693531752im, -0.42204034225565756 - 0.8935839633750001im, -0.482804939690531 - 0.8569597719907606im, -0.5482988750917162 - 0.8073961788463138im, -0.6192138795537401 - 0.7366515483005034im, -0.6933185211339263 - 0.6275456790515287im, -0.7516906131398544 - 0.4423794345939197im, -0.6869177849794051 - 0.1199544796214037im, -0.1701446560698587 + 0.12450659766153936im, 0.24505988236835077 - 0.3786178454286804im, 0.05492488529124552 - 0.75618856670314im]