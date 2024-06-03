"""
This Julia program is designed to simulate a corrugated waveguide using various mathematical and scientific computing libraries.

The program begins by importing necessary libraries: DifferentialEquations for solving differential equations, Plots for data visualization, LinearAlgebra for linear algebra operations, BenchmarkTools for performance benchmarking, DSP for digital signal processing, and FFTW for computing Fast Fourier Transforms.

Global parameters are defined next. 'L' represents the length of the waveguide and 'number_of_gridpoints' is the number of points in the grid for the simulation.

The program then defines a function, but this part is currently commented out. When uncommented, it will create a range of x values, apply a function to each x value to get corresponding y values, and convert these real y values to complex values. This is typically done to prepare data for further complex number computations.

Finally, the program defines functions to compute κ(z) and δ(z), which are likely related to the waveguide's properties. 'kappa_z(z)' represents a Flattop gaussian smooth window function, which is often used in signal processing to reduce the side lobes of the Fourier transform of the window. 'delta_z(z)' is currently commented out, but it seems to be a placeholder for a function related to the waveguide's properties.

Please note that to run this program successfully, the commented sections may need to be uncommented and properly defined.


the complex reflectivity r = A(z=L)/B(z=L) = A(z=L)
the complex transmission t = B(z=0)/B(z=L) = B(z=0)  as B(z=L) was normalized to 1

"""

using Dates,DifferentialEquations, Plots, LinearAlgebra, BenchmarkTools, DSP, FFTW

# Get the current date and time
now = Dates.now()
timestamp = Dates.format(now, "yyyy-mm-dd_HH-MM-SS")

# Global Parameters
L = 5.0
number_of_gridpoints_in_z = 100
z_values = LinRange(-L, L, number_of_gridpoints_in_z)  # Create a linear range of z values

# Function to compute κ(z) and δ(z)

# Chirped gratitanh.(5*exp.(-((z .- L/2) / L * 5).^2))ng
# kappa_z(z) = sin.(π * z / L)

# Flattop gaussian smooth window function
kappa_z(z) = tanh.(5*exp.(-((z .- L/2) / L * 5).^2))

delta_z(z) = z^2
# delta_z(z) = z
# Grid of δ values #TODO: check subtility of generating δ values with Thibault
# const δ::Array{ComplexF64, 1} = Float64.(new_z_values)
δ::Array{Float64, 1} = Float64.(delta_z.(z_values))  #TODO: Can δ be constant? 
#TODO: Decouple into beta and Lambda
# δ = collect(-5:2L/number_of_gridpoints_in_z:5)

beta_z(z) = z.^2
Lambda_z(z) = 15*sin.(z)

function coupled_mode_equations!(du::Array{ComplexF64, 2}, u::Array{ComplexF64, 2}, p, z)
    # coupled_mode_equations is called many times by ODEProblem and assigns Float64 values to κ, β, and Λ
    κ = p[1](z)  # kappa_z(z)  # Kappa is dynamically computed at each z
    # β = p[2](z)  # beta_z(z) 
    # Λ = p[3](z)  # Lambda_z(z)
    
    
    dA = @view du[:, 1]
    dB = @view du[:, 2]
    A = @view u[:, 1]
    B = @view u[:, 2]
    
    # Might be improved by using matrix operations instad of two separate equations
    @. dA = -1im * δ * A + κ * B
    @. dB = 1im * δ * B + conj(κ) * A
end

# Initial conditions
u0 = Array{ComplexF64, 2}(undef, (number_of_gridpoints_in_z, 2))
u0[:, 1] .= 0.0
u0[:, 2] .= 1.0

# delta_z(z) = beta_z(z) - π./Lambda_z(z)

# Full simulation
# p=(kappa_z, beta_z, Lambda_z, delta_z)
# small scale simulation with only kappa_z and constant delta
p=(kappa_z, δ) 
prob = ODEProblem{true}(coupled_mode_equations!, u0, (0.0, L), p) 
sol = solve(prob, RK4(), reltol=1e-6, abstol=1e-6, saveat=L/number_of_gridpoints_in_z) 

u = sol.u # Dimensions of u: (different z values --> 100\saveat, 2000, 2)
u = cat(u..., dims=3)
r = u  ./ u[:,:,end]

# Normalizing A and B by B(z=L)
A = u[:,1,:]./u[:,2,end]
B = u[:,2,:]./u[:,2,end]

# Dimensionality checks
# size_u0 = size(u0)
# type_u0 = typeof(u0)
# size_u = size(u)
# type_u = typeof(u)
# size_u_1 = size(u[1])
# type_u_1 = typeof(u[1])
# size_u_unwrapped = size(u_unwrapped)
# type_u_unwrapped = typeof(u_unwrapped)
# size_r = size(u[end][:, 1] ./ u[end][:, 2])
# type_r = typeof(u[end][:, 1] ./ u[end][:, 2])
# size_angle_r = size(angle.(r))
# type_angle_r = typeof(angle.(r))
# println("size(u0) is $size_u0, type(u0) is $type_u0")
# println("size(u) is $size_u, type(u) is $type_u")
# println("size(u)[1] is $size_u_1, type(u) is $type_u_1")
# println("size(u_unwrapped) is $size_u_unwrapped, type(u_unwrapped) is $type_u_unwrapped")
# println("size(r) is $size_r, type(r) is $type_r")
# println("size(angle_r) is $size_angle_r, type(angle_r) is $type_angle_r")

function get_r_of_mode_a(δ, L)

    u0 = Array{ComplexF64, 2}(undef, (length(δ), 2))
    u0[:, 1] .= 0.0
    u0[:, 2] .= 1.0

    prob = ODEProblem(coupled_mode_equations!, u0, (0.0, L), p)
    sol = solve(prob, RK4(), reltol=1e-6, abstol=1e-6, saveat=L/number_of_gridpoints_in_z)

    u = sol.u
    u = cat(u..., dims=3)
    r = u  ./ u[:,:,end]
    A = u[:,1,:]./u[:,2,end]
    B = u[:,2,:]./u[:,2,end]

    return r, A, B
end

function get_r_of_mode_a_for_all_z(δ, L)

    u0 = Array{ComplexF64, 2}(undef, (length(δ), 2))
    u0[:, 1] .= 0.0
    u0[:, 2] .= 1.0

    prob = ODEProblem(coupled_mode_equations!, u0, (0.0, L), p)
    sol = solve(prob, RK4(), reltol=1e-6, abstol=1e-6, saveat=L/number_of_gridpoints_in_z)

    u = sol.u
    u_unwrapped = cat(u..., dims=3)

    r_full = u_unwrapped[:, 1, :] ./ u_unwrapped[:, 2, :]

    return r_full 
end

function plot_kappa_z(L)
    z = range(0, stop=L, length=number_of_gridpoints_in_z)
    κz = kappa_z.(z)
    plt = plot(z, κz, label="κ(z)", title="Plot of κ(z) from 0 to L=$L", xlabel="z", ylabel="κ(z)", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_kappa_z_$timestamp.png")
    display(plt)
end

function plot_delta_z(L)
    z = range(0, stop=L, length=number_of_gridpoints_in_z)
    δz = beta_z(z) - pi./Lambda_z(z)
    plt = plot(z, δz, label="δ(z)", title="Plot of δ(z) from 0 to L=$L", xlabel="z", ylabel="δ(z)", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_delta_z_$timestamp.png")
    display(plt)
end

function plot_Lambda_z(L)
    z = range(0, stop=L, length=number_of_gridpoints_in_z)
    Λz = Lambda_z(z)
    plt = plot(z, Λz, label="Λ(z)", title="Plot of Λ(z) from 0 to L=$L", xlabel="z", ylabel="Λ(z)", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_Lambda_z_$timestamp.png")
    display(plt)
end

function plot_beta_z(L)
    z = range(0, stop=L, length=number_of_gridpoints_in_z)
    βz = beta_z(z)
    plt = plot(z, βz, label="β(z)", title="Plot of β(z) from 0 to L=$L", xlabel="z", ylabel="β(z)", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_beta_z_$timestamp.png")
    display(plt)
end

function plot_amplitude_reflectivity_over_delta(L)
   
    r, A, B = get_r_of_mode_a(δ, L) # Vector{ComplexF64}(2000,)
    
    plt1 = plot(abs.(δ[:,1]), abs.(r[:,2,1]), label="Amp_R(δ)", title="Amplitude of mode B over δ at z=0", xlabel="δ", ylabel="Amplitude of R", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_amplitude_reflectivity_over_delta_$timestamp.png")
    display(plt1)
    plt2 = plot(abs.(δ[:,1]), abs.(r[:,2,1]).^2, label="R^2(δ)", title="Amplitude^2 of mode B over δ at z=0", xlabel="δ", ylabel="|R|^2", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_amplitude_squared_reflectivity_over_delta_$timestamp.png")
    display(plt2)
end

function animated_over_z_plot_amplitude_reflectivity_over_delta(L)
    r_full = get_r_of_mode_a_for_all_z(δ, L)

    abs_full = abs.(r_full)
    abs2_full = abs2.(r_full)

    max_z = size(r_full)[2]

    anim = @animate for i in 1:size(r_full)[2]
        plt1 = plot(abs.(δ[:,1]), abs_full[:,i], label="Amp_R(δ)", title="Amplitude of mode A z = $i of $max_z ", xlabel="δ", ylabel="Amplitude of R", legend=:top, show=true)
        plt2 = plot(abs.(δ[:,1]), abs2_full[:,i], label="R^2(δ)", title="Amplitude squared of mode A z = $i of $max_z ", xlabel="δ", ylabel="|R|^2", legend=:top, show=true)
    end
    gif(anim, "D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\amplitude_reflectivity_over_delta_$timestamp.gif", fps=30)
end

function plot_phase_reflectivity_over_delta(L)

    r, A, B = get_r_of_mode_a(δ, L)
    phase_r = angle.(r) # (1001, 2, number_of_gridpoints_in_z + 1)
    plt = plot(δ, phase_r[:,2,1], label="Φ_R(δ)", title="Phase of mode B over δ at z=0", xlabel="δ", ylabel="Phase Φ from R", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_phase_reflectivity_over_delta_$timestamp.png")
    display(plt)
end

function animated_over_z_plot_phase_reflectivity_over_delta(L)
    r_full = get_r_of_mode_a_for_all_z(δ, L)
    phase_full = angle.(r_full)

    max_z = size(r_full)[2]

    anim = @animate for i in 1:size(r_full)[2]
        plt = plot(real(δ[:,1]), phase_full[:,i], label="Φ_R(δ)", title="Phase of mode A z = $i of $max_z over δ", xlabel="δ", ylabel="Phase Φ from R", legend=:top, show=true)
    end
    gif(anim, "D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\phase_reflectivity_over_delta_$timestamp.gif", fps=30)
end

function plot_phase_and_amplitude_reflectivity_over_delta_polar(δ)

    r_full = get_r_of_mode_a_for_all_z(δ, L)

    ang = angle.(r_full[:,end])
    mag = abs.(r_full[:,end])
    
    
    plt = plot(ang, mag, proj = :polar, title="Phaser of mode B for δ", size=(900, 700), label="Φ_R(δ)", show=true)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_phase_and_amplitude_reflectivity_over_delta_polar_$timestamp.png")
    display(plt)
end 

function animated_over_z_plot_phase_and_amplitude_reflectivity_over_delta_polar(δ)
    r_full = get_r_of_mode_a_for_all_z(δ, L)
    ang_full = angle.(r_full)
    mag_full = abs.(r_full)

    max_z = size(r_full)[2]

    anim = @animate for i in 1:size(r_full)[2]
        plt = plot(ang_full[:,i], mag_full[:,i], proj = :polar, title="Phaser of mode B z = $i of $max_z ", xlabel="δ", size=(900, 700), ylabel="Phase Φ from R", label="Φ_R(δ)", show=true)
    end
    gif(anim, "D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\phase_and_amplitude_reflectivity_over_delta_polar_$timestamp.gif", fps=30)
end

function plot_phase_after_transmission(L) # B is the transmitted mode
    r, A, B = get_r_of_mode_a(δ, L)
    plt = plot(unwrap(angle.(B[:,1])), label="Φ(δ)", title="Phase of mode B after transmission", xlabel="δ", ylabel="Phase Φ", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_phase_after_transmission_$timestamp.png")
    display(plt)
end

function plot_amplitude_after_transmission(L) # B is the transmitted mode
    r, A, B = get_r_of_mode_a(δ, L)
    plt = plot(unwrap(abs.(B[:,1])), label="Amplitude(δ)", title="Amplitude of mode B after transmission", xlabel="δ", ylabel="Amplitude", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_amplitude_after_transmission_$timestamp.png")
    display(plt)
end

function plot_input_vs_output_in_time_domain(L) # B is the transmitted mode A the reflected mode # fft from frequency to time domain
    r, A, B = get_r_of_mode_a(δ, L)
    input_pulse_amplitude_fd = sech.(real.(δ)) # input amplitude in frequency domain
    input_pulse_phase_fd = sin.(real.(δ)) # input phase in frequency domain
    #Amplitude
    plt = plot(abs2.(fftshift(fft(input_pulse_amplitude_fd))), label="input")
    plt = plot(abs2.(fftshift(fft(input_pulse_amplitude_fd .* A[:,end]))) , label="output", title="Amplitude of reflected mode A after transmission", xlabel="time", ylabel="Amplitude")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\reflected_A_amplitude_input_vs_output_in_time_domain_$timestamp.png")
    display(plt)

    plt = plot(abs2.(fftshift(fft(input_pulse_amplitude_fd))), label="input")
    plt = plot!(abs2.(fftshift(fft(input_pulse_amplitude_fd .* B[:,1]))), label="output", title="Amplitude of transmitted mode B after transmission", xlabel="time", ylabel="Amplitude")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\transmitted_B_amplitude_after_transmission_$timestamp.png")
    display(plt)
    #Phase
    plt = plot(abs2.(fftshift(fft(input_pulse_phase_fd))), label="input")
    plt = plot!(abs2.(fftshift(fft(input_pulse_phase_fd .* A[:,end]))), label="output", title="Phase of reflected mode A after transmission", xlabel="time", ylabel="Phase")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\reflected_A_phase_input_vs_output_in_time_domain_$timestamp.png")
    display(plt)

    plt = plot(abs2.(fftshift(fft(input_pulse_phase_fd))), label="input")
    plt = plot!(abs2.(fftshift(fft(input_pulse_phase_fd .* B[:,1]))), label="output", title="Phase of transmitted mode B after transmission", xlabel="time", ylabel="Phase")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\transmitted_B_phase_after_transmission_$timestamp.png")
    display(plt)
end

function plot_heatmap_over_z_and_δ_for_transmission_and_reflection(L) # B is the transmitted mode A the reflected mode
    r, A, B = get_r_of_mode_a(δ, L)
    plot(kappa_z(sol.t), label="κ(z)", xlabel="z", ylabel="κ")
    #Amplitude
    plt = heatmap(sort!(kappa_z(sol.t)), sort!(real.(δ)), abs2.(A), ylabel="δ", xlabel="z", title="Reflection |A|^2")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_reflection_amplitude_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(kappa_z(sol.t)), sort!(real.(δ)), abs2.(B), ylabel="δ", xlabel="z", title="Transmission |B|^2")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_transmisson_amplitude_$timestamp.png")
    display(plt)
    #Phase
    plt = heatmap(sort!(kappa_z(sol.t)), sort!(real.(δ)), angle.(A), ylabel="δ", xlabel="z", title="Reflection Φ_A")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_reflection_phase_$timestamp.png")
    display(plt)
    plt = heatmap(sort!(kappa_z(sol.t)), sort!(real.(δ)), angle.(B), ylabel="δ", xlabel="z", title="Transmission Φ_B")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_transmisson_phase_$timestamp.png")
    display(plt)
end











# OPTIMIZATION

using Optim, Interpolations

# Define the number of grid points
number_of_optimization_gridpoints_in_z = 100

# Function to create an interpolation object and sample it
function sample_kappa_z(L, number_of_optimization_gridpoints_in_z)
    # Define the analytic function kappa_z(z)
    kappa_z(z) = tanh.(5 .* exp.(-((z .- L/2) ./ (L * 5)).^2))

    # Define the domain of z, for example from 0 to L
    interpolation_points = collect(LinRange(0, L, number_of_optimization_gridpoints_in_z*5))  # Use a high-resolution grid for creating the interpolation <--- how hight should the resolution be?
    sample_points = collect(LinRange(0, L, number_of_optimization_gridpoints_in_z))

    # Evaluate kappa_z at these points
    kappa_values = kappa_z(interpolation_points)

    # Create the interpolation object
    itp = interpolate((interpolation_points,), kappa_values, Gridded(Linear()))  # Linear interpolation

    # Create an evenly spaced grid of N points within the domain
    z_sample_points = LinRange(-L, L, number_of_optimization_gridpoints_in_z)

    # Sample the interpolation object at these new points
    sampled_kappa_values = itp.(sample_points)

    # Optionally, plot the results to visualize the interpolation and sampling
    plt = plot(interpolation_points, kappa_values, label="Sampled Points", marker=:circle, title= "Interpolation and Sampling of Κ", xlabel="z", ylabel="kappa_z(z)", legend=:top)
    display(plt)
    return sampled_kappa_values
end

    # Define the cost function
    function cost_function(params_vector)
        # Reshape the parameter vector back to the matrix
        # params_matrix = reshape(params_vector, (4, number_of_gridpoints_in_z))
        params_matrix = reshape(params_vector, (1, number_of_optimization_gridpoints_in_z)) # reshape(initial_params_vector, (length(optimization_params), number_of_gridpoints_in_z))
        # print(typeof(params_matrix))
        # Extract parameters
        # Lambda_values = params_matrix[1, :]
        # delta_values = params_matrix[2, :]
        kappa_values = params_matrix[1, :]
        # beta_values = params_matrix[4, :]

        r, A, B = get_r_of_mode_a(δ, L)                                                                 # Alter to take in Lambda_values, delta_values, beta, kappa etc.... <-- sure? just need A and B from get_r_of_mode_a right?
        # input_pulse_amplitude_fd = sech.(real.(δ)) # input amplitude in frequency domain
        input_pulse_amplitude_fd = tanh.(5*exp.(-((z_values .- L/2) / L * 5).^2))
        input_pulse_phase_fd = sin.(real.(δ)) # input phase in frequency domain


        # Run the simulation (pseudo-code, replace with your actual simulation function)
        # A_calculated = simulate_waveguide(Lambda_values, delta_values, kappa_values, beta_values)
        A_calculated = abs2.(fftshift(fft(input_pulse_amplitude_fd .* A[:,end])))

        # Define the target output at z = L, here just a placeholder
        # A_target = exp(-1im * π * L)
        A_target = tanh.(5*exp.(-((z_values .- L/2) / L * 5).^2))

        # Compute costs
        # C_smooth = sum((diff(Lambda_values) ./ diff(LinRange(0, L, number_of_gridpoints_in_z))).^2)
        C_output = sum(A_calculated .- A_target).^2  # Ensure A_calculated calculates value at z = L

        α = 1.0  # Weight for smoothness
        β = 5.0  # Weight for output match
        # return α * C_smooth + β * C_output
        return β * C_output
    end





















function main()
    @time begin
        plot_kappa_z(L)
        plot_delta_z(L)
        plot_Lambda_z(L)
        plot_beta_z(L)
        plot_phase_reflectivity_over_delta(L)
        plot_amplitude_reflectivity_over_delta(L)
        plot_phase_and_amplitude_reflectivity_over_delta_polar(δ)
        # animated_over_z_plot_amplitude_reflectivity_over_delta(L)
        # animated_over_z_plot_phase_reflectivity_over_delta(L)
        # animated_over_z_plot_phase_and_amplitude_reflectivity_over_delta_polar(δ)
        plot_phase_after_transmission(L) 
        plot_amplitude_after_transmission(L)
        plot_input_vs_output_in_time_domain(L)
        # plot_heatmap_over_z_and_δ_for_transmission_and_reflection(L)
    
        

        
        # Initial parameters
        #initial_Lambda = fill(15.0, number_of_optimization_gridpoints_in_z)  # Spatial frequency
        #initial_delta = zeros(number_of_optimization_gridpoints_in_z)        # Detuning parameter cannot be optimized independently of beta and Lambda
        # initial_kappa = fill(1.0, number_of_optimization_gridpoints_in_z)    # Coupling between modes
        initial_kappa = sample_kappa_z(L, number_of_optimization_gridpoints_in_z)    # Coupling between modes
        #initial_beta = LinRange(0, 10, number_of_optimization_gridpoints_in_z)  # Propagation constant

        # Create the parameter matrix
        optimization_params = [initial_kappa]
        # optimization_params = [initial_Lambda; initial_delta; initial_kappa; initial_beta]



        # Flatten the initial optimization_params matrix to pass to optimizer
        # initial_params_vector = vec(optimization_params)
        initial_params_vector = vcat(optimization_params...)

        # Setup optimizer with L-BFGS and automatic differentiation
        opt_result = optimize(cost_function, initial_params_vector, LBFGS(), autodiff=:forward)

        # Results
        optimized_params_matrix = reshape(Optim.minimizer(opt_result), (length(optimization_params), number_of_optimization_gridpoints_in_z))
        minimum_cost = Optim.minimum(opt_result)

        println("Optimized Parameters Matrix:")
        println(optimized_params_matrix)
        println("Minimum cost achieved: $minimum_cost")
    end
end

main()



# # Concept for Optimization: 

# # Parameter functions to be optimized: 
# # delta(z): Detuning parameter: beta(z) - pi/Lambda(z)
# # kappa(z): Coupling between the two modes
# # beta(z): Propagation constant of the waveguide
# # Lambda(z): Spatial frequency of the corrugation

# # Optimization with respect to costfunction with constraints:
# # - smooth spatial frequency of the corrugation: Lambda(z) should be smooth --> minimize the squared derivative of Lambda(z)
# # - output should match desired output: 


# using Optim, ForwardDiff, Interpolations

# # Example function for Lambda(z) using parameter vector
# # function Lambda_z(optimization_params, z)
# #     # Simple interpolation or use of polynomial/spline based on optimization_params
# #     # For simplicity, let's assume optimization_params directly represent Lambda(z) at grid points
# #     return interp1(optimization_params, z)  # Define interp1 or use an appropriate interpolation function
# # end

# function Lambda_z(optimization_params, z)
#     # Create an interpolation object
#     interp_distance = L / (number_of_gridpoints_in_z - 1)
#     interpolation_points = 1:interp_distance:L
#     # xs = 1:0.2:5
#     itp = LinearInterpolation(interpolation_points, Lambda_z(z))

#     # Interpolate the value at z
#     return itp(z)
# end

# function Lambda_z(optimization_params, z)
#     # Create an interpolation object
#     interpolation_points = LinRange(1, L, length(optimization_params))
#     itp = LinearInterpolation(interpolation_points, optimization_params)

#     # Interpolate the value at z
#     return itp(z)
# end

# # Derivative of Lambda(z) for smoothness cost calculation
# # function derivative_Lambda_z(optimization_params, z_values)
# #     Lambda_values = Lambda_z(optimization_params, z_values)
# #     dLambda_dz = diff(Lambda_values) ./ diff(z_values)
# #     return dLambda_dz
# # end

# z_values = LinRange(1, L, number_of_gridpoints_in_z) 

# L = 5.0  # Length of the waveguide

# # Define the target output pulse at z = L
# # A_target = exp.(-1im .* π .* L)  # Example, modify as needed
# A_target = tanh.(5*exp.(.-((collect(z_values) .- L/2) ./ L * 5).^2))
# # kappa_z(z) = tanh.(5*exp.(-((z .- L/2) / L * 5).^2))

# # Calculate the real and imaginary parts
# real_part = real.(A_target)
# imag_part = imag.(A_target)


# # κz = kappa_z.(z_values)

# # Plot the desired output function in the complex plane
# # scatter(real_part, imag_part, xlabel="Real", ylabel="Imaginary", title="Plot in the Complex Plane")
# plot(z_values, A_target)

# # plot!(z_values, κz)
# # Cost function accepting parameter vector

# function cost_function(optimization_params)
#     z_values = LinRange(1, L, number_of_gridpoints_in_z)
#     r, A, B = get_r_of_mode_a(δ, L)
#     input_pulse_amplitude_fd = sech.(real.(δ)) # input amplitude in frequency domain
#     input_pulse_phase_fd = sin.(real.(δ)) # input phase in frequency domain

#     # Recompute Lambda(z) with current parameters
#     Lambda_values = Lambda_z(optimization_params, z_values)
    
#     # Re-run simulation with new Lambda(z) to get A_calculated at z = L
#     # Simulate the waveguide (pseudo-code, replace with actual function call)
#     # A_calculated = simulate_waveguide(optimization_params)  # You need to define this based on your simulation
#     A_calculated = abs2.(fftshift(fft(input_pulse_amplitude_fd .* A[:,end])))
#     # Calculate costs
#     C_smooth = sum((diff(Lambda_values) ./ diff(z_values)).^2)
#     C_output = abs.(A_calculated[end] .- A_target).^2

#     # Total cost
#     α = 1.0
#     β = 5.0
#     return α .* C_smooth .+ β .* C_output
# end

# # Optimization setup
# initial_params = fill(15.0, number_of_gridpoints_in_z)  # Initial guess for Lambda(z), adjust as needed
# opt_result = optimize(cost_function, initial_params, LBFGS(), autodiff=:forward)  # Using LBFGS algorithm

# # Extract optimized parameters
# optimized_params = Optim.minimizer(opt_result)

# # Print results
# println("Optimized Lambda parameters: ", optimized_params)
# println("Minimum cost achieved: ", Optim.minimum(opt_result))







