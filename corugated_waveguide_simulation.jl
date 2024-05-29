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
number_of_gridpoints = 2000




# Define the function

# # Sample 2000 points from the function into a ComplexF64 array
# x_values = LinRange(-10, 10, number_of_gridpoints)  # Create a range of x values
# y_values = delta_z.(x_values)  # Apply the function to each x value

# # Convert the real values to complex values
# complex_values = Float64.(y_values)




# Function to compute κ(z) and δ(z)

# Chirped grating
# kappa_z(z) = sin.(π * z / L)

# Flattop gaussian smooth window function
kappa_z(z) = tanh.(5*exp.(-((z .- L/2) / L * 5).^2))

# delta_z(z) = z^2
# delta_z(z) = z


# Grid of δ values #TODO: check subtility of generating δ values with Thibault
z_values = LinRange(-10, 10, number_of_gridpoints)  # Create a linear range of z values
# new_z_values = delta_z.(z_values)  # Apply the function to each x value
# const δ::Array{ComplexF64, 1} = Float64.(new_z_values)

#TODO: Decouple into beta and Lambda
δ = collect(-5:0.01:5)


function coupled_mode_equations!(du::Array{ComplexF64, 2}, u::Array{ComplexF64, 2}, δ, z)
    κ = kappa_z(z)  # Kappa is dynamically computed at each z
    dA = @view du[:, 1]
    dB = @view du[:, 2]
    A = @view u[:, 1]
    B = @view u[:, 2]

    @. dA = -1im * δ * A + κ * B
    @. dB = 1im * δ * B + conj(κ) * A
end

# Initial conditions
u0 = Array{ComplexF64, 2}(undef, (length(δ), 2))
u0[:, 1] .= 0.0
u0[:, 2] .= 1.0


prob = ODEProblem(coupled_mode_equations!, u0, (0.0, L), δ)
sol = solve(prob, RK4(), reltol=1e-6, abstol=1e-6, saveat=0.01) 

u = sol.u # Dimensions of u: (different z values --> 100\saveat, 2000, 2)
u = cat(u..., dims=3)
r = u  ./ u[:,:,end]

# Normalizing A and B by B(z=L)
A = u[:,1,:]./u[:,2,end]
B = u[:,2,:]./u[:,2,end]

# r = u[end][:, 1] ./ u[end][:, 2]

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

    prob = ODEProblem(coupled_mode_equations!, u0, (0.0, L), δ)
    sol = solve(prob, RK4(), reltol=1e-6, abstol=1e-6, saveat=0.01)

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

    prob = ODEProblem(coupled_mode_equations!, u0, (0.0, L), δ)
    sol = solve(prob, RK4(), reltol=1e-6, abstol=1e-6, saveat=0.01)

    u = sol.u
    u_unwrapped = cat(u..., dims=3)

    r_full = u_unwrapped[:, 1, :] ./ u_unwrapped[:, 2, :]

    return r_full 
end

function plot_kappa_z(L)
    z = range(0, stop=L, length=number_of_gridpoints)
    κz = kappa_z.(z)
    plt = plot(z, κz, label="κ(z)", title="Plot of κ(z) from 0 to L=$L", xlabel="z", ylabel="κ(z)", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_kappa_z_$timestamp.png")
    display(plt)
end

function plot_delta_z(L)
    z = range(0, stop=L, length=number_of_gridpoints)
    δz = kappa_z.(z)
    plt = plot(z, δz, label="δ(z)", title="Plot of δ(z) from 0 to L=$L", xlabel="z", ylabel="δ(z)", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_delta_z_$timestamp.png")
    display(plt)
end

function plot_amplitude_reflectivity_over_delta(L)
   
    r, A, B = get_r_of_mode_a(δ, L) # Vector{ComplexF64}(2000,)
    
    plt1 = plot(abs.(δ[:,1]), abs.(r[:,2,1]), label="Amp_R(δ)", title="Amplitude of mode B over δ at z=0", xlabel="δ", ylabel="Amplitude of R", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_amplitude_reflectivity_over_delta_$timestamp.png")
    display(plt1)
    # savefig("path/to/save/your_plot.png")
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
    phase_r = angle.(r) # (1001, 2, 501)
    plt = plot(δ, phase_r[:,2,1], label="Φ_R(δ)", title="Phase of mode B over δ at z=0", xlabel="δ", ylabel="Phase Φ from R", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_phase_reflectivity_over_delta_$timestamp.png")
    display(plt)
end

function animated_over_z_plot_phase_reflectivity_over_delta(L)
    r_full = get_r_of_mode_a_for_all_z(δ, L)
    # println(size(r_full))
    # println(typeof(r_full[2]))
    phase_full = angle.(r_full)

    max_z = size(r_full)[2]

    anim = @animate for i in 1:size(r_full)[2]
        plt = plot(real(δ[:,1]), phase_full[:,i], label="Φ_R(δ)", title="Phase of mode A z = $i of $max_z over δ", xlabel="δ", ylabel="Phase Φ from R", legend=:top, show=true)
    end
    gif(anim, "D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\phase_reflectivity_over_delta_$timestamp.gif", fps=30)
end

function plot_phase_and_amplitude_reflectivity_over_delta_polar(δ)

    # r, A, B = get_r_of_mode_a(δ, L)

    # ang = angle.(1 .- r[2, :])
    # mag = abs.(1 .- r[2, :])
    
    # ang = angle.(r[:,1,end])
    # mag = abs.(r[:,1,end])

    r_full = get_r_of_mode_a_for_all_z(δ, L)

    ang = angle.(r_full[:,end])
    mag = abs.(r_full[:,end])
    
    
    plt = plot(ang, mag, proj = :polar, title="Phaser of mode B for δ", size=(900, 700), label="Φ_R(δ)", show=true)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_phase_and_amplitude_reflectivity_over_delta_polar_$timestamp.png")
    display(plt)
end 

function animated_over_z_plot_phase_and_amplitude_reflectivity_over_delta_polar(δ)
    r_full = get_r_of_mode_a_for_all_z(δ, L)
    # println(size(r_full))
    # println(typeof(r_full[2]))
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
    # phase_r = angle.(r)
    # A = u[:,1,:]./u[:,2,end]
    # B = u[:,2,:]./u[:,2,end]
    plt = plot(unwrap(angle.(B[:,1])), label="Φ(δ)", title="Phase of mode B after transmission", xlabel="δ", ylabel="Phase Φ", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_phase_after_transmission_$timestamp.png")
    display(plt)
end

function plot_amplitude_after_transmission(L) # B is the transmitted mode
    r, A, B = get_r_of_mode_a(δ, L)
    # phase_r = angle.(r)
    # A = u[:,1,:]./u[:,2,end]
    # B = u[:,2,:]./u[:,2,end]
    plt = plot(unwrap(abs.(B[:,1])), label="Amplitude(δ)", title="Amplitude of mode B after transmission", xlabel="δ", ylabel="Amplitude", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_amplitude_after_transmission_$timestamp.png")
    display(plt)
end

function plot_input_vs_output_in_time_domain(L) # B is the transmitted mode A the reflected mode # fft from frequency to time domain
    r, A, B = get_r_of_mode_a(δ, L)
    pulse_amplitude_fd = sech.(real.(δ)) # input amplitude in frequency domain
    pulse_phase_fd = sin.(real.(δ)) # input phase in frequency domain
    #Amplitude
    plt = plot(abs2.(fftshift(fft(pulse_amplitude_fd))), label="input")
    plt = plot!(abs2.(fftshift(fft(pulse_amplitude_fd .* A[:,end]))), xlim=(450, 550) , label="output", title="Amplitude of reflected mode A after transmission", xlabel="time", ylabel="Amplitude")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\reflected_A_amplitude_input_vs_output_in_time_domain_$timestamp.png")
    display(plt)

    plt = plot(abs2.(fftshift(fft(pulse_amplitude_fd))), label="input")
    plt = plot!(abs2.(fftshift(fft(pulse_amplitude_fd .* B[:,1]))), xlim=(450, 550) , label="output", title="Amplitude of transmitted mode B after transmission", xlabel="time", ylabel="Amplitude")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\transmitted_B_amplitude_after_transmission_$timestamp.png")
    display(plt)
    #Phase
    plt = plot(abs2.(fftshift(fft(pulse_phase_fd))), label="input")
    plt = plot!(abs2.(fftshift(fft(pulse_phase_fd .* A[:,end]))), xlim=(450, 550) , label="output", title="Phase of reflected mode A after transmission", xlabel="time", ylabel="Phase")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\reflected_A_phase_input_vs_output_in_time_domain_$timestamp.png")
    display(plt)

    plt = plot(abs2.(fftshift(fft(pulse_phase_fd))), label="input")
    plt = plot!(abs2.(fftshift(fft(pulse_phase_fd .* B[:,1]))), xlim=(450, 550) , label="output", title="Phase of transmitted mode B after transmission", xlabel="time", ylabel="Phase")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\transmitted_B_phase_after_transmission_$timestamp.png")
    display(plt)
end

function plot_heatmap_over_z_and_δ_for_transmission_and_reflection(L) # B is the transmitted mode A the reflected mode
    r, A, B = get_r_of_mode_a(δ, L)
    plot(kappa_z(sol.t), label="κ(z)", xlabel="z", ylabel="κ")
    #Amplitude
    plt = heatmap(sort!(kappa_z(sol.t)), real.(δ), abs2.(A), ylabel="δ", xlabel="z", title="Reflection |A|^2")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_reflection_amplitude_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(kappa_z(sol.t)), real.(δ), abs2.(B), ylabel="δ", xlabel="z", title="Transmission |B|^2")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_transmisson_amplitude_$timestamp.png")
    display(plt)
    #Phase
    plt = heatmap(sort!(kappa_z(sol.t)), real.(δ), angle.(A), ylabel="δ", xlabel="z", title="Reflection Φ_A")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_reflection_phase_$timestamp.png")
    display(plt)
    plt = heatmap(sort!(kappa_z(sol.t)), real.(δ), angle.(B), ylabel="δ", xlabel="z", title="Transmission Φ_B")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_transmisson_phase_$timestamp.png")
    display(plt)
    # pulse_amplitude_fd = sech.(real.(δ)) # input amplitude in frequency domain
    # pulse_phase_fd = sin.(real.(δ)) # input phase in frequency domain
    # #Amplitude
    # plt = plot(abs2.(fftshift(fft(pulse_amplitude_fd))), label="input")
    # plt = plot!(abs2.(fftshift(fft(pulse_amplitude_fd .* A[:,end]))), xlim=(450, 550) , label="output", title="Amplitude of reflected mode A after transmission", xlabel="time", ylabel="Amplitude")
    # savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_reflected_A_amplitude_input_vs_output_in_time_domain")
    # display(plt)

    # plt = plot(abs2.(fftshift(fft(pulse_amplitude_fd))), label="input")
    # plt = plot!(abs2.(fftshift(fft(pulse_amplitude_fd .* B[:,1]))), xlim=(450, 550) , label="output", title="Amplitude of transmitted mode B after transmission", xlabel="time", ylabel="Amplitude")
    # savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_transmitted_B_amplitude_after_transmission.png")
    # display(plt)
    #Phase
    
end

#TODO Plot complex transmission over δ -- check
#TODO Plot 2D evolution of fields |A|^2, |B|^2, over z
#TODO Plot 1D slices of evolution of fields |A|^2, |B|^2, over z z.B. beginning vs. end
#TODO Plot Amplitude of input and output fields over time with A (reflectivity) and B (transmission) also with phase!


function main()
    @time begin
        # plot_kappa_z(L)
        # plot_delta_z(L)
        # plot_phase_reflectivity_over_delta(L)
        # plot_amplitude_reflectivity_over_delta(L)
        # plot_phase_and_amplitude_reflectivity_over_delta_polar(δ)
        # animated_over_z_plot_amplitude_reflectivity_over_delta(L)
        # animated_over_z_plot_phase_reflectivity_over_delta(L)
        # animated_over_z_plot_phase_and_amplitude_reflectivity_over_delta_polar(δ)
        plot_phase_after_transmission(L) 
        plot_amplitude_after_transmission(L)
        plot_input_vs_output_in_time_domain(L)
        plot_heatmap_over_z_and_δ_for_transmission_and_reflection(L)
    end
end

main()


