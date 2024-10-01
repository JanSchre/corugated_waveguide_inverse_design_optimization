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

using Dates,DifferentialEquations, Plots, LinearAlgebra, BenchmarkTools, DSP, FFTW, Interpolations, DataInterpolations
using PrettyTables

# Get the current date and time
now = Dates.now()
timestamp = Dates.format(now, "yyyy-mm-dd_HH-MM-SS")

# Global Parameters
# L = 20
L = 189.52e-6 # [m]
number_of_gridpoints_in_z = 1000
z_values = LinRange(0, L, number_of_gridpoints_in_z)  # Create a linear range of z values

# Function to compute κ(z) and δ(z)

# Chirped gratitanh.(5*exp.(-((z .- L/2) / L * 5).^2))ng
# kappa_z(z) = sin.(π * z / L)

# Flattop gaussian smooth window function
# kappa_z(z) = tanh.(5*exp.(-((z .- L/2) / L * 5).^2))

# delta_z(z) = z^2
# delta_z(z) = z

# f(x): chirped sinus signal  f0 = 0.001  # initial frequency in Hz k = 0.1   # chirp rate in Hz/s L = 10.0  # length of the range n = 1000   # number of sample points
# x: chirped sinus signal  f0 = 0.001  # initial frequency in Hz k = 0.1   # chirp rate in Hz/s L = 10.0  # length of the range n = 1000   # number of sample points

# Function to compute κ(z) and δ(z) - linear interpolation
# Finding a seed for perfect amplitude and quadratic phase upon transmission
# κ = linear_interpolation([0.0, 0.5, 1.0, 3.5, 4.5, 7.0, 10], [0.0, 0.5, 1.0, 3.5, 4.5, 7.0, 10]) 
# Λ = linear_interpolation([0.0, 3.0, 5.0, 10.0], 0.40.*[0.0, 3.0, 5.0, 10.0])
# Λ = linear_interpolation([0.0, 6.0, 10.0, 20.0], 0.40.*[0.0, 6.0, 10.0, 20.0])
# FP-cavity 63
Λ = linear_interpolation([0.0, L], [pi/0.5e-6,pi/0.5e-6]) # [1/m]

# Simulating FP-cavity bragg mirrots - 240924:
# κ = linear_interpolation([0.0, 2.76e-6, 184e-6+2.76e-6, 184e-6+2.76e-6+2.76e-6],[0.0, 9.019e4, 9.019e4, 0.0]) 
κ = linear_interpolation([0.0, L],[9.0186e4, 9.0186e4]) # [1/m] 

# linear chrip for Λ and flat for κ
# κ = linear_interpolation([0.0, 0.2, 0.4, 0.6, 1.0, 2.0, 7.0, 9.0, 14.0, 18.0, 19.0, 19.6, 20.0], 4.2.*[0.01, 0.1, 0.2, 0.3, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.3, 0.1, 0.01]) 
# Λ = linear_interpolation(xΛ, yΛ)

# Frunction to compute β(z) and Λ(z) - Quadratic interpolation
# κ = QuadraticInterpolation([0.0, 0.5, 1.0, 3.5, 4.5, 7.0, 10], [2.2, 2.4, 2.5, 3, 3.5, 5.3, 6.1], extrapolate=true) 
# Λ = QuadraticInterpolation([0.0, 3.0, 5.0, 10.0], [0, -0.5, -3, 3], extrapolate=true)

# δ₀ = LinRange(1520e-9, 1600e-9, 1000) # [m]
# δ₀ = LinRange(-3, 3, 1000) # [a.u.]
# δ = δ₀ .- Λ.(z_values) # Achtung δ₀ ist keine Wellenlaenge hier sondern braucht einheit 1/m 
# Alternative definition of δ: δ = β - pi./Λ where β is taylor expanden around ω_0 -> δ = β_1(ω - ω_0) + ...
β_1 = 7.002604969e-9 # [s/m] 
f_0 = 193.519e12 # [1/s]
λ_range = LinRange(1520e-9, 1600e-9, 1000) # [m] 
ω_0 = 2pi * f_0 # [rad/s]
c = 3e8
ω_range = 2pi * c./λ_range # [rad/s]
δ = β_1 .* (ω_range .- ω_0) # [s/m] * [rad/s] = [1/m] detuning parameter

function coupled_mode_equations!(du::Array{ComplexF64, 2}, u::Array{ComplexF64, 2}, p, z)
    # z = collect(LinRange(0, L, number_of_gridpoints_in_z))
    κ = p[1](z)  # kappa_z(z)  # Kappa is dynamically computed at each z
    # β = p[2](z)  # beta_z(z) 
    # Λ = p[3](z)  # Lambda_z(z)
    
    dA = @view du[:, 1]
    dB = @view du[:, 2]
    A = @view u[:, 1]
    B = @view u[:, 2]
    
    # Might be improved by using matrix operations instad of two separate equations
    # A: Reflection, B: Transmission
    @. dA = -1im * δ * A + κ * B
    @. dB = 1im * δ * B + conj(κ) * A
end

# Initial conditions
u0 = Array{ComplexF64, 2}(undef, (number_of_gridpoints_in_z, 2))
u0[:, 1] .= 0.0
u0[:, 2] .= 1.0

p=(κ, δ, Λ) 

prob = ODEProblem{true}(coupled_mode_equations!, u0, (0, L), p) 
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

    prob = ODEProblem(coupled_mode_equations!, u0, (0, L), p)
    sol = solve(prob, RK4(), reltol=1e-6, abstol=1e-6, saveat=L/number_of_gridpoints_in_z)

    # intermediate_kappa_values = p[1].(z_values)
    # plt1 = plot(z_values, intermediate_kappa_values, label="kappa values", marker=:circle, title= "intermediate kappa values plotted in get_r_of_mode_a", xlabel="z", ylabel="kappa_z(z)", legend=:top)
    # display(plt1)
    # print(p[1].(z_values))

    u = sol.u
    # print(size(u))
    u = cat(u..., dims=3)
    # print(size(u))
    r = u  ./ u[:,:,end]
    A = u[:,1,:]./u[:,2,end]
    B = u[:,2,:]./u[:,2,end]
    # println("size of A in get_r_of_mode_a: ", size(A))
    # println("size of B in get_r_of_mode_a: ", size(A))
    return r, A, B
end

function get_r_of_mode_a_for_all_z(δ, L)

    u0 = Array{ComplexF64, 2}(undef, (length(δ), 2))
    u0[:, 1] .= 0.0
    u0[:, 2] .= 1.0

    prob = ODEProblem(coupled_mode_equations!, u0, (0, L), p)
    sol = solve(prob, RK4(), reltol=1e-6, abstol=1e-6, saveat=L/number_of_gridpoints_in_z)

    u = sol.u
    u_unwrapped = cat(u..., dims=3)

    r_full = u_unwrapped[:, 1, :] ./ u_unwrapped[:, 2, :]

    return r_full 
end

function plot_kappa_z(L)
    z = range(0, stop=L, length=number_of_gridpoints_in_z)
    # κz = kappa_z.(z)
    # κz = xκ
    κz = round.(κ.(z),digits = 5)
    plt = plot(z.*1e6, κz.*1e-6, label="κ(z)", title="Plot of κ(z) from 0 to L=$(round(L*1e6, digits = 3)) [μm]", xlabel="z [μm]", ylabel="κ(z) [1/μm]", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_kappa_z_$timestamp.png")
    display(plt)
end

function plot_delta_z(L)
    z = range(0, stop=L, length=number_of_gridpoints_in_z)
    # δz = beta_z(z) - pi./Lambda_z(z)
    δz = δ
    # pretty_table(δz ,crop = :horizontal)
    plt = plot(z*1e6, δz*1e-6, label="δ(z)", title="Plot of δ(z) from 0 to L=$(round(L*1e6, digits = 3)) [μm]", xlabel="z [μm]", ylabel="δ(z) [1/μm]", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_delta_z_$timestamp.png")
    display(plt)
end

function plot_Lambda_z(L)
    z = range(0, stop=L, length=number_of_gridpoints_in_z)
    # Λz = Lambda_z(z)
    # Λz = pi./xΔ
    Λz = Λ.(z)
    # pretty_table(Λz ,crop = :horizontal)
    plt = plot(z*1e6, round.(Λz*1e-6, digits=4), label="Λ(z)", title="corugation wavenumber Λ(z) from 0 to L=$(round(L*1e6, digits = 3)) [μm]", xlabel="z [μm]", ylabel="Λ(z) [1/μm]", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_Lambda_z_$timestamp.png")
    display(plt)
end

function plot_beta_z(L)
    # z = range(0, stop=L, length=number_of_gridpoints_in_z)
    # βz = beta_z(z)
    plt = histogram(collect(λ_range).* 1e9, titel = "distribution of input wavelengths" ,bins = 10, xlabel="λ [nm]", ylabel = "count", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_beta_z_$timestamp.png")
    display(plt)
end

function plot_amplitude_reflectivity_over_delta(L)
   
    r, A, B = get_r_of_mode_a(δ, L) # Vector{ComplexF64}(2000,)
    
    plt1 = plot(δ₀*1e6, abs.(r[:,1,2]), label="Amp_R(δ)", title="Amplitude of mode A at z=0 (reflection)", xlabel="δ₀ in [μm]", ylabel="Amplitude of R", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_amplitude_reflectivity_over_delta_$timestamp.png")
    display(plt1)
    # plt2 = plot(δ[:,1], abs.(r[:,2,1]).^2, label="R^2(δ)", title="Amplitude^2 of mode B over δ at z=0", xlabel="δ", ylabel="|R|^2", legend=:top)
    # savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_amplitude_squared_reflectivity_over_delta_$timestamp.png")
    # display(plt2)
end

function animated_over_z_plot_amplitude_reflectivity_over_delta(L)
    r_full = get_r_of_mode_a_for_all_z(δ, L)

    abs_full = abs.(r_full)
    abs2_full = abs2.(r_full)

    max_z = size(r_full)[2]

    anim = @animate for i in 1:size(r_full)[2]
        plt1 = plot(abs.(δ₀), abs_full[:,i], label="Amp_R(δ)", title="Amplitude of mode A z = $i of $max_z ", xlabel="δ", ylabel="Amplitude of R", legend=:top, show=true)
        plt2 = plot(abs.(δ₀), abs2_full[:,i], label="R^2(δ)", title="Amplitude squared of mode A z = $i of $max_z ", xlabel="δ", ylabel="|R|^2", legend=:top, show=true)
    end
    gif(anim, "D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\amplitude_reflectivity_over_delta_$timestamp.gif", fps=30)
end

function plot_phase_reflectivity_over_delta(L)

    r, A, B = get_r_of_mode_a(δ, L)
    phase_r = angle.(r) # (1001, 2, number_of_gridpoints_in_z + 1)
    plt = plot(δ₀*1e6, phase_r[:,1,2], label="Φ_R(δ)", title="Phase of mode A at z=0 (reflection)", xlabel="δ₀ in [μm]", ylabel="Phase Φ from R", legend=:top) # phase_r[:,1,1] is the phase of mode A at z=2
    plot!(δ₀*1e6, unwrap(phase_r[:,1,2]), label="unwrapped Φ_R(δ)")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_phase_reflectivity_over_delta_$timestamp.png")
    display(plt)
end

function animated_over_z_plot_phase_reflectivity_over_delta(L)
    r_full = get_r_of_mode_a_for_all_z(δ, L)
    phase_full = angle.(r_full)

    max_z = size(r_full)[2]

    anim = @animate for i in 1:size(r_full)[2]
        plt = plot(real(δ₀), phase_full[:,i], label="Φ_R(δ)", title="Phase of mode A z = $i of $max_z over δ", xlabel="δ", ylabel="Phase Φ from R", legend=:top, show=true)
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
    plt = plot(δ₀, angle.(B[:,1]), label="Φ(δ)", title="Phase of mode B at z=0 (transmission)", xlabel="δ₀", ylabel="Phase Φ", legend=:top)
    plot!(δ₀, unwrap(angle.(B[:,1])))
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_phase_after_transmission_$timestamp.png")
    display(plt)
end

function plot_amplitude_after_transmission(L) # B is the transmitted mode
    r, A, B = get_r_of_mode_a(δ, L)
    plt = plot(δ₀, abs.(B[:,1]), label="Amplitude(δ)", title="Amplitude of mode B at z=0 (transmission)", xlabel="δ₀", ylabel="Amplitude", legend=:top)
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_amplitude_after_transmission_$timestamp.png")
    display(plt)
end

function plot_input_vs_output_in_time_domain(L) # B is the transmitted mode A the reflected mode # fft from frequency to time domain
    r, A, B = get_r_of_mode_a(δ, L)
    input_pulse_amplitude_fd = sech.(real.(δ)) # input amplitude in frequency domain
    input_pulse_phase_fd = sin.(real.(δ)) # input phase in frequency domain
    time = LinRange(0, 10, 1000)
    #Amplitude
    plt = plot(time, abs2.(fftshift(fft(input_pulse_amplitude_fd))), label="input")
    plt = plot!(time, abs2.(fftshift(fft(input_pulse_amplitude_fd .* A[:,end]))) , label="output", title="Amplitude of reflected mode A after transmission", xlabel="time", ylabel="Amplitude")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\reflected_A_amplitude_input_vs_output_in_time_domain_$timestamp.png")
    display(plt)

    plt = plot(time, abs2.(fftshift(fft(input_pulse_amplitude_fd))), label="input")
    plt = plot!(time, abs2.(fftshift(fft(input_pulse_amplitude_fd .* B[:,1]))), label="output", title="Amplitude of transmitted mode B after transmission", xlabel="time", ylabel="Amplitude")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\transmitted_B_amplitude_after_transmission_$timestamp.png")
    display(plt)
    #Phase
    plt = plot(time, abs2.(fftshift(fft(input_pulse_phase_fd))), label="input")
    plt = plot!(time, abs2.(fftshift(fft(input_pulse_phase_fd .* A[:,end]))), label="output", title="Phase of reflected mode A after transmission", xlabel="time", ylabel="Phase")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\reflected_A_phase_input_vs_output_in_time_domain_$timestamp.png")
    display(plt)

    plt = plot(time, abs2.(fftshift(fft(input_pulse_phase_fd))), label="input")
    plt = plot!(time, abs2.(fftshift(fft(input_pulse_phase_fd .* B[:,1]))), label="output", title="Phase of transmitted mode B after transmission", xlabel="time", ylabel="Phase")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\transmitted_B_phase_after_transmission_$timestamp.png")
    display(plt)
end

function plot_heatmap_over_z_and_δ_for_transmission_and_reflection(L) # B is the transmitted mode A the reflected mode
    r, A, B = get_r_of_mode_a(δ, L)
    # plot(kappa_z(sol.t), label="κ(z)", xlabel="z", ylabel="κ")
    # plot(xκ, label="κ(z)", xlabel="z", ylabel="κ")

    #Amplitude
    println("size of sol.t inside plot_heatmap",size(sol.t))
    println("size of real(δ) inside plot_heatmap",size(real.(δ)))
    plt = heatmap(sort!(sol.t), sort!(real.(δ₀)), abs2.(A), ylabel="δ", xlabel="z", title="Reflection |A|^2")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_reflection_amplitude_$timestamp.png")
    display(plt)

    plt = heatmap(sort!(sol.t), sort!(real.(δ₀)), abs2.(B), ylabel="δ", xlabel="z", title="Transmission |B|^2")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_transmisson_amplitude_$timestamp.png")
    display(plt)
    #Phase
    plt = heatmap(sort!(sol.t), sort!(real.(δ₀)), angle.(A), ylabel="δ", xlabel="z", title="Reflection Φ_A")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_reflection_phase_$timestamp.png")
    display(plt)
    plt = heatmap(sort!(sol.t), sort!(real.(δ₀)), unwrap(angle.(A),dims=2), ylabel="δ", xlabel="z", title="Unwrapped Reflection Φ_A")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_unwrapped_reflection_phase_$timestamp.png")
    display(plt)
    plt = heatmap(sort!(sol.t), sort!(real.(δ₀)), angle.(B), ylabel="δ", xlabel="z", title="Transmission Φ_B")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_transmisson_phase_$timestamp.png")
    display(plt)
    plt = heatmap(sort!(sol.t), sort!(real.(δ₀)), unwrap(angle.(B),dims=2), ylabel="δ", xlabel="z", title="Unwrapped Transmission Φ_B")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\heatmap_over_z_and_δ_for_unwrapped_transmisson_phase_$timestamp.png")
    display(plt)
end

function plot_expected_wavelength_dependent_decay_times_in_fp_cavity(L)
    r, A, B = get_r_of_mode_a(δ, L) # Vector{ComplexF64}(2000,)
    
    plt1 = plot(f_range, abs2.(A[:,end]).^0.1, label="t=0.1T_R", title="Reflectivity at the mirror surface after different #roundtrips", xlabel="δ₀ in [μm]", ylabel="Amplitude", legend=:top) #abs2.(A[:,end]) equivalent to abs.(A[:,end].*A[:,end]))
    plot!(f_range, abs2.(A[:,end]).^1, label="t=1T_R")
    plot!(f_range, abs2.(A[:,end]).^10, label="t=10T_R")
    plot!(f_range, abs2.(A[:,end]).^100, label="t=100T_R")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_amplitude_after_different_amount_of_roundtrips_$timestamp.png")
    display(plt1)

    k_of_ω_expected_t_01 = (-1 / 0.1) .* log.(abs2.(A[:,end]) .^ 0.1)
    k_of_ω_expected_t_1 = (-1 / 1) .* log.(abs2.(A[:,end]) .^ 1)
    k_of_ω_expected_t_10 = (-1 / 10) .* log.(abs2.(A[:,end]) .^ 10)
    k_of_ω_expected_t_100 = (-1 / 100) .* log.(abs2.(A[:,end]) .^ 100)
    plt2 = plot(ω_range, k_of_ω_expected_t_01, label="t=0.1T_R", title="res. widths(ω) in FPcav - identical mirrors, no chirp", xlabel="ω", ylabel="k(ω)", legend=:top)
    plot!(ω_range, k_of_ω_expected_t_1, label="t=1T_R")
    plot!(ω_range, k_of_ω_expected_t_10, label="t=10T_R")
    plot!(ω_range, k_of_ω_expected_t_100, label="t=100T_R")
    savefig("D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\plot_expected_wavelength_dependence_of_lifetimes_$timestamp.png")
    display(plt2)
end


function main()
    @time begin
        plot_kappa_z(L)
        plot_delta_z(L)
        plot_Lambda_z(L)
        plot_beta_z(L)
        plot_phase_reflectivity_over_delta(L)
        plot_amplitude_reflectivity_over_delta(L)
        # plot_phase_and_amplitude_reflectivity_over_delta_polar(δ)
        # animated_over_z_plot_amplitude_reflectivity_over_delta(L)
        # animated_over_z_plot_phase_reflectivity_over_delta(L)
        # animated_over_z_plot_phase_and_amplitude_reflectivity_over_delta_polar(δ)
        plot_phase_after_transmission(L) 
        plot_amplitude_after_transmission(L)
        plot_input_vs_output_in_time_domain(L)
        plot_heatmap_over_z_and_δ_for_transmission_and_reflection(L)

        # simulating FP-cavity bragg mirrors
        plot_expected_wavelength_dependent_decay_times_in_fp_cavity(L)

        # println("Phase of mode B at z=0 (transmission):")
        # println(angle.(B[:,1]))
        # println("-----------------------------------------------------------------------------------------------------------------")
        # println("Amplitude of mode B at z=0 (transmission):")
        # println(angle.(B[:,1]))

    end
end

main()



