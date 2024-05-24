using DifferentialEquations, Plots, LinearAlgebra, BenchmarkTools, DSP

# Global Parameters
L = 1.0
number_of_gridpoints = 2000

# Grid of δ values
const δ::Array{ComplexF64, 1} = collect(LinRange(-10, 10, number_of_gridpoints))

# Function to compute kappa as a function of z
# kappa_z(z) = sin(π * z / L)
kappa_z(z) = 3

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
u_unwrapped = cat(u..., dims=3)

r = u[end][:, 1] ./ u[end][:, 2]

# Dimensionality checks
size_u0 = size(u0)
type_u0 = typeof(u0)
size_u = size(u)
type_u = typeof(u)
size_u_1 = size(u[1])
type_u_1 = typeof(u[1])
size_u_unwrapped = size(u_unwrapped)
type_u_unwrapped = typeof(u_unwrapped)
size_r = size(u[end][:, 1] ./ u[end][:, 2])
type_r = typeof(u[end][:, 1] ./ u[end][:, 2])
size_angle_r = size(angle.(r))
type_angle_r = typeof(angle.(r))
println("size(u0) is $size_u0, type(u0) is $type_u0")
println("size(u) is $size_u, type(u) is $type_u")
println("size(u)[1] is $size_u_1, type(u) is $type_u_1")
println("size(u_unwrapped) is $size_u_unwrapped, type(u_unwrapped) is $type_u_unwrapped")
println("size(r) is $size_r, type(r) is $type_r")
println("size(angle_r) is $size_angle_r, type(angle_r) is $type_angle_r")

function get_r_of_mode_a(δ, L)

    u0 = Array{ComplexF64, 2}(undef, (length(δ), 2))
    u0[:, 1] .= 0.0
    u0[:, 2] .= 1.0

    prob = ODEProblem(coupled_mode_equations!, u0, (0.0, L), δ)
    sol = solve(prob, RK4(), reltol=1e-6, abstol=1e-6, saveat=0.01)

    u = sol.u
    r = u[end][:, 1] ./ u[end][:, 2]

    return r 
end

function get_r_of_mode_a_for_all_z(δ, L)

    u0 = Array{ComplexF64, 2}(undef, (length(δ), 2))
    u0[:, 1] .= 0.0
    u0[:, 2] .= 1.0

    prob = ODEProblem(coupled_mode_equations!, u0, (0.0, L), δ)
    sol = solve(prob, RK4(), reltol=1e-6, abstol=1e-6, saveat=0.001)

    u = sol.u
    u_unwrapped = cat(u..., dims=3)

    r_full = u_unwrapped[:, 1, :] ./ u_unwrapped[:, 2, :]

    return r_full 
end



function plot_kappa_z(L)
    z = range(0, stop=L, length=number_of_gridpoints)
    κz = kappa_z.(z)
    plt = plot(z, κz, label="κ(z) = 3.0", title="Plot of κ(z) = 3.0 from 0 to L=$L", xlabel="z", ylabel="κ(z)", legend=:top)
    display(plt)
    # savefig("path/to/save/your_plot.png")
end

function plot_amplitude_reflectivity_over_delta(L)
   
    r = get_r_of_mode_a(δ, L) # Vector{ComplexF64}(2000,)
    
    plt1 = plot(abs.(δ[:,1]), abs.(r), label="Amp_R(δ)", title="Amplitude of mode A over detuning parameter δ", xlabel="δ", ylabel="Amplitude of R", legend=:top)
    display(plt1)
    # savefig("path/to/save/your_plot.png")
    plt2 = plot(abs.(δ[:,1]), abs.(r).^2, label="R^2(δ)", title="Amplitude squared of mode A over detuning parameter δ", xlabel="δ", ylabel="|R|^2", legend=:top)
    display(plt2)
    # savefig("path/to/save/your_plot.png")
end

function animated_over_z_plot_amplitude_reflectivity_over_delta(L)
    r_full = get_r_of_mode_a_for_all_z(δ, L)

    abs_full = abs.(r_full)
    abs2_full = abs2.(r_full)

    max_z = size(r_full)[2]

    anim = @animate for i in 1:size(r_full)[2]
        plt1 = plot(abs.(δ[:,1]), abs_full[:,i], label="Amp_R(δ)", title="Amplitude of mode A z = $i of $max_z ", xlabel="δ", ylabel="Amplitude of R", legend=:top)
        plt2 = plot(abs.(δ[:,1]), abs2_full[:,i], label="R^2(δ)", title="Amplitude squared of mode A z = $i of $max_z ", xlabel="δ", ylabel="|R|^2", legend=:top)
    end
    gif(anim, "D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\amplitude_reflectivity_over_delta.gif", fps=30)
end

function plot_phase_reflectivity_over_delta(L)

    r = get_r_of_mode_a(δ, L)
    phase_r = angle.(r)
    plt = plot(real(δ[:,1]), phase_r, label="Φ_R(δ)", title="Phase of mode A over detuning parameter δ", xlabel="δ", ylabel="Phase Φ from R", legend=:top)
    # display(plt)
    # savefig("path/to/save/your_plot.png")
end

function animated_over_z_plot_phase_reflectivity_over_delta(L)
    r_full = get_r_of_mode_a_for_all_z(δ, L)
    # println(size(r_full))
    # println(typeof(r_full[2]))
    phase_full = angle.(r_full)

    max_z = size(r_full)[2]

    anim = @animate for i in 1:size(r_full)[2]
        plt = plot(real(δ[:,1]), phase_full[:,i], label="Φ_R(δ)", title="Phase of mode A z = $i of $max_z over δ", xlabel="δ", ylabel="Phase Φ from R", legend=:top)
    end
    gif(anim, "D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\phase_reflectivity_over_delta.gif", fps=30)
end

function plot_phase_and_amplitude_reflectivity_over_delta_polar(δ)

    r = get_r_of_mode_a(δ, L)

    # ang = angle.(1 .- r[2, :])
    # mag = abs.(1 .- r[2, :])
    ang = angle.(r)
    mag = abs.(r)
    
    plt = plot(ang, mag, proj = :polar, title="Phaser of mode B for detuning parameter δ = $(δ) for κ = 3", xlabel="δ", size=(900, 700), ylabel="Phase Φ from R", label="Φ_R(δ)", show=true)
    # savefig("path/to/save/your_plot.png")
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
    gif(anim, "D:\\Documents\\CFEL\\Masterthesis\\Local Code\\Plots\\phase_and_amplitude_reflectivity_over_delta_polar.gif", fps=30)
end

function main()
    @time begin
        plot_kappa_z(L)
        plot_phase_reflectivity_over_delta(L)
        plot_amplitude_reflectivity_over_delta(L)
        plot_phase_and_amplitude_reflectivity_over_delta_polar(δ)
        animated_over_z_plot_amplitude_reflectivity_over_delta(L)
        animated_over_z_plot_phase_reflectivity_over_delta(L)
        animated_over_z_plot_phase_and_amplitude_reflectivity_over_delta_polar(δ)
    end
end

main()


