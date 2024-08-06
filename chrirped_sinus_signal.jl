# Define the linear chirp sinusoid function
function linear_chirp_sinusoid(f0, k, t)
    # f0: initial frequency
    # k: chirp rate (frequency change per unit time)
    # t: time vector

    # Compute the instantaneous frequency
    instantaneous_frequency = f0 .+ k .* t

    # Generate the sinusoidal signal with the chirp
    signal = sin.(2 * π * (f0 .* t .+ 0.5 .* k .* t.^2))

    return signal
end

# Parameters
f0 = 0.001  # initial frequency in Hz
k = 0.1   # chirp rate in Hz/s
L = 10.0  # length of the range
n = 1000   # number of sample points

# Create a time vector from 1 to L with n sample points
L = 10.0
t = range(0, stop=L, length=n)

# Generate the chirped sinusoidal signal
chirped_signal = linear_chirp_sinusoid(f0, k, t)

# Plot the chirped sinusoidal signal
using Plots
plt = plot(t, pi./chirped_signal, xlabel="Time (s)", ylabel="Amplitude", title="Sinusoidal Signal with Linear Chirp")
display(plt)
println(chirped_signal)
println("--------------------------------------------------------------------------------------------------------------------------------------------------")
println(collect(t))