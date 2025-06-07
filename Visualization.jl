module Visualization

using Plots
using DSP

export plot_amplitude_phase_comparison

"""
    plot_amplitude_phase_comparison(δ, signal, target, label; ylabel="Amplitude")
Generates a 2-panel plot showing amplitude and phase comparison between a signal and target.
"""
function plot_amplitude_phase_comparison(δ, signal, target, label; ylabel="Amplitude")
    amp_plot = plot(δ, abs2.(signal), label="Current $(label)", xlabel="δ [rad/μm]", ylabel=ylabel, legend=:topright)
    plot!(δ, target, label="Target", linestyle=:dash)

    phase_plot = plot(δ, unwrap(angle.(signal)), label="Phase $(label)", xlabel="δ [rad/μm]", ylabel="Phase [rad]", legend=:topright)

    return plot(amp_plot, phase_plot, layout=(2,1), size=(800, 600))
end

end # module