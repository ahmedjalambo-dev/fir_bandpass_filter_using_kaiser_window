import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
import os


def design_kaiser_bandpass_filter(
    lowcut, highcut, fs, transition_width=100, stopband_attn=60
):
    """
    Design FIR bandpass filter using Kaiser window method

    Parameters:
    lowcut: Lower cutoff frequency (Hz)
    highcut: Upper cutoff frequency (Hz)
    fs: Sampling frequency (Hz)
    transition_width: Transition bandwidth (Hz)
    stopband_attn: Stopband attenuation (dB)

    Returns:
    b: Filter coefficients
    beta: Kaiser window parameter
    M: Filter order
    """

    # Normalize frequencies to Nyquist frequency
    nyquist = fs / 2
    low = lowcut / nyquist
    high = highcut / nyquist

    # Calculate Kaiser window parameters
    # Convert stopband attenuation to linear scale
    delta = 10 ** (-stopband_attn / 20)

    # Determine Kaiser window parameter beta
    A = -20 * np.log10(delta)
    if A > 50:
        beta = 0.1102 * (A - 8.7)
    elif A >= 21:
        beta = 0.5842 * (A - 21) ** 0.4 + 0.07886 * (A - 21)
    else:
        beta = 0.0

    # Calculate filter order
    transition_norm = transition_width / nyquist
    M = int(np.ceil((A - 8) / (2.285 * transition_norm * np.pi)))

    # Make M odd for Type I FIR filter
    if M % 2 == 0:
        M += 1

    # Design the filter using Kaiser window
    b = signal.firwin(M, [low, high], window=("kaiser", beta), pass_zero=False)

    return b, beta, M


def apply_fir_filter(audio_data, filter_coeffs):
    """
    Apply FIR filter to audio data

    Parameters:
    audio_data: Input audio signal
    filter_coeffs: FIR filter coefficients

    Returns:
    filtered_audio: Filtered audio signal
    """
    # Apply filter using convolution
    filtered_audio = signal.filtfilt(filter_coeffs, 1, audio_data)
    return filtered_audio


def plot_results(
    original_audio,
    noisy_audio,
    filtered_audio,
    fs,
    filter_coeffs,
    lowcut,
    highcut,
    input_filename,
    output_filename,
):
    """
    Create comprehensive plots of the filtering results
    """
    # Create time axis
    duration = len(original_audio) / fs
    time = np.linspace(0, duration, len(original_audio))

    # Limit plot to first 3 seconds for clarity
    plot_samples = min(int(3 * fs), len(original_audio))
    time_plot = time[:plot_samples]

    # Create figure with subplots
    fig = plt.figure(figsize=(15, 12))

    # 1. Original vs Noisy Signal
    plt.subplot(2, 2, 1)
    plt.plot(
        time_plot,
        original_audio[:plot_samples],
        "b-",
        alpha=0.7,
        label="Original",
        linewidth=0.8,
    )
    plt.plot(
        time_plot,
        noisy_audio[:plot_samples],
        "r-",
        alpha=0.7,
        label="Noisy",
        linewidth=0.8,
    )
    plt.title("Original vs Noisy Speech Signal (First 3 seconds)")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim([0, min(3, duration)])

    # 2. Filtered Signal
    plt.subplot(2, 2, 2)
    plt.plot(
        time_plot,
        noisy_audio[:plot_samples],
        "r-",
        alpha=0.5,
        label="Noisy",
        linewidth=0.8,
    )
    plt.plot(
        time_plot,
        filtered_audio[:plot_samples],
        "g-",
        alpha=0.8,
        label="Filtered",
        linewidth=0.8,
    )
    plt.title("Noisy vs Filtered Speech Signal (First 3 seconds)")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim([0, min(3, duration)])

    # 3. Filter Frequency Response
    plt.subplot(2, 2, 3)
    w, h = signal.freqz(filter_coeffs, 1, worN=8000, fs=fs)
    plt.plot(w, 20 * np.log10(abs(h)), "b-", linewidth=2)
    plt.axvline(
        lowcut, color="r", linestyle="--", alpha=0.7, label=f"Lower cutoff: {lowcut} Hz"
    )
    plt.axvline(
        highcut,
        color="r",
        linestyle="--",
        alpha=0.7,
        label=f"Upper cutoff: {highcut} Hz",
    )
    plt.title("FIR Bandpass Filter Frequency Response")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim([0, fs / 2])
    plt.ylim([-100, 5])

    # 4. Spectrograms comparison
    plt.subplot(2, 2, 4)
    # Spectrogram of filtered signal
    f, t, Sxx = signal.spectrogram(filtered_audio, fs, nperseg=1024)
    plt.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10), shading="gouraud", cmap="viridis")
    plt.title("Spectrogram of Filtered Signal")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Hz)")
    plt.colorbar(label="Power (dB)")
    plt.ylim([0, 4000])  # Focus on speech frequencies

    plt.tight_layout()

    # Save the plot
    plot_filename = (
        f"outputs/filter_analysis_{os.path.splitext(os.path.basename(input_filename))[0]}.png"
    )
    plt.savefig(plot_filename, dpi=300, bbox_inches="tight")
    print(f"Analysis plots saved as: {plot_filename}")

    plt.show()


def process_speech_audio(
    input_filename,
    output_filename=None,
    lowcut=300,
    highcut=3400,
    transition_width=100,
    stopband_attn=60,
):
    """
    Main function to process speech audio with FIR bandpass filter

    Parameters:
    input_filename: Path to input .wav file
    output_filename: Path for output .wav file (optional)
    lowcut: Lower cutoff frequency (Hz)
    highcut: Upper cutoff frequency (Hz)
    transition_width: Transition bandwidth (Hz)
    stopband_attn: Stopband attenuation (dB)
    """

    try:
        # Read the audio file
        print(f"Reading audio file: {input_filename}")
        fs, audio_data = wavfile.read(input_filename)

        # Convert to float for processing
        if audio_data.dtype == np.int16:
            audio_data = audio_data.astype(np.float32) / 32768.0
        elif audio_data.dtype == np.int32:
            audio_data = audio_data.astype(np.float32) / 2147483648.0

        # Handle stereo audio (convert to mono)
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)

        print(f"Audio properties:")
        print(f"  Sample rate: {fs} Hz")
        print(f"  Duration: {len(audio_data)/fs:.2f} seconds")
        print(f"  Data type: {audio_data.dtype}")

        # Store original for comparison
        original_audio = audio_data.copy()

        # For demonstration, we'll treat the input as "noisy"
        # In practice, you might add noise or have a separate noisy version
        noisy_audio = audio_data.copy()

        # Design the FIR bandpass filter
        print(f"\nDesigning FIR bandpass filter:")
        print(f"  Passband: {lowcut} - {highcut} Hz")
        print(f"  Transition width: {transition_width} Hz")
        print(f"  Stopband attenuation: {stopband_attn} dB")

        filter_coeffs, beta, M = design_kaiser_bandpass_filter(
            lowcut, highcut, fs, transition_width, stopband_attn
        )

        print(f"  Filter order: {M}")
        print(f"  Kaiser beta parameter: {beta:.2f}")
        print(f"  Number of coefficients: {len(filter_coeffs)}")

        # Apply the filter
        print("\nApplying FIR filter...")
        filtered_audio = apply_fir_filter(noisy_audio, filter_coeffs)

        # Generate output filename if not provided
        if output_filename is None:
            base_name = os.path.splitext(input_filename)[0]
            output_filename = f"{base_name}_filtered.wav"

        # Convert back to appropriate format for saving
        if np.max(np.abs(filtered_audio)) > 1.0:
            filtered_audio = filtered_audio / np.max(np.abs(filtered_audio))

        # Convert to 16-bit integer
        filtered_audio_int = (filtered_audio * 32767).astype(np.int16)

        # Save the filtered audio
        wavfile.write(output_filename, fs, filtered_audio_int)
        print(f"Filtered audio saved as: {output_filename}")

        # Create plots
        print("\nGenerating analysis plots...")
        plot_results(
            original_audio,
            noisy_audio,
            filtered_audio,
            fs,
            filter_coeffs,
            lowcut,
            highcut,
            input_filename,
            output_filename,
        )

        # Print summary statistics
        print(f"\nSummary:")
        print(f"  Original RMS: {np.sqrt(np.mean(original_audio**2)):.4f}")
        print(f"  Filtered RMS: {np.sqrt(np.mean(filtered_audio**2)):.4f}")
        print(f"  Processing complete!")

        return filtered_audio, filter_coeffs

    except FileNotFoundError:
        print(f"Error: Could not find input file '{input_filename}'")
        return None, None
    except Exception as e:
        print(f"Error processing audio: {str(e)}")
        return None, None


# Example usage and demonstration
if __name__ == "__main__":
    # Example usage
    input_file = "inputs/english_speech_noisy.wav"  # Replace with your input file path
    output_file = f"outputs/filtered_speech_{os.path.splitext(os.path.basename(input_file))[0]}.wav"  # Output file path

    # You can adjust these parameters based on your specific needs:
    # - For telephone quality speech: lowcut=300, highcut=3400
    # - For wideband speech: lowcut=80, highcut=8000
    # - For music or high-quality audio: lowcut=20, highcut=20000

    print("FIR Bandpass Filter for Speech Noise Reduction")
    print("=" * 50)

    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"Input file '{input_file}' not found!")
        print("Please ensure you have a .wav file to process.")
        print("\nTo use this code:")
        print("1. Place your .wav file in the same directory")
        print("2. Update the 'input_file' variable with your filename")
        print("3. Run the script")
    else:
        # Process the audio
        filtered_audio, filter_coeffs = process_speech_audio(
            input_filename=input_file,
            output_filename=output_file,
            lowcut=300,  # Lower cutoff frequency (Hz)
            highcut=3400,  # Upper cutoff frequency (Hz)
            transition_width=100,  # Transition bandwidth (Hz)
            stopband_attn=60,  # Stopband attenuation (dB)
        )

        if filtered_audio is not None:
            print("\n" + "=" * 50)
            print("Processing completed successfully!")
            print(f"Check the output file: {output_file}")
            print("And the analysis plots for visual comparison.")
