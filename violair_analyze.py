#!/usr/bin/env python3
"""Compare a pickup recording convolved with an impulse response to a mic recording."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

import violair_lib as vlib


def read_inputs(pickup_path, microphone_path, impulse_response_path):
    (pickup, microphone), sample_rate = vlib.read_audio_files(
        pickup_path, microphone_path, equal_length=True
    )
    impulse_response, ir_rate = vlib.read_audio(impulse_response_path)
    vlib.verify_sample_rates(sample_rate, ir_rate)
    return pickup, microphone, impulse_response, ir_rate


def compare_transfer_response(pickup, microphone, impulse_response):
    predicted = signal.fftconvolve(pickup, impulse_response, mode="full")
    correlation = signal.correlate(
        microphone, predicted, mode="full", method="fft"
    )
    lag = np.argmax(np.abs(correlation)) - (len(predicted) - 1)

    if lag >= 0:
        predicted_aligned = predicted[:min(len(predicted), len(microphone) - lag)]
        microphone_aligned = microphone[lag:lag + len(predicted_aligned)]
    else:
        microphone_aligned = microphone[
            :min(len(microphone), len(predicted) + lag)
        ]
        predicted_aligned = predicted[
            -lag:-lag + len(microphone_aligned)
        ]

    gain = np.dot(predicted_aligned, microphone_aligned) / max(
        np.dot(predicted_aligned, predicted_aligned), np.finfo(float).tiny
    )
    fitted = gain * predicted_aligned
    error = microphone_aligned - fitted

    centered_microphone = microphone_aligned - microphone_aligned.mean()
    microphone_energy = np.dot(centered_microphone, centered_microphone)
    r_squared = 1 - np.dot(error, error) / max(
        microphone_energy, np.finfo(float).tiny
    )
    correlation = np.corrcoef(fitted, microphone_aligned)[0, 1]
    return correlation, r_squared


def save_analysis_plot(impulse_response, sample_rate, path):
    times = np.arange(impulse_response.size) / sample_rate
    frequencies = np.fft.rfftfreq(impulse_response.size, d=1 / sample_rate)
    magnitude_db = 20 * np.log10(
        np.maximum(np.abs(np.fft.rfft(impulse_response)), 1e-12)
    )

    fig, axes = plt.subplots(2, 1)
    axes[0].plot(times, impulse_response)
    axes[0].set(
        title="Estimated impulse response",
        xlabel="Time (s)",
        ylabel="Amplitude",
    )
    axes[0].set_ylim(-1, 1)
    axes[0].grid(True)
    axes[1].semilogx(frequencies, magnitude_db)
    axes[1].set(
        title="Magnitude frequency response",
        xlabel="Frequency (Hz)",
        ylabel="Magnitude (dB)",
        xlim=(20, 20000),
    )
    axes[1].set_ylim(-50, 50)
    axes[1].grid(True, which="both")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot an IR, optionally comparing it against pickup and mic recordings."
    )
    parser.add_argument(
        "files",
        nargs="+",
        metavar="FILE",
        help="IR file alone, or pickup, microphone, and IR files",
    )
    args = parser.parse_args()

    if len(args.files) == 1:
        ir_path = Path(args.files[0])
        impulse_response, sample_rate = vlib.read_audio(ir_path)
        comparison = None
    elif len(args.files) == 3:
        pickup_path, microphone_path, ir_path = map(Path, args.files)
        pickup, microphone, impulse_response, sample_rate = read_inputs(
            pickup_path, microphone_path, ir_path
        )
        comparison = compare_transfer_response(
            pickup, microphone, impulse_response
        )
    else:
        parser.error("Provide either one IR file or pickup, microphone, and IR files")

    plot_path = ir_path.with_suffix(".png")
    save_analysis_plot(impulse_response, sample_rate, plot_path)
    if comparison is not None:
        correlation, r_squared = comparison
        print(f"Correlation: {correlation:.6f}")
        print(f"R2: {r_squared:.6f}")
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
