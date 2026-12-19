#!/usr/bin/env python3
"""Estimate an impulse response from aligned pickup and microphone recordings."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import signal


DEFAULT_NPERSEG = 1 << 15
MAX_IR_SECONDS = 0.2


def read_audio_files(pickup_path, microphone_path):
    pickup, pickup_rate = sf.read(pickup_path, dtype="float64")
    microphone, microphone_rate = sf.read(microphone_path, dtype="float64")

    if pickup.ndim != 1 or microphone.ndim != 1:
        raise ValueError("Pickup and microphone WAV files must be mono")
    if pickup.size < 2 or microphone.size < 2:
        raise ValueError("Pickup and microphone WAV files must contain audio samples")
    if pickup_rate != microphone_rate or pickup_rate <= 0:
        raise ValueError("Pickup and microphone WAV files must use the same sample rate")
    if pickup.size != microphone.size:
        raise ValueError("Pickup and microphone recordings must have equal lengths")
    if not np.all(np.isfinite(pickup)) or not np.all(np.isfinite(microphone)):
        raise ValueError("Pickup and microphone recordings must contain finite samples")
    if not np.any(pickup) or not np.any(microphone):
        raise ValueError("Pickup and microphone recordings must not be silent")

    return pickup, microphone, pickup_rate


def estimate_transfer_welch(pickup, microphone, sample_rate, nperseg=DEFAULT_NPERSEG):
    nperseg = min(nperseg, pickup.size)

    _, cross_spectrum = signal.csd(
        pickup,
        microphone,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        scaling="density",
    )
    _, pickup_spectrum = signal.welch(
        pickup,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        scaling="density",
    )

    transfer_function = cross_spectrum / np.maximum(
        pickup_spectrum, np.finfo(float).tiny
    )
    return np.fft.irfft(transfer_function, n=nperseg)


def post_process(impulse_response, sample_rate):
    length = min(
        impulse_response.size // 2, int(round(MAX_IR_SECONDS * sample_rate))
    )
    response = impulse_response[:length].copy()
    fade_start = min(int(0.8 * length), length)
    fade_db = np.linspace(0, -30, length - fade_start)
    response[fade_start:] *= 10 ** (fade_db / 20)

    peak = np.max(np.abs(response))
    return 0.95 * response / peak


def extract_impulse_response(pickup_path, microphone_path):
    pickup, microphone, sample_rate = read_audio_files(
        pickup_path, microphone_path
    )
    estimate = estimate_transfer_welch(pickup, microphone, sample_rate)
    return post_process(estimate, sample_rate), sample_rate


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
        description="Extract an impulse response from aligned pickup and mic WAV files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("pickup", type=Path, help="mono pickup WAV recording")
    parser.add_argument("mic", type=Path, help="mono microphone WAV recording")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("impulse_response.wav"),
        help="output WAV path",
    )
    args = parser.parse_args()

    impulse_response, sample_rate = extract_impulse_response(args.pickup, args.mic)
    sf.write(args.output, impulse_response, sample_rate, subtype="PCM_24")
    plot_path = args.output.with_suffix(".png")
    save_analysis_plot(impulse_response, sample_rate, plot_path)

    print(
        f"Wrote {args.output} ({impulse_response.size} samples, "
        f"{impulse_response.size / sample_rate:.3f} s at {sample_rate} Hz)"
    )
    print(f"Wrote {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
