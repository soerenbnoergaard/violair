#!/usr/bin/env python3
"""Estimate an impulse response from aligned pickup and microphone recordings."""

import argparse
from pathlib import Path

import numpy as np
from scipy import signal

import violair_lib as vlib


DEFAULT_NPERSEG = 1 << 15
MAX_IR_SECONDS = 0.2
DEFAULT_FADE_START_SECONDS = 0.03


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


def post_process(
    impulse_response,
    sample_rate,
    fade_start_seconds=DEFAULT_FADE_START_SECONDS,
):
    length = min(
        impulse_response.size // 2, int(round(MAX_IR_SECONDS * sample_rate))
    )
    response = impulse_response[:length].copy()
    fade_start = min(int(round(fade_start_seconds * sample_rate)), length)
    fade_db = np.linspace(0, -30, length - fade_start)
    response[fade_start:] *= 10 ** (fade_db / 20)

    peak = np.max(np.abs(response))
    return 0.95 * response / peak


def extract_impulse_response(
    pickup_path,
    microphone_path,
    fade_start_seconds=DEFAULT_FADE_START_SECONDS,
):
    (pickup, microphone), sample_rate = vlib.read_audio_files(
        pickup_path, microphone_path, equal_length=True
    )
    estimate = estimate_transfer_welch(pickup, microphone, sample_rate)
    return post_process(estimate, sample_rate, fade_start_seconds), sample_rate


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
    parser.add_argument(
        "--fade-start",
        type=float,
        default=DEFAULT_FADE_START_SECONDS,
        help="fade start time in seconds",
    )
    args = parser.parse_args()

    impulse_response, sample_rate = extract_impulse_response(
        args.pickup, args.mic, args.fade_start
    )
    vlib.write_audio(args.output, impulse_response, sample_rate)

    print(
        f"Wrote {args.output} ({impulse_response.size} samples, "
        f"{impulse_response.size / sample_rate:.3f} s at {sample_rate} Hz)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
