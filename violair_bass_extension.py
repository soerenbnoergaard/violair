#!/usr/bin/env python3
"""Apply the notebook's low-frequency extension to an impulse response WAV."""

import argparse
from pathlib import Path

import numpy as np

import violair_lib as vlib


def read_impulse_response(path, start_hz, stop_hz, magnitude_diff_db):
    impulse_response, sample_rate = vlib.read_audio(path)
    vlib.verify_frequency_range(
        impulse_response, sample_rate, start_hz, stop_hz
    )
    vlib.verify_finite_number(magnitude_diff_db, "Magnitude difference")
    return impulse_response, sample_rate


def extend_bass_response(
    impulse_response, sample_rate, start_hz, stop_hz, magnitude_diff_db
):
    frequencies = np.fft.rfftfreq(impulse_response.size, d=1 / sample_rate)
    spectrum = np.fft.rfft(impulse_response)
    extension_range = (frequencies > start_hz) & (frequencies < stop_hz)
    reference_range = frequencies >= stop_hz
    extension_magnitude = (
        np.median(np.abs(spectrum[reference_range]))
        * 10 ** (magnitude_diff_db / 20)
    )
    spectrum[extension_range] += extension_magnitude * np.exp(
        1j * np.angle(spectrum[extension_range])
    )
    return np.fft.irfft(spectrum, n=impulse_response.size)


def main():
    parser = argparse.ArgumentParser(
        description="Apply the notebook's bass extension to an impulse response.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("ir", type=Path, help="input impulse response WAV")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=argparse.SUPPRESS,
        help="output WAV path (defaults to <input>_bass_extended.wav)",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=100,
        help="start frequency in Hz",
    )
    parser.add_argument(
        "--stop",
        type=float,
        default=220,
        help="stop frequency in Hz",
    )
    parser.add_argument(
        "--diff",
        type=float,
        default=0,
        help="magnitude difference from the reference band in dB",
    )
    args = parser.parse_args()

    impulse_response, sample_rate = read_impulse_response(
        args.ir,
        args.start,
        args.stop,
        args.diff,
    )
    impulse_response = extend_bass_response(
        impulse_response,
        sample_rate,
        args.start,
        args.stop,
        args.diff,
    )
    impulse_response = 0.95 * impulse_response / np.max(
        np.abs(impulse_response)
    )

    output = getattr(
        args, "output", args.ir.with_name(f"{args.ir.stem}_bass_extended.wav")
    )
    vlib.write_audio(output, impulse_response, sample_rate)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
