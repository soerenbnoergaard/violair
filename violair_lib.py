"""Shared audio file, validation, and plotting helpers for ViolaIR scripts."""

import numpy as np
import soundfile as sf


def read_audio(path):
    audio, sample_rate = sf.read(path, dtype="float64")
    if audio.ndim != 1:
        raise ValueError(f"{path} must be a mono WAV file")
    if audio.size < 2:
        raise ValueError(f"{path} must contain at least two audio samples")
    if sample_rate <= 0 or not np.all(np.isfinite(audio)):
        raise ValueError(f"{path} must have a valid sample rate and finite samples")
    if not np.any(audio):
        raise ValueError(f"{path} must not be silent")
    return audio, sample_rate


def verify_sample_rates(*sample_rates):
    if any(sample_rate != sample_rates[0] for sample_rate in sample_rates):
        raise ValueError("WAV files must use the same sample rate")


def verify_equal_lengths(*audio_files):
    if any(audio.size != audio_files[0].size for audio in audio_files):
        raise ValueError("Audio files must have equal lengths")


def read_audio_files(*paths, equal_length=False):
    files = [read_audio(path) for path in paths]
    verify_sample_rates(*(sample_rate for _, sample_rate in files))
    audio = tuple(data for data, _ in files)
    if equal_length:
        verify_equal_lengths(*audio)
    return audio, files[0][1]


def verify_frequency_range(impulse_response, sample_rate, start_hz, stop_hz):
    highest_frequency = np.fft.rfftfreq(
        impulse_response.size, d=1 / sample_rate
    )[-1]
    if not 0 < start_hz < stop_hz < highest_frequency:
        raise ValueError("Frequency range must be positive and below Nyquist")


def verify_finite_number(value, name):
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")


def write_audio(path, audio, sample_rate):
    sf.write(path, audio, sample_rate, subtype="PCM_24")
