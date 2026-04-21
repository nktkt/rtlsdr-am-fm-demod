from __future__ import annotations

import numpy as np
import pytest

from sdr.fm_demod import FMDemodulator


INPUT_RATE = 1_000_000.0
AUDIO_RATE = 48_000
OFFSET_HZ = 200_000.0
DEVIATION_HZ = 75_000.0
DURATION_S = 0.5


def _synthesize_fm(tone_hz: float, duration_s: float = DURATION_S) -> np.ndarray:
    n = int(INPUT_RATE * duration_s)
    t = np.arange(n, dtype=np.float64) / INPUT_RATE
    tone = np.sin(2.0 * np.pi * tone_hz * t)
    # integrate message for FM phase
    mod_phase = 2.0 * np.pi * DEVIATION_HZ * np.cumsum(tone) / INPUT_RATE
    carrier_phase = 2.0 * np.pi * OFFSET_HZ * t
    iq = np.exp(1j * (carrier_phase + mod_phase))
    return iq.astype(np.complex64)


def _dominant_bin(audio: np.ndarray, audio_rate: int) -> tuple[float, np.ndarray, np.ndarray]:
    # skip initial transient region to avoid filter startup energy biasing the peak
    trimmed = audio[len(audio) // 5:]
    window = np.hanning(trimmed.size)
    spec = np.abs(np.fft.rfft(trimmed * window))
    freqs = np.fft.rfftfreq(trimmed.size, d=1.0 / audio_rate)
    return freqs[int(np.argmax(spec))], freqs, spec


def test_recovers_1khz_tone():
    iq = _synthesize_fm(1_000.0)
    demod = FMDemodulator(input_rate_hz=INPUT_RATE, audio_rate_hz=AUDIO_RATE, freq_offset_hz=OFFSET_HZ)
    audio = demod.process(iq)

    assert audio.dtype == np.float32
    assert np.max(np.abs(audio)) <= 1.0 + 1e-6

    peak_freq, freqs, _ = _dominant_bin(audio, AUDIO_RATE)
    bin_width = freqs[1] - freqs[0]
    assert abs(peak_freq - 1000.0) <= 2.0 * bin_width, (
        f"peak at {peak_freq:.1f} Hz, expected ~1000 Hz (bin width {bin_width:.2f} Hz)"
    )


def test_block_streaming_matches_single_call():
    iq = _synthesize_fm(1_000.0)

    demod_single = FMDemodulator(input_rate_hz=INPUT_RATE, audio_rate_hz=AUDIO_RATE, freq_offset_hz=OFFSET_HZ)
    single = demod_single.process(iq)

    demod_blocks = FMDemodulator(input_rate_hz=INPUT_RATE, audio_rate_hz=AUDIO_RATE, freq_offset_hz=OFFSET_HZ)
    chunks = np.array_split(iq, 4)
    blocks = np.concatenate([demod_blocks.process(c) for c in chunks])

    # lengths may differ by a handful of samples due to per-block resample_poly alignment
    n = min(single.size, blocks.size)
    assert abs(single.size - blocks.size) <= 64

    # skip the startup transient — the streaming state ramps up differently under blocking
    skip = max(256, n // 20)
    a = single[skip:n]
    b = blocks[skip:n]

    # compare spectrally: per-sample differences can accumulate from normalization + resampler
    # but the recovered tone should match in frequency and relative magnitude
    fa = np.abs(np.fft.rfft(a * np.hanning(a.size)))
    fb = np.abs(np.fft.rfft(b * np.hanning(b.size)))
    peak_a = int(np.argmax(fa))
    peak_b = int(np.argmax(fb))
    assert abs(peak_a - peak_b) <= 2

    # compare signal energy correlation
    corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    assert corr > 0.9, f"streaming output correlation {corr:.3f} below threshold"


def _synthesize_fm_two_tones(tone_a_hz: float, tone_b_hz: float) -> np.ndarray:
    # keep total deviation modest so wideband FM sidebands stay inside the IF LPF
    deviation = 30_000.0
    n = int(INPUT_RATE * DURATION_S)
    t = np.arange(n, dtype=np.float64) / INPUT_RATE
    message = 0.5 * np.sin(2.0 * np.pi * tone_a_hz * t) + 0.5 * np.sin(2.0 * np.pi * tone_b_hz * t)
    mod_phase = 2.0 * np.pi * deviation * np.cumsum(message) / INPUT_RATE
    carrier_phase = 2.0 * np.pi * OFFSET_HZ * t
    iq = np.exp(1j * (carrier_phase + mod_phase))
    return iq.astype(np.complex64)


def test_deemphasis_attenuates_high_frequencies():
    iq = _synthesize_fm_two_tones(1_000.0, 10_000.0)
    demod = FMDemodulator(input_rate_hz=INPUT_RATE, audio_rate_hz=AUDIO_RATE, freq_offset_hz=OFFSET_HZ)
    audio = demod.process(iq)

    # measure tone amplitudes in output spectrum
    trimmed = audio[len(audio) // 5:]
    window = np.hanning(trimmed.size)
    spec = np.abs(np.fft.rfft(trimmed * window))
    freqs = np.fft.rfftfreq(trimmed.size, d=1.0 / AUDIO_RATE)

    def bin_at(freq: float) -> float:
        idx = int(np.argmin(np.abs(freqs - freq)))
        # sum a small window around the bin to be robust to leakage
        return float(np.max(spec[max(0, idx - 1): idx + 2]))

    amp_1k = bin_at(1_000.0)
    amp_10k = bin_at(10_000.0)

    # de-emphasis (single-pole at tau=75us) corner ≈ 2.1 kHz; by 10 kHz it attenuates ≈14 dB
    # relative to 1 kHz. Input tones have equal amplitude, so output ratio should show it.
    ratio = amp_10k / amp_1k
    # theoretical ratio with 75us de-emphasis only: sqrt((1+(2πf1 τ)^2) / (1+(2πf2 τ)^2))
    # = sqrt((1 + (2π·1000·75e-6)^2) / (1 + (2π·10000·75e-6)^2)) ≈ 0.22
    # allow generous tolerance for filter and window effects
    assert ratio < 0.4, f"expected 10 kHz attenuated; got 10k/1k amplitude ratio = {ratio:.3f}"
    assert ratio > 0.05, f"ratio suspiciously low ({ratio:.3f}); 10 kHz tone may be lost entirely"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
