from __future__ import annotations

import numpy as np
import pytest

from sdr.am_demod import AMDemodulator


INPUT_RATE = 240_000
AUDIO_RATE = 48_000
CARRIER_OFFSET = 10_000.0
TONE_HZ = 1_000.0
MOD_INDEX = 0.5
DURATION_S = 0.5


def _synthesize_am(duration_s: float = DURATION_S) -> np.ndarray:
    n = int(round(duration_s * INPUT_RATE))
    t = np.arange(n, dtype=np.float64) / INPUT_RATE
    message = np.cos(2.0 * np.pi * TONE_HZ * t)
    envelope = 1.0 + MOD_INDEX * message
    carrier = np.exp(1j * 2.0 * np.pi * CARRIER_OFFSET * t)
    iq = envelope * carrier
    return iq.astype(np.complex64)


def _dominant_freq_hz(audio: np.ndarray, sample_rate: int) -> tuple[float, int]:
    # Skip the DC/very-low bins to ignore any residual settling.
    spectrum = np.abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(audio.shape[0], d=1.0 / sample_rate)
    low_mask = freqs >= 50.0
    idx_rel = int(np.argmax(spectrum[low_mask]))
    idx = int(np.where(low_mask)[0][idx_rel])
    return float(freqs[idx]), idx


def test_am_demod_recovers_1khz_tone():
    iq = _synthesize_am()
    demod = AMDemodulator(
        input_rate_hz=INPUT_RATE,
        audio_rate_hz=AUDIO_RATE,
        freq_offset_hz=CARRIER_OFFSET,
    )
    audio = demod.process(iq)

    assert audio.dtype == np.float32
    assert audio.size > 0
    # Drop startup transient from FIR filter history.
    trimmed = audio[AUDIO_RATE // 10 :]
    assert trimmed.size > 1024

    peak_hz, peak_idx = _dominant_freq_hz(trimmed, AUDIO_RATE)
    bin_hz = AUDIO_RATE / trimmed.size
    expected_idx = int(round(TONE_HZ / bin_hz))
    assert abs(peak_idx - expected_idx) <= 2, f"peak at {peak_hz} Hz (bin {peak_idx}), expected near {TONE_HZ} Hz (bin {expected_idx})"

    assert float(np.max(np.abs(trimmed))) <= 1.0 + 1e-6


def test_am_demod_streaming_continuity():
    iq = _synthesize_am()

    demod_full = AMDemodulator(
        input_rate_hz=INPUT_RATE,
        audio_rate_hz=AUDIO_RATE,
        freq_offset_hz=CARRIER_OFFSET,
    )
    full = demod_full.process(iq)

    demod_split = AMDemodulator(
        input_rate_hz=INPUT_RATE,
        audio_rate_hz=AUDIO_RATE,
        freq_offset_hz=CARRIER_OFFSET,
    )
    half = iq.size // 2
    part_a = demod_split.process(iq[:half])
    part_b = demod_split.process(iq[half:])
    split = np.concatenate([part_a, part_b])

    # Normalization is per-call, so compare shapes first then correlate on common length
    # after skipping startup transient.
    common = min(full.size, split.size)
    assert common > AUDIO_RATE // 5

    skip = AUDIO_RATE // 10
    a = full[skip:common]
    b = split[skip:common]

    # Per-call peak normalization scales part_a and part_b independently, so
    # compare shape via correlation with a tolerance that accepts scale seam.
    a_n = (a - a.mean()) / (a.std() + 1e-12)
    b_n = (b - b.mean()) / (b.std() + 1e-12)
    corr = float(np.mean(a_n * b_n))
    assert corr > 0.9, f"streaming continuity failed, correlation={corr}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
