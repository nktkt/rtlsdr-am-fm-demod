from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import resample_poly

from sdr.filters import Decimator, design_lowpass


class AMDemodulator:
    def __init__(
        self,
        input_rate_hz: float,
        audio_rate_hz: int = 48000,
        freq_offset_hz: float = 0.0,
        audio_cutoff_hz: float = 5000.0,
    ) -> None:
        self.input_rate_hz = float(input_rate_hz)
        self.audio_rate_hz = int(audio_rate_hz)
        self.freq_offset_hz = float(freq_offset_hz)
        self.audio_cutoff_hz = float(audio_cutoff_hz)

        # Integer decimation stage from input_rate to an intermediate rate >= audio_rate.
        # If input_rate / audio_rate is integer, decimate directly; otherwise decimate as
        # much as possible then use resample_poly for the fractional remainder.
        ratio = self.input_rate_hz / self.audio_rate_hz
        if ratio <= 0:
            raise ValueError("input_rate_hz must be greater than audio_rate_hz")

        int_ratio = int(round(ratio))
        if abs(ratio - int_ratio) < 1e-9 and int_ratio >= 1:
            self._decim_factor = int_ratio
            self._needs_resample = False
        else:
            self._decim_factor = max(1, int(np.floor(ratio)))
            self._needs_resample = True

        self._intermediate_rate_hz = self.input_rate_hz / self._decim_factor

        # Lowpass must limit bandwidth to well below Nyquist of the intermediate rate and
        # also bound the audio content we care about.
        lpf_cutoff = min(self.audio_cutoff_hz, 0.45 * self._intermediate_rate_hz)
        taps = design_lowpass(lpf_cutoff, self.input_rate_hz, num_taps=64)
        self._decimator = Decimator(taps, self._decim_factor)

        # NCO state for continuous phase across process() calls.
        self._nco_phase = 0.0
        self._nco_incr = -2.0 * np.pi * self.freq_offset_hz / self.input_rate_hz

        # Single-pole high-pass DC-blocker state (~20 Hz corner at audio rate).
        # y[n] = x[n] - x[n-1] + a * y[n-1] with a = exp(-2*pi*fc/fs).
        self._dc_alpha = float(np.exp(-2.0 * np.pi * 20.0 / self.audio_rate_hz))
        self._dc_prev_x = 0.0
        self._dc_prev_y = 0.0

        # Resample ratio for fractional stage (up/down in lowest terms).
        if self._needs_resample:
            up = self.audio_rate_hz
            down = int(round(self._intermediate_rate_hz))
            g = gcd(up, down)
            self._resample_up = up // g
            self._resample_down = down // g
        else:
            self._resample_up = 1
            self._resample_down = 1

    def process(self, iq: np.ndarray) -> np.ndarray:
        if iq.size == 0:
            return np.zeros(0, dtype=np.float32)

        iq = np.asarray(iq, dtype=np.complex64)

        n = iq.shape[0]
        phases = self._nco_phase + self._nco_incr * np.arange(n, dtype=np.float64)
        mixer = np.exp(1j * phases).astype(np.complex64)
        # Advance stored phase and wrap to keep it bounded.
        self._nco_phase = float((self._nco_phase + self._nco_incr * n) % (2.0 * np.pi))

        shifted = iq * mixer

        baseband = self._decimator.process(shifted)
        if baseband.size == 0:
            return np.zeros(0, dtype=np.float32)

        envelope = np.abs(baseband).astype(np.float32)

        if self._needs_resample:
            # resample_poly is not stateful; acceptable here because fractional stage
            # only runs when rates don't divide evenly, and edge artifacts are small
            # relative to block size in typical SDR usage.
            audio = resample_poly(envelope, self._resample_up, self._resample_down).astype(np.float32)
        else:
            audio = envelope

        if audio.size == 0:
            return audio

        out = np.empty_like(audio)
        a = self._dc_alpha
        prev_x = self._dc_prev_x
        prev_y = self._dc_prev_y
        for i, x in enumerate(audio):
            y = x - prev_x + a * prev_y
            out[i] = y
            prev_x = float(x)
            prev_y = float(y)
        self._dc_prev_x = prev_x
        self._dc_prev_y = prev_y

        peak = float(np.max(np.abs(out)))
        if peak > 1e-9:
            out = (out * (0.9 / peak)).astype(np.float32)

        return out
