from __future__ import annotations

import numpy as np
from scipy import signal

from sdr.filters import Decimator, Deemphasis, design_lowpass


class FMDemodulator:
    def __init__(
        self,
        input_rate_hz: float,
        audio_rate_hz: int = 48000,
        freq_offset_hz: float = 0.0,
        max_deviation_hz: float = 75_000.0,
        deemphasis_tau_s: float = 75e-6,
        audio_cutoff_hz: float = 15_000.0,
    ):
        self.input_rate = float(input_rate_hz)
        self.audio_rate = int(audio_rate_hz)
        self.freq_offset = float(freq_offset_hz)
        self.max_deviation = float(max_deviation_hz)

        # choose integer decimation to an intermediate rate >= 2 * audio_rate
        min_intermediate = 2 * self.audio_rate
        self.decim_factor = max(1, int(self.input_rate // min_intermediate))
        while self.input_rate / self.decim_factor < min_intermediate and self.decim_factor > 1:
            self.decim_factor -= 1
        self.intermediate_rate = self.input_rate / self.decim_factor

        # complex LPF must pass the full FM signal bandwidth before decimation
        if_cutoff = self.max_deviation + 10_000.0
        if_taps = design_lowpass(if_cutoff, self.input_rate, num_taps=64)
        # filter I and Q separately with real-tap decimators to keep complex envelope intact
        self._dec_i = Decimator(if_taps, self.decim_factor)
        self._dec_q = Decimator(if_taps, self.decim_factor)

        # audio LPF at intermediate rate; discriminator output is real
        audio_taps = design_lowpass(audio_cutoff_hz, self.intermediate_rate, num_taps=64)
        self._audio_lp = Decimator(audio_taps, 1)

        # resample_poly ratio from intermediate to audio_rate
        g = np.gcd(int(round(self.intermediate_rate)), self.audio_rate)
        self._up = self.audio_rate // g
        self._down = int(round(self.intermediate_rate)) // g

        self._deemph = Deemphasis(deemphasis_tau_s, self.audio_rate)

        # streaming state
        self._nco_phase = 0.0  # accumulated phase for NCO so shift is seamless across blocks
        self._prev_sample = np.complex128(1.0 + 0.0j)  # unit reference avoids spurious kick at first block
        # resample_poly has no streaming primitive in scipy; carry tail samples to overlap
        self._resample_tail = np.zeros(0, dtype=np.float64)

        # discriminator scaling: angle per sample at deviation D is 2π*D/fs_intermediate
        self._disc_scale = self.intermediate_rate / (2.0 * np.pi * self.max_deviation)

    def process(self, iq: np.ndarray) -> np.ndarray:
        if iq.size == 0:
            return np.zeros(0, dtype=np.float32)

        x = np.asarray(iq, dtype=np.complex128)

        # NCO shift by -freq_offset; maintain phase across blocks for spectral continuity
        n = np.arange(x.size, dtype=np.float64)
        phase = self._nco_phase + 2.0 * np.pi * (-self.freq_offset) * n / self.input_rate
        x = x * np.exp(1j * phase)
        self._nco_phase = (phase[-1] + 2.0 * np.pi * (-self.freq_offset) / self.input_rate) % (2.0 * np.pi)

        # complex LPF + decimate (I and Q carry real-tap filters independently)
        xi = self._dec_i.process(x.real)
        xq = self._dec_q.process(x.imag)
        n_out = min(xi.size, xq.size)
        if n_out == 0:
            return np.zeros(0, dtype=np.float32)
        xc = xi[:n_out] + 1j * xq[:n_out]

        # polar discriminator with carryover sample for continuity
        prev = np.empty(xc.size + 1, dtype=np.complex128)
        prev[0] = self._prev_sample
        prev[1:] = xc
        angle = np.angle(prev[1:] * np.conj(prev[:-1]))
        self._prev_sample = xc[-1]

        demod = angle * self._disc_scale

        # audio LPF (no decimation here; resample_poly does the rate change)
        audio_if = self._audio_lp.process(demod)

        # overlap-carry trick: prepend last tail so resample_poly edges match across blocks
        tail_len = min(self._resample_tail.size, audio_if.size * 2)
        combined = np.concatenate([self._resample_tail, audio_if])
        resampled = signal.resample_poly(combined, self._up, self._down)
        # drop samples corresponding to the prepended tail
        drop = int(round(self._resample_tail.size * self._up / self._down))
        resampled = resampled[drop:]
        # retain a tail proportional to filter length; resample_poly default is 10 per side
        keep = min(audio_if.size, 256)
        self._resample_tail = audio_if[-keep:].astype(np.float64, copy=True)

        if resampled.size == 0:
            return np.zeros(0, dtype=np.float32)

        audio = self._deemph.process(resampled)

        # normalize to peak ~0.9 without clipping; avoid divide-by-zero on silence
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-9:
            audio = audio * (0.9 / peak)

        return audio.astype(np.float32, copy=False)
