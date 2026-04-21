from __future__ import annotations

import numpy as np
from scipy import signal


def design_lowpass(cutoff_hz: float, sample_rate_hz: float, num_taps: int = 64) -> np.ndarray:
    return signal.firwin(num_taps, cutoff=cutoff_hz, fs=sample_rate_hz).astype(np.float64)


class Decimator:
    def __init__(self, taps: np.ndarray, factor: int):
        self.taps = np.asarray(taps)
        self.factor = int(factor)
        # retain last len(taps)-1 samples so convolution is seamless across blocks
        self._tail = np.zeros(len(self.taps) - 1, dtype=self.taps.dtype)
        self._phase = 0  # which output index aligns with block start after decimation

    def process(self, x: np.ndarray) -> np.ndarray:
        dtype = np.result_type(x, self.taps)
        taps = self.taps.astype(dtype, copy=False)
        buf = np.concatenate([self._tail.astype(dtype, copy=False), x.astype(dtype, copy=False)])
        y = np.convolve(buf, taps, mode="valid")
        # keep last len(taps)-1 samples so next convolve continues seamlessly
        if len(self.taps) > 1:
            self._tail = buf[-(len(self.taps) - 1):]
        # decimate while preserving phase across block boundaries
        start = self._phase
        out = y[start::self.factor]
        # next start = (start - len(y)) mod factor, so samples align across blocks
        self._phase = (start - len(y)) % self.factor
        return out


class Deemphasis:
    def __init__(self, tau_s: float, sample_rate_hz: float):
        # single-pole IIR: y[n] = a*x[n] + (1-a)*y[n-1], a = 1 - exp(-1/(fs*tau))
        self.alpha = 1.0 - np.exp(-1.0 / (sample_rate_hz * tau_s))
        self._y_prev = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        a = self.alpha
        b = 1.0 - a
        out = np.empty_like(x, dtype=np.float64)
        y = self._y_prev
        xf = x.astype(np.float64, copy=False)
        for i in range(xf.shape[0]):
            y = a * xf[i] + b * y
            out[i] = y
        self._y_prev = y
        return out.astype(x.dtype, copy=False) if np.issubdtype(x.dtype, np.floating) else out
