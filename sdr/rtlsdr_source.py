from __future__ import annotations

import logging
from typing import Literal

import numpy as np

log = logging.getLogger(__name__)

# 100 kHz matches the CLI's default IF-offset convention (tune the SDR 100 kHz
# below the station to push the DC spike out of the audio band).
_MOCK_OFFSET_HZ = 100_000.0
_MOCK_TONE_HZ = 1_000.0
_MOCK_FM_DEVIATION_HZ = 75_000.0


class MockSource:
    def __init__(
        self,
        sample_rate_hz: float,
        center_freq_hz: float,
        gain: float | str = "auto",
        mode: Literal["am", "fm"] = "fm",
    ):
        self.sample_rate = float(sample_rate_hz)
        self.center_freq = float(center_freq_hz)
        self.gain = gain
        self.mode = mode
        self._n = 0  # sample counter for phase continuity across reads

    def read(self, num_samples: int) -> np.ndarray:
        n = np.arange(self._n, self._n + num_samples, dtype=np.float64)
        self._n += num_samples
        t = n / self.sample_rate
        tone = np.sin(2.0 * np.pi * _MOCK_TONE_HZ * t)
        carrier_phase = 2.0 * np.pi * _MOCK_OFFSET_HZ * t
        if self.mode == "am":
            envelope = 0.5 * (1.0 + 0.8 * tone)
            iq = envelope * np.exp(1j * carrier_phase)
        else:
            # integrate tone to get FM phase; use cumulative sum scaled by dt
            phase = 2.0 * np.pi * _MOCK_FM_DEVIATION_HZ * np.cumsum(tone) / self.sample_rate
            iq = 0.7 * np.exp(1j * (carrier_phase + phase))
        return iq.astype(np.complex64)

    def close(self) -> None:
        pass


class RTLSDRSource:
    def __init__(
        self,
        sample_rate_hz: float,
        center_freq_hz: float,
        gain: float | str = "auto",
        use_mock: bool = False,
        mock_mode: Literal["am", "fm"] = "fm",
    ):
        self.sample_rate = float(sample_rate_hz)
        self.center_freq = float(center_freq_hz)
        self.gain = gain
        self._mock: MockSource | None = None
        self._dev = None

        if use_mock:
            self._mock = MockSource(sample_rate_hz, center_freq_hz, gain, mock_mode)
            return

        try:
            from rtlsdr import RtlSdr  # type: ignore
        except Exception as e:
            log.warning("pyrtlsdr not importable (%s); falling back to MockSource", e)
            self._mock = MockSource(sample_rate_hz, center_freq_hz, gain, mock_mode)
            return

        try:
            dev = RtlSdr()
            dev.sample_rate = self.sample_rate
            dev.center_freq = self.center_freq
            dev.gain = gain
            self._dev = dev
        except Exception as e:
            log.warning("No RTL-SDR device available (%s); falling back to MockSource", e)
            self._mock = MockSource(sample_rate_hz, center_freq_hz, gain, mock_mode)

    def read(self, num_samples: int) -> np.ndarray:
        if self._mock is not None:
            return self._mock.read(num_samples)
        samples = self._dev.read_samples(num_samples)
        return np.asarray(samples, dtype=np.complex64)

    def close(self) -> None:
        if self._mock is not None:
            self._mock.close()
            return
        if self._dev is not None:
            self._dev.close()
            self._dev = None


def open_source(
    sample_rate_hz: float,
    center_freq_hz: float,
    gain: float | str = "auto",
    use_mock: bool = False,
    mock_mode: Literal["am", "fm"] = "fm",
) -> RTLSDRSource:
    # try real hardware first unless use_mock forces MockSource;
    # RTLSDRSource internally falls back to mock with a warning
    return RTLSDRSource(
        sample_rate_hz=sample_rate_hz,
        center_freq_hz=center_freq_hz,
        gain=gain,
        use_mock=use_mock,
        mock_mode=mock_mode,
    )
