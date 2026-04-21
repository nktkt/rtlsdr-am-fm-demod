from __future__ import annotations

import wave

import numpy as np


def _to_int16(samples: np.ndarray) -> np.ndarray:
    x = np.clip(samples.astype(np.float32), -1.0, 1.0)
    return (x * 32767.0).astype(np.int16)


class AudioSink:
    def __init__(self, sample_rate_hz: int):
        import sounddevice as sd  # required for live playback
        self.sample_rate = int(sample_rate_hz)
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
        )
        self._stream.start()

    def write(self, samples: np.ndarray) -> None:
        x = np.clip(samples.astype(np.float32), -1.0, 1.0)
        # sounddevice expects shape (frames,) or (frames, channels)
        self._stream.write(x)

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class WavFileSink:
    def __init__(self, path: str, sample_rate_hz: int):
        self.path = path
        self.sample_rate = int(sample_rate_hz)
        self._wav = wave.open(path, "wb")
        self._wav.setnchannels(1)
        self._wav.setsampwidth(2)  # 16-bit PCM
        self._wav.setframerate(self.sample_rate)

    def write(self, samples: np.ndarray) -> None:
        self._wav.writeframes(_to_int16(samples).tobytes())

    def close(self) -> None:
        self._wav.close()
