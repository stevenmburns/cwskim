"""Split wideband IQ into many narrow channels at once with a short-time FFT.

Every frame is one FFT of a Hann-windowed slice of the input. Bin k of each
frame is a narrow filter centred on its frequency, so the column of powers
for bin k over successive frames is that channel's envelope: exactly what a
CW decoder needs. One FFT serves every signal in the band.

Defaults give about 47 Hz bins (Hann: 70 Hz noise bandwidth) and 200 frames a
second (5 ms), fine enough in time for 50 WPM and in frequency to separate
stations a couple of hundred Hz apart.
"""
from __future__ import annotations

import numpy as np

from .accel import accel


class Stft:
    def __init__(self, fs: float, bin_hz: float = 47.0, frame_rate: float = 200.0):
        self.fs = float(fs)
        self.n = 1 << int(np.ceil(np.log2(fs / bin_hz)))
        self.hop = max(1, int(round(fs / frame_rate)))
        self.window = np.hanning(self.n).astype(np.float32)
        # Scale so complex white noise of power 1 per sample gives power 1 per bin
        # on average; then signal powers read directly against the noise.
        self.scale = 1.0 / np.sqrt(np.sum(self.window ** 2))
        self._buf = np.zeros(0, dtype=np.complex64)

    @property
    def frame_rate(self) -> float:
        return self.fs / self.hop

    @property
    def bin_hz(self) -> float:
        return self.fs / self.n

    @property
    def enbw_hz(self) -> float:
        """Noise bandwidth of one bin."""
        return self.bin_hz * self.n * np.sum(self.window ** 2) / np.sum(self.window) ** 2

    def bin_offset_hz(self, k: float) -> float:
        """Frequency of (possibly fractional) bin k from the centre of the IQ band."""
        return (k - self.n / 2) * self.bin_hz

    def offset_to_bin(self, hz: float) -> int:
        return int(round(hz / self.bin_hz + self.n / 2))

    def process(self, iq: np.ndarray) -> np.ndarray:
        """Feed samples; return the new frames as powers, shape (frames, n).

        Bins run from -fs/2 (index 0) to just under +fs/2. Samples that don't
        yet fill a frame are kept for the next call.
        """
        buf = np.concatenate([self._buf, np.asarray(iq, dtype=np.complex64)])
        count = 0 if len(buf) < self.n else 1 + (len(buf) - self.n) // self.hop
        if count == 0:
            self._buf = buf
            return np.zeros((0, self.n), dtype=np.float32)
        self._buf = buf[count * self.hop:]
        if accel is not None:
            return accel.stft_powers(buf, self.window, self.hop, count, float(self.scale))
        idx = np.arange(self.n)[None, :] + self.hop * np.arange(count)[:, None]
        frames = buf[idx] * self.window
        spec = np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1) * self.scale
        return (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
