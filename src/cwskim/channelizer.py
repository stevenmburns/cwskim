"""Split wideband IQ into many narrow channels at once with a short-time FFT.

Every frame is one FFT of a Hann-windowed slice of the input. Bin k of each
frame is a narrow filter centred on its frequency, so the column of powers
for bin k over successive frames is that channel's envelope: exactly what a
CW decoder needs. One FFT serves every signal in the band.

Defaults give about 47 Hz bins (Hann: 70 Hz noise bandwidth) and 200 frames a
second (5 ms), fine enough in time for 50 WPM and in frequency to separate
stations a couple of hundred Hz apart.

On a PolarFire SoC Discovery Kit whose fabric has the channelizer (the
PolarFire-Discovery repository: Channelizer.hdl, and the overlay in Apps/chan),
one Stft in one process can hand the work to the fabric: see fabric_stft.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from .accel import accel

# The fabric takes 18-bit samples: cwskim's +-1 floats (the HL2's 24-bit values over 2^23) times 2^17 keep their top
# 18 bits, and the HL2's noise floor (several hundred 24-bit counts) stays several steps of the 18.
FABRIC_GAIN = float(1 << 17)
FABRIC_KEEP = 2      # the fabric's windowed samples carry 2 fraction bits, so its powers are 16 times larger


def fabric_stft(window: np.ndarray, hop: int, shared: bool = False):
    """The fabric's channelizer as an accel.FabricStft for this window and hop, or None: not on such a board, the
    overlay not loaded, another frame length, another process already using it, or CWSKIM_NO_FABRIC=1.

    shared: take turns with other shared users a frame at a time (several bands, in this process or others), not hold
    it; each frame then sends all its samples. CWSKIM_FABRIC_SHARED=1 makes every user shared."""
    if accel is None or not hasattr(accel, "FabricStft") or os.environ.get("CWSKIM_NO_FABRIC") == "1":
        return None
    if not any(os.path.exists(f"/sys/class/uio/uio{i}/name") and open(f"/sys/class/uio/uio{i}/name").read().strip()
               == "chan-window" for i in range(32)):
        return None
    try:
        shared = shared or os.environ.get("CWSKIM_FABRIC_SHARED") == "1"
        return accel.FabricStft(window, hop, FABRIC_GAIN, shared)
    except (RuntimeError, OSError, ValueError) as e:
        print(f"cwskim: channelizer on the CPU, not the fabric: {e}", file=sys.stderr)
        return None


class Stft:
    def __init__(self, fs: float, bin_hz: float = 47.0, frame_rate: float = 200.0, fabric: bool = True,
                 fabric_shared: bool = False):
        self.fs = float(fs)
        self.n = 1 << int(np.ceil(np.log2(fs / bin_hz)))
        self.hop = max(1, int(round(fs / frame_rate)))
        self.window = np.hanning(self.n).astype(np.float32)
        # Scale so complex white noise of power 1 per sample gives power 1 per bin
        # on average; then signal powers read directly against the noise.
        self.scale = 1.0 / np.sqrt(np.sum(self.window ** 2))
        self._buf = np.zeros(0, dtype=np.complex64)
        self._fabric = fabric_stft(self.window, self.hop, fabric_shared) if fabric else None
        # the fabric's powers are |FFT(x gain w 2^KEEP)|^2: this brings them to the scale of the code below
        self._fabric_scale = float((self.scale / (FABRIC_GAIN * (1 << FABRIC_KEEP))) ** 2)

    @property
    def backend(self) -> str:
        """Where the FFTs run: fabric, accel (C++) or numpy."""
        return "fabric" if self._fabric is not None else "accel" if accel is not None else "numpy"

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
        yet fill a frame are kept for the next call (in the fabric, if it runs there).
        """
        if self._fabric is not None:
            return self._fabric.process(np.asarray(iq, dtype=np.complex64), self._fabric_scale)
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

    def process_ring(self, iq: np.ndarray, ring: np.ndarray, sums: np.ndarray, pos: int,
                     filled: int) -> tuple[int, int, int] | None:
        """With the fabric only: feed samples and put the new frames straight into a history ring of a row per
        frame, and each bin's running sum, as accel.ring_push would. Returns (frames, pos, filled), or None (and
        feeds nothing) where it can't: without the fabric, or with more new frames than the ring holds."""
        if self._fabric is None or not hasattr(self._fabric, "process_ring"):
            return None
        iq = np.asarray(iq, dtype=np.complex64)
        if self._fabric.frames_for(len(iq)) > len(ring):
            return None
        return self._fabric.process_ring(iq, self._fabric_scale, ring, sums, pos, filled)
