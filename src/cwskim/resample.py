"""Halve the sample rate of a complex stream: 192 ksps recordings at 96 ksps.

A half-band FIR (Kaiser-windowed sinc, 71 taps, 90 dB design attenuation)
then every second sample. Half the taps of a half-band filter are zero, and
the filter only runs at the output rate, so it costs 37 real multiplies per
output per I/Q rail. At 192 ksps in, 96 ksps out:

  passband   flat to about +/-0.0003 dB out to +/-40 kHz
  stopband   about -90 dB from 56 kHz up, so nothing that folds into +/-40 kHz
             at the output comes back above -89 dB
  delay      35 input samples (182 us), linear phase

Pure NumPy and streaming: state carries across calls, so a stream cut into
blocks of any length gives the same output as one call on the whole of it.
"""
from __future__ import annotations

import numpy as np

TAPS = 71                 # 4K + 3, so the centre tap sits between two zeros
ATTEN_DB = 90.0           # Kaiser design attenuation


def halfband(n: int = TAPS, atten_db: float = ATTEN_DB) -> np.ndarray:
    """Half-band lowpass, cutoff fs/4: unity DC gain, every second tap zero
    except the centre one."""
    if n % 4 != 3:
        raise ValueError("half-band length must be 4K + 3")
    k = np.arange(n) - (n - 1) / 2
    beta = 0.1102 * (atten_db - 8.7)
    h = 0.5 * np.sinc(k / 2) * np.kaiser(n, beta)
    h[(k % 2 == 0) & (k != 0)] = 0.0
    return h / h.sum()


class Decimator2:
    """Streaming 2:1 complex decimator, optionally shifting the band first.

    `shift_hz` mixes the input by exp(+j*2*pi*shift_hz*n/fs) before filtering,
    so a signal at +f comes out at f + shift_hz: to recentre a band recorded
    at 14.060 MHz on 14.050 MHz, use shift_hz = +10e3. The mixer's phase runs
    on across calls.
    """

    def __init__(self, fs: float, shift_hz: float = 0.0, taps: np.ndarray | None = None):
        self.fs = float(fs)
        self.fs_out = self.fs / 2
        self.shift_hz = float(shift_hz)
        h = halfband() if taps is None else np.asarray(taps, dtype=float)
        self.n_taps = len(h)
        self.centre = (len(h) - 1) // 2                # odd: on the other phase
        self._h_even = h[0::2].astype(np.float32)      # taps at even indices
        self._h_centre = np.float32(h[self.centre])
        self.delay_in = self.centre                    # input samples
        self.delay_s = self.centre / self.fs
        # History of the last n_taps - 1 inputs, zeros before the stream
        # starts, and whether the next input sample is an even one (outputs
        # land on even input indices: y[m] belongs to input 2m).
        self._buf = np.zeros(len(h) - 1, dtype=np.complex64)
        self._next_even = True
        self._phase = 0.0                              # mixer, in cycles

    def _mix(self, x: np.ndarray) -> np.ndarray:
        if not self.shift_hz:
            return x
        step = self.shift_hz / self.fs
        # Phase in float64 cycles, wrapped before it goes to float32 radians.
        ang = (2 * np.pi * ((self._phase + step * np.arange(len(x))) % 1.0)).astype(np.float32)
        self._phase = float((self._phase + step * len(x)) % 1.0)
        lo = np.empty(len(x), dtype=np.complex64)
        lo.real = np.cos(ang)
        lo.imag = np.sin(ang)
        return x * lo

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.complex64).ravel()
        if not len(x):
            return np.zeros(0, dtype=np.complex64)
        hist = len(self._buf)
        buf = np.concatenate([self._buf, self._mix(x)])
        # buf[hist] is the first new sample; outputs sit on even input
        # indices, starting at hist or hist + 1.
        first = hist if self._next_even else hist + 1
        n_out = (len(buf) - first + 1) // 2
        self._next_even = (len(x) % 2 == 0) == self._next_even
        if n_out <= 0:
            self._buf = buf[-hist:]
            return np.zeros(0, dtype=np.complex64)
        last = first + 2 * (n_out - 1)
        # Taps at even offsets read inputs of the output's own parity...
        p = first % 2
        lane = buf[p: last + 1: 2]
        y = np.convolve(lane.real, self._h_even, "valid") + 1j * np.convolve(lane.imag, self._h_even, "valid")
        # ...and the centre tap reads the other phase.
        y += self._h_centre * buf[first - self.centre: last - self.centre + 1: 2]
        self._buf = buf[-hist:]
        return y.astype(np.complex64)
