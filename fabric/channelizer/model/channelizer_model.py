"""Bit-exact model of the channelizer gateware (../rtl), in Python integers.

It is written the textbook way, not the way the hardware is built: the FFT is the in-place
decimation-in-frequency transform over a whole frame, not a pipeline of delay lines. The two must
agree bit for bit; the arithmetic they share is only where rounding happens:

- window:  round(x * w / 2^(16 - KEEP)), ties up, w = round(2^16 * window), ties away from zero
- FFT:     each twiddled difference rounded once, (d * t + 2^15) >> 16 per component,
           t = round(2^16 * exp(-2 pi i j / N)) per component, ties away from zero
- power:   re^2 + im^2 exactly, then float32 rounded to nearest, ties up

`reference_powers` is the same computation in floating point (what cwskim's NumPy channelizer does,
before its scale factor), for checking that the fixed-point result is close to the ideal one.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
# the twiddles live in the ROM's generator, which needs only Python 3
from gen_twiddles import TW_F, round_away, twiddles

WIN_F = 16         # window fraction bits


def window_coefficients(window: np.ndarray) -> list[int]:
    """The window as the processor loads it: round(2^16 w), ties away from zero."""
    return [round_away(float(w) * (1 << WIN_F)) for w in window]


def windowed(x: int, w: int, keep: int) -> int:
    s = WIN_F - keep
    return (x * w + (1 << (s - 1))) >> s


def bitrev(v: int, bits: int) -> int:
    return int(f"{v:0{bits}b}"[::-1], 2)


def fft(re: list[int], im: list[int]) -> tuple[list[int], list[int]]:
    """The gateware's FFT: bins in natural order (bin k = sum x[n] exp(-2 pi i n k / N))."""
    n = len(re)
    bits = n.bit_length() - 1
    assert 1 << bits == n
    tw = twiddles(n)
    xr, xi = list(re), list(im)
    for s in range(bits):
        length = n >> s
        half = length // 2
        for b in range(0, n, length):
            for k in range(half):
                a_r, a_i = xr[b + k], xi[b + k]
                c_r, c_i = xr[b + k + half], xi[b + k + half]
                d_r, d_i = a_r - c_r, a_i - c_i
                t_r, t_i = tw[k << s]
                xr[b + k], xi[b + k] = a_r + c_r, a_i + c_i
                xr[b + k + half] = (d_r * t_r - d_i * t_i + (1 << (TW_F - 1))) >> TW_F
                xi[b + k + half] = (d_r * t_i + d_i * t_r + (1 << (TW_F - 1))) >> TW_F
    # in-place DIF leaves bin bitrev(p) at position p
    br, bi = [0] * n, [0] * n
    for p in range(n):
        br[bitrev(p, bits)], bi[bitrev(p, bits)] = xr[p], xi[p]
    return br, bi


def to_float32(p: int) -> float:
    """The gateware's integer-to-float32: round to nearest, ties up."""
    if p == 0:
        return 0.0
    e = p.bit_length() - 1
    if e <= 23:
        m = p << (23 - e)
    else:
        m = (p >> (e - 23)) + ((p >> (e - 24)) & 1)
        if m >> 24:
            m >>= 1
            e += 1
    bits = ((e + 127) << 23) | (m & 0x7FFFFF)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def frame_powers(re: list[int], im: list[int], win: list[int], keep: int) -> np.ndarray:
    """One frame: window, FFT, power, float32, shifted so that the first power is -fs/2."""
    n = len(re)
    wr = [windowed(x, w, keep) for x, w in zip(re, win)]
    wi = [windowed(x, w, keep) for x, w in zip(im, win)]
    br, bi = fft(wr, wi)
    p = np.array([to_float32(br[k] * br[k] + bi[k] * bi[k]) for k in range(n)], dtype=np.float32)
    return np.fft.fftshift(p)


def channelize(re: list[int], im: list[int], n: int, hop: int, win: list[int], keep: int) -> list[np.ndarray]:
    """Every frame of a sample stream: frame f is samples f*hop .. f*hop + n - 1."""
    frames = []
    f = 0
    while f * hop + n <= len(re):
        s = f * hop
        frames.append(frame_powers(re[s:s + n], im[s:s + n], win, keep))
        f += 1
    return frames


def reference_powers(x: np.ndarray, window: np.ndarray, keep: int) -> np.ndarray:
    """The ideal result for one frame, in double precision: |FFT(x w)|^2 at the gateware's scale
    (windowed samples carry `keep` fraction bits), shifted like the gateware's output."""
    X = np.fft.fft(x.astype(np.complex128) * window.astype(np.float64) * (1 << keep))
    return np.fft.fftshift(np.abs(X) ** 2)
