"""The model against NumPy: the fixed-point transform is close to the exact one (pytest)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import channelizer_model as m


@pytest.mark.parametrize("log2n", [4, 8, 11, 12])
def test_fft_matches_numpy(log2n):
    n = 1 << log2n
    rng = np.random.default_rng(log2n)
    full = 1 << 19                                             # 20-bit inputs (18 bits + KEEP)
    re = rng.integers(-full, full, n).tolist()
    im = rng.integers(-full, full, n).tolist()
    br, bi = m.fft(re, im)
    ref = np.fft.fft(np.array(re, float) + 1j * np.array(im, float))
    err = np.abs(np.array(br) + 1j * np.array(bi) - ref)
    # each of the log2n - 1 twiddled stages adds at most ~1 count of rounding, which later
    # butterflies add up: a few counts against bins of about 2^19 * sqrt(n)
    assert err.max() < 2 * n ** 0.5 * log2n, err.max()


def test_twiddles_exact_where_they_can_be():
    tw = m.twiddles(16)
    assert tw[0] == (65536, 0) and tw[4] == (0, -65536)          # 1 and -j


def test_float32_rounding():
    for p in [0, 1, 2 ** 24 - 1, 2 ** 24, 2 ** 24 + 1, 2 ** 25 + 3, 2 ** 61 + 2 ** 37, (1 << 62) - 1]:
        assert m.to_float32(p) == pytest.approx(float(p), rel=2 ** -24)
    assert m.to_float32(2 ** 24 + 1) == 2 ** 24 + 2              # a tie rounds up
    assert m.to_float32(2 ** 25 - 1) == 2 ** 25                  # rounding carries into the exponent


def test_channelize_is_close_to_floating_point():
    n, hop, keep = 256, 60, 2
    rng = np.random.default_rng(5)
    t = np.arange(4 * n)
    x = 3000 * (rng.standard_normal(len(t)) + 1j * rng.standard_normal(len(t))) + 60000 * np.exp(2j * np.pi * 0.1234 * t)
    re, im = np.round(x.real).astype(int).tolist(), np.round(x.imag).astype(int).tolist()
    win = np.hanning(n)
    frames = m.channelize(re, im, n, hop, m.window_coefficients(win), keep)
    assert len(frames) == (len(t) - n) // hop + 1
    xi = np.array(re) + 1j * np.array(im)
    for f, p in enumerate(frames):
        ref = m.reference_powers(xi[f * hop:f * hop + n], win, keep)
        assert np.abs(p - ref).max() < 1e-4 * ref.max()
        assert np.argmax(p) == np.argmax(ref)
