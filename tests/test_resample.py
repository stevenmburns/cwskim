import numpy as np
import pytest

from cwskim.resample import Decimator2, halfband

FS = 192000.0


def _tone(f, n, fs=FS, phase=0.3):
    return np.exp(1j * (2 * np.pi * f * np.arange(n) / fs + phase)).astype(np.complex64)


def _level_db(y, f, fs):
    """Amplitude of the complex tone at f in y, in dB (Hann-weighted projection)."""
    w = np.hanning(len(y))
    ref = np.exp(-2j * np.pi * f * np.arange(len(y)) / fs)
    return 20 * np.log10(abs(np.sum(y * ref * w)) / w.sum())


def _gain_db(f_in, f_out=None, n=1 << 15, **kw):
    d = Decimator2(FS, **kw)
    y = d.process(_tone(f_in, n))[200:]          # past the start-up transient
    return _level_db(y, f_in if f_out is None else f_out, d.fs_out)


def test_taps_are_a_half_band():
    h = halfband()
    c = (len(h) - 1) // 2
    assert len(h) == 71 and np.allclose(h, h[::-1])
    assert h[c] == pytest.approx(0.5)
    assert np.all(h[c + 2::2] == 0) and np.count_nonzero(h) == 37


def test_passband_is_flat_to_40_khz():
    offsets = np.arange(-40000, 40001, 2500)
    g = np.array([_gain_db(f) for f in offsets])
    print(f"\npassband ripple over +/-40 kHz: {g.min():+.4f} .. {g.max():+.4f} dB")
    assert np.all(np.abs(g) < 0.1)


def test_what_folds_into_40_khz_is_80_db_down():
    # Input tones from 56 to 96 kHz fold to (f - 96 kHz) at the output, all
    # inside +/-40 kHz; and the mirror on the negative side.
    worst = -np.inf
    for f in np.r_[np.arange(56000, 96001, 4000), -np.arange(56000, 96001, 4000)]:
        alias = f - np.sign(f) * 96000
        worst = max(worst, _gain_db(f, f_out=alias))
    print(f"\nworst alias into +/-40 kHz: {worst:.1f} dB")
    assert worst < -80


def test_blocks_of_any_size_give_the_same_output():
    rng = np.random.default_rng(1)
    n = 20011
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    whole = Decimator2(FS, shift_hz=-7300).process(x)
    d = Decimator2(FS, shift_hz=-7300)
    parts, i = [], 0
    for size in [1, 2, 3, 70, 71, 1, 1000, 5, 4097, 0, 13]:
        parts.append(d.process(x[i:i + size]))
        i += size
    while i < n:
        size = int(rng.integers(1, 3000))
        parts.append(d.process(x[i:i + size]))
        i += size
    pieces = np.concatenate(parts)
    assert len(whole) == len(pieces) == (n + 1) // 2
    assert np.max(np.abs(pieces - whole)) < 1e-5


def test_shift_moves_the_band():
    # A station 10 kHz below the recording's centre comes out at DC after a +10 kHz shift.
    d = Decimator2(FS, shift_hz=10000)
    y = d.process(_tone(-10000, 1 << 14))[200:]
    assert _level_db(y, 0, d.fs_out) == pytest.approx(0, abs=0.01)
    assert _level_db(y, -10000, d.fs_out) < -60
    # ...and a tone at +35 kHz moves to +45 kHz, into the filter's transition band.
    assert -3 < _gain_db(35000, f_out=45000, shift_hz=10000) < -0.5
    assert _gain_db(35000, f_out=35000, shift_hz=10000) < -60


def test_shift_phase_runs_on_across_calls():
    x = np.ones(5001, dtype=np.complex64)
    a = Decimator2(FS, shift_hz=1234.5)
    whole = a.process(x)
    b = Decimator2(FS, shift_hz=1234.5)
    split = np.concatenate([b.process(x[:777]), b.process(x[777:])])
    assert np.max(np.abs(whole - split)) < 1e-5


def test_group_delay():
    d = Decimator2(FS)
    print(f"\ngroup delay: {d.delay_in} input samples = {1e6 * d.delay_s:.0f} us "
          f"= {d.delay_in / 2} output samples")
    assert d.delay_in == 35
    # An impulse at input 2m comes out at its peak delay_in input samples later
    # (the half sample falls between outputs; check both neighbours share it).
    x = np.zeros(400, dtype=np.complex64)
    x[100] = 1
    y = np.abs(d.process(x))
    k = (100 + d.delay_in) / 2
    assert y[int(k)] == pytest.approx(y[int(k) + 1]) and y.argmax() in (int(k), int(k) + 1)
    # A tone's phase lag matches the same delay.
    f = 12345.0
    dd = Decimator2(FS)
    y = dd.process(_tone(f, 8000, phase=0.0))[1000:2000]
    m = np.arange(1000, 2000)
    expect = np.exp(1j * 2 * np.pi * f * (2 * m - dd.delay_in) / FS)
    assert np.max(np.abs(y - expect)) < 1e-3
