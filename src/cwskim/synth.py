"""Synthetic band: many CW stations in complex baseband IQ, with known answers.

Each station has its own frequency, speed, keying quirks, fading and text.
White Gaussian noise is added so every station's SNR is exact. The truth
(call, frequency, speed, text, SNR) comes back with the samples, so the
skimmer can be scored without a radio or a recording.

SNR is given in a 500 Hz bandwidth, the way CW signals are usually quoted:
the station's key-down power over the noise power in 500 Hz.
"""
from __future__ import annotations

import dataclasses
import random
from typing import Iterator

import numpy as np

from . import morse

PREFIXES = ["K", "W", "N", "AA", "KB", "KD", "WA", "WB", "VE", "VA", "G", "M",
            "DL", "DK", "F", "EA", "I", "IK", "OH", "SM", "LA", "OK", "SP", "UA",
            "JA", "JH", "VK", "ZL", "PY", "LU", "ZS", "HA", "YO", "LZ", "S5", "9A",
            "EI", "ON", "PA", "OE", "HB9", "CT", "4X", "VU", "BV", "HL", "KH6", "KL7"]
SUFFIX_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def random_call(rng: random.Random) -> str:
    """A plausible callsign: prefix, digit, one to three letters."""
    pre = rng.choice(PREFIXES)
    if not pre[-1].isdigit():
        pre += str(rng.randint(0, 9))
    return pre + "".join(rng.choice(SUFFIX_LETTERS) for _ in range(rng.randint(1, 3)))


def random_message(rng: random.Random, call: str) -> str:
    """What a station sends: mostly CQs, sometimes an exchange."""
    style = rng.random()
    if style < 0.5:
        return f"CQ TEST {call} {call}"
    if style < 0.75:
        return f"CQ CQ DE {call} {call} K"
    if style < 0.9:
        return f"TU {call} TEST"
    return f"{random_call(rng)} 5NN {rng.randint(1, 40)} {call}"


@dataclasses.dataclass
class Station:
    call: str
    offset_hz: float              # from the band centre
    wpm: float
    snr_db: float                 # key-down power over noise in 500 Hz
    text: str                     # what it sends, once; it repeats with gaps
    jitter: float = 0.05          # random spread of each element, fraction of its length
    dah_ratio: float = 3.0        # dah length in dits (3 is perfect)
    rise_ms: float = 5.0          # raised-cosine key edges
    fade_hz: float = 0.0          # QSB rate; 0 for none
    fade_depth: float = 0.0       # 0..1: how far the level dips
    gap_s: float = 2.0            # silence between repeats
    start_s: float = 0.0          # first key-down

    def keying(self, fs: float, n: int, rng: np.random.Generator) -> np.ndarray:
        """Key-down envelope, 0..1, n samples long, the text repeated."""
        env = np.zeros(n)
        unit = morse.unit_seconds(self.wpm)
        t = self.start_s
        elements = morse.to_elements(self.text)
        while t < n / fs:
            for down, units in elements:
                if down and units == 3:
                    units = self.dah_ratio
                dur = units * unit * (1 + self.jitter * rng.standard_normal())
                dur = max(dur, 0.3 * unit)
                if down:
                    a, b = int(t * fs), min(int((t + dur) * fs), n)
                    if a < n:
                        env[a:b] = 1.0
                t += dur
            t += self.gap_s
        if self.rise_ms > 0:            # soften the edges: no key clicks
            k = max(1, int(self.rise_ms * 1e-3 * fs))
            w = np.sin(np.linspace(0, np.pi, k)) ** 2
            env = _smooth_keying(env, w / w.sum())
        if self.fade_hz > 0 and self.fade_depth > 0:
            tt = np.arange(n) / fs
            phase = rng.uniform(0, 2 * np.pi)
            env *= 1 - self.fade_depth * 0.5 * (1 + np.sin(2 * np.pi * self.fade_hz * tt + phase))
        return env

    def key_intervals(self, seconds: float, rng: np.random.Generator) -> np.ndarray:
        """Key-down times as rows of (start, end) seconds: keying()'s timing without
        the samples."""
        out = []
        unit = morse.unit_seconds(self.wpm)
        t = self.start_s
        elements = morse.to_elements(self.text)
        while t < seconds:
            for down, units in elements:
                if down and units == 3:
                    units = self.dah_ratio
                dur = max(units * unit * (1 + self.jitter * rng.standard_normal()), 0.3 * unit)
                if down and t < seconds:
                    out.append((t, min(t + dur, seconds)))
                t += dur
            t += self.gap_s
        return np.asarray(out, dtype=float).reshape(-1, 2)


def make_stations(n: int, span_hz: float, seed: int = 1, snr_db: tuple[float, float] = (0, 25),
                  wpm: tuple[float, float] = (16, 36), min_spacing_hz: float = 250) -> list[Station]:
    """n stations at random, spread over +-span_hz/2, at least min_spacing_hz apart."""
    rng = random.Random(seed)
    stations: list[Station] = []
    calls: set[str] = set()
    tries = 0
    while len(stations) < n and tries < 10000:
        tries += 1
        off = rng.uniform(-span_hz / 2, span_hz / 2)
        if any(abs(off - s.offset_hz) < min_spacing_hz for s in stations):
            continue
        call = random_call(rng)
        if call in calls:
            continue
        calls.add(call)
        fading = rng.random() < 0.3
        stations.append(Station(
            call=call, offset_hz=round(off, 1), wpm=round(rng.uniform(*wpm), 1),
            snr_db=round(rng.uniform(*snr_db), 1), text=random_message(rng, call),
            jitter=rng.uniform(0.0, 0.12), dah_ratio=rng.uniform(2.7, 3.6),
            fade_hz=rng.uniform(0.1, 0.5) if fading else 0.0,
            fade_depth=rng.uniform(0.3, 0.8) if fading else 0.0,
            gap_s=rng.uniform(0.5, 3.0), start_s=rng.uniform(0.0, 3.0)))
    return stations


def render(stations: list[Station], fs: float, seconds: float, seed: int = 1) -> np.ndarray:
    """Complex baseband IQ at fs: the stations plus unit-power white noise.

    Noise has power 1 across the full bandwidth fs, so its power in 500 Hz
    is 500 / fs; each station's amplitude is set from that.
    """
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    t = np.arange(n) / fs
    noise_500 = 500.0 / fs
    for s in stations:
        amp = np.sqrt(noise_500 * 10 ** (s.snr_db / 10))
        phase = rng.uniform(0, 2 * np.pi)
        env = s.keying(fs, n, rng)
        on = np.flatnonzero(env)                  # key-up adds nothing: skip it
        iq[on] += amp * env[on] * np.exp(1j * (2 * np.pi * s.offset_hz * t[on] + phase))
    return iq.astype(np.complex64)


def _smooth_keying(env: np.ndarray, v: np.ndarray) -> np.ndarray:
    """np.convolve(env, v, mode="same"), the same to the bit, for an envelope that is
    0 and 1 with few edges: away from the edges the result is a constant, so only the
    stretches near an edge (and the ends, which the convolution pads with zeros) are
    convolved. At 192 ksps that's a few times faster, which matters on a slow
    computer (cwskim bench renders a minute of a busy band)."""
    n, k = len(env), len(v)
    if n < 4 * k:
        return np.convolve(env, v, mode="same")
    off = (k - 1) // 2                            # out[i] = full[i + off]
    out = env * np.convolve(np.ones(k), v, mode="valid")[0]
    # out[i] sums env[i+off-k+1 .. i+off]: not constant when an edge falls inside
    d = np.flatnonzero(np.diff(env)) + 1
    a = np.clip(d - off, 0, n)
    b = np.clip(d - off + k - 1, 0, n)
    spans: list[list[int]] = []
    for x, y in zip(a.tolist(), b.tolist()):
        if y <= x:
            continue
        if spans and x <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], y)
        else:
            spans.append([x, y])
    for x, y in spans + [[0, k], [n - k, n]]:
        if x >= k and y <= n - k:
            out[x:y] = np.convolve(env[x + off - k + 1: y + off], v, mode="valid")
        else:
            lo = max(0, x + off - k + 1)
            full = np.convolve(env[lo: min(n, y + off)], v, mode="full")
            out[x:y] = full[np.arange(x, y) + off - lo]
    return out


def write_iq_wav(path: str, iq: np.ndarray, fs: int, peak: float | None = None) -> None:
    """Two-channel 16-bit WAV, I left and Q right (the usual SDR recording format)."""
    import wave
    peak = peak or float(np.max(np.abs(np.concatenate([iq.real, iq.imag])))) or 1.0
    scale = 32767 / peak
    data = np.empty(2 * len(iq), dtype=np.int16)
    data[0::2] = np.clip(np.round(iq.real * scale), -32767, 32767)
    data[1::2] = np.clip(np.round(iq.imag * scale), -32767, 32767)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(int(fs))
        w.writeframes(data.tobytes())


def render_blocks(stations: list[Station], fs: float, seconds: float, seed: int = 1,
                  block_s: float = 0.1) -> Iterator[np.ndarray]:
    """The same kind of band as render(), a block at a time, so a long or wide band
    never has to fit in memory: render() needs about 60 bytes a sample at once
    (700 MB for a minute at 192 ksps), more than a small board has to spare. Not the
    same samples as render() for the same seed."""
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    noise_500 = 500.0 / fs
    plans = []
    for st in stations:
        iv = np.round(st.key_intervals(seconds, rng) * fs).astype(np.int64)
        k = max(1, int(st.rise_ms * 1e-3 * fs)) if st.rise_ms > 0 else 1
        w = np.sin(np.linspace(0, np.pi, k)) ** 2 if k > 1 else np.ones(1)
        # Smoothing a key-down interval [a, b) with the raised cosine gives
        # ramp(i - a) - ramp(i - b): the ramp is the window's running sum.
        ramp = np.concatenate([[0.0], np.cumsum(w / w.sum())])
        plans.append(dict(st=st, amp=np.sqrt(noise_500 * 10 ** (st.snr_db / 10)), iv=iv, k=k, ramp=ramp,
                          phase=rng.uniform(0, 2 * np.pi), fade=rng.uniform(0, 2 * np.pi)))
    m = max(1, int(block_s * fs))
    for s0 in range(0, n, m):
        s1 = min(n, s0 + m)
        iq = (rng.standard_normal(s1 - s0) + 1j * rng.standard_normal(s1 - s0)) / np.sqrt(2)
        t = np.arange(s0, s1) / fs
        for p in plans:
            st, k, ramp, iv = p["st"], p["k"], p["ramp"], p["iv"]
            off = (k - 1) // 2
            # intervals whose smoothed shape reaches into [s0, s1)
            lo = np.searchsorted(iv[:, 1], s0 + off - k + 1, side="left") if len(iv) else 0
            hi = np.searchsorted(iv[:, 0], s1 + off, side="left") if len(iv) else 0
            if hi <= lo:
                continue
            env = np.zeros(s1 - s0)
            for a, b in iv[lo:hi]:
                i0, i1 = max(s0, a - off), min(s1, b - off + k)
                x = np.arange(i0, i1) + off
                env[i0 - s0:i1 - s0] += ramp[np.clip(x - a + 1, 0, k)] - ramp[np.clip(x - b + 1, 0, k)]
            if st.fade_hz > 0 and st.fade_depth > 0:
                env *= 1 - st.fade_depth * 0.5 * (1 + np.sin(2 * np.pi * st.fade_hz * t + p["fade"]))
            on = np.flatnonzero(env)
            iq[on] += p["amp"] * env[on] * np.exp(1j * (2 * np.pi * st.offset_hz * t[on] + p["phase"]))
        yield iq.astype(np.complex64)
