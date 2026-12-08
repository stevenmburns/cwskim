"""Decode a whole channel at once, as a yardstick for the online decoder.

The live decoder (decoder.py) decides each frame with under a dit of lookahead,
and estimates level, speed and word spacing from the past only. This one sees
the whole envelope first:

1. Overs. A rough key state (centred levels) splits the stream into overs:
   stretches of keying separated by a second or more of silence. One over is
   usually one station, so each gets its own level and speed.
2. Per over, a few passes: smooth and key the envelope with the current dit
   estimate, using levels from centred windows (the element's own peak, from
   both sides; the over's 95th percentile), then re-estimate the dit from all
   the over's marks (Otsu on log length, as online). Repeat until it settles.
3. Spacing. Character and word gaps are split from all of the over's gaps
   together, by the same rule as online.

Same thresholds, glitch rule and Morse table as decoder.py, so the difference
in copy is what being online costs, not a different decoder.
"""
from __future__ import annotations

import numpy as np

from . import morse
from .decoder import FLOOR, FLOOR_NOISE, LOCAL_DITS, RAYLEIGH_MEAN, SMOOTH_DITS, thresholds

QUIET_S = 1.0          # silence that separates overs
MIN_SNR = 2.6          # as CwDecoder: key-down amplitude over mean noise amplitude


def _centred_mean(x: np.ndarray, n: int) -> np.ndarray:
    n = max(1, int(n))
    if n == 1:
        return x.copy()
    pad = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    c = np.cumsum(np.concatenate([[0.0], pad]))
    return ((c[n:] - c[:-n]) / n).astype(np.float32)


def _centred_max(x: np.ndarray, n: int) -> np.ndarray:
    n = max(1, int(n))
    pad = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(pad, n).max(axis=1)


def _runs(state: np.ndarray) -> list[list[int]]:
    """[[state, length], ...]"""
    if not len(state):
        return []
    edges = np.flatnonzero(np.diff(state)) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [len(state)]])
    return [[int(state[s]), int(e - s)] for s, e in zip(starts, ends)]


def _merge_glitches(runs: list[list[int]], dit: float) -> list[list[int]]:
    out: list[list[int]] = []
    for r in runs:
        out.append(list(r))
        while len(out) >= 3 and out[-2][1] < 0.33 * dit and out[-3][0] == out[-1][0]:
            a, b, c = out[-3:]
            out[-3:] = [[a[0], a[1] + b[1] + c[1]]]
    return out


def _hysteresis(sm: np.ndarray, hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    code = np.where(sm > hi, 1, np.where(sm < lo, 0, -1))
    idx = np.where(code >= 0, np.arange(len(code)), -1)
    np.maximum.accumulate(idx, out=idx)
    return np.where(idx >= 0, code[np.maximum(idx, 0)], 0).astype(np.int8)


def _otsu_dit(marks: list[float], dit: float, fr: float) -> float:
    """The online speed rule, on all the marks at once. Keeps `dit` if the marks
    don't split into dits and dahs."""
    if len(marks) < 4:
        return dit
    d = np.log(np.sort(np.asarray(marks, dtype=float)))
    best, split = -1.0, 0
    for i in range(1, len(d)):
        between = i * (len(d) - i) * (d[:i].mean() - d[i:].mean()) ** 2
        if between > best:
            best, split = between, i
    short, long_ = np.exp(d[:split].mean()), np.exp(d[split:].mean())
    if not 2.0 <= long_ / short <= 4.5:
        return dit
    n1, n2 = split, len(d) - split
    est = (short * n1 + long_ / 3 * n2) / (n1 + n2)
    lo, hi = fr * 1.2 / 55, fr * 1.2 / 8
    if not lo < est < hi:              # noise and fading fragments, not a speed
        return dit
    return float(est)


def _word_dits(gaps: list[float]) -> float:
    """The online word-gap rule (CwDecoder._update_spacing), on all gaps at once."""
    g = [x for x in gaps if x < 25]
    if len(g) < 8:
        return 5.0
    d = np.log(np.sort(np.asarray(g)))
    best, split = -1.0, 0
    for i in range(2, len(d) - 1):
        between = i * (len(d) - i) * (d[:i].mean() - d[i:].mean()) ** 2
        if between > best:
            best, split = between, i
    if not split:
        return 5.0
    char, word = np.exp(d[:split].mean()), np.exp(d[split:].mean())
    if word / char >= 1.8:
        return float(np.clip(min(np.sqrt(char * word), 1.75 * char), 4.0, 14.0))
    if char > 5.5:
        return float(np.clip(1.6 * char, 5.0, 14.0))
    return 5.0


def _level(amp: np.ndarray, fr: float, window_s: float = 6.0) -> np.ndarray:
    """95th percentile over a centred window, frame by frame (from one value a
    second): the key-down level, local in time like the online decoder's, so a
    station keyed for part of a recording isn't measured against all of it."""
    step = max(1, int(fr))
    half = int(window_s * fr / 2)
    centres = np.arange(0, len(amp), step)
    vals = [np.percentile(amp[max(0, c - half): c + half + 1], 95) for c in centres]
    return np.interp(np.arange(len(amp)), centres, vals).astype(np.float32)


def _key(amp: np.ndarray, noise: float, dit: float, level) -> np.ndarray:
    span = max(1, int(round(SMOOTH_DITS * dit)))
    sm = _centred_mean(amp, span)
    w = max(2, int(round(LOCAL_DITS * dit)))
    local = _centred_max(sm, w + span)
    local = np.maximum(local, np.maximum(FLOOR * level, np.maximum(np.minimum(0.45 * level, FLOOR_NOISE * noise), 3.2 * noise)))
    hi, lo = thresholds(local, noise)
    return _hysteresis(sm, hi, lo)


def overs(amp: np.ndarray, noise: float, fr: float) -> list[tuple[int, int]]:
    """(start, end) frames of stretches of keying separated by QUIET_S of silence."""
    if not len(amp):
        return []
    level = _level(amp, fr)
    state = _key(amp, noise, fr * 1.2 / 22, level) & (level > MIN_SNR * noise)
    on = np.flatnonzero(state)
    if not len(on):
        return []
    quiet = int(QUIET_S * fr)
    breaks = np.flatnonzero(np.diff(on) > quiet)
    starts = np.concatenate([[on[0]], on[breaks + 1]])
    ends = np.concatenate([on[breaks], [on[-1]]]) + 1
    pad = int(0.2 * fr)
    return [(max(0, int(s) - pad), min(len(amp), int(e) + pad)) for s, e in zip(starts, ends)]


def decode_over(amp: np.ndarray, noise: float, fr: float, wpm: float | None = None,
                passes: int = 4) -> tuple[str, float]:
    """Decode one over; return (text, wpm). With `wpm`, use that speed (an oracle)."""
    level = float(np.percentile(amp, 95))
    if level <= MIN_SNR * noise:
        return "", 0.0
    dit = fr * 1.2 / (wpm or 22.0)
    for _ in range(1 if wpm else passes):
        runs = _merge_glitches(_runs(_key(amp, noise, dit, level)), dit)
        marks = [float(n) for s, n in runs if s == 1 and n >= 0.33 * dit]
        if not wpm:
            new = _otsu_dit(marks, dit, fr)
            if abs(new - dit) < 0.02 * dit:
                dit = new
                break
            dit = new
    runs = _merge_glitches(_runs(_key(amp, noise, dit, level)), dit)
    gaps = [n / dit for s, n in runs[1:-1] if s == 0 and n >= 2 * dit]
    word = _word_dits(gaps)
    out, symbol = [], ""
    for s, n in runs:
        if s == 1:
            if n >= 0.33 * dit:
                symbol += "." if n < 2 * dit else "-"
            continue
        if n >= 2 * dit and symbol:
            out.append(morse.decode_symbol(symbol) if len(symbol) <= 8 else morse.UNKNOWN)
            symbol = ""
            if n >= word * dit:
                out.append(" ")
    if symbol:
        out.append(morse.decode_symbol(symbol) if len(symbol) <= 8 else morse.UNKNOWN)
    return "".join(out).strip(), fr * 1.2 / dit


def decode(amp: np.ndarray, noise_rms: float, fr: float, wpm: float | None = None) -> list[tuple[float, str, float]]:
    """Decode a whole channel envelope: [(start_s, text, wpm)] per over."""
    amp = np.asarray(amp, dtype=np.float32)
    noise = RAYLEIGH_MEAN * noise_rms
    result = []
    for s, e in overs(amp, noise, fr):
        text, w = decode_over(amp[s:e], noise, fr, wpm)
        if text:
            result.append((s / fr, text, w))
    return result


def text_of(result: list[tuple[float, str, float]]) -> str:
    return " ".join(t for _, t, _ in result)
