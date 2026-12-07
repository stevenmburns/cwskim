"""Score the skimmer against a synthetic band whose answers are known.

For every station: was it found, how much of its text was decoded right
(character error rate), and was its call spotted. For every spot: was it a
real station at the right frequency (busted calls count against precision).
`sweep` repeats this across SNRs to show where decoding falls off.
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np

from . import synth
from .skimmer import Skimmer


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance, one row at a time."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def best_window_cer(truth: str, decoded: str) -> float:
    """Character error rate of the decoded text against the station's repeating message.

    The decoder starts and stops part-way through a repeat, so compare with
    the truth repeated and trimmed to the decoded length, at the best start.
    """
    dec = " ".join(decoded.split())
    if not dec:
        return 1.0
    unit = " ".join(truth.split()) + " "
    rep = unit * (len(dec) // len(unit) + 3)
    best = len(dec)
    for start in range(len(unit)):
        ref = rep[start:start + len(dec)]
        best = min(best, edit_distance(ref, dec))
    return best / len(dec)


@dataclasses.dataclass
class Result:
    stations: int
    found: int
    spotted: int              # stations calling CQ whose call was spotted correctly
    cq_stations: int
    spots: int
    good_spots: int
    mean_cer: float           # over found stations
    cpu_s: float
    seconds: float
    rows: list[dict]
    skimmer: Skimmer | None = None

    @property
    def precision(self) -> float:
        return self.good_spots / self.spots if self.spots else 1.0

    @property
    def recall(self) -> float:
        return self.spotted / self.cq_stations if self.cq_stations else 1.0

    def summary(self) -> str:
        return (f"{self.found}/{self.stations} stations found, mean character error {100 * self.mean_cer:.1f}%; "
                f"{self.spotted}/{self.cq_stations} CQing stations spotted, "
                f"{self.good_spots}/{self.spots} spots correct; "
                f"{self.cpu_s:.1f} s CPU for {self.seconds:.0f} s of signal")


def is_cq(text: str) -> bool:
    words = text.split()
    return words[0] in ("CQ", "TU") if words else False


def run(stations: list[synth.Station], fs: float = 48000, seconds: float = 60, seed: int = 1,
        block_s: float = 0.1, **skimmer_args) -> Result:
    iq = synth.render(stations, fs, seconds, seed)
    sk = Skimmer(fs, 0.0, start_time=0.0, **skimmer_args)
    block = int(block_s * fs)
    t0 = time.process_time()
    for i in range(0, len(iq), block):
        sk.process(iq[i:i + block])
    cpu = time.process_time() - t0
    tol = 1.5 * sk.stft.bin_hz
    rows, cers = [], []
    for s in stations:
        ch = min(sk.channels.values(), key=lambda c: abs(c.offset_hz - s.offset_hz), default=None)
        found = ch is not None and abs(ch.offset_hz - s.offset_hz) <= tol
        cer = best_window_cer(s.text, ch.text) if found else 1.0
        if found:
            cers.append(cer)
        spotted = any(sp.call == s.call and abs(sp.freq_hz - s.offset_hz) <= tol for sp in sk.spots)
        rows.append(dict(call=s.call, offset_hz=s.offset_hz, snr_db=s.snr_db, wpm=s.wpm, found=found,
                         cer=cer, spotted=spotted, cq=is_cq(s.text),
                         decoded=ch.text.strip()[-80:] if found else ""))
    truth = {(s.call, s.offset_hz) for s in stations}
    good = sum(any(sp.call == c and abs(sp.freq_hz - f) <= tol for c, f in truth) for sp in sk.spots)
    return Result(stations=len(stations), found=sum(r["found"] for r in rows),
                  spotted=sum(r["spotted"] for r in rows if r["cq"]),
                  cq_stations=sum(r["cq"] for r in rows), spots=len(sk.spots), good_spots=good,
                  mean_cer=float(np.mean(cers)) if cers else 1.0, cpu_s=cpu, seconds=seconds, rows=rows,
                  skimmer=sk)


def sweep(snrs: list[float], n: int = 12, fs: float = 48000, seconds: float = 45, trials: int = 3) -> list[tuple]:
    """Decode quality at fixed SNRs: (snr, found %, mean CER %, CQ recall %, spot precision %)."""
    out = []
    for snr in snrs:
        found = cer = rec = prec = 0.0
        for t in range(trials):
            st = synth.make_stations(n, 0.4 * fs, seed=100 + t, snr_db=(snr, snr))
            r = run(st, fs, seconds, seed=200 + t)
            found += r.found / r.stations
            cer += r.mean_cer
            rec += r.recall
            prec += r.precision
        out.append((snr, 100 * found / trials, 100 * cer / trials, 100 * rec / trials, 100 * prec / trials))
    return out
