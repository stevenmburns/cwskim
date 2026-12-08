"""Score a recording against the Reverse Beacon Network.

RBN publishes every spot its skimmers made, a zip per day:
https://data.reversebeacon.net/rbn_history/YYYYMMDD.zip . Over the same minutes
and the same stretch of band as a recording, the calls RBN heard are a good
(not perfect) answer key: RBN hears from many places, so it has stations this
antenna can't hear, and it misses some that this one can.

For each of our spots: confirmed (RBN has the call within SPOT_HZ), a likely
miscopy (one or two characters from a call RBN has there), or not on RBN.

For each call RBN heard that we didn't spot, why, from what the skimmer did
near its frequency around the times RBN heard it:
  no channel      nothing opened there: too weak here, or not heard at all
  garbled         a channel decoded text there, but not the call
                  (the closest word is shown)
  copied          the call is in the decoded text, but the spot rules held it
                  back (copied once, not in a CQ...)
"""
from __future__ import annotations

import csv
import dataclasses
import io
import os
import re
import zipfile
from collections import defaultdict

import numpy as np

from .evaluate import edit_distance
from .skimmer import Skimmer

URL = "https://data.reversebeacon.net/rbn_history/{date}.zip"
SPOT_HZ = 300.0         # our spot and RBN's agree on frequency within this
NEAR_HZ = 150.0         # channels this close to RBN's frequency count as listening to it
AROUND_S = 120.0        # text this long before RBN's first report and after its last counts


@dataclasses.dataclass
class Heard:
    """One call in RBN's spots over the recording."""
    call: str
    freqs_khz: list = dataclasses.field(default_factory=list)
    times: list = dataclasses.field(default_factory=list)       # Unix time of each report
    skimmers: set = dataclasses.field(default_factory=set)
    best_db: int = -99

    @property
    def khz(self) -> float:
        return float(np.median(self.freqs_khz))


def rbn_rows(path: str) -> list[dict]:
    """The rows of an RBN day file, zipped (as downloaded) or not."""
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith(".csv"))
            with z.open(name) as f:
                return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace")))
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def _unix(stamp: str) -> float:
    import calendar
    import time
    return float(calendar.timegm(time.strptime(stamp, "%Y-%m-%d %H:%M:%S")))


def heard(rows: list[dict], sk: Skimmer, t0: float, t1: float) -> dict[str, Heard]:
    """CW calls RBN spotted (CQ or DX, not beacons) between t0 and t1, at frequencies
    this skimmer looks at: inside the receiver's usable band, outside the digital
    windows it skips."""
    out: dict[str, Heard] = {}
    for r in rows:
        if r.get("tx_mode") != "CW" or r.get("mode") not in ("CQ", "DX"):
            continue
        try:
            khz, t = float(r["freq"]), _unix(r["date"])
        except (KeyError, ValueError):
            continue
        if not t0 <= t <= t1:
            continue
        k = sk.stft.offset_to_bin(khz * 1e3 - sk.center_hz)
        if not 0 <= k < sk.stft.n or not sk.allowed[k]:
            continue
        h = out.setdefault(r["dx"], Heard(r["dx"]))
        h.freqs_khz.append(khz)
        h.times.append(t)
        h.skimmers.add(r["callsign"])
        try:
            h.best_db = max(h.best_db, int(r["db"]))
        except ValueError:
            pass
    return out


class Transcript:
    """Every piece of text each channel decoded, with when and where: give it to the
    Skimmer as on_text."""

    def __init__(self, sk: Skimmer):
        self.sk = sk
        self.pieces: list[tuple[float, float, str]] = []     # (Unix time, Hz, text)

    def __call__(self, ch, text: str) -> None:
        if not ch.junk:
            self.pieces.append((self.sk.start_time + self.sk.now, self.sk.center_hz + ch.offset_hz, text))

    def near(self, hz: float, t0: float, t1: float) -> str:
        return "".join(x for t, f, x in self.pieces if abs(f - hz) <= NEAR_HZ and t0 <= t <= t1)


def closest_word(call: str, text: str) -> tuple[int, str]:
    """The word (or two adjacent words run together) in text nearest the call."""
    words = text.split()
    cands = words + [a + b for a, b in zip(words, words[1:])]
    best = (99, 99, "")
    for w in cands:
        if abs(len(w) - len(call)) <= 2:          # ties: the one the call's length
            best = min(best, (edit_distance(call, w), abs(len(w) - len(call)), w))
    return best[0], best[2]


def miscopy_of(call: str, khz: float, rbn: dict[str, Heard]) -> str:
    """An RBN call near this frequency within one or two characters of call, else ''."""
    best = (99, "")
    for h in rbn.values():
        if h.call != call and abs(h.khz - khz) * 1e3 <= SPOT_HZ:
            d = edit_distance(call, h.call)
            if d <= (2 if len(h.call) >= 5 else 1):
                best = min(best, (d, h.call))
    return best[1]


@dataclasses.dataclass
class Score:
    name: str
    t0: float
    t1: float
    spots: list            # (Spot, verdict, detail)
    misses: list           # (Heard, reason, detail)
    rbn: dict

    def counts(self) -> dict:
        c = defaultdict(int)
        for _, v, _ in self.spots:
            c["spot " + v] += 1
        for _, r, _ in self.misses:
            c["miss " + r] += 1
        c["rbn calls"] = len(self.rbn)
        c["spotted rbn calls"] = len(self.rbn) - len(self.misses)
        return dict(c)


def score(sk: Skimmer, transcript: Transcript, rows: list[dict], name: str = "") -> Score:
    t0, t1 = sk.start_time, sk.start_time + sk.now
    rbn = heard(rows, sk, t0, t1)
    spots = []
    for sp in sk.spots:
        khz = sp.freq_hz / 1e3
        h = rbn.get(sp.call)
        if h and abs(h.khz - khz) * 1e3 <= SPOT_HZ:
            spots.append((sp, "confirmed", f"RBN {h.khz:.1f}, {len(h.times)} reports from {len(h.skimmers)} skimmers"))
        elif other := miscopy_of(sp.call, khz, rbn):
            spots.append((sp, "miscopy?", f"RBN has {other} here"))
        elif h:
            spots.append((sp, "elsewhere", f"RBN has it at {h.khz:.1f}"))
        else:
            spots.append((sp, "not on RBN", ""))
    misses = []
    for h in sorted(rbn.values(), key=lambda h: h.khz):
        if any(sp.call == h.call and abs(sp.freq_hz / 1e3 - h.khz) * 1e3 <= SPOT_HZ for sp in sk.spots):
            continue
        text = transcript.near(h.khz * 1e3, min(h.times) - AROUND_S, max(h.times) + AROUND_S)
        if not text.strip():
            misses.append((h, "no channel", ""))
        elif h.call in text.split() or h.call in re.sub(r"\s+", "", text):
            misses.append((h, "copied", "in the text, not spotted"))
        else:
            d, w = closest_word(h.call, text)
            tail = " ".join(text.split())[-40:]
            misses.append((h, "garbled", f"closest {w!r}" if d <= 2 else f"…{tail}"))
    return Score(name, t0, t1, spots, misses, rbn)


def report(s: Score) -> str:
    import time
    hhmm = lambda t: time.strftime("%H:%M:%S", time.gmtime(t))   # noqa: E731
    lines = [f"== {s.name}: {hhmm(s.t0)}-{hhmm(s.t1)} UTC; RBN heard {len(s.rbn)} CW calls where this skims",
             "", f"Our spots ({len(s.spots)}):"]
    for sp, verdict, detail in sorted(s.spots, key=lambda x: x[0].freq_hz):
        lines.append(f"  {sp.call:<10} {sp.freq_hz / 1e3:9.1f}  {sp.snr_db:3.0f} dB {sp.wpm:3.0f} WPM  "
                     f"{verdict:<11} {detail}")
    lines += ["", f"On RBN, not spotted here ({len(s.misses)}):"]
    for h, reason, detail in s.misses:
        lines.append(f"  {h.call:<10} {h.khz:9.1f}  {len(h.times):3} reports {len(h.skimmers):2} skimmers "
                     f"best {h.best_db:2} dB  {reason:<10} {detail}")
    c = s.counts()
    lines += ["", summary_line(c)]
    return "\n".join(lines)


def summary_line(c: dict) -> str:
    spots = sum(v for k, v in c.items() if k.startswith("spot "))
    misses = ", ".join(f"{k[5:]} {v}" for k, v in sorted(c.items()) if k.startswith("miss "))
    pct = 100 * c.get("spotted rbn calls", 0) / c["rbn calls"] if c.get("rbn calls") else 0
    return (f"{c.get('spot confirmed', 0)}/{spots} spots confirmed, {c.get('spot miscopy?', 0)} likely miscopies, "
            f"{c.get('spot elsewhere', 0)} at another frequency, {c.get('spot not on RBN', 0)} not on RBN; "
            f"spotted {c.get('spotted rbn calls', 0)} of {c.get('rbn calls', 0)} RBN calls ({pct:.0f}%)"
            + (f"; missed: {misses}" if misses else ""))


def rbn_file_for(wav: str, start: float) -> str | None:
    """RBN's file for the day a recording started, if it's next to the recording or here."""
    import time
    date = time.strftime("%Y%m%d", time.gmtime(start))
    for d in (os.path.dirname(os.path.abspath(wav)), os.getcwd()):
        for ext in (".zip", ".csv"):
            p = os.path.join(d, date + ext)
            if os.path.exists(p):
                return p
    return None
