"""Score a recording against the Reverse Beacon Network.

RBN publishes every spot its skimmers made, a zip per day:
https://data.reversebeacon.net/rbn_history/YYYYMMDD.zip . Over the same minutes
and the same stretch of band as a recording, the calls RBN heard are a good
(not perfect) answer key: RBN hears from many places, so it has stations this
antenna can't hear, and it misses some that this one can.

RBN's spots are grouped into stations: one call on one frequency (a call heard
on two frequencies is two stations: one operator moving, or two operators of a
special-event call). Two kinds are set apart and not counted as misses:
  busts       a call one or two characters from a much better-reported call
              on the same frequency (KI5O beside KI5OEZ): RBN's own miscopies
  one skimmer heard by a single RBN skimmer only, so too uncertain to score

For each of our spots: confirmed (RBN has the call within SPOT_HZ), a likely
miscopy (a character or two from a call RBN has there), elsewhere (RBN has the
call, on another frequency), or not on RBN.

For each station RBN heard that we didn't spot, why, from what the skimmer did
near its frequency around the times RBN heard it:
  no channel      nothing opened there: too weak here, or not heard at all
  garbled         a channel decoded text there, but not the call
                  (the closest word is shown, if one is close)
  copied          the call is in the decoded text, but the spot rules held it
                  back (copied once, not in a CQ...)
  copied, junk    the call is in text from a channel judged not to be CW
"""
from __future__ import annotations

import csv
import dataclasses
import io
import os
import zipfile
from collections import defaultdict

import numpy as np

from .evaluate import edit_distance
from .skimmer import Skimmer

URL = "https://data.reversebeacon.net/rbn_history/{date}.zip"
SPOT_HZ = 300.0         # our spot and RBN's agree on frequency within this
NEAR_HZ = 150.0         # channels this close to RBN's frequency count as listening to it
AROUND_S = 120.0        # text this long before RBN's first report and after its last counts
BUST_RATIO = 2          # a bust has at most 1/BUST_RATIO the skimmers of the call it resembles


@dataclasses.dataclass
class Heard:
    """One station in RBN's spots over the recording: a call on one frequency."""
    call: str
    freqs_khz: list = dataclasses.field(default_factory=list)
    times: list = dataclasses.field(default_factory=list)       # Unix time of each report
    skimmers: set = dataclasses.field(default_factory=set)
    best_db: int = -99

    @property
    def khz(self) -> float:
        return float(np.median(self.freqs_khz))

    def add(self, khz: float, t: float, skimmer: str, db: str) -> None:
        self.freqs_khz.append(khz)
        self.times.append(t)
        self.skimmers.add(skimmer)
        try:
            self.best_db = max(self.best_db, int(db))
        except ValueError:
            pass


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


def heard(rows: list[dict], sk: Skimmer, t0: float, t1: float) -> list[Heard]:
    """The stations RBN spotted in CW (CQ or DX spots, not beacons) between t0 and
    t1, at frequencies this skimmer looks at: inside the receiver's usable band,
    outside the digital windows it skips. A call's reports more than SPOT_HZ apart
    are separate stations."""
    by_call: dict[str, list] = defaultdict(list)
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
        by_call[r["dx"]].append((khz, t, r["callsign"], r.get("db", "")))
    out = []
    for call, reps in by_call.items():
        reps.sort()
        h = None
        for khz, t, skimmer, db in reps:
            if h is None or (khz - h.freqs_khz[-1]) * 1e3 > SPOT_HZ:
                h = Heard(call)
                out.append(h)
            h.add(khz, t, skimmer, db)
    return out


def _close(a: str, b: str) -> int | None:
    """Edit distance if a and b are near enough to be one call miscopied: one
    character for calls of up to five, two for longer ones; else None."""
    d = edit_distance(a, b)
    return d if d <= (2 if min(len(a), len(b)) >= 6 else 1) else None


def _bust_of(a: str, b: str) -> bool:
    """a could be b miscopied: close to it, or b cut short by up to two characters."""
    return _close(a, b) is not None or (b.startswith(a) and len(b) - len(a) <= 2 and len(a) >= 3)


def split_busts(stations: list[Heard]) -> tuple[list[Heard], list[tuple[Heard, Heard]]]:
    """(stations, [(bust, the station it's a bust of)]): a station is a bust when a
    call a character or two away (or the start of it, cut short), on the same
    frequency, has BUST_RATIO times as many skimmers."""
    keep, busts = [], []
    for h in stations:
        rival = max((g for g in stations
                     if g is not h and abs(g.khz - h.khz) * 1e3 <= SPOT_HZ
                     and len(g.skimmers) >= BUST_RATIO * len(h.skimmers) and _bust_of(h.call, g.call)),
                    key=lambda g: len(g.skimmers), default=None)
        if rival is not None:
            busts.append((h, rival))
        else:
            keep.append(h)
    return keep, busts


class Transcript:
    """Every piece of text each channel decoded, with when and where: give it to the
    Skimmer as on_text."""

    def __init__(self, sk: Skimmer):
        self.sk = sk
        self.pieces: list[tuple[float, float, str, bool]] = []     # (Unix time, Hz, text, junk)

    def __call__(self, ch, text: str) -> None:
        self.pieces.append((self.sk.start_time + self.sk.now, self.sk.center_hz + ch.offset_hz, text, ch.junk))

    def near(self, hz: float, t0: float, t1: float, junk: bool = False) -> str:
        """Text decoded within NEAR_HZ of hz between t0 and t1; with junk, also from
        channels judged not to be CW."""
        return "".join(x for t, f, x, j in self.pieces
                       if abs(f - hz) <= NEAR_HZ and t0 <= t <= t1 and (junk or not j))


GLUE_BEFORE = ("DE", "=")                     # what the decoder runs into a call ahead of it
GLUE_AFTER = ("DE", "K", "TU", "5NN", "599", "/", "=")


def copied(call: str, text: str, longer: set[str]) -> bool:
    """The call in the text: as a word; as consecutive words run together (the
    decoder splits calls at long gaps: "K 0 H H B"); or inside a word, glued to
    DE, =, K, TU, 5NN or a / ahead of or after it ("=N5NLPDEWA5ZEG", "DEN5NLP",
    "VP2V/EE"). Not as the start of a longer call that RBN has or we spotted
    (K9UC in "K 9 UC X"), and not when a lone character after it makes it nearly
    one ("K 9U C U K" is K9UCX with the X garbled)."""
    words = text.split()
    others = {c for c in longer if len(c) > len(call)}
    longer = {c for c in others if c.startswith(call)}

    def resolved(after: list[str]) -> bool:
        ahead = call + "".join(after[:3])
        if any(ahead.startswith(c) for c in longer):
            return False
        # A lone character after it that makes it nearly a longer known call: K9UC U is
        # K9UCX garbled. A lone E, T or F after N2TNN is just noise.
        if after and len(after[0]) == 1 and after[0].isalnum() and after[0] != "K":
            return not any(edit_distance(call + after[0], c) <= 1 for c in others)
        return True

    for i, w in enumerate(words):
        # glued inside one word
        at = w.find(call)
        while at >= 0:
            before, after = w[:at], w[at + len(call):]
            if before in ("", *GLUE_BEFORE) or before.endswith(GLUE_BEFORE):
                if after == "" and resolved(words[i + 1:]):
                    return True
                if after and after.startswith(GLUE_AFTER) and not any(call + after == c[:len(call + after)]
                                                                      for c in longer):
                    return True
            at = w.find(call, at + 1)
        # split across words
        joined = ""
        for j in range(i, len(words)):
            joined += words[j]
            if joined == call:
                if j > i and resolved(words[j + 1:]):
                    return True
                break
            if not call.startswith(joined):
                break
    return False


def closest_word(call: str, text: str) -> tuple[int, str]:
    """The word (or two adjacent words run together) in text nearest the call, and
    its edit distance."""
    words = text.split()
    cands = words + [a + b for a, b in zip(words, words[1:])]
    best = (99, 99, "")
    for w in cands:
        if abs(len(w) - len(call)) <= 2:          # ties: the one the call's length
            best = min(best, (edit_distance(call, w), abs(len(w) - len(call)), w))
    return best[0], best[2]


def miscopy_of(call: str, khz: float, stations: list[Heard]) -> str:
    """An RBN call near this frequency within a character or two of call (the best
    reported, if several), else ''."""
    best = (99, 0, "")
    for h in stations:
        if h.call != call and abs(h.khz - khz) * 1e3 <= SPOT_HZ:
            d = _close(call, h.call)
            if d is not None:
                best = min(best, (d, -len(h.skimmers), h.call))
    return best[2]


@dataclasses.dataclass
class Score:
    name: str
    t0: float
    t1: float
    spots: list            # (Spot, verdict, detail)
    misses: list           # (Heard, reason, detail): stations heard by 2+ RBN skimmers
    stations: list         # those stations: the answer key
    busts: list            # (Heard, Heard it's a bust of)
    single: list           # (Heard, reason, detail): misses heard by one RBN skimmer only

    def counts(self) -> dict:
        c = defaultdict(int)
        for _, v, _ in self.spots:
            c["spot " + v] += 1
        for _, r, _ in self.misses:
            c["miss " + r] += 1
        c["rbn stations"] = len(self.stations)
        c["spotted rbn stations"] = len(self.stations) - len(self.misses)
        c["rbn busts"] = len(self.busts)
        c["rbn one skimmer"] = len(self.single)
        return dict(c)


def score(sk: Skimmer, transcript: Transcript, rows: list[dict], name: str = "") -> Score:
    t0, t1 = sk.start_time, sk.start_time + sk.now
    stations, busts = split_busts(heard(rows, sk, t0, t1))
    # Confirming a spot may look a little past the ends: a station we copied in the last
    # seconds of a recording is often on RBN just after it (NI4E, 4 s after the end).
    wide, _ = split_busts(heard(rows, sk, t0 - AROUND_S, t1 + AROUND_S))
    known = {h.call for h in stations} | {sp.call for sp in sk.spots}

    def found(h: Heard) -> bool:
        return any(sp.call == h.call and abs(sp.freq_hz / 1e3 - h.khz) * 1e3 <= SPOT_HZ for sp in sk.spots)

    spots = []
    for sp in sk.spots:
        khz = sp.freq_hz / 1e3
        same = [h for h in wide if h.call == sp.call]
        here = [h for h in same if abs(h.khz - khz) * 1e3 <= SPOT_HZ]
        if here:
            h = max(here, key=lambda h: len(h.skimmers))
            late = "" if any(t0 <= t <= t1 for t in h.times) else ", just outside the recording"
            spots.append((sp, "confirmed", f"RBN {h.khz:.1f}, {len(h.times)} reports from "
                                           f"{len(h.skimmers)} skimmers{late}"))
        elif other := miscopy_of(sp.call, khz, wide):
            spots.append((sp, "miscopy?", f"RBN has {other} here"))
        elif same:
            spots.append((sp, "elsewhere", "RBN has it at " + ", ".join(f"{h.khz:.1f}" for h in same)))
        else:
            spots.append((sp, "not on RBN", ""))

    misses, single = [], []
    for h in sorted(stations, key=lambda h: h.khz):
        if found(h):
            continue
        hz, a, b = h.khz * 1e3, min(h.times) - AROUND_S, max(h.times) + AROUND_S
        text, all_text = transcript.near(hz, a, b), transcript.near(hz, a, b, junk=True)
        if not all_text.strip():
            miss = (h, "no channel", "")
        elif copied(h.call, text, known):
            miss = (h, "copied", "in the text, not spotted")
        elif copied(h.call, all_text, known):
            miss = (h, "copied, junk", "in text from a channel judged not CW")
        else:
            d, w = closest_word(h.call, all_text)
            near = _close(h.call, w) is not None if w else False
            ours = [sp.call for sp in sk.spots if sp.call == w and abs(sp.freq_hz - hz) <= SPOT_HZ]
            detail = (f"closest {w!r}" + (" (which we spotted)" if ours else "")) if near else \
                f"no close word (best {w!r}, {d} off)" if w else "no word of its length"
            miss = (h, "garbled", detail)
        (single if len(h.skimmers) < 2 else misses).append(miss)
    multi = [h for h in stations if len(h.skimmers) >= 2]
    return Score(name, t0, t1, spots, misses, multi, busts, single)


def report(s: Score) -> str:
    import time
    hhmm = lambda t: time.strftime("%H:%M:%S", time.gmtime(t))   # noqa: E731
    lines = [f"== {s.name}: {hhmm(s.t0)}-{hhmm(s.t1)} UTC; RBN heard {len(s.stations)} CW stations "
             f"(2+ skimmers) where this skims", "", f"Our spots ({len(s.spots)}):"]
    for sp, verdict, detail in sorted(s.spots, key=lambda x: x[0].freq_hz):
        lines.append(f"  {sp.call:<10} {sp.freq_hz / 1e3:9.1f}  {sp.snr_db:3.0f} dB {sp.wpm:3.0f} WPM  "
                     f"{verdict:<11} {detail}")

    def rows(misses):
        return [f"  {h.call:<10} {h.khz:9.1f}  {len(h.times):3} reports {len(h.skimmers):2} skimmers "
                f"best {h.best_db:2} dB  {reason:<12} {detail}" for h, reason, detail in misses]
    lines += ["", f"On RBN, not spotted here ({len(s.misses)}):"] + rows(s.misses)
    if s.single:
        lines += ["", f"Heard by one RBN skimmer only, not scored ({len(s.single)}):"] + rows(s.single)
    if s.busts:
        lines += ["", "RBN busts, not scored: " + ", ".join(f"{b.call} ({g.call})" for b, g in s.busts)]
    lines += ["", summary_line(s.counts())]
    return "\n".join(lines)


def summary_line(c: dict) -> str:
    spots = sum(v for k, v in c.items() if k.startswith("spot "))
    misses = ", ".join(f"{k[5:]} {v}" for k, v in sorted(c.items()) if k.startswith("miss "))
    n = c.get("rbn stations", 0)
    pct = 100 * c.get("spotted rbn stations", 0) / n if n else 0
    return (f"{c.get('spot confirmed', 0)}/{spots} spots confirmed, {c.get('spot miscopy?', 0)} likely miscopies, "
            f"{c.get('spot elsewhere', 0)} at another frequency, {c.get('spot not on RBN', 0)} not on RBN; "
            f"spotted {c.get('spotted rbn stations', 0)} of {n} RBN stations ({pct:.0f}%)"
            + (f"; missed: {misses}" if misses else "")
            + f" (not scored: {c.get('rbn one skimmer', 0)} heard by one skimmer, {c.get('rbn busts', 0)} busts)")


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
