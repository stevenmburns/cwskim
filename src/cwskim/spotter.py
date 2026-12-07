"""Find callsigns in decoded text and turn them into spots.

A decoder makes mistakes, and a single wrong character turns one call into
another ("busted" spots). So a call is only spotted once the same channel has
decoded it at least twice within a minute. If CQ or TEST came just before it,
the spot is a CQ; otherwise it is a plain DX spot.

Spots go out in the DX-cluster format that loggers and the Reverse Beacon
Network's tools read:

    DX de KK7KNB-#:  14025.3  K1ABC        CW  18 dB 26 WPM  CQ      1234Z
"""
from __future__ import annotations

import collections
import dataclasses
import re
import time

# Prefix of one to three characters ending in a digit, then one to four letters,
# optionally /P, /M, /QRP or a portable suffix. "5NN", "599" and "TEST" don't match.
CALL_RE = re.compile(r"^(?=[A-Z0-9/]*[A-Z])([A-Z0-9]{0,2}[A-Z][0-9]|[A-Z0-9][0-9]|[A-Z]{1,2}[0-9]{1,2})[A-Z]{1,4}(/[A-Z0-9]{1,4})?$")
NOT_CALLS = {"5NN", "TU", "CQ", "TEST", "DE", "QRZ", "AGN", "NR", "BK", "RR", "TNX"}
CQ_WORDS = ("CQ", "TEST")


def is_call(word: str) -> bool:
    if word in NOT_CALLS or len(word) < 3 or len(word) > 12:
        return False
    if not CALL_RE.match(word):
        return False
    base = word.split("/")[0]
    return any(c.isdigit() for c in base) and base[-1].isalpha()


@dataclasses.dataclass
class Spot:
    time: float           # Unix time
    freq_hz: float
    call: str
    snr_db: float         # in 500 Hz, the usual skimmer convention
    wpm: float
    kind: str             # "CQ" or "DX"

    def format(self, spotter: str) -> str:
        hhmm = time.strftime("%H%M", time.gmtime(self.time))
        de = f"{spotter}-#:"
        return (f"DX de {de:<10} {self.freq_hz / 1e3:>8.1f}  {self.call:<12} CW "
                f"{self.snr_db:>3.0f} dB {self.wpm:>2.0f} WPM  {self.kind:<6} {hhmm}Z")


class CallTracker:
    """Per channel: collects words as they are decoded, and reports calls worth spotting.

    A call qualifies once it has been decoded `repeats` times within
    `window_s`. Like the Reverse Beacon Network, only stations calling CQ are
    spotted unless `all_calls` is set: the call must come shortly after CQ,
    TEST, DE or QRZ, or right before TEST or CQ ("TU K1ABC TEST"). Other calls
    in a QSO belong to the station being worked, who is on another frequency.
    """

    def __init__(self, repeats: int = 2, window_s: float = 60.0, all_calls: bool = False):
        self.repeats = repeats
        self.window_s = window_s
        self.all_calls = all_calls
        self.partial = ""
        self.words: collections.deque[str] = collections.deque(maxlen=6)
        self.seen: dict[str, list[float]] = collections.defaultdict(list)
        self.cq_context: set[str] = set()
        self.reported: set[str] = set()

    def add_text(self, text: str, now: float) -> list[tuple[str, str]]:
        """Add decoded text; return (call, kind) for calls that just qualified."""
        found: list[tuple[str, str]] = []
        for ch in text:
            if ch != " ":
                self.partial += ch
                continue
            word, self.partial = self.partial, ""
            if word:
                found.extend(self._word(word, now))
        return found

    def _word(self, word: str, now: float) -> list[tuple[str, str]]:
        prev = self.words[-1] if self.words else ""
        # A slightly long gap inside a call splits it ("N6 HU"). If neither piece is a call
        # but the two together are, take the joined call in place of this piece.
        joined = prev + word
        if prev and not is_call(prev) and not is_call(word) and not prev.startswith(CQ_WORDS) \
                and prev not in ("DE", "QRZ") and is_call(joined):
            self.words.pop()
            prev = self.words[-1] if self.words else ""
            word = joined
        if word.startswith(("CQ", "TEST")) and is_call(prev):
            self.cq_context.add(prev)        # "TU K1ABC TEST": the call before TEST is the runner
        if is_call(word):
            self.seen[word] = [t for t in self.seen[word] if now - t < self.window_s] + [now]
            if any(w.startswith(CQ_WORDS) or w in ("DE", "QRZ") for w in list(self.words)[-4:]):
                self.cq_context.add(word)
        self.words.append(word)
        found = []
        for call in (word, prev):
            if not is_call(call) or call in self.reported or len(self.seen[call]) < self.repeats:
                continue
            if call in self.cq_context:
                found.append((call, "CQ"))
            elif self.all_calls:
                found.append((call, "DX"))
            else:
                continue
            self.reported.add(call)
        return found


class SpotFilter:
    """Across channels: drop repeats of the same call near the same frequency."""

    def __init__(self, hold_s: float = 600.0, near_hz: float = 500.0):
        self.hold_s = hold_s
        self.near_hz = near_hz
        self.last: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)

    def accept(self, spot: Spot) -> bool:
        recent = [(t, f) for t, f in self.last[spot.call] if spot.time - t < self.hold_s]
        if any(abs(f - spot.freq_hz) < self.near_hz for _, f in recent):
            self.last[spot.call] = recent
            return False
        self.last[spot.call] = recent + [(spot.time, spot.freq_hz)]
        return True
