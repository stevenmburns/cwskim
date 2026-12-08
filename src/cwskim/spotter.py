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
# No ITU prefix starts with two digits, so "73TU" is not a call.
CALL_RE = re.compile(r"^(?=[A-Z0-9/]*[A-Z])(?![0-9]{2})([A-Z0-9]{0,2}[A-Z][0-9]|[A-Z]{1,2}[0-9]{1,2})[A-Z]{1,4}(/[A-Z0-9]{1,4})?$")
NOT_CALLS = {"5NN", "TU", "CQ", "TEST", "DE", "QRZ", "AGN", "NR", "BK", "RR", "TNX"}
CQ_WORDS = ("CQ", "TEST")


def similar(a: str, b: str) -> bool:
    """One character apart: substituted, added or dropped (N2RRA / I2RRA, KT8M / T8M)."""
    if a == b or abs(len(a) - len(b)) > 1:
        return a == b
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = sorted((a, b), key=len)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


FRAGMENT_STOP = NOT_CALLS | {"DX", "K", "KN", "BK", "SK", "AR", "UR", "ES", "FB", "EE", "73", "599", "QRL", "QSL"}


def calling(word: str) -> bool:
    """A word that puts the next call in calling position: CQ (CQCQ, CQDX, CQP of
    "CQP OTA"...), TEST, QRZ, QST."""
    return word.startswith(CQ_WORDS) or word in ("QRZ", "QST")


def related(a: str, b: str) -> bool:
    """Copies of the same call: one inside the other (N7M, N7MEB), or at most two
    characters changed, added or dropped (NF7EE, NF7N)."""
    return a in b or b in a or edits(a, b) <= 2


def edits(a: str, b: str) -> int:
    """Levenshtein distance."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def unglue(word: str) -> list[str]:
    """Split a call off CQ or DE run into it without a gap: "CQCQKG2KJ" is CQ KG2KJ,
    "CQDEWA8VTD" is CQ DE WA8VTD, "DEJR2IUB" is DE JR2IUB."""
    if word.startswith("CQ") and not is_call(word):
        rest = word
        while rest.startswith("CQ"):
            rest = rest[2:]
        if rest.startswith("DE") and is_call(rest[2:]):
            return ["CQ", "DE", rest[2:]]
        if is_call(rest):
            return ["CQ", rest]
    if word.startswith("DE") and not is_call(word) and is_call(word[2:]):
        return ["DE", word[2:]]
    return [word]


def is_fragment(word: str) -> bool:
    """A short piece that may be part of a split call: "K", "T8", "M", "JM7", "VE6C" (of
    "VE6C TJ"), "6RUN" (of "N 6RUN")."""
    return len(word) <= 4 and word.isalnum() and word not in FRAGMENT_STOP


def is_joined_call(word: str) -> bool:
    """A call rebuilt from fragments. Stricter than is_call: at most three letters
    after the last digit, so a trailing fragment isn't swallowed ("N 8 H N N" is
    N8HN, then N)."""
    return is_call(word) and "/" not in word and len(word) - len(word.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")) <= 3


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
    `window_s`, and is reported `hold_s` later unless a call one character
    away (a misread of the same station) has more support by then. Like the Reverse Beacon Network, only stations calling CQ are
    spotted unless `all_calls` is set: the call must come shortly after CQ,
    TEST, DE or QRZ, or right before TEST or CQ ("TU K1ABC TEST"). Other calls
    in a QSO belong to the station being worked, who is on another frequency.
    """

    def __init__(self, repeats: int = 2, window_s: float = 60.0, all_calls: bool = False, hold_s: float = 15.0):
        self.repeats = repeats
        self.hold_s = hold_s              # wait this long after a call qualifies, for a better-supported variant
        self.pending: dict[str, float] = {}
        self.window_s = window_s
        self.all_calls = all_calls
        self.partial = ""
        self.words: collections.deque[str] = collections.deque(maxlen=10)
        self.seen: dict[str, list[float]] = collections.defaultdict(list)
        self.cq_context: set[str] = set()
        self.reported: set[str] = set()
        self.worked: set[str] = set()                # calls given a report (5NN): being worked, not calling
        self.run: list[tuple] = []                   # fragments of a split call: (word, words before it, tag)
        self.tag = None
        self.tags: dict = {}                         # call -> tag when it was last copied

    def add_text(self, text: str, now: float, tag=None) -> list[tuple[str, str]]:
        """Add decoded text; return (call, kind) for calls that just qualified.
        `tag` (the skimmer passes SNR and speed) is kept with each call as it is copied:
        see `tags`."""
        self.tag = tag
        found: list[tuple[str, str]] = []
        for ch in text:
            if ch != " ":
                self.partial += ch
                continue
            word, self.partial = self.partial, ""
            for w in unglue(word):
                found.extend(self._word(w, now))
        return found

    def _word(self, word: str, now: float) -> list[tuple[str, str]]:
        prev = self.words[-1] if self.words else ""
        if (prev, word) in (("D", "E"), ("C", "Q")):               # "D E", "C Q": slow DE and CQ
            self.words.pop()
            if self.run and self.run[-1][0] == prev:
                self.run.pop()
            word = prev + word
        # Operators often leave a gap inside a call ("DE K T8 M", "K E2 B V B"), so the
        # decoder splits it. Collect runs of short fragments; when a run ends, rebuild
        # the calls in it. A lone K ends an over, so it starts a new run.
        if word == "K":
            self._end_run(now)
            self.run = [(word, list(self.words), self.tag)]
        elif is_fragment(word):
            self.run.append((word, list(self.words), self.tag))
        else:
            self._end_run(now)
        prev = self.words[-1] if self.words else ""
        if word in ("5NN", "599") and is_call(prev):
            self.worked.add(prev)            # "JA1SKE 5NN": the runner sending JA1SKE his report
        if word.startswith(("CQ", "TEST")) and is_call(prev):
            self.cq_context.add(prev)        # "TU K1ABC TEST": the call before TEST is the runner
        if is_call(word):
            self._saw(word, self._context(word, list(self.words)), now, self.tag)
        self.words.append(word)
        if is_call(prev):
            self._qualify(prev, now)
        return self.due(now)

    def _context(self, call: str, words: list[str]) -> bool:
        """Was `call`, arriving after `words`, sent in calling position?

        After CQ, TEST, QRZ or QST, a call within a few words is the caller. After DE,
        a call within the next three words is the sender, if CQ, TEST, QRZ or QST came
        shortly before the DE and the over didn't end first: "CQ CN PO DE N7A N7MEB"
        (a miscopy right after DE doesn't hide the call after it). DE alone isn't
        enough: in a QSO ("KT5E DE VK2BJ", "K*YZ DE W5ZR") the sender is a station
        being worked. And only the first station there counts: in "CQ POTA DE N7MEB
        KU2O" or "CQ KI5O E Z VA3TEW" the second call is someone answering."""
        n = len(words)
        start = None
        for i in range(n - 1, max(-1, n - 5), -1):
            if calling(words[i]):
                start = i
                break
        if start is None:
            for i in range(n - 1, max(-1, n - 4), -1):
                if words[i] == "DE":
                    if any(calling(x) for x in words[max(0, i - 4):i]):
                        start = i
                    break
                if words[i] in ("K", "KN", "BK"):
                    break
        if start is None:
            return False
        # a different full call in between means this one is answering (a 3-character
        # "call" there is more likely a miscopy: "DE N7A N7MEB")
        return not any(len(w) >= 4 and is_call(w) and not related(w, call) for w in words[start + 1:])

    def _saw(self, call: str, context: bool, now: float, tag=None) -> None:
        self.seen[call] = [t for t in self.seen[call] if now - t < self.window_s] + [now]
        if context:
            self.cq_context.add(call)
        if tag is not None:
            self.tags[call] = tag
        self._qualify(call, now)

    def _qualify(self, call: str, now: float) -> None:
        if len(self.seen[call]) >= self.repeats and (call in self.cq_context or self.all_calls):
            self.pending.setdefault(call, now)

    def _end_run(self, now: float) -> None:
        """Rebuild split calls from the run of fragments just ended: from each
        point, the longest join of two or more fragments that makes a call, but one
        that is copied again later in the run first ("N 8 H N N 8 H N" is N8HN twice,
        not N8HNN)."""
        run, self.run = self.run, []
        i = 0
        while i < len(run):
            best = again = 0
            for j in range(i + 2, min(len(run), i + 6) + 1):
                joined = "".join(r[0] for r in run[i:j])
                if len(joined) <= 7 and is_joined_call(joined):
                    best = j
                    if joined in "".join(r[0] for r in run[j:]):
                        again = j
            best = again or best
            if best:
                call = "".join(r[0] for r in run[i:best])
                self._saw(call, self._context(call, run[i][1]), now, run[i][2])
                i = best
            else:
                i += 1

    def due(self, now: float, flush: bool = False) -> list[tuple[str, str]]:
        """Calls whose hold time is over (all pending calls with flush, at the end of a
        stream or when the channel closes). Among calls one character apart on this
        channel only the best supported is reported: see _beats."""
        found = []
        for call, t in list(self.pending.items()):
            if now - t < self.hold_s and not flush:
                continue
            del self.pending[call]
            rivals = [c for c in self.seen if c != call and similar(c, call) and self._count(c, now)]
            if any(self._beats(r, call, now) for r in rivals):
                continue
            if call in self.worked and not self.all_calls:
                continue
            # part of a longer call that also qualified here: T8M in KT8M, KE2B in KE2BVB
            if any(call in c and c != call and (self._count(c, now) >= self.repeats or c in self.reported)
                   for c in self.seen):
                continue
            # a variant of a call already spotted here, unless it is one character longer:
            # then it is the fuller copy (K1M was spotted before K1RM was ever copied whole)
            if any(similar(call, r) and len(call) != len(r) + 1 for r in self.reported):
                continue
            self.reported.add(call)
            found.append((call, "CQ" if call in self.cq_context else "DX"))
        return found

    def flush(self, now: float) -> list[tuple[str, str]]:
        self._end_run(now)
        return self.due(now, flush=True)

    def _count(self, c: str, now: float) -> int:
        return len([x for x in self.seen[c] if now - x < self.window_s])

    def _beats(self, a: str, b: str, now: float) -> bool:
        """Does call a have better support than b? A decoder loses a character far more
        often than it invents one (a dit missed while locking on, a slow letter split
        off), so a call one character longer that has qualified wins: K1RM over K1M or
        K1R, KT8M over T8M. Otherwise most decodes, then the longer call."""
        if len(a) == len(b) + 1 and self._count(a, now) >= self.repeats:
            return True
        if len(b) == len(a) + 1 and self._count(b, now) >= self.repeats:
            return False
        return (self._count(a, now), len(a)) > (self._count(b, now), len(b))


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
        for other, seen in self.last.items():       # a misread of a station already spotted here
            if other != spot.call and similar(other, spot.call) and len(spot.call) != len(other) + 1 and any(
                    spot.time - t < self.hold_s and abs(f - spot.freq_hz) < self.near_hz for t, f in seen):
                return False
        self.last[spot.call] = recent + [(spot.time, spot.freq_hz)]
        return True
