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


def truncation(a: str, b: str) -> bool:
    """Is a a cut-short copy of b: shorter, and all of a but its last character starts
    b, prefix digit included? KI5O of KI5OEZ, PY1I of PY1LOG, K1M of K1RM."""
    head = a[:-1]
    return len(a) < len(b) and any(c.isdigit() for c in head) and b.startswith(head)


FRAGMENT_STOP = NOT_CALLS | {"DX", "K", "KN", "BK", "SK", "AR", "UR", "ES", "FB", "EE", "73", "599", "QRL", "QSL"}


def calling(word: str) -> bool:
    """A word that puts the next call in calling position: CQ (CQCQ, CQDX, CQP of
    "CQP OTA"...), TEST, QRZ, QST."""
    return word.startswith(CQ_WORDS) or word in ("QRZ", "QST")


AFTER_CQ = ("POTA", "SOTA", "WWFF", "DE", "DX", "TEST")


def calling_at(words: list[str], i: int) -> bool:
    """calling(words[i]), or a CQ misread as one or two other characters then Q, when
    the word after it is what follows a CQ: "6Q POTA", "NQ POTA", "TRQ POTA" (TR is C
    split in two)."""
    w = words[i]
    if calling(w):
        return True
    return 2 <= len(w) <= 3 and w.endswith("Q") and i + 1 < len(words) and words[i + 1] in AFTER_CQ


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


TAILS = ("5NN", "599", "TU", "KN", "K")


def split_calls(word: str) -> list[str] | None:
    """A call, perhaps sent twice, perhaps followed by K, KN, TU or reports, all run
    together: "KA0SIXKA0SIXK" is KA0SIX KA0SIX K, "KW5CW5NN" is KW5CW 5NN. None if the
    word doesn't come apart that way."""
    if is_call(word):
        return [word]
    half = len(word) // 2
    if len(word) % 2 == 0 and word[:half] == word[half:] and is_call(word[:half]):
        return [word[:half]] * 2
    for tail in TAILS:
        if word.endswith(tail) and len(word) > len(tail):
            head = split_calls(word[:-len(tail)])
            if head:
                return head + [tail]
    return None


def unglue(word: str) -> list[str]:
    """Split calls off CQ, DE or TU run into them without a gap: "CQCQKG2KJ" is CQ KG2KJ,
    "CQDEWA8VTD" is CQ DE WA8VTD, "DEJR2IUB" is DE JR2IUB, "CQDEKA0SIXKA0SIXK" is
    CQ DE KA0SIX KA0SIX K, "DEKI5OEZ5NN5NN" is DE KI5OEZ 5NN 5NN.
    CQ or TU then a letter is never a call's prefix (Portugal's CQ and Ivory Coast's
    TU are followed by a digit), so "CQN7US" is CQ N7US and "TUN5EE", a contest
    runner's "TU N5EE" sent fast, is TU N5EE."""
    if word.startswith("TU") and word[2:3].isalpha() and (parts := split_calls(word[2:])):
        return ["TU"] + parts
    if word.startswith("CQ") and (not is_call(word) or word[2:3].isalpha()):
        rest = word
        while rest.startswith("CQ"):
            rest = rest[2:]
        if rest.startswith("DE") and (parts := split_calls(rest[2:])):
            return ["CQ", "DE"] + parts
        if parts := split_calls(rest):
            return ["CQ"] + parts
    if word.startswith("DE") and not is_call(word) and (parts := split_calls(word[2:])):
        return ["DE"] + parts
    if not is_call(word):                 # "N8JMHDEKW5CW5NN": N8JMH DE KW5CW 5NN
        i = word.find("DE", 3)
        while i > 0:
            if is_call(word[:i]) and (parts := split_calls(word[i + 2:])):
                return [word[:i], "DE"] + parts
            i = word.find("DE", i + 1)
    return [word]


def is_fragment(word: str) -> bool:
    """A short piece that may be part of a split call: "K", "T8", "M", "JM7", "VE6C" (of
    "VE6C TJ"), "6RUN" (of "N 6RUN")."""
    return len(word) <= 4 and word.isalnum() and word not in FRAGMENT_STOP


def is_joined_call(word: str) -> bool:
    """A call rebuilt from fragments. Stricter than is_call: at most three letters
    after the last digit, so a trailing fragment isn't swallowed ("N 8 H N N" is
    N8HN, then N), and at most two letters before the first digit, so a leading one
    isn't ("SE N 0ZB" is not SEN0ZB)."""
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return (is_call(word) and "/" not in word and len(word) - len(word.rstrip(letters)) <= 3
            and len(word) - len(word.lstrip(letters)) <= 2)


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
        self.partners: dict[str, set] = collections.defaultdict(set)   # "X DE call": the Xs call has worked
        self.cq_copies: list[tuple[str, float]] = []  # copies in calling position, for the skimmer to collect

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
                if self._roger(w, now):
                    # R then the call. The R isn't a piece of a split call, so it ends
                    # any run of them rather than joining one.
                    self._end_run(now)
                    self.words.append("R")
                    w = w[1:]
                found.extend(self._word(w, now))
        return found

    def _roger(self, word: str, now: float) -> bool:
        """Is word an R ("roger") run into a call copied here: "RN4ZZ" after N4ZZ?
        R then a letter can start a real call (RN4ZZ, a Russian one), so only when the
        call without the R has been copied on this channel at least as often."""
        rest = word[1:]
        return word.startswith("R") and is_call(rest) and self._count(rest, now) >= max(1, self._count(word, now))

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
        if word in ("5NN", "599") and is_call(prev) and not (len(self.words) >= 2 and self.words[-2] == "DE"):
            self.worked.add(prev)            # "JA1SKE 5NN": the runner sending JA1SKE a report ("DE KI5OEZ 5NN" is KI5OEZ sending one)
        if word.startswith(("CQ", "TEST")) and is_call(prev):
            self.cq_context.add(prev)        # "TU K1ABC TEST": the call before TEST is the runner
        # "K0VK DE KW5CW 5NN", "KQ4MVW DE KW5CW": a station sending to one caller after
        # another is running the frequency, as good as a CQ. In a ragchew it's one partner.
        if is_call(word) and len(self.words) >= 2 and self.words[-1] == "DE" and is_call(self.words[-2]) \
                and not related(self.words[-2], word):
            self.partners[word].add(self.words[-2])
            if len(self.partners[word]) >= 2:
                self.cq_context.add(word)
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
            if calling_at(words, i):
                start = i
                break
        if start is None:
            for i in range(n - 1, max(-1, n - 4), -1):
                if words[i] == "DE":
                    if any(calling_at(words, j) for j in range(max(0, i - 4), i)):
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
            self.cq_copies.append((call, now))
        if tag is not None:
            self.tags[call] = tag
        self._qualify(call, now)

    def _qualify(self, call: str, now: float) -> None:
        if len(self.seen[call]) >= self.repeats and (call in self.cq_context or self.all_calls):
            self.pending.setdefault(call, now)

    def _end_run(self, now: float) -> None:
        """Rebuild split calls from the run of fragments just ended. From each point,
        of the joins of two or more fragments that make a call, take:
        - one copied again later in the run ("N 8 H N N 8 H N" is N8HN twice, not N8HNN);
        - else one already copied on this channel ("B N 0ZB N" after N0ZB is N0ZB);
        - else the longest, but not one ending in a lone letter that repeats its first
          (in "N 0ZB N 0ZB" the second N starts the next copy).
        A point where no join is known, when one starting a fragment or two later is,
        is a stray piece in front: skip it ("SE N 0ZB"). So is a lone E or T, the commonest
        noise, in front of a join ("I E N 9 Q F" is N9QF). A K right after DE is never
        stray: "DE K M 0V" is a miscopied K?0V, not M0V."""
        run, self.run = self.run, []

        def joins(i: int) -> list[tuple[int, str]]:
            out = []
            for j in range(i + 2, min(len(run), i + 6) + 1):
                joined = "".join(r[0] for r in run[i:j])
                if len(joined) <= 7 and is_joined_call(joined) \
                        and not (j == i + 2 and self._stray(run[i][0], run[i + 1][0], run[j][0] if j < len(run) else "", now)):
                    out.append((j, joined))
            return out

        def known(i: int) -> list[tuple[int, str]]:
            return [(j, c) for j, c in joins(i) if self.seen.get(c)]

        i = 0
        while i < len(run):
            cands = joins(i)
            again = [(j, c) for j, c in cands if c in "".join(r[0] for r in run[j:])]
            seen = known(i)
            noise = run[i][0] in ("E", "T") and joins(i + 1)
            # A K right after DE starts the call ("DE K M 0V" is K?0V, not M0V): it can't be
            # the K that ends an over, so it isn't a stray piece in front of a known call.
            after_de = run[i][0] == "K" and run[i][1][-1:] == ["DE"]
            if noise or (not again and not seen and not after_de
                         and any(known(k) for k in range(i + 1, min(len(run), i + 3)))):
                i += 1
                continue
            if again:
                best = again[-1]
            elif seen:
                best = max(seen, key=lambda jc: (len(self.seen[jc[1]]), len(jc[1])))
            else:
                plain = [(j, c) for j, c in cands
                         if not (len(run[j - 1][0]) == 1 and run[j - 1][0] == c[0] and any(jj == j - 1 for jj, _ in cands))]
                best = plain[-1] if plain else None
            if best:
                j, call = best
                self._saw(call, self._context(call, run[i][1]), now, run[i][2])
                i = j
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
            # (but not W8FJ in RW8FJ, a "roger" run into it)
            if any(call in c and c not in (call, "R" + call) and (self._count(c, now) >= self.repeats or c in self.reported)
                   for c in self.seen):
                continue
            # a variant of a call already spotted here, unless it is one character longer:
            # then it is the fuller copy (K1M was spotted before K1RM was ever copied whole)
            if any(similar(call, r) and (len(call) != len(r) + 1 or call == "R" + r) and r != "R" + call
                   for r in self.reported):
                continue
            self.reported.add(call)
            found.append((call, "CQ" if call in self.cq_context else "DX"))
        return found

    def flush(self, now: float) -> list[tuple[str, str]]:
        self._end_run(now)
        return self.due(now, flush=True)

    def _stray(self, a: str, b: str, after: str, now: float) -> bool:
        """Is a + b a call copied here with a stray letter beside it? A short call is a
        fragment too, so "N4ZZ E" and "T N8KH" (the T of CWT or TEST) would join into
        N4ZZE and TN8KH. The stray letter is an E or a T, the commonest noise, or any
        letter starting a split or misread CQ ("N8KH N Q"). And only when the call has
        been copied on this channel at least as often as the join, so "K1R M" is still
        K1RM. (The cost: a call ending in E or T, sent with a gap before that letter,
        is taken for the shorter call if that is a call shape: "K1R E" for K1RE.)"""
        if len(b) == 1:
            letter, call, trailing = b, a, True
        elif len(a) == 1:
            letter, call, trailing = a, b, False
        else:
            return False
        noise = letter in ("E", "T") or (trailing and after.startswith("Q"))
        return noise and is_call(call) and self._count(call, now) >= max(1, self._count(a + b, now))

    def _count(self, c: str, now: float) -> int:
        return len([x for x in self.seen[c] if now - x < self.window_s])

    def _beats(self, a: str, b: str, now: float) -> bool:
        """Does call a have better support than b? A decoder loses a character far more
        often than it invents one (a dit missed while locking on, a slow letter split
        off), so a call one character longer that has qualified wins: K1RM over K1M or
        K1R, KT8M over T8M. But not by a leading R: "RN4ZZ" is more often a "roger"
        run into N4ZZ than a lost R. Otherwise most decodes, then the longer call."""
        if len(a) == len(b) + 1 and self._count(a, now) >= self.repeats and a != "R" + b:
            return True
        if len(b) == len(a) + 1 and self._count(b, now) >= self.repeats and b != "R" + a:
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
        for other, seen in self.last.items():       # a cut-short copy of a station already spotted here
            if truncation(spot.call, other) and any(
                    spot.time - t < self.hold_s and abs(f - spot.freq_hz) < self.near_hz for t, f in seen):
                return False
            # a misread (one character off), unless it is the fuller copy; an R in front
            # ("roger") doesn't make a fuller copy, and dropping one doesn't make a misread
            if other != spot.call and similar(other, spot.call) and other != "R" + spot.call \
                    and (len(spot.call) != len(other) + 1 or spot.call == "R" + other) and any(
                    spot.time - t < self.hold_s and abs(f - spot.freq_hz) < self.near_hz for t, f in seen):
                return False
        self.last[spot.call] = recent + [(spot.time, spot.freq_hz)]
        return True
