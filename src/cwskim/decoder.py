"""Decode one CW signal from its envelope.

The input is the amplitude of one channel, one value per frame (5 ms by
default). The steps:

1. Levels. The noise level comes from the band (the channelizer's median
   bin). The key-down level is the largest value over about the last
   element, so it follows fading and flutter. If the last six seconds never rise well above the
   noise, the decoder stays silent.
2. Key state. A light moving average, then two thresholds with hysteresis
   turn the envelope into key up / key down. The key-down level follows each
   element, so fast flutter doesn't drop the weaker ones.
3. Runs. Consecutive frames with the same state make a run. A run shorter
   than a third of a dit between two runs of the other state is a glitch
   (noise or a fade) and is merged away.
4. Speed. The lengths of recent marks fall into two groups, dits and dahs,
   about 1:3 apart. Splitting them (Otsu's method on log length) gives the
   dit length, which adapts as the operator speeds up or slows down.
5. Symbols. A mark under two dits is a dit, otherwise a dah. A gap under two
   dits is inside a character. Longer gaps fall into two groups, character
   gaps and word gaps (3 and 7 dits by the book, stretched by many senders),
   split the same way as the marks; the boundary between them ends words.
   Characters come from the Morse table. The two groups also give the
   effective (Farnsworth) speed: characters sent at one speed, spaced out
   to a slower one, as in code practice.

All of it runs on blocks of frames, so a channel costs a few array operations
per block plus a little Python per mark.
"""
from __future__ import annotations

import collections
import copy
import math

import numpy as np

from . import morse
from .accel import accel

RAYLEIGH_MEAN = 0.8862          # mean amplitude of complex noise with unit rms
SMOOTH_DITS = 0.75              # envelope moving average, in dits
LOCAL_DITS = 1.5                # key-down level: the largest value over this many dits
FLOOR = 0.15                    # ...but not below this fraction of the six-second level,
FLOOR_NOISE = 8.0               # nor below 45% of it unless that is over this many times the noise
OVER_S = 1.0                    # silence that ends an over: the next one may be another station
OVER_MARKS = 8                  # marks of a new over that set its speed before it is decoded
SPACED_RUN = 6                  # this many one-letter words in a row: the sender spaced the letters out,
SPACED_SHORTER = 0.85           # if their gaps (the median) are under this fraction of the word gaps so far


def thresholds(local: np.ndarray, noise: float) -> tuple[np.ndarray, np.ndarray]:
    """Key-down (hi) and key-up (lo) thresholds: 55% and 40% of the way from the
    noise to the key-down level. Halfway up the edge is where the timing is right:
    the channelizer's window smears each edge over about 20 ms, and a lower
    threshold would stretch marks and swallow the gaps between them."""
    return noise + 0.55 * (local - noise), noise + 0.40 * (local - noise)


class _Reported:
    """What a decoder reports, from its state: shared by CwDecoder and the C++ one, so both report the same."""
    fr: float
    dit: float
    char_gap: float
    word_gap: float
    sig: float
    noise: float
    frame: int
    last_mark: int

    @property
    def wpm(self) -> float:
        return self.fr * 1.2 / self.dit

    @property
    def effective_wpm(self) -> float:
        """Words per minute counting the spacing: PARIS is 31 dits of characters and 4 character gaps and a
        word gap, 3 and 7 dits by the book, so at standard spacing this is the character speed (wpm). With
        the gaps stretched (Farnsworth) it is slower: W1AW's 10 WPM practice sends 15 WPM characters with
        7-dit character gaps and 16-dit word gaps."""
        return self.wpm * 50 / (31 + 4 * self.char_gap + self.word_gap)

    @property
    def snr_db(self) -> float:
        """Key-down power over noise power in this channel's bandwidth."""
        if self.noise <= 0 or self.sig <= self.noise:
            return 0.0
        ratio = (self.sig / (self.noise / RAYLEIGH_MEAN)) ** 2 - 1
        return 10 * np.log10(max(ratio, 1e-3))

    def idle_seconds(self) -> float:
        return (self.frame - self.last_mark) / self.fr


class CwDecoder(_Reported):
    """With the C++ extension, CwDecoder(...) gives the same decoder in C++ (accel.CwCore: the same steps and
    arithmetic, so the same text); this class is the reference, and the decoder without it."""

    def __new__(cls, *args, **kwargs):
        if cls is CwDecoder and (args or kwargs) and accel is not None and _CwDecoderC is not None:
            return _c_decoder(*args, **kwargs)
        return super().__new__(cls)          # (copy.copy comes here without arguments)

    def __init__(self, frame_rate: float, wpm: float = 22.0, min_snr: float = 2.6):
        self.fr = frame_rate
        self.dit = frame_rate * morse.unit_seconds(wpm)      # in frames
        self.min_snr = min_snr        # key-down amplitude over mean noise amplitude
        self.hist = np.zeros(0, dtype=np.float32)
        self.hist_len = int(6 * frame_rate)
        self.tail = np.zeros(0, dtype=np.float32)
        self.sm_hist = np.zeros(0, dtype=np.float32)
        self.sm_wait = np.zeros(0, dtype=np.float32)     # smoothed frames not yet decided
        self.state = 0                # key state at the end of the last block
        self.run = 0                  # length of the run still open
        self.pending: list[list[int]] = []   # finished runs waiting for glitch checks
        self.flushed = False          # the open space already ended the character/word
        self.symbol = ""
        self.marks: collections.deque[float] = collections.deque(maxlen=40)
        self.gaps: collections.deque[float] = collections.deque(maxlen=40)   # gaps over 2 dits, in dits
        self.word_dits = 5.0          # a gap this long (in dits) ends a word
        self.char_gap = 3.0           # the sender's character and word gaps, in dits (the two groups' means)
        self.word_gap = 7.0
        self.spaced = 0               # word gaps in a row: one-letter words
        self.frame = 0                # frames seen
        self.last_mark = -10 ** 9     # frame of the last key-down
        self.sig = 0.0
        self.noise = 0.0
        self.valid = False
        self.n_marks = 0              # marks so far
        self._snap = None             # (state at the start of this over, its mark count)
        self._blocks: list = []       # input since then, to decode again at the over's own speed
        self._held: list[str] = []    # text decoded since then, not yet released

    # --- main entry ------------------------------------------------------
    def feed(self, amp: np.ndarray, noise_rms: float) -> str:
        """Feed a block of amplitudes; return any newly decoded text.

        Each over starts at its own speed. In a QSO two stations take turns, often at
        very different speeds, and the speed carried over from the last over garbles
        the start of the next one (the whole of a short one: 32 WPM after 15 WPM came
        out as "*IS*ES*E"). So after a second of silence the decoder keeps a copy of
        its state and holds its text; once the new over has OVER_MARKS marks, if they
        say the speed is more than 30% off, it decodes the over again from the copy at
        that speed. Text from the start of an over comes a couple of seconds late."""
        amp = np.asarray(amp, dtype=np.float32)
        quiet = self.state == 0 and (self.frame == 0 or self.run >= OVER_S * self.fr)
        if quiet and (self._snap is None or (self.n_marks == self._snap[1] and len(self._blocks) * len(amp) > 2 * self.fr)):
            self._release()
            self._snap = (self._copy(), self.n_marks)
        text = self._feed(amp, noise_rms)
        if self._snap is None:
            return text
        self._blocks.append((amp, noise_rms))
        self._held.append(text)
        new = self.n_marks - self._snap[1]
        if new < OVER_MARKS and len(self._blocks) < 200:
            return ""
        snap, n0 = self._snap
        marks = list(self.marks)[-new:] if new else []
        est = _two_group_dit(marks)
        if est is not None and abs(est / snap.dit - 1) > 0.3:
            blocks = self._blocks
            snap.dit = est
            snap.marks.clear()
            snap.marks.extend(marks)
            self.__dict__.update(snap.__dict__)
            return "".join(self._feed(a, n) for a, n in blocks)
        return self._release()

    def _copy(self) -> "CwDecoder":
        keep = self._snap, self._blocks, self._held
        self._snap, self._blocks, self._held = None, [], []
        # A shallow copy with its own containers: the arrays are only ever replaced, never changed in place, and
        # copy.deepcopy's walk took 6% of a 192k band's time on the board (quiet channels copy every 2 s).
        c = copy.copy(self)
        c.pending = [list(r) for r in self.pending]
        c.marks = collections.deque(self.marks, maxlen=self.marks.maxlen)
        c.gaps = collections.deque(self.gaps, maxlen=self.gaps.maxlen)
        self._snap, self._blocks, self._held = keep
        return c

    def _release(self) -> str:
        text = "".join(self._held)
        self._snap, self._blocks, self._held = None, [], []
        return text

    def _feed(self, amp: np.ndarray, noise_rms: float) -> str:
        out: list[str] = []
        self.noise = RAYLEIGH_MEAN * noise_rms
        span = max(1, int(round(SMOOTH_DITS * self.dit)))
        w = max(2, int(round(LOCAL_DITS * self.dit)))
        n, edges, last_one = self._key_states(amp, span, w)

        # Runs: where the state changes, a run ends.
        pos = 0
        for e in edges:                      # e: index of the first frame of the new state
            self.run += e - pos
            out.extend(self._finish_run(self.state, self.run))
            self.state = 1 - self.state
            self.run = 0
            pos = e
        self.run += n - pos
        self.frame += n
        if last_one >= 0:
            self.last_mark = self.frame - (n - 1 - last_one)

        # A long open gap ends the character and then the word without waiting for the next mark.
        if self.state == 0 and not self.flushed and self.run > max(5.0, self.word_dits) * self.dit:
            out.extend(self._drain(force=True))
            out.append(self._end_char())
            out.append(" ")
            self.flushed = True
        return "".join(out)

    def _key_states(self, amp: np.ndarray, span: int, w: int) -> tuple[int, list[int], int]:
        """The array stage of _feed (the reference for accel.KeyState, which CwCore uses): the
        levels, the key state of the frames decided now, and where it changes.
        Returns (frames decided, indexes where the state changes, index of the last
        key-down frame or -1)."""
        self.hist = np.concatenate([self.hist, amp])[-self.hist_len:]
        long_sig = float(percentile_rows(self.hist[None, :], 95)[0]) if len(self.hist) else 0.0
        self.valid = long_sig > self.min_snr * self.noise
        self.sig = long_sig

        # Smooth over about a quarter of a dit, carrying samples across blocks.
        x = np.concatenate([self.tail, amp])
        need = span - 1
        if len(self.tail) < need:
            x = np.concatenate([np.full(need - len(self.tail), x[0] if len(x) else 0, np.float32), x])
        sm = np.convolve(x, np.ones(span, np.float32) / span, mode="valid")[-len(amp):] if len(amp) else amp
        self.tail = x[-16:] if len(x) >= 16 else x

        # Key-down level, frame by frame: the largest smoothed value over the last
        # LOCAL_DITS, about one element, so each element is timed against its own
        # level. Strong signals flutter: on W1AW at 50 dB, elements jumped 6-14 dB
        # from one to the next, and a level held over six dits missed 5-11% of them.
        # It never drops below 45% of the level over the last six seconds, so the
        # gaps don't key on noise, except on strong signals, where noise is far
        # below: there it may drop to FLOOR, but not under FLOOR_NOISE x the noise.
        # An element's smoothed edge rises over `span` frames, so the decision for a
        # frame waits that long: the key-down level then includes the top of the
        # element being keyed, and it keys halfway up its own edge, not at the floor.
        buf = np.concatenate([self.sm_wait, sm])
        n = max(0, len(buf) - span)              # frames decided now
        past = self.sm_hist[-(w - 1):]
        pad = np.full(w - 1 - len(past), buf[0] if len(buf) else 0, np.float32)
        z = np.concatenate([pad, past, buf])
        local = np.lib.stride_tricks.sliding_window_view(z, w + span).max(axis=1)[:n] if n else buf[:0]
        sm, self.sm_wait = buf[:n], buf[n:]
        self.sm_hist = np.concatenate([self.sm_hist, sm])[-400:]
        local = np.maximum(local, max(FLOOR * long_sig, min(0.45 * long_sig, FLOOR_NOISE * self.noise), 3.2 * self.noise))

        # Key state with hysteresis: above hi is down, below lo is up, between keeps the last state.
        if self.valid and len(sm):
            hi, lo = thresholds(local, self.noise)
            code = np.where(sm > hi, 1, np.where(sm < lo, 0, -1))
        else:
            code = np.zeros(len(sm), dtype=int)
        state = self._hold(code, self.state)
        edges = np.flatnonzero(np.diff(np.concatenate([[self.state], state])))
        ones = np.flatnonzero(state)
        return len(state), edges.tolist(), int(ones[-1]) if len(ones) else -1

    # --- helpers ---------------------------------------------------------
    @staticmethod
    def _hold(code: np.ndarray, start: int) -> np.ndarray:
        """Replace -1 (between thresholds) with the last definite state."""
        known = code >= 0
        idx = np.where(known, np.arange(len(code)), -1)
        np.maximum.accumulate(idx, out=idx)
        return np.where(idx >= 0, code[np.maximum(idx, 0)], start).astype(np.int8)

    def _finish_run(self, state: int, length: int) -> list[str]:
        if state == 0 and self.flushed:      # this gap already ended the word
            self.flushed = False
            self.gaps.append(length / self.dit)
            self._update_spacing()
            self._count_spaced(length < 25 * self.dit)
            return []
        self.pending.append([state, length])
        return self._drain()

    def _drain(self, force: bool = False) -> list[str]:
        out: list[str] = []
        p = self.pending
        while len(p) >= 3:
            a, b, c = p[0], p[1], p[2]
            if b[1] < 0.33 * self.dit and a[0] == c[0]:     # glitch: merge it away
                p[0:3] = [[a[0], a[1] + b[1] + c[1]]]
                continue
            out.extend(self._element(*p.pop(0)))
        if force:
            while p:
                out.extend(self._element(*p.pop(0)))
        return out

    def _element(self, state: int, length: int) -> list[str]:
        if state == 1:
            if length < 0.33 * self.dit:
                return []
            self.marks.append(float(length))
            self.n_marks += 1
            self._update_speed()
            self.symbol += "." if length < 2 * self.dit else "-"
            if len(self.symbol) > 8:          # runaway: not Morse
                self.symbol = ""
                return [morse.UNKNOWN]
            return []
        if length < 2 * self.dit:
            return []
        self.gaps.append(length / self.dit)
        self._update_spacing()
        word = length >= self.word_dits * self.dit
        self._count_spaced(word and length < 25 * self.dit)   # not a pause between overs
        if not word:
            return [self._end_char()]
        return [self._end_char(), " "]

    def _update_spacing(self) -> None:
        """Where a character gap ends and a word gap begins. Standard spacing is 3 and
        7 dits, but many senders stretch the gaps: W1AW's slow practice sends 14 WPM
        characters with 6.6-dit character gaps and 15-dit word gaps (Farnsworth), and
        a fixed 5-dit split made every letter a word. So split the recent gaps longer
        than 2 dits into two groups, like the marks, and put the boundary between them."""
        g = [x for x in self.gaps if x < 25]      # not the pauses between overs
        if len(g) < 8:
            return
        split, char, word, _ = split_log(g, 2, 1)   # at least two gaps in each group
        if not split:
            return
        if word / char >= 1.8:
            target = _clip(min(math.sqrt(char * word), 1.75 * char), 4.0, 14.0)
            self.char_gap, self.word_gap = char, word
        elif char > 5.5:                          # one group, all stretched: letters spaced out
            target = _clip(1.6 * char, 5.0, 14.0)
        else:
            target = 5.0
        self.word_dits = 0.7 * self.word_dits + 0.3 * target

    def _count_spaced(self, word: bool) -> None:
        """A sender can change its spacing at once: W1AW's code practice goes from 13 to 10 WPM by
        stretching the gaps (character gaps from 4 dits to 7, word gaps from 10 to 16), and the
        recent gaps, mostly the old ones, kept the boundary at 6.4 dits for half a minute: every
        letter a word ("A T T E N D A N C E"). Text doesn't have SPACED_RUN one-letter words in a
        row, so then the gaps are the new character gaps: start the spacing again from them. But
        only if they are shorter than the word gaps so far, a new group between the two: some
        operators pause a full word gap between the letters of their call (N9QF: "N 9 Q F"),
        and those are word gaps."""
        self.spaced = self.spaced + 1 if word else 0
        if self.spaced < SPACED_RUN:
            return
        self.spaced = 0
        recent = list(self.gaps)[-SPACED_RUN:]
        mid = sorted(recent)
        if (mid[SPACED_RUN // 2 - 1] + mid[SPACED_RUN // 2]) / 2 >= SPACED_SHORTER * self.word_gap:
            return
        logs = 0.0
        for x in recent:              # summed in order, as the C++ does (sum() compensates)
            logs += math.log(x)
        char = math.exp(logs / len(recent))
        self.gaps = collections.deque(recent, maxlen=self.gaps.maxlen)
        self.word_dits = _clip(1.75 * char, 5.0, 14.0)
        self.char_gap, self.word_gap = char, 7 / 3 * char

    def _end_char(self) -> str:
        if not self.symbol:
            return ""
        ch = morse.decode_symbol(self.symbol)
        self.symbol = ""
        return ch

    def _update_speed(self) -> None:
        if len(self.marks) < 4:
            return
        split, short, long_, m = split_log(self.marks)   # the split with most variance between groups
        if 2.0 <= long_ / short <= 4.5:
            n1, n2 = split, len(self.marks) - split
            est = (short * n1 + long_ / 3 * n2) / (n1 + n2)
        else:                                 # one group only: dits or dahs? (m: their geometric mean)
            est = m if m < 2 * self.dit else m / 3
        lo, hi = self.fr * 1.2 / 55, self.fr * 1.2 / 8
        self.dit = 0.7 * self.dit + 0.3 * _clip(float(est), lo, hi)



def _c_decoder(frame_rate: float, wpm: float = 22.0, min_snr: float = 2.6) -> CwDecoder:
    return _CwDecoderC(frame_rate, frame_rate * morse.unit_seconds(wpm), min_snr, int(6 * frame_rate),
                       RAYLEIGH_MEAN, SMOOTH_DITS, LOCAL_DITS, FLOOR, FLOOR_NOISE, OVER_S, OVER_MARKS)


_CwDecoderC = None
if accel is not None and hasattr(accel, "CwCore"):
    accel.set_morse(morse.DECODE, morse.UNKNOWN)

    class _CwDecoderC(_Reported, accel.CwCore):  # noqa: F811 (defined only with the extension)
        """CwDecoder in C++: what CwDecoder(...) gives when the extension is built."""

def _two_group_dit(marks: list[float]) -> float | None:
    """The dit length (frames) from marks that split cleanly into dits and dahs
    (Otsu on log length, dahs 2 to 4.5 times dits); None if they don't."""
    if len(marks) < 4:
        return None
    split, short, long_, _ = split_log(marks)
    if not 2.0 <= long_ / short <= 4.5:
        return None
    n1, n2 = split, len(marks) - split
    return float((short * n1 + long_ / 3 * n2) / (n1 + n2))


def _clip(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)


def split_log(values, first: int = 1, last: int = 0) -> tuple[int, float, float, float]:
    """Split positive values into two groups by length ratio: Otsu on their sorted
    logs, trying splits first..len-1-last. Returns (split, geometric mean of the
    lower group, of the upper group, of all); split is 0 if there was none to try."""
    if accel is not None:
        return accel.split_log(list(values), first, last)
    d = np.log(np.sort(np.asarray(values, dtype=float)))
    split, a, b = otsu(d, first, last)
    return split, float(np.exp(a)), float(np.exp(b)), float(np.exp(d.mean())) if len(d) else 0.0


def otsu(d: np.ndarray, first: int = 1, last: int = 0) -> tuple[int, float, float]:
    """Split sorted values d where the variance between the two groups is largest,
    trying splits first..len(d)-1-last; return (split, mean below, mean above), or
    (0, 0, 0) if there is no split to try. Same result as trying each split in a loop,
    in one pass of cumulative sums."""
    n = len(d)
    i = np.arange(first, n - last)
    if not len(i):
        return 0, 0.0, 0.0
    c = np.cumsum(d)
    m1 = c[i - 1] / i
    m2 = (c[-1] - c[i - 1]) / (n - i)
    j = int(np.argmax(i * (n - i) * (m1 - m2) ** 2))
    return int(i[j]), float(m1[j]), float(m2[j])


def percentile_rows(a: np.ndarray, q: float) -> np.ndarray:
    """np.percentile(a, q, axis=1) (linear interpolation), but partitioning only
    around the two values it needs: a few times faster than np.percentile (on the
    skimmer's 4096 bins x 500 frames, and on each block's six seconds here)."""
    if accel is not None and a.dtype == np.float32 and a.ndim == 2:
        return accel.percentile_rows(a, q)
    n = a.shape[1]
    if not len(a) or not n:
        return np.zeros(len(a), dtype=a.dtype)
    pos = q / 100 * (n - 1)
    lo = int(np.floor(pos))
    hi = min(lo + 1, n - 1)
    s = np.partition(a, [lo, hi] if hi != lo else [lo], axis=1)
    t = pos - lo
    return s[:, lo] + t * (s[:, hi] - s[:, lo])


def percentile_cols(a: np.ndarray, q: float, cols: np.ndarray | None = None) -> np.ndarray:
    """percentile_rows for each column of a (rows may be strided), or only the columns in cols."""
    if accel is not None and hasattr(accel, "percentile_cols") and a.dtype == np.float32 and a.ndim == 2 \
            and a.strides[1] == a.itemsize:
        return accel.percentile_cols(a, q, None if cols is None else np.asarray(cols, dtype=np.int64))
    return percentile_rows(np.ascontiguousarray((a if cols is None else a[:, cols]).T), q)
