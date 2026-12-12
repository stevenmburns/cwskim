"""The skimmer: channelize, find CW signals, decode each one, and spot calls.

    IQ -> Stft -> powers (frames x bins) --+--> detector, once a second
                                          |      finds keyed signals, opens channels
                                          +--> each open channel: CwDecoder -> text
                                                 -> CallTracker -> Spot

One Skimmer handles one IQ stream (one receiver, one stretch of a band).
For several bands, run one per receiver.
"""
from __future__ import annotations

import dataclasses
import time
from typing import Callable

import numpy as np

from .accel import accel
from .bandplan import digital_windows
from .channelizer import Stft
from .decoder import CwDecoder, percentile_cols
from .spotter import CallTracker, Spot, SpotFilter, is_call, truncation


@dataclasses.dataclass
class Channel:
    bin: int
    offset_hz: float              # refined frequency, from the IQ centre
    decoder: CwDecoder
    tracker: CallTracker
    text: str = ""                # everything decoded so far (trimmed)
    opened: float = 0.0           # stream time it was opened, s
    call: str = ""                # the last call spotted on this channel
    junk: bool = False            # decoding as noise or a non-CW signal (see looks_like_junk)
    snr_db: float = 0.0           # SNR and speed as of the last decoded text: a held spot is
    wpm: float = 0.0              # reported later, perhaps after the station has stopped


SHORT_SYMBOLS = set("EISTH5*")    # what noise and FSK/PSK signals decode as: tiny symbols, or none at all
MAX_PLAUSIBLE_WPM = 48
CQ_MEMORY_S = 600.0     # two single CQ copies of a call this far apart, near one frequency, spot it
CQ_MEMORY_HZ = 300.0


def looks_like_junk(text: str, wpm: float) -> bool:
    """True when a channel's recent text is not plausibly Morse sent by a person.

    Noise, RTTY, PSK and other digital signals decode as streams of the
    shortest symbols (E, I, S, T, H, 5), usually at the decoder's top speed,
    or as element patterns that aren't Morse characters at all (*). Real CW
    text, even "CQ TEST K1ABC", has plenty of other letters and few *s: even
    a 4 dB station on the synthetic bands decodes with under 10% *.
    """
    if wpm >= MAX_PLAUSIBLE_WPM:
        return True
    words = text[-120:].split()
    if any(words.count(w) >= 2 for w in set(words) if is_call(w)):
        return False                      # a call copied cleanly twice is CW, whatever the QRM did
    recent = [c for c in text[-120:] if c != " "]
    if len(recent) >= 8 and sum(c in "ET" for c in recent) / len(recent) >= 0.8:
        return True                       # slow on/off with no structure: "T T T TT"
    if len(recent) < 20:
        return False
    short = sum(c in SHORT_SYMBOLS for c in recent) / len(recent)
    unknown = recent.count("*") / len(recent)
    # English and call text is about 40% short symbols, and a weak but real signal
    # decodes with under 10% *s. RTTY's random bits come out as mostly short symbols
    # with some *s; a decoder that follows each element's level makes them look a
    # little more like letters, so take the two together as well as each alone.
    return short >= 0.7 or unknown >= 0.2 or (short >= 0.6 and unknown >= 0.1)


class Skimmer:
    def __init__(self, fs: float, center_hz: float = 0.0, *, bin_hz: float = 47.0,
                 frame_rate: float = 200.0, detect_db: float = 6.0, keyed_db: float = 6.0,
                 history_s: float = 2.5, detect_every_s: float = 1.0, idle_close_s: float = 30.0,
                 start_time: float | None = None, all_calls: bool = False,
                 exclude: list[tuple[float, float]] | None = None,
                 on_spot: Callable[[Spot], None] | None = None,
                 on_text: Callable[[Channel, str], None] | None = None,
                 on_frames: Callable[[np.ndarray], None] | None = None, fabric_shared: bool = False):
        # fabric_shared: with other bands, take turns with a PolarFire board's channelizer (channelizer.fabric_stft)
        self.stft = Stft(fs, bin_hz, frame_rate, fabric_shared=fabric_shared)
        # Seconds spent in each stage of process(), when set to a dict (parallel's CWSKIM_TIMING does)
        self.stages: dict[str, float] | None = None
        self.center_hz = center_hz
        self.detect_db = detect_db          # signal over the band's noise floor to open a channel
        self.keyed_db = keyed_db            # on/off contrast that marks a keyed signal, not a carrier
        self.hist_frames = int(history_s * self.stft.frame_rate)
        self.detect_every = int(detect_every_s * self.stft.frame_rate)
        self.idle_close_s = idle_close_s
        self.start_time = time.time() if start_time is None else start_time
        self.on_spot = on_spot
        self.all_calls = all_calls
        self.on_text = on_text
        self.on_frames = on_frames          # every new block of FFT powers, for displays
        # The last history_s of FFT powers, one row per frame, as a ring: row _pos is next. (A row per bin made each
        # frame's writes touch a page per two bins, which on the board cost more than the FFTs.)
        self._ring = np.zeros((self.hist_frames, self.stft.n), dtype=np.float32)
        self._filled = 0
        self._pos = 0
        self._sums = np.zeros(self.stft.n)            # each bin's sum over the ring (with accel)
        self.channels: dict[int, Channel] = {}
        self.filter = SpotFilter()
        self.cq_seen: dict[str, list[tuple[float, float]]] = {}   # call -> (time, Hz) of copies in calling position
        self.spots: list[Spot] = []
        self.frames = 0
        self._since_detect = 0
        self.noise_power = 1.0
        # Keep away from the band edges, where the receiver's own filter rolls off.
        guard = int(0.04 * self.stft.n)
        self.usable = slice(guard, self.stft.n - guard)
        # Bins where no channel opens: the band edges, and frequency ranges to leave
        # alone (by default the FT8/FT4/WSPR/JS8 windows; see bandplan.py).
        if exclude is None:
            exclude = [(lo, hi) for _, lo, hi in digital_windows()]
        self.exclude = exclude
        self.wide_bins = max(3, int(round(280.0 / self.stft.bin_hz)))
        freqs = center_hz + self.stft.bin_offset_hz(np.arange(self.stft.n))
        half = self.stft.bin_hz
        self.allowed = np.zeros(self.stft.n, dtype=bool)
        self.allowed[self.usable] = True
        for lo, hi in exclude:
            self.allowed &= ~((freqs + half > lo) & (freqs - half < hi))

    @property
    def now(self) -> float:
        """Stream time in seconds."""
        return self.frames / self.stft.frame_rate

    def process(self, iq: np.ndarray) -> None:
        st = self.stages
        if st is None:
            self._process(iq)
            return
        t0 = time.perf_counter()
        self._process(iq, st)
        st["total"] = st.get("total", 0.0) + time.perf_counter() - t0

    def _process(self, iq: np.ndarray, st: dict[str, float] | None = None) -> None:
        # With the fabric, its frames go straight into the ring (one pass over each, not two), and the channels
        # read their bins from there; a display hook (on_frames) still gets the frames as an array.
        t = time.perf_counter() if st is not None else 0.0

        def lap(stage: str) -> None:
            nonlocal t
            now = time.perf_counter()
            st[stage] = st.get(stage, 0.0) + now - t
            t = now

        got = None if self.on_frames else self.stft.process_ring(iq, self._ring, self._sums, self._pos, self._filled)
        if got is not None:
            m, self._pos, self._filled = got
            if not m:
                return
            start = self._pos - m
            p = self._ring[start:self._pos] if start >= 0 else self._ring[np.arange(start, self._pos)]
        else:
            p = self.stft.process(iq)
            if not len(p):
                return
            self._push(p)
        if st is not None:
            lap("stft")
        if accel is not None:            # the same mean, from the running sums: no pass over the ring
            self.noise_power = float(np.median(self._sums[self.usable])) / self._filled
        else:
            self.noise_power = float(np.median(self._ring[:self._filled, self.usable].mean(axis=0)))
        noise_rms = np.sqrt(self.noise_power)
        self.frames += len(p)
        if st is not None:
            lap("noise")
        if self.on_frames:
            self.on_frames(p)
            if st is not None:
                lap("rows")
        chans = list(self.channels.values())
        if chans and accel is not None and hasattr(accel, "feed_channels") and isinstance(chans[0].decoder, accel.CwCore):
            # every decoder in one C++ call (the column, the square root, the decoding), then the text in Python,
            # channel by channel in the same order as below: no channel's text changes another's decoder
            t0 = time.perf_counter() if st is not None else 0.0
            got = dict(accel.feed_channels([ch.decoder for ch in chans],
                                           np.fromiter((ch.bin for ch in chans), np.int64, len(chans)), p, noise_rms))
            if st is not None:
                st["decode"] = st.get("decode", 0.0) + time.perf_counter() - t0
                st["feeds"] = st.get("feeds", 0.0) + len(chans)
            for i, ch in enumerate(chans):
                text = got.get(i)
                if text:
                    self._text(ch, text)
                elif not ch.junk and ch.tracker.pending:
                    self._spot(ch, ch.tracker.due(self.now))
        else:
            for ch in chans:
                self._feed(ch, np.sqrt(p[:, ch.bin]), noise_rms)
        if st is not None:
            lap("channels")
        self._since_detect += len(p)
        if self._since_detect >= self.detect_every and self._filled >= self.hist_frames // 2:
            self._since_detect = 0
            self.detect()
            if st is not None:
                lap("detect")

    def _push(self, p: np.ndarray) -> None:
        """Add frames (rows of p) to the ring, overwriting the oldest."""
        if accel is not None:
            self._pos, self._filled = accel.ring_push(self._ring, self._sums, self._pos, self._filled, p)
            return
        n = self.hist_frames
        p = p[-n:]
        m = len(p)
        first = min(m, n - self._pos)
        self._ring[self._pos:self._pos + first] = p[:first]
        self._ring[:m - first] = p[first:]
        self._pos = (self._pos + m) % n
        self._filled = min(n, self._filled + m)

    def _bin_history(self, k: int) -> np.ndarray:
        """One bin's frames in the ring, oldest first."""
        col = self._ring[:, k]
        if self._filled < self.hist_frames:
            return col[:self._filled].copy()
        return np.concatenate([col[self._pos:], col[:self._pos]])

    # --- detection -------------------------------------------------------
    def detect(self) -> None:
        # Frame order doesn't matter here, and every second frame is enough: a dit at 40 WPM is still three of
        # them, and it halves the board's work (the percentiles over thousands of bins are its costliest step).
        h = self._ring[:self._filled:2]
        p90 = percentile_cols(h, 90)
        floor = float(np.median(p90[self.usable]))
        cand = self.allowed & (p90 > floor * 10 ** (self.detect_db / 10))
        # the 10th percentile only where it can matter: a few bins, not thousands
        idx = np.flatnonzero(cand)
        cand[idx] = p90[idx] > percentile_cols(h, 10, idx) * 10 ** (self.keyed_db / 10)
        # local maxima only (within +-2 bins)
        padded = np.pad(p90, 2, constant_values=0)
        local_max = np.ones(self.stft.n, dtype=bool)
        for d in (-2, -1, 1, 2):
            local_max &= p90 >= padded[2 + d: 2 + d + self.stft.n]
        idx = np.flatnonzero(cand & local_max)
        accepted: list[int] = []
        for k in idx[np.argsort(-p90[idx])]:           # strongest first
            if any(abs(k - a) <= 3 for a in accepted):
                continue
            # skirts of a much stronger signal (keying sidebands) are not stations
            if any(abs(k - a) <= 10 and p90[a] > 300 * p90[k] for a in accepted):
                continue
            accepted.append(int(k))
        # Four or more peaks packed within a few hundred Hz are one wide signal
        # (packet, Olivia, MFSK...): open nothing new there. Three is not enough: two or
        # three CW stations working each other, or a small pileup, sit that close. Channels
        # already open stay open; if one is a wide signal, looks_like_junk quiets it.
        wide = {k for k in accepted if sum(abs(k - j) <= self.wide_bins for j in accepted) >= 4}
        for k in accepted:
            if k in wide:
                continue
            near = [b for b in self.channels if abs(k - b) <= 3]
            # A channel that opened off-centre (on the skirt of a signal, or on noise next to
            # it) would otherwise hold the slot for good: move it to a peak 6 dB stronger.
            # But a channel already copying calls may be a runner whose callers, a little
            # off frequency and louder, take turns with it: within two bins it hears them
            # anyway, so it stays. Further off it moves, and keeps its call history, so the
            # runner's CQs still add up when it comes back.
            carry = None
            if near and all(b != k and p90[k] > 4 * p90[b] for b in near):
                live = [b for b in near if self._copying(self.channels[b])]
                if live and all(abs(k - b) <= 2 for b in live):
                    continue
                if live:
                    carry = max((self.channels[b] for b in live), key=lambda c: len(c.tracker.seen))
                for b in near:
                    self._close(b, keep=self.channels[b] is carry)
                near = []
            if not near:
                self._open(k, p90, carry)
        for b, ch in list(self.channels.items()):
            if ch.decoder.idle_seconds() > self.idle_close_s and self.now - ch.opened > self.idle_close_s:
                self._close(b)

    @staticmethod
    def _copying(ch: Channel) -> bool:
        """Decoding real CW: not junk, and some call copied."""
        return not ch.junk and bool(ch.tracker.seen)

    def _open(self, k: int, p90: np.ndarray, carry: Channel | None = None) -> None:
        # refine the frequency: parabola through the log powers around the peak
        y0, y1, y2 = np.log(p90[k - 1: k + 2] + 1e-20)
        den = y0 - 2 * y1 + y2
        frac = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        ch = Channel(bin=k, offset_hz=self.stft.bin_offset_hz(k + float(np.clip(frac, -0.5, 0.5))),
                     decoder=CwDecoder(self.stft.frame_rate), tracker=CallTracker(all_calls=self.all_calls), opened=self.now)
        self.channels[k] = ch
        if carry is not None:
            # moved from a nearby bin: the old channel already decoded the recent history
            # into this call history, so warm up the decoder only
            ch.tracker, ch.text, ch.call = carry.tracker, carry.text, carry.call
            text = ch.decoder.feed(np.sqrt(self._bin_history(k)), np.sqrt(self.noise_power))
            ch.text = (ch.text + text)[-400:]
            return
        # warm start: decode the history we already have, so the first characters aren't lost
        self._feed(ch, np.sqrt(self._bin_history(k)), np.sqrt(self.noise_power))

    def _close(self, b: int, keep: bool = False) -> None:
        """keep: the call history moves to a new channel, so don't flush it here."""
        ch = self.channels.pop(b)
        if not ch.junk and not keep:
            self._spot(ch, ch.tracker.flush(self.now))       # don't lose calls still on hold
            self._remember(ch)
        if self.on_text and ch.decoder.symbol:
            self.on_text(ch, "\n")

    # --- decoding and spotting -------------------------------------------
    def _feed(self, ch: Channel, amp: np.ndarray, noise_rms: float) -> None:
        st = self.stages
        if st is None:
            text = ch.decoder.feed(amp, noise_rms)
        else:
            t = time.perf_counter()
            text = ch.decoder.feed(amp, noise_rms)
            st["decode"] = st.get("decode", 0.0) + time.perf_counter() - t
            st["feeds"] = st.get("feeds", 0.0) + 1
        if text:
            self._text(ch, text)
        elif not ch.junk and ch.tracker.pending:     # (due finds nothing when nothing is pending)
            self._spot(ch, ch.tracker.due(self.now))

    def _text(self, ch: Channel, text: str) -> None:
        """A channel decoded some text: update it and its calls."""
        ch.text = (ch.text + text)[-400:]
        ch.junk = looks_like_junk(ch.text, ch.decoder.wpm)
        if ch.junk:                       # keep decoding, so it recovers if real CW appears, but stay quiet
            return
        ch.snr_db, ch.wpm = ch.decoder.snr_db, ch.decoder.wpm
        if self.on_text:
            self.on_text(ch, text)
        self._spot(ch, ch.tracker.add_text(text, self.now, tag=(ch.decoder.snr_db, ch.decoder.wpm)))
        self._remember(ch)

    def _remember(self, ch: Channel) -> None:
        """Calls copied in calling position, across channels and minutes. A station that
        sends one clean CQ, listens, and CQs again minutes later (KB5YZY, five minutes
        apart) never has two copies in one channel's minute, and its channel closes in
        between. The same call copied cleanly in calling position twice, near the same
        frequency, is as good as two copies in a row."""
        copies, ch.tracker.cq_copies = ch.tracker.cq_copies, []
        f = self.center_hz + ch.offset_hz
        for call, t in copies:
            tag = ch.tracker.tags.get(call)
            past = [c for c in self.cq_seen.get(call, []) if t - c[0] < CQ_MEMORY_S]
            match = [c for c in past if t - c[0] > 5 and abs(f - c[1]) < CQ_MEMORY_HZ]
            # not a cut-short copy of a longer call heard calling there (KI5O of KI5OEZ, PY1I of PY1LOG)
            longer = any(truncation(call, other) and any(t - t0 < CQ_MEMORY_S and abs(f - f0) < CQ_MEMORY_HZ for t0, f0, _ in seen)
                         for other, seen in self.cq_seen.items())
            if match and call not in ch.tracker.worked and not longer:
                tags = [c[2] for c in match + [(t, f, tag)] if c[2] is not None]
                self._spot(ch, [(call, "CQ")], tag=max(tags) if tags else None)   # the stronger copy's SNR
            self.cq_seen[call] = past + [(t, f, tag)]

    def flush(self) -> None:
        """End of the stream: report the calls still on hold."""
        for ch in self.channels.values():
            if not ch.junk:
                self._spot(ch, ch.tracker.flush(self.now))
                self._remember(ch)

    def _spot(self, ch: Channel, calls: list[tuple[str, str]], tag=None) -> None:
        for call, kind in calls:
            # SNR and speed as of when this call was last copied: a held spot goes out
            # later, perhaps after the station stopped or while another one is sending
            snr, wpm = tag or ch.tracker.tags.get(call, (ch.snr_db, ch.wpm or ch.decoder.wpm))
            spot = Spot(time=self.start_time + self.now, freq_hz=self.center_hz + ch.offset_hz,
                        call=call, kind=kind, wpm=wpm, snr_db=snr + 10 * np.log10(self.stft.enbw_hz / 500.0))
            ch.call = call
            if self.filter.accept(spot):
                self.spots.append(spot)
                if self.on_spot:
                    self.on_spot(spot)

