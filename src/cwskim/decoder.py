"""Decode one CW signal from its envelope.

The input is the amplitude of one channel, one value per frame (5 ms by
default). The steps:

1. Levels. The noise level comes from the band (the channelizer's median
   bin). The key-down level is the largest value over the last few dits, so
   it follows fading. If the last six seconds never rise well above the
   noise, the decoder stays silent.
2. Key state. A light moving average, then two thresholds with hysteresis
   turn the envelope into key up / key down.
3. Runs. Consecutive frames with the same state make a run. A run shorter
   than a third of a dit between two runs of the other state is a glitch
   (noise or a fade) and is merged away.
4. Speed. The lengths of recent marks fall into two groups, dits and dahs,
   about 1:3 apart. Splitting them (Otsu's method on log length) gives the
   dit length, which adapts as the operator speeds up or slows down.
5. Symbols. A mark under two dits is a dit, otherwise a dah. A gap under two
   dits is inside a character, under five ends the character, longer ends the
   word. Characters come from the Morse table.

All of it runs on blocks of frames, so a channel costs a few array operations
per block plus a little Python per mark.
"""
from __future__ import annotations

import collections

import numpy as np

from . import morse

RAYLEIGH_MEAN = 0.8862          # mean amplitude of complex noise with unit rms
SMOOTH_DITS = 0.75              # envelope moving average, in dits


class CwDecoder:
    def __init__(self, frame_rate: float, wpm: float = 22.0, min_snr: float = 2.6):
        self.fr = frame_rate
        self.dit = frame_rate * morse.unit_seconds(wpm)      # in frames
        self.min_snr = min_snr        # key-down amplitude over mean noise amplitude
        self.hist = np.zeros(0, dtype=np.float32)
        self.hist_len = int(6 * frame_rate)
        self.tail = np.zeros(0, dtype=np.float32)
        self.sm_hist = np.zeros(0, dtype=np.float32)
        self.state = 0                # key state at the end of the last block
        self.run = 0                  # length of the run still open
        self.pending: list[list[int]] = []   # finished runs waiting for glitch checks
        self.flushed = False          # the open space already ended the character/word
        self.symbol = ""
        self.marks: collections.deque[float] = collections.deque(maxlen=40)
        self.frame = 0                # frames seen
        self.last_mark = -10 ** 9     # frame of the last key-down
        self.sig = 0.0
        self.noise = 0.0
        self.valid = False

    # --- reported values -------------------------------------------------
    @property
    def wpm(self) -> float:
        return self.fr * 1.2 / self.dit

    @property
    def snr_db(self) -> float:
        """Key-down power over noise power in this channel's bandwidth."""
        if self.noise <= 0 or self.sig <= self.noise:
            return 0.0
        ratio = (self.sig / (self.noise / RAYLEIGH_MEAN)) ** 2 - 1
        return 10 * np.log10(max(ratio, 1e-3))

    def idle_seconds(self) -> float:
        return (self.frame - self.last_mark) / self.fr

    # --- main entry ------------------------------------------------------
    def feed(self, amp: np.ndarray, noise_rms: float) -> str:
        """Feed a block of amplitudes; return any newly decoded text."""
        amp = np.asarray(amp, dtype=np.float32)
        out: list[str] = []
        self.hist = np.concatenate([self.hist, amp])[-self.hist_len:]
        self.noise = RAYLEIGH_MEAN * noise_rms
        long_sig = float(np.percentile(self.hist, 95))
        self.valid = long_sig > self.min_snr * self.noise
        self.sig = long_sig

        # Smooth over about a quarter of a dit, carrying samples across blocks.
        span = max(1, int(round(SMOOTH_DITS * self.dit)))
        x = np.concatenate([self.tail, amp])
        need = span - 1
        if len(self.tail) < need:
            x = np.concatenate([np.full(need - len(self.tail), x[0] if len(x) else 0, np.float32), x])
        sm = np.convolve(x, np.ones(span, np.float32) / span, mode="valid")[-len(amp):] if len(amp) else amp
        self.tail = x[-16:] if len(x) >= 16 else x

        # Key-down level, frame by frame: the largest smoothed value over the last
        # six dits, so the thresholds follow fading. It never drops below 45%
        # of the level over the last six seconds, so the gaps between words don't
        # pull it down into the noise.
        w = max(2, int(round(6 * self.dit)))
        past = self.sm_hist[-(w - 1):]
        pad = np.full(w - 1 - len(past), sm[0] if len(sm) else 0, np.float32)
        y = np.concatenate([pad, past, sm])
        local = np.lib.stride_tricks.sliding_window_view(y, w).max(axis=1)
        self.sm_hist = np.concatenate([self.sm_hist, sm])[-400:]
        local = np.maximum(local, max(0.45 * long_sig, 3.2 * self.noise))

        # Key state with hysteresis: above hi is down, below lo is up, between keeps the last state.
        if self.valid and len(sm):
            hi = self.noise + 0.55 * (local - self.noise)
            lo = self.noise + 0.40 * (local - self.noise)
            code = np.where(sm > hi, 1, np.where(sm < lo, 0, -1))
        else:
            code = np.zeros(len(amp), dtype=int)
        state = self._hold(code, self.state)

        # Runs: where the state changes, a run ends.
        edges = np.flatnonzero(np.diff(np.concatenate([[self.state], state])))
        pos = 0
        for e in edges:                      # e: index of the first frame of the new state
            self.run += e - pos
            out.extend(self._finish_run(self.state, self.run))
            self.state = 1 - self.state
            self.run = 0
            pos = e
        self.run += len(state) - pos
        self.frame += len(amp)
        if np.any(state):
            self.last_mark = self.frame - (len(state) - 1 - int(np.flatnonzero(state)[-1]))

        # A long open gap ends the character and then the word without waiting for the next mark.
        if self.state == 0 and not self.flushed and self.run > 5 * self.dit:
            out.extend(self._drain(force=True))
            out.append(self._end_char())
            out.append(" ")
            self.flushed = True
        return "".join(out)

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
            self._update_speed()
            self.symbol += "." if length < 2 * self.dit else "-"
            if len(self.symbol) > 8:          # runaway: not Morse
                self.symbol = ""
                return [morse.UNKNOWN]
            return []
        if length < 2 * self.dit:
            return []
        if length < 5 * self.dit:
            return [self._end_char()]
        return [self._end_char(), " "]

    def _end_char(self) -> str:
        if not self.symbol:
            return ""
        ch = morse.decode_symbol(self.symbol)
        self.symbol = ""
        return ch

    def _update_speed(self) -> None:
        if len(self.marks) < 4:
            return
        d = np.log(np.sort(np.asarray(self.marks)))
        best, split = -1.0, 0
        for i in range(1, len(d)):           # Otsu: the split with most variance between groups
            w1, w2 = i, len(d) - i
            between = w1 * w2 * (d[:i].mean() - d[i:].mean()) ** 2
            if between > best:
                best, split = between, i
        short, long_ = np.exp(d[:split].mean()), np.exp(d[split:].mean())
        if 2.0 <= long_ / short <= 4.5:
            n1, n2 = split, len(d) - split
            est = (short * n1 + long_ / 3 * n2) / (n1 + n2)
        else:                                 # one group only: dits or dahs?
            m = np.exp(d.mean())
            est = m if m < 2 * self.dit else m / 3
        lo, hi = self.fr * 1.2 / 55, self.fr * 1.2 / 8
        self.dit = 0.7 * self.dit + 0.3 * float(np.clip(est, lo, hi))
