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

from .bandplan import digital_windows
from .channelizer import Stft
from .decoder import CwDecoder
from .spotter import CallTracker, Spot, SpotFilter


@dataclasses.dataclass
class Channel:
    bin: int
    offset_hz: float              # refined frequency, from the IQ centre
    decoder: CwDecoder
    tracker: CallTracker
    text: str = ""                # everything decoded so far (trimmed)
    opened: float = 0.0           # stream time it was opened, s
    call: str = ""                # the last call spotted on this channel


class Skimmer:
    def __init__(self, fs: float, center_hz: float = 0.0, *, bin_hz: float = 47.0,
                 frame_rate: float = 200.0, detect_db: float = 6.0, keyed_db: float = 6.0,
                 history_s: float = 2.5, detect_every_s: float = 1.0, idle_close_s: float = 30.0,
                 start_time: float | None = None, all_calls: bool = False,
                 exclude: list[tuple[float, float]] | None = None,
                 on_spot: Callable[[Spot], None] | None = None,
                 on_text: Callable[[Channel, str], None] | None = None,
                 on_frames: Callable[[np.ndarray], None] | None = None):
        self.stft = Stft(fs, bin_hz, frame_rate)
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
        self.history = np.zeros((0, self.stft.n), dtype=np.float32)
        self.channels: dict[int, Channel] = {}
        self.filter = SpotFilter()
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
        p = self.stft.process(iq)
        if not len(p):
            return
        self.history = np.concatenate([self.history, p])[-self.hist_frames:]
        self.noise_power = float(np.median(self.history[:, self.usable].mean(axis=0)))
        noise_rms = np.sqrt(self.noise_power)
        self.frames += len(p)
        if self.on_frames:
            self.on_frames(p)
        for ch in list(self.channels.values()):
            self._feed(ch, np.sqrt(p[:, ch.bin]), noise_rms)
        self._since_detect += len(p)
        if self._since_detect >= self.detect_every and len(self.history) >= self.hist_frames // 2:
            self._since_detect = 0
            self.detect()

    # --- detection -------------------------------------------------------
    def detect(self) -> None:
        h = self.history
        p90 = np.percentile(h, 90, axis=0)
        p10 = np.percentile(h, 10, axis=0)
        floor = float(np.median(p90[self.usable]))
        cand = self.allowed & (p90 > floor * 10 ** (self.detect_db / 10)) & (p90 > p10 * 10 ** (self.keyed_db / 10))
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
        for k in accepted:
            if any(abs(k - b) <= 1 for b in self.channels):
                continue
            self._open(k, p90)
        for b, ch in list(self.channels.items()):
            if ch.decoder.idle_seconds() > self.idle_close_s and self.now - ch.opened > self.idle_close_s:
                self._close(b)

    def _open(self, k: int, p90: np.ndarray) -> None:
        # refine the frequency: parabola through the log powers around the peak
        y0, y1, y2 = np.log(p90[k - 1: k + 2] + 1e-20)
        den = y0 - 2 * y1 + y2
        frac = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        ch = Channel(bin=k, offset_hz=self.stft.bin_offset_hz(k + float(np.clip(frac, -0.5, 0.5))),
                     decoder=CwDecoder(self.stft.frame_rate), tracker=CallTracker(all_calls=self.all_calls), opened=self.now)
        self.channels[k] = ch
        # warm start: decode the history we already have, so the first characters aren't lost
        self._feed(ch, np.sqrt(self.history[:, k]), np.sqrt(self.noise_power))

    def _close(self, b: int) -> None:
        ch = self.channels.pop(b)
        if self.on_text and ch.decoder.symbol:
            self.on_text(ch, "\n")

    # --- decoding and spotting -------------------------------------------
    def _feed(self, ch: Channel, amp: np.ndarray, noise_rms: float) -> None:
        text = ch.decoder.feed(amp, noise_rms)
        if not text:
            return
        ch.text = (ch.text + text)[-400:]
        if self.on_text:
            self.on_text(ch, text)
        for call, kind in ch.tracker.add_text(text, self.now):
            spot = Spot(time=self.start_time + self.now, freq_hz=self.center_hz + ch.offset_hz,
                        call=call, kind=kind, wpm=ch.decoder.wpm,
                        snr_db=ch.decoder.snr_db + 10 * np.log10(self.stft.enbw_hz / 500.0))
            ch.call = call
            if self.filter.accept(spot):
                self.spots.append(spot)
                if self.on_spot:
                    self.on_spot(spot)
