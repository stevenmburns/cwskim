"""FT8 and FT4 from an IQ recording, decoded by WSJT-X's jt9.

The recording's band is cut down to what a WSJT-X user hears on a USB radio
at the mode's dial frequency: real audio, 12 ksps, the dial at 0 Hz and only
what is above it (upper sideband). Each UTC slot (15 s for FT8, 7.5 s for FT4)
becomes a WAV named for the slot's start time, and jt9 decodes the lot.

The cut is done per slot in the frequency domain. One FFT of the slot (with a
second of margin either side) at the recording's rate, keep the bins from the
dial up to 6 kHz above it, and an inverse real FFT 1/16 the length gives the
audio at 12 ksps. That is an exact brick wall: nothing below the dial (the
other sideband) and nothing above 6 kHz can fold in.

Recordings carry their start time in the name, to the second, from the PC's
clock when recording began. Slot boundaries need better than a second, so
`offset_s` corrects it: the true start is the named start plus offset_s.
jt9 reports each decode's DT, its time offset in the slot, which is about 0
for stations with good clocks. `sweep` tries a few offsets and suggests the
one that brings the median DT to its usual small value.
"""
from __future__ import annotations

import calendar
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass

import numpy as np

FS_AUDIO = 12000
MODES = {"ft8": (15.0, "-8"), "ft4": (7.5, "-5")}
DIALS = {   # kHz, the WSJT-X defaults
    "ft8": [1840, 3573, 7074, 10136, 14074, 18100, 21074, 24915, 28074, 50313],
    "ft4": [3575, 7047.5, 10140, 14080, 18104, 21140, 24919, 28180, 50318],
}
MARGIN_S = 1.0
TOP_HZ = 6000.0          # audio kept above the dial (Nyquist at 12 ksps)
LINE = re.compile(r"^(\d{6})\s+(-?\d+)\s+(-?\d+\.\d)\s+(\d+)\s+([~+])\s+(.*?)\s*$")


@dataclass
class Decode:
    t: float            # slot start, Unix time
    snr: int
    dt: float           # seconds from the slot start
    audio_hz: int
    freq_hz: float      # on the air: dial + audio
    message: str

    def __str__(self) -> str:
        return (f"{time.strftime('%H%M%S', time.gmtime(self.t))} {self.snr:4d} {self.dt:5.1f} "
                f"{self.freq_hz / 1e3:10.3f}  {self.message}")


class Recording:
    """Random access to an IQ WAV or FLAC (I left, Q right), by time."""

    def __init__(self, path: str, center_hz: float, start: float, swap_iq: bool = False):
        self.path, self.center_hz, self.start, self.swap_iq = path, center_hz, start, swap_iq
        if path.lower().endswith(".flac"):
            import soundfile
            self._sf = soundfile.SoundFile(path)
            self.fs, self.frames = float(self._sf.samplerate), self._sf.frames
            self._w = None
        else:
            self._sf = None
            self._w = wave.open(path, "rb")
            self.fs, self.frames = float(self._w.getframerate()), self._w.getnframes()
        self.length_s = self.frames / self.fs

    def read(self, t0: float, seconds: float) -> np.ndarray:
        """IQ from Unix time t0, zero where the recording doesn't reach."""
        n = int(round(seconds * self.fs))
        first = int(round((t0 - self.start) * self.fs))
        out = np.zeros(n, dtype=np.complex64)
        a, b = max(first, 0), min(first + n, self.frames)
        if b <= a:
            return out
        if self._sf is not None:
            self._sf.seek(a)
            x = self._sf.read(b - a, dtype="float32", always_2d=True)
        else:
            from .sources import _pcm_to_float
            self._w.setpos(a)
            x = _pcm_to_float(self._w.readframes(b - a), self._w.getsampwidth()).reshape(-1, 2)
        i, q = (x[:, 1], x[:, 0]) if self.swap_iq else (x[:, 0], x[:, 1])
        out[a - first: b - first] = i + 1j * q
        return out

    def close(self) -> None:
        (self._sf or self._w).close()


def usb_audio(iq: np.ndarray, fs: float, dial_offset_hz: float) -> np.ndarray:
    """Real audio at 12 ksps: the upper sideband above dial_offset_hz (from the
    recording's centre), 0 to 6 kHz."""
    n = len(iq)
    dec = fs / FS_AUDIO
    if abs(dec - round(dec)) > 1e-9 or n % round(dec):
        raise ValueError("need fs a multiple of 12 kHz and a whole number of audio samples")
    m = n // int(round(dec))
    spec = np.fft.fft(iq)
    df = fs / n
    k0 = int(round(dial_offset_hz / df))
    if abs(k0 * df - dial_offset_hz) > 1e-6 * fs:
        # Off the bin grid: shift in time first so the dial lands on a bin.
        frac = dial_offset_hz - k0 * df
        iq = iq * np.exp(-2j * np.pi * frac * np.arange(n) / fs).astype(np.complex64)
        spec = np.fft.fft(iq)
    keep = m // 2 + 1                       # rfft bins 0..6 kHz of the audio
    idx = (k0 + np.arange(keep)) % n
    half = spec[idx].copy()
    half[0] = half[0].real                  # the dial itself: a real DC term
    # x(t) has these bins on the positive side only; the real part of it is
    # half of x + x*, and irfft builds that from one side. Scale for the
    # shorter inverse transform.
    return np.fft.irfft(half, m) * (m / n)


def slots(rec: Recording, period: float, offset_s: float = 0.0) -> list[float]:
    """Start times of the whole slots inside the recording, given the offset."""
    t0, t1 = rec.start + offset_s, rec.start + offset_s + rec.length_s
    first = np.ceil(t0 / period) * period
    return [float(t) for t in np.arange(first, t1 - period + 1e-6, period)]


def slot_audio(rec: Recording, t: float, period: float, dial_hz: float, offset_s: float = 0.0) -> np.ndarray:
    """One slot of USB audio. `t` is the true UTC slot start; the recording's own
    clock is offset_s behind, so its samples for t sit at t - offset_s."""
    iq = rec.read(t - offset_s - MARGIN_S, period + 2 * MARGIN_S)
    a = usb_audio(iq, rec.fs, dial_hz - rec.center_hz)
    k = int(MARGIN_S * FS_AUDIO)
    return a[k: k + int(round(period * FS_AUDIO))]


def write_wav(path: str, audio: np.ndarray) -> None:
    rms = float(np.sqrt(np.mean(audio ** 2))) or 1.0
    pcm = np.clip(np.round(audio * (2000.0 / rms)), -32767, 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(FS_AUDIO)
        w.writeframes(pcm.tobytes())


def jt9_path() -> str:
    p = shutil.which("jt9")
    if not p:
        raise FileNotFoundError("jt9 not found: install WSJT-X (it ships jt9)")
    return p


def run_jt9(wavs: list[tuple[float, str]], mode: str, depth: int = 3, workdir: str | None = None) -> list[tuple[float, str]]:
    """jt9 over the slot files; [(slot start, decode line)]. jt9 takes the time
    from the file name, so each file is named for its slot, one per call."""
    out = []
    for t, path in wavs:
        r = subprocess.run([jt9_path(), MODES[mode][1], "-d", str(depth), "-p", str(int(MODES[mode][0])), path],
                           cwd=workdir or os.path.dirname(path), capture_output=True, text=True, timeout=120)
        out += [(t, line) for line in r.stdout.splitlines()]
    return out


def parse(lines: list[tuple[float, str]], dial_hz: float) -> list[Decode]:
    out = []
    for t, line in lines:
        m = LINE.match(line.strip())
        if m:
            _, snr, dt, hz, _, msg = m.groups()
            out.append(Decode(t, int(snr), float(dt), int(hz), dial_hz + int(hz), msg))
    return out


def decode(rec: Recording, mode: str = "ft8", dial_hz: float | None = None, offset_s: float = 0.0,
           depth: int = 3, max_slots: int | None = None, on_slot=None) -> list[Decode]:
    """Decode every whole slot in the recording."""
    period = MODES[mode][0]
    dial_hz = dial_hz or dial_for(rec, mode)
    ts = slots(rec, period, offset_s)[:max_slots]
    out: list[Decode] = []
    with tempfile.TemporaryDirectory(prefix="cwskim-ft8-") as tmp:
        for t in ts:
            # jt9 prints the time from the name (whole seconds); Decode keeps t itself.
            path = os.path.join(tmp, time.strftime("%y%m%d_%H%M%S", time.gmtime(np.floor(t))) + ".wav")
            write_wav(path, slot_audio(rec, t, period, dial_hz, offset_s))
            got = parse(run_jt9([(t, path)], mode, depth, tmp), dial_hz)
            os.remove(path)
            out += got
            if on_slot:
                on_slot(t, got)
    return out


def dial_for(rec: Recording, mode: str) -> float:
    """The mode's standard dial frequency inside the recording's band."""
    lo, hi = rec.center_hz - rec.fs / 2, rec.center_hz + rec.fs / 2
    for khz in DIALS[mode]:
        if lo < khz * 1e3 and khz * 1e3 + 3000 < hi:
            return khz * 1e3
    raise ValueError(f"no standard {mode.upper()} frequency within {lo / 1e6:.3f}-{hi / 1e6:.3f} MHz")


def recording_start(path: str) -> float | None:
    m = re.search(r"(\d{8})_(\d{6})Z", os.path.basename(path))
    if not m:
        return None
    return float(calendar.timegm(time.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")))


def estimate_offset(rec: Recording, mode: str = "ft8", dial_hz: float | None = None,
                    n_slots: int = 2, guess: float = 0.0) -> tuple[float, int]:
    """(offset_s, decodes it rests on): decode a few slots with `guess`, then move
    the slots by the decodes' median DT so the typical station sits at DT 0. A
    negative DT means the slots were cut late: the recording started later than
    the guess says, so the offset grows.
    jt9 finds signals with DT from about -2.5 to +2.5 s, so the guess only has
    to be that close; `sweep` maps the whole range when it isn't."""
    d = decode(rec, mode, dial_hz, guess, depth=1, max_slots=n_slots)
    if not d:
        return guess, 0
    return round(guess - float(np.median([x.dt for x in d])), 2), len(d)


def sweep(rec: Recording, mode: str = "ft8", dial_hz: float | None = None, offsets=None,
          slots_per_try: int = 4, depth: int = 1) -> list[tuple[float, int, float]]:
    """[(offset, decodes, median DT)] over a few slots for each trial offset."""
    period = MODES[mode][0]
    if offsets is None:
        offsets = np.arange(-period / 2, period / 2, 1.0 if mode == "ft8" else 0.5)
    rows = []
    for off in offsets:
        d = decode(rec, mode, dial_hz, float(off), depth, max_slots=slots_per_try)
        rows.append((float(off), len(d), float(np.median([x.dt for x in d])) if d else float("nan")))
    return rows
