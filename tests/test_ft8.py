import os
import shutil
import subprocess
import wave

import numpy as np
import pytest

from cwskim import ft8
from cwskim.sources import IqRecorder

FS = 48000.0
CENTER, DIAL = 14.060e6, 14.074e6


def _iq_tone(f_off, n, fs=FS):
    return np.exp(2j * np.pi * f_off * np.arange(n) / fs).astype(np.complex64)


def _level_db(a, f, fs=ft8.FS_AUDIO):
    w = np.hanning(len(a))
    return 20 * np.log10(abs(np.sum(a * w * np.exp(-2j * np.pi * f * np.arange(len(a)) / fs))) / w.sum() + 1e-30)


def test_usb_audio_keeps_the_upper_sideband_only():
    n = int(4 * FS)
    off = DIAL - CENTER
    usb = ft8.usb_audio(_iq_tone(off + 1000, n), FS, off)
    lsb = ft8.usb_audio(_iq_tone(off - 1000, n), FS, off)
    assert len(usb) == n // 4
    assert _level_db(usb, 1000) > _level_db(lsb, 1000) + 100
    # Exactly at 1 kHz: no stray energy elsewhere.
    assert _level_db(usb, 1500) < _level_db(usb, 1000) - 80


def test_usb_audio_off_the_bin_grid():
    n = int(3 * FS)
    off = DIAL - CENTER + 0.37                       # not a multiple of fs/n
    a = ft8.usb_audio(_iq_tone(off + 800, n), FS, off)
    assert _level_db(a, 800) > _level_db(a, 820) + 40


def test_parse_reads_jt9_lines():
    lines = [(0.0, "204745   -5  -0.1 1510 +  WE2N KO4WSU R+02"),
             (0.0, "204745   16  -0.8 2554 ~  KJ7MMU KE7VVP +00         "),
             (0.0, "<DecodeFinished>   0   1        0")]
    d = ft8.parse(lines, DIAL)
    assert [x.message for x in d] == ["WE2N KO4WSU R+02", "KJ7MMU KE7VVP +00"]
    assert d[1].snr == 16 and d[1].dt == -0.8 and d[1].freq_hz == DIAL + 2554


class _Fake:
    def __init__(self, start, length_s):
        self.start, self.length_s = start, length_s


def test_slots_are_whole_utc_slots_inside_the_recording():
    t0 = 1_800_000_007.0                            # 7 s past a slot boundary
    assert ft8.slots(_Fake(t0, 50.0), 15.0) == [t0 + 8, t0 + 23]
    # The recording really started 0.6 s later: the same slots, it still covers them.
    assert ft8.slots(_Fake(t0, 50.0), 15.0, 0.6) == [t0 + 8, t0 + 23]
    assert ft8.slots(_Fake(t0, 50.0), 7.5) == [t0 + 0.5, t0 + 8, t0 + 15.5, t0 + 23, t0 + 30.5, t0 + 38]


def test_dial_for_picks_the_band_s_frequency():
    rec = _Fake(0, 0)
    rec.center_hz, rec.fs = CENTER, 192000.0
    assert ft8.dial_for(rec, "ft8") == 14.074e6
    assert ft8.dial_for(rec, "ft4") == 14.080e6


def test_recording_start_to_the_millisecond():
    assert ft8.recording_start("hl2_20m_14074000Hz_192k_20261209_203634.912Z.flac") == pytest.approx(1796848594.912)
    assert ft8.recording_start("hl2_20m_14060000Hz_192k_20261207_213940Z.flac") == 1796679580.0
    assert ft8.recording_start("rx.wav") is None


needs_wsjtx = pytest.mark.skipif(not (shutil.which("jt9") and shutil.which("ft8sim")),
                                 reason="needs WSJT-X's jt9 and ft8sim")


@needs_wsjtx
def test_decodes_a_simulated_recording_and_finds_its_clock(tmp_path):
    # Two slots of ft8sim audio (CQ K1ABC FN42 at 1500 Hz, DT 0), as the upper
    # sideband of an IQ recording centred 14 kHz below the dial.
    subprocess.run(["ft8sim", "CQ K1ABC FN42", "1500", "0", "0", "0", "2", "-5"], cwd=tmp_path,
                   check=True, capture_output=True)
    audio = []
    for name in sorted(p for p in os.listdir(tmp_path) if p.endswith(".wav")):
        with wave.open(str(tmp_path / name)) as w:
            audio.append(np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float))
    a = np.concatenate(audio + [np.zeros(ft8.FS_AUDIO * 3)])
    # Real audio at 12 ksps -> analytic -> 48 ksps -> up to the dial.
    spec = np.fft.fft(a)
    m = len(a)
    up = np.zeros(m * 4, dtype=complex)
    up[1: m // 2] = 2 * spec[1: m // 2]
    iq = np.fft.ifft(up) * 4
    iq = iq * np.exp(2j * np.pi * (DIAL - CENTER) * np.arange(len(iq)) / FS)
    # The recording is named for a slot boundary but really started 0.6 s later,
    # so its first 0.6 s of signal is missing.
    late = 0.6
    iq = iq[int(late * FS):]
    iq = (0.3 * iq / np.abs(iq).max()).astype(np.complex64)
    iq += (0.002 * (np.random.default_rng(1).standard_normal((len(iq), 2)) @ [1, 1j])).astype(np.complex64)
    path = str(tmp_path / "hl2_20m_14060000Hz_48k_20261207_120000Z.wav")
    r = IqRecorder(path, FS)
    r.write(iq)
    r.close()

    rec = ft8.Recording(path, CENTER, ft8.recording_start(path))
    offset, n = ft8.estimate_offset(rec, "ft8", n_slots=1)
    assert n >= 1 and offset == pytest.approx(late, abs=0.15)
    d = ft8.decode(rec, "ft8", offset_s=offset)
    # Only the 12:00:15 slot is whole: the recording starts at 12:00:00.6.
    assert [x.message for x in d] == ["CQ K1ABC FN42"]
    assert d[0].freq_hz == pytest.approx(DIAL + 1500, abs=3)
    assert abs(d[0].dt) <= 0.15
