"""The whole skimmer on synthetic bands, with fixed seeds so results are repeatable."""
import numpy as np

from cwskim import evaluate, synth
from cwskim.skimmer import Skimmer


def test_one_strong_station_decodes_exactly():
    st = [synth.Station(call="K1ABC", offset_hz=1234.0, wpm=25, snr_db=20, text="CQ TEST K1ABC K1ABC",
                        jitter=0.0, gap_s=1.0, start_s=0.5)]
    r = evaluate.run(st, fs=48000, seconds=40, seed=3)
    assert r.found == 1
    assert r.rows[0]["cer"] < 0.03
    assert r.spotted == 1 and r.spots == 1


def test_busy_band():
    st = synth.make_stations(14, 0.4 * 48000, seed=1, snr_db=(8, 25))
    r = evaluate.run(st, fs=48000, seconds=45, seed=1)
    assert r.found == r.stations
    assert r.mean_cer < 0.10
    assert r.recall >= 0.8
    assert r.precision == 1.0


def test_noise_only_gives_no_spots():
    r = evaluate.run([], fs=48000, seconds=20, seed=5)
    assert r.spots == 0


def test_spot_frequency_and_center():
    fs = 48000
    st = [synth.Station(call="W1AW", offset_hz=-3000.0, wpm=22, snr_db=20, text="CQ CQ DE W1AW W1AW K",
                        jitter=0.0, gap_s=1.0)]
    iq = synth.render(st, fs, 40, seed=2)
    sk = Skimmer(fs, 7.030e6, start_time=0)
    for i in range(0, len(iq), 4800):
        sk.process(iq[i:i + 4800])
    assert [s.call for s in sk.spots] == ["W1AW"]
    assert abs(sk.spots[0].freq_hz - 7.027e6) < 30
    assert abs(sk.spots[0].wpm - 22) < 3
    assert 15 < sk.spots[0].snr_db < 25


def test_digital_windows_are_skipped():
    # 14.060 MHz centre: one CW station at 14.050, one sitting in the FT8 window (14.074-14.077)
    fs, center = 48000, 14.060e6
    st = [synth.Station(call="K1ABC", offset_hz=-10000.0, wpm=25, snr_db=20, text="CQ TEST K1ABC K1ABC", jitter=0.0, gap_s=1.0),
          synth.Station(call="W2XYZ", offset_hz=15500.0, wpm=25, snr_db=20, text="CQ TEST W2XYZ W2XYZ", jitter=0.0, gap_s=1.0)]
    iq = synth.render(st, fs, 35, seed=4)
    calls = {}
    for exclude in (None, []):
        sk = Skimmer(fs, center, start_time=0, exclude=exclude)
        for i in range(0, len(iq), 4800):
            sk.process(iq[i:i + 4800])
        calls[exclude is None] = {s.call for s in sk.spots}
    assert calls[True] == {"K1ABC"}                 # default: the FT8 window is left alone
    assert calls[False] == {"K1ABC", "W2XYZ"}       # --keep-digital: both


def test_rtty_next_to_cw_is_not_decoded_or_spotted():
    """An RTTY signal (170 Hz shift, 45.45 baud, random bits) beside a CW station."""
    fs, seconds = 48000, 40
    rng = np.random.default_rng(9)
    st = [synth.Station(call="K1ABC", offset_hz=-3000.0, wpm=25, snr_db=18, text="CQ TEST K1ABC K1ABC",
                        jitter=0.0, gap_s=1.0)]
    iq = synth.render(st, fs, seconds, seed=9)
    n = len(iq)
    bits = rng.integers(0, 2, int(seconds * 45.45) + 1)
    f = 4000.0 + 170.0 * bits[(np.arange(n) * 45.45 / fs).astype(int)]
    amp = np.sqrt(500.0 / fs * 10 ** (18 / 10))
    iq = iq + (amp * np.exp(2j * np.pi * np.cumsum(f) / fs)).astype(np.complex64)
    sk = Skimmer(fs, 0.0, start_time=0)
    for i in range(0, n, 4800):
        sk.process(iq[i:i + 4800])
    assert [s.call for s in sk.spots] == ["K1ABC"]
    shown = [c for c in sk.channels.values() if not c.junk and c.text.strip() and abs(c.offset_hz - 4085) < 400]
    assert shown == [], [(c.offset_hz, c.text[-60:]) for c in shown]


def test_held_spot_carries_the_snr_from_while_it_was_keying():
    """A station sends one CQ and listens. Its spot comes out after the 15 s hold,
    when the decoder's level has fallen to the noise (-5 dB on the real band)."""
    fs = 48000
    st = [synth.Station(call="K1ABC", offset_hz=1000.0, wpm=25, snr_db=20, text="CQ TEST K1ABC K1ABC",
                        jitter=0.0, gap_s=60.0, start_s=1.0)]
    iq = synth.render(st, fs, 30, seed=6)
    sk = Skimmer(fs, 7.0e6, start_time=0)
    for i in range(0, len(iq), 4800):
        sk.process(iq[i:i + 4800])
    assert [s.call for s in sk.spots] == ["K1ABC"]
    ch = next(iter(sk.channels.values()))
    assert ch.decoder.snr_db < ch.snr_db - 15     # the stale value the spot must not use
    assert 15 < sk.spots[0].snr_db < 25


def test_call_on_hold_at_end_of_stream_is_flushed():
    fs = 48000
    st = [synth.Station(call="K1ABC", offset_hz=1000.0, wpm=25, snr_db=20, text="CQ TEST K1ABC K1ABC",
                        jitter=0.0, gap_s=60.0, start_s=1.0)]
    iq = synth.render(st, fs, 14, seed=6)
    sk = Skimmer(fs, 7.0e6, start_time=0)
    for i in range(0, len(iq), 4800):
        sk.process(iq[i:i + 4800])
    assert sk.spots == []                         # still on hold when the stream ends...
    sk.flush()
    assert [s.call for s in sk.spots] == ["K1ABC"]   # ...and reported by the flush


def test_three_cw_stations_close_together_are_not_a_wide_signal():
    """Three stations 200 Hz apart (a QSO next to a CQ, as at 14028 kHz in the replay)
    all decode; only four or more packed peaks count as one wide signal."""
    fs = 48000
    st = [synth.Station(call=c, offset_hz=f, wpm=w, snr_db=s, text=f"CQ TEST {c} {c}", jitter=0.0, gap_s=1.0)
          for c, f, w, s in (("K6RIM", 1000.0, 24, 22), ("K6DDJ", 1200.0, 28, 18), ("AB2IQG", 1400.0, 20, 20))]
    iq = synth.render(st, fs, 40, seed=7)
    sk = Skimmer(fs, 7.0e6, start_time=0)
    for i in range(0, len(iq), 4800):
        sk.process(iq[i:i + 4800])
    sk.flush()
    assert {s.call for s in sk.spots} == {"K6RIM", "K6DDJ", "AB2IQG"}


def test_off_centre_channel_gives_way_to_the_real_signal():
    """c15 at 21019.0: a channel opened 94 Hz low, on junk beside JM7OLW, and held the
    slot for good. A peak 6 dB stronger within 3 bins now takes the channel over."""
    fs = 48000
    sk = Skimmer(fs, 7.0e6, start_time=0)
    # first a weak keyed signal three bins low, then a strong station at the real frequency
    weak = [synth.Station(call="W2XYZ", offset_hz=1000.0 - 3 * sk.stft.bin_hz, wpm=25, snr_db=10,
                          text="E E E E E E E E E E E E", jitter=0.0, gap_s=0.5, start_s=0.2)]
    strong = [synth.Station(call="JM7OLW", offset_hz=1000.0, wpm=24, snr_db=28, text="CQ CQ DX JM7OLW JM7OLW K",
                            jitter=0.0, gap_s=1.0, start_s=0.2)]
    iq = np.concatenate([synth.render(weak, fs, 8, seed=11), synth.render(strong, fs, 40, seed=12)])
    for i in range(0, len(iq), 4800):
        sk.process(iq[i:i + 4800])
    sk.flush()
    assert "JM7OLW" in {s.call for s in sk.spots}


def test_spot_snr_is_the_callers_not_a_weaker_station_answering():
    """A strong station calls CQ; a weak one answers on the same frequency afterwards.
    The spot (held 15 s) carries the caller's SNR, not the answering station's."""
    fs = 48000
    caller = synth.Station(call="K1ABC", offset_hz=1000.0, wpm=25, snr_db=25, text="CQ CQ DE K1ABC K1ABC K",
                           jitter=0.0, gap_s=60.0, start_s=0.5)
    answer = synth.Station(call="W2XYZ", offset_hz=1000.0, wpm=25, snr_db=8, text="K1ABC DE W2XYZ W2XYZ 5NN TU 5NN TU",
                           jitter=0.0, gap_s=60.0, start_s=12.0)
    iq = synth.render([caller, answer], fs, 35, seed=13)
    sk = Skimmer(fs, 7.0e6, start_time=0)
    for i in range(0, len(iq), 4800):
        sk.process(iq[i:i + 4800])
    sk.flush()
    spots = {s.call: s for s in sk.spots}
    assert "K1ABC" in spots and spots["K1ABC"].snr_db > 18


def _segments(parts, fs, seed):
    """Render (stations, seconds) pieces one after another: overs that take turns."""
    return np.concatenate([synth.render(st, fs, secs, seed=seed + i) for i, (st, secs) in enumerate(parts)])


def test_runner_and_caller_taking_turns_close_together_keep_one_call_history():
    """14036.0 KI5OEZ and 14064.9 KB5YZY: a runner and its stronger callers alternate
    59 Hz apart. Each over moved the channel to the louder one and started its call
    history afresh, so the runner's CQs (one copy per over) never added up."""
    fs = 48000
    sk = Skimmer(fs, 14.06e6, start_time=0)
    runner = [synth.Station(call="KB5YZY", offset_hz=1000.0, wpm=22, snr_db=14, text="CQ POTA DE KB5YZY K",
                            jitter=0.0, gap_s=60.0, start_s=0.3)]
    def caller(call):
        return [synth.Station(call=call, offset_hz=1059.0, wpm=24, snr_db=24,
                              text=f"KB5YZY DE {call} {call} 5NN", jitter=0.0, gap_s=60.0, start_s=0.3)]
    iq = _segments([(runner, 11), (caller("W2XYZ"), 13), (runner, 11), (caller("K3ABC"), 13), (runner, 11)], fs, 21)
    for i in range(0, len(iq), 4800):
        sk.process(iq[i:i + 4800])
    sk.flush()
    assert "KB5YZY" in {s.call for s in sk.spots}


def test_slow_station_at_zero_beat_keeps_its_long_dahs():
    """KD0V on 14060.000 at about 10 WPM, where the radio was tuned: a 0 is five dahs,
    two seconds of nearly continuous key-down. A DC tracker (a running mean of the IQ)
    took the station's own carrier for the DC offset and broke its dahs ("K D TTMT
    V"). With no tracker it decodes; the radio's real offset is far below it."""
    fs = 48000
    st = [synth.Station(call="KD0V", offset_hz=0.4, wpm=10, snr_db=26, text="CQ CQ DE KD0V KD0V K",
                        jitter=0.0, gap_s=1.5, start_s=0.5)]
    iq = synth.render(st, fs, 75, seed=23)
    sk = Skimmer(fs, 14.06e6, start_time=0)
    for i in range(0, len(iq), 4800):
        sk.process(iq[i:i + 4800])
    sk.flush()
    texts = " ".join(c.text for c in sk.channels.values())
    assert "KD0V" in texts.replace(" ", ""), texts
    assert [s.call for s in sk.spots] == ["KD0V"]


def test_band_centres_put_dc_where_the_skimmer_skips():
    """Each band's centre, where the receiver's DC offset lands, is inside a digital
    window the skimmer leaves alone, and its CW segment is inside the usable band."""
    from cwskim.cli import BAND_CENTERS
    cw = {"160": (1.800e6, 1.840e6), "80": (3.500e6, 3.570e6), "40": (7.000e6, 7.070e6),
          "30": (10.100e6, 10.130e6), "20": (14.000e6, 14.070e6), "17": (18.068e6, 18.095e6),
          "15": (21.000e6, 21.070e6), "12": (24.890e6, 24.915e6), "10": (28.000e6, 28.070e6)}
    for band, centre in BAND_CENTERS.items():
        sk = Skimmer(192000, centre, start_time=0)
        assert not sk.allowed[sk.stft.n // 2], band
        lo, hi = (sk.stft.offset_to_bin(f - centre) for f in cw[band])
        assert sk.usable.start <= lo and hi < sk.usable.stop, band
        assert sk.allowed[lo:hi].mean() > 0.9, band        # all but WSPR/JS8 slivers inside it


def test_two_single_cqs_minutes_apart_are_spotted():
    """14064.9 KB5YZY: two clean CQs five minutes apart, each in a channel that closed
    in between, so neither channel ever had two copies."""
    fs = 48000
    st = [synth.Station(call="KB5YZY", offset_hz=1000.0, wpm=22, snr_db=18, text="CQ POTA DE KB5YZY K",
                        jitter=0.0, gap_s=100.0, start_s=0.5)]
    iq = synth.render(st, fs, 125, seed=23)
    sk = Skimmer(fs, 14.06e6, start_time=0)
    opened = []
    real_open = sk._open
    sk._open = lambda k, p90, carry=None: (opened.append(sk.now), real_open(k, p90, carry))
    for i in range(0, len(iq), 4800):
        sk.process(iq[i:i + 4800])
    sk.flush()
    assert len(opened) == 2                        # the first channel closed before the second CQ
    assert [s.call for s in sk.spots] == ["KB5YZY"]


def test_score_against_rbn(tmp_path, capsys):
    """cwskim score on a recording and an RBN day file: a confirmed spot, a miscopy,
    a miss with no channel, a garbled miss, and what isn't scored."""
    from cwskim import cli
    fs, center = 48000, 14.03e6
    st = [synth.Station(call="K1ABC", offset_hz=-5000.0, wpm=24, snr_db=20, text="CQ CQ DE K1ABC K1ABC K",
                        jitter=0.0, gap_s=1.0, start_s=0.5),
          synth.Station(call="W9XYZ", offset_hz=6000.0, wpm=24, snr_db=20, text="CQ CQ DE W9XYZ W9XYZ K",
                        jitter=0.0, gap_s=1.0, start_s=0.8)]
    wav = tmp_path / f"hl2_20m_{int(center)}Hz_48k_20261207_204739Z.wav"
    synth.write_iq_wav(str(wav), synth.render(st, fs, 40, seed=4), fs)
    hdr = "callsign,de_pfx,de_cont,freq,band,dx,dx_pfx,dx_cont,mode,db,date,speed,tx_mode"
    rows = [hdr,
            "S1,K,NA,14025.0,20m,K1ABC,K,NA,CQ,20,2026-12-07 20:47:50,24,CW",      # we spot it: confirmed
            "S2,K,NA,14025.1,20m,K1ABC,K,NA,CQ,18,2026-12-07 20:48:05,24,CW",
            "S1,K,NA,14012.0,20m,VE3AAA,VE,NA,CQ,9,2026-12-07 20:48:00,22,CW",    # nothing there: no channel
            "S2,K,NA,14012.0,20m,VE3AAA,VE,NA,CQ,9,2026-12-07 20:48:10,22,CW",
            "S1,K,NA,14036.0,20m,W9XYQ,K,NA,CQ,15,2026-12-07 20:48:00,24,CW",     # one letter off what we copy
            "S2,K,NA,14036.0,20m,W9XYQ,K,NA,CQ,15,2026-12-07 20:48:10,24,CW",
            "S3,K,NA,14030.0,20m,N0ONE,K,NA,CQ,9,2026-12-07 20:48:00,22,CW",      # one skimmer: not scored
            "S1,K,NA,14025.0,20m,K1ABD,K,NA,CQ,9,2026-12-07 20:48:00,22,CW",      # RBN's bust of K1ABC
            "S1,K,NA,14020.0,20m,OUT1,K,NA,CQ,15,2026-12-07 21:30:00,24,CW",      # after the recording
            "S1,K,NA,14100.0,20m,LU4AA,LU,SA,NCDXF B,7,2026-12-07 20:48:00,19,CW",  # a beacon
            "S1,K,NA,14040.0,20m,RTTY1,K,NA,CQ,15,2026-12-07 20:48:00,45,RTTY"]
    (tmp_path / "20261207.csv").write_text("\n".join(rows) + "\n")
    out_json = tmp_path / "s.json"
    cli.main(["score", str(wav), "--json", str(out_json)])          # finds the RBN file next to the WAV
    out = capsys.readouterr().out
    import json
    r = json.load(open(out_json))["recordings"][0]
    assert {s["call"]: s["verdict"] for s in r["spots"]} == {"K1ABC": "confirmed", "W9XYZ": "miscopy?"}, out
    assert {m["call"]: m["reason"] for m in r["misses"]} == {"VE3AAA": "no channel", "W9XYQ": "garbled"}, out
    assert "closest 'W9XYZ' (which we spotted)" in out
    assert [m["call"] for m in r["one_skimmer"]] == ["N0ONE"]
    assert r["busts"] == [{"call": "K1ABD", "khz": 14025.0, "of": "K1ABC"}]
    assert r["counts"]["rbn stations"] == 3                         # not the late one, the beacon or RTTY
