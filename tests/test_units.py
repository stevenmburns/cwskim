import calendar
import struct

import numpy as np
import pytest

from cwskim import morse, sources, synth
from cwskim.channelizer import Stft
from cwskim.decoder import CwDecoder
from cwskim.evaluate import best_window_cer, edit_distance
from cwskim.spotter import CallTracker, Spot, SpotFilter, is_call, is_joined_call

# --- morse ---------------------------------------------------------------------

def test_paris_is_50_units():
    # PARIS plus its word gap is the standard 50-unit word
    assert morse.text_units("PARIS") + 7 == 50


def test_elements_round_trip():
    text = "CQ TEST K1ABC 5NN"
    symbols, words, cur = [], [], ""
    for down, n in morse.to_elements(text):
        if down:
            cur += "." if n == 1 else "-"
        elif n >= 3:
            symbols.append(cur)
            cur = ""
            if n == 7:
                words.append("".join(morse.decode_symbol(s) for s in symbols))
                symbols = []
    symbols.append(cur)
    words.append("".join(morse.decode_symbol(s) for s in symbols))
    assert " ".join(words) == text


# --- decoder on a clean envelope ------------------------------------------------

def clean_envelope(text: str, wpm: float, fr: float = 200.0, level: float = 10.0) -> np.ndarray:
    unit = morse.unit_seconds(wpm) * fr
    env = [np.zeros(int(4 * unit))]
    for down, n in morse.to_elements(text):
        env.append(np.full(int(round(n * unit)), level if down else 0.0))
    env.append(np.zeros(int(20 * unit)))
    return np.concatenate(env) + 1.0          # noise floor amplitude about 1


@pytest.mark.parametrize("wpm", [12, 20, 28, 40])
def test_decoder_clean(wpm):
    text = "CQ TEST K1ABC K1ABC CQ TEST K1ABC K1ABC"
    env = clean_envelope(text, wpm)
    d = CwDecoder(200.0)
    out = "".join(d.feed(env[i:i + 20], noise_rms=1.0 / 0.886) for i in range(0, len(env), 20))
    words = out.split()
    # the first character or two can be lost while the speed locks on
    assert " ".join(words[-6:]) == "CQ TEST K1ABC K1ABC" or " ".join(words[-4:]) == "CQ TEST K1ABC K1ABC"
    assert abs(d.wpm - wpm) / wpm < 0.12


def test_decoder_silent_on_noise():
    rng = np.random.default_rng(0)
    noise = np.abs(rng.standard_normal(4000) + 1j * rng.standard_normal(4000)) / np.sqrt(2)
    d = CwDecoder(200.0)
    out = "".join(d.feed(noise[i:i + 20], noise_rms=1.0) for i in range(0, len(noise), 20))
    assert out.strip() == ""


# --- channelizer -----------------------------------------------------------------

def test_stft_tone_lands_in_its_bin_and_noise_is_unit():
    fs = 48000
    st = Stft(fs)
    t = np.arange(fs) / fs
    rng = np.random.default_rng(1)
    noise = (rng.standard_normal(fs) + 1j * rng.standard_normal(fs)) / np.sqrt(2)
    p = st.process(noise + 3 * np.exp(2j * np.pi * 1500.0 * t))
    k = int(np.argmax(p.mean(axis=0)))
    assert abs(st.bin_offset_hz(k) - 1500) <= st.bin_hz / 2
    assert 0.9 < np.median(p.mean(axis=0)) < 1.1


# --- spotting ----------------------------------------------------------------------

@pytest.mark.parametrize("w,ok", [("K1ABC", True), ("W6UDF", True), ("9A3NPL", True), ("HB9QOH", True),
                                  ("S50A", True), ("KH6XX/P", True), ("T8M", True), ("5NN", False), ("599", False), ("73TUEE", False),
                                  ("TEST", False), ("CQ", False), ("E5", False), ("K1", False)])
def test_is_call(w, ok):
    assert is_call(w) == ok


def test_tracker_spots_cq_after_two():
    tr = CallTracker(hold_s=0)
    assert tr.add_text("CQ TEST K1ABC ", 0) == []
    assert tr.add_text("K1ABC ", 1) == [("K1ABC", "CQ")]
    assert tr.add_text("CQ TEST K1ABC K1ABC ", 10) == []           # reported once


def test_tracker_runner_before_test():
    tr = CallTracker(hold_s=0)
    tr.add_text("TU W1AW TEST TU W1AW TEST ", 0)
    assert "W1AW" in tr.reported


def test_tracker_skips_calls_in_a_qso_unless_asked():
    text = "OH9EW 5NN 3 N4C OH9EW 5NN 3 N4C "
    assert CallTracker(hold_s=0).add_text(text, 0) == []
    got = CallTracker(all_calls=True, hold_s=0).add_text(text, 0)
    assert ("OH9EW", "DX") in got and ("N4C", "DX") in got


def test_spot_filter():
    f = SpotFilter(hold_s=600, near_hz=500)
    s = Spot(0, 14025000, "K1ABC", 10, 25, "CQ")
    assert f.accept(s)
    assert not f.accept(Spot(60, 14025200, "K1ABC", 10, 25, "CQ"))      # same place, soon after
    assert f.accept(Spot(60, 14040000, "K1ABC", 10, 25, "CQ"))          # moved
    assert f.accept(Spot(700, 14025000, "K1ABC", 10, 25, "CQ"))         # after the hold


def test_spot_format():
    line = Spot(0, 14025300, "K1ABC", 18.2, 26, "CQ").format("KK7KNB")
    assert line.startswith("DX de KK7KNB-#:")
    assert "14025.3" in line and "K1ABC" in line and "18 dB" in line and "26 WPM" in line and "0000Z" in line


# --- scoring --------------------------------------------------------------------------

def test_edit_distance():
    assert edit_distance("KITTEN", "SITTING") == 3
    assert edit_distance("", "ABC") == 3


def test_cer_aligns_to_repeating_text():
    assert best_window_cer("CQ TEST K1ABC", "TEST K1ABC CQ TEST K1") == 0
    assert best_window_cer("CQ TEST K1ABC", "") == 1.0


# --- sources ----------------------------------------------------------------------------

def test_wav_round_trip(tmp_path):
    rng = np.random.default_rng(2)
    iq = (rng.standard_normal(4800) + 1j * rng.standard_normal(4800)).astype(np.complex64) * 0.1
    path = str(tmp_path / "x.wav")
    synth.write_iq_wav(path, iq, 48000, peak=1.0)
    fs, blocks = sources.read_iq_wav(path, block_s=0.01)
    back = np.concatenate(list(blocks))
    assert fs == 48000
    assert np.max(np.abs(back - iq)) < 1e-3


def test_hl2_packet_parse():
    nrx = 2
    step = 6 * nrx + 2
    nsamp = 504 // step

    def frame(values):
        body = b""
        for rx_pairs in values:
            for i, q in rx_pairs:
                body += (i & 0xFFFFFF).to_bytes(3, "big") + (q & 0xFFFFFF).to_bytes(3, "big")
            body += b"\x00\x00"
        return b"\x7f\x7f\x7f" + bytes(5) + body + bytes(504 - len(body))

    vals = [[(1000 * s + 1, -(1000 * s + 2)), (-5, 7)] for s in range(nsamp)]
    pkt = b"\xef\xfe\x01\x06" + struct.pack("!I", 0) + frame(vals) + frame(vals)
    x = sources.parse_packet(pkt, nrx)
    assert x.shape == (2 * nsamp, nrx)
    assert x[0, 0] == pytest.approx((1 + 2j) / 2 ** 23)      # Q negated: the HL2 spectrum is mirrored
    assert x[3, 1] == pytest.approx((-5 - 7j) / 2 ** 23)
    assert sources.parse_packet(b"\xef\xfe\x01\x07" + bytes(1028), nrx) is None


# --- real-band fixes: junk channels and split calls ---------------------------------

def test_looks_like_junk():
    from cwskim.skimmer import looks_like_junk
    assert looks_like_junk("E*VDLUEISEEEIE E EIEEEEI IEIEES EIET EIIE TE", 30)
    assert looks_like_junk("CQ TEST K1ABC", 55)                         # beyond a plausible hand speed
    assert not looks_like_junk("CQ TEST K1ABC K1ABC CQ TEST K1ABC K1ABC", 28)
    assert not looks_like_junk("VVI SE W1AW = CO RRACTICE ST", 18)
    assert not looks_like_junk("E E I", 25)                             # too little to judge
    assert looks_like_junk("***TT*V*UNSEF E*KIE*TWT MGMAPN*A*", 30)       # an RTTY tone
    assert not looks_like_junk("M1ZE B CQ TEST M1ZIB M1ZIB K Q TEST M1ZIB M1ZIB CMT TEST M1ZIB", 30)  # 2 dB CW


def test_tracker_joins_a_split_call():
    tr = CallTracker(hold_s=0)
    got = tr.add_text("CQCQ P OTA DE N6 HU K CQCQ P OTA DE N6 HU K ", 0)
    assert got == [("N6HU", "CQ")]


def test_tracker_does_not_join_two_calls():
    tr = CallTracker(all_calls=True, hold_s=0)
    got = tr.add_text("K1ABC W2XYZ K1ABC W2XYZ ", 0)
    assert set(got) == {("K1ABC", "DX"), ("W2XYZ", "DX")}


def test_tracker_holds_and_picks_the_best_variant():
    from cwskim.spotter import similar
    assert similar("N2RRA", "I2RRA") and similar("KT8M", "T8M") and not similar("K1ABC", "W2XYZ")
    tr = CallTracker(hold_s=15)
    assert tr.add_text("CQ TEST N2RRA N2RRA ", 0) == []            # qualified, but held
    assert tr.add_text("CQ TEST I2RRA I2RRA CQ TEST N2RRA N2RRA ", 5) == []
    assert tr.due(16) == [("N2RRA", "CQ")]                          # I2RRA has less support
    assert tr.due(30) == []                                         # and is never reported


def test_tracker_prefers_the_longer_call_on_a_tie():
    tr = CallTracker(hold_s=15)
    tr.add_text("CQ TEST T8M T8M ", 0)                              # first letter lost while locking on
    tr.add_text("CQ TEST KT8M KT8M ", 6)
    assert tr.due(16) == []                                         # T8M loses to KT8M (same count, longer)
    assert tr.due(22) == [("KT8M", "CQ")]


def test_no_join_into_a_non_call():
    assert CallTracker(hold_s=0).add_text("73 TU EE 73 TU EE ", 0) == []


def test_slow_t_junk():
    from cwskim.skimmer import looks_like_junk
    assert looks_like_junk("T T T TT T E T TT", 9)


# --- replay fixes: end-of-stream flush, longer variant, QSO partner, timestamps ------

def test_flush_reports_a_call_still_on_hold():
    tr = CallTracker(hold_s=15)
    assert tr.add_text("CQ TEST K1ABC K1ABC ", 0) == []
    assert tr.flush(3) == [("K1ABC", "CQ")]
    assert tr.flush(4) == []


def test_longer_variant_wins_even_with_fewer_decodes():
    # 15 m replay: "DE K1RM K1R T CQCQ DX DE K ARM K1R M" made K1M/K1R out-count K1RM
    tr = CallTracker(hold_s=15)
    tr.add_text("CQ DX DE K1M K1M CQ DX DE K1M ", 0)
    tr.add_text("CQ DX DE K1RM K1RM ", 5)
    assert tr.due(16) == []                       # K1M loses to K1RM
    assert tr.due(21) == [("K1RM", "CQ")]


def test_qso_partner_after_an_earlier_de_is_not_cq():
    # "VK2BJ DE KT5E K" repeated: the DE before VK2BJ belongs to the previous over, and
    # DE alone (no CQ before it) is a QSO, so neither station is spotted as calling
    assert spots_from("VK2BJ DE KT5E K VK2BJ DE KT5E K VK2BJ DE KT5E K ") == set()
    assert spots_from("KT5E KT5E KT5E DE VK2 BJ VK2 B K DE VK2B J FB GM ") == set()
    assert spots_from("CQ DX DE KT5E KT5E K CQ DX DE KT5E K ") == {"KT5E"}


def test_call_given_a_report_is_being_worked():
    # W1AW/7's pile-up channel at 14058: "JA1SKE 5NN" is W1AW/7 working JA1SKE
    assert "JA1SKE" not in spots_from("D E JA O S K E JA * S K E N K JA1SKE ? QE E QSR D E JA1SKE 5NN MT TU "
                                      "CQ DE JA1SKE JA1SKE 5NN TU ")


def test_four_character_piece_of_a_split_call():
    assert spots_from("CQ CQ CQ DE VE6 C TJ VE6C TJ K ") == {"VE6CTJ"}
    assert "N6RUN" in spots_from("CQ N6RUN EE NE DE N 6RUN E R CQ DE N 6RUN K ")


def test_stamp_names_the_millisecond_and_reads_back():
    t = calendar.timegm((2026, 12, 9, 20, 36, 34, 0, 0, 0)) + 0.9128
    assert sources.stamp(t) == "20261209_203634.912Z"
    assert sources.stamp_time(f"/x/hl2_20m_14074000Hz_192k_{sources.stamp(t)}.flac") == pytest.approx(t, abs=1e-3)
    old = "hl2_20m_14060000Hz_192k_20261207_213940Z.flac"            # to the second, as before
    assert sources.stamp_time(old) == calendar.timegm((2026, 12, 7, 21, 39, 40, 0, 0, 0))
    assert sources.stamp_time("rx.wav") is None


def test_recording_start_from_the_file_name(tmp_path):
    import calendar

    from cwskim.cli import _recording_start
    p = tmp_path / "hl2_20m_14060000Hz_192k_20261207_213940Z.wav"
    synth.write_iq_wav(str(p), np.zeros(4800, np.complex64), 48000)
    assert _recording_start(str(p)) == calendar.timegm((2026, 12, 7, 21, 39, 40, 0, 0, 0))
    # to the millisecond, as hl2 --record now names them
    p = tmp_path / "hl2_20m_14074000Hz_192k_20261209_203634.912Z.flac"
    assert _recording_start(str(p)) == pytest.approx(calendar.timegm((2026, 12, 9, 20, 36, 34, 0, 0, 0)) + 0.912)
    q = tmp_path / "plain.wav"
    synth.write_iq_wav(str(q), np.zeros(48000, np.complex64), 48000)
    assert abs(_recording_start(str(q)) - (q.stat().st_mtime - 1.0)) < 1e-3


# --- second replay: channel texts copied from the recordings ---------------------------

def spots_from(text: str) -> set[str]:
    tr = CallTracker(hold_s=15)
    got = tr.add_text(text, 0) + tr.flush(1)
    return {c for c, _ in got}


def test_call_sent_with_a_gap_after_the_prefix_letter():
    # 21014.9: KT8M sends "DE K T8 M"; it was spotted as T8M
    assert spots_from("KE QRED ? K R L IZ CQ * CQ D E K T8 M K T8 M CQ CQ D E K T8 M N T T T EL T T K E NQ ") == {"KT8M"}
    # 21041.0: KE2BVB sends "K E2 B V B"; it was spotted as E2B
    assert spots_from("QRL ? URL? RQ CQ CQ D E K E2 B E T B K E2 B V B K E NQ CQ CQ E K E2 B VB K E2 B A B K "
                      "EQ CQ CQ D E K E2 B V B K E2 B K NQ CQ CQ D E K E2 B V B K J B VB K ") == {"KE2BVB"}


def test_split_call_after_a_split_de():
    assert spots_from("CQ DX DE JM7 O L W JM7 O L W K ") == {"JM7OLW"}


def test_k1rm_corrects_an_earlier_k1m():
    tr = CallTracker(hold_s=15)
    got = tr.add_text("VV TEIT C GT CGT CQ DX DE K1 M K1 M CQ CQ ", 0) + tr.due(16)
    assert got == [("K1M", "CQ")]                        # all there was to go on
    got = tr.add_text("CQDX DE K1R M K1 M K1R M DX K NQ CQ K QDX DE K1RM J Q CQ ", 60) + tr.due(80)
    assert ("K1RM", "CQ") in got                         # the fuller copy still goes out


def test_miscopy_right_after_de_does_not_hide_the_call():
    # 14059.0 and 14041.0: the word after DE was a miscopy, the call came next
    assert "N7MEB" in spots_from(" Q QR I? *** CQ CN PO DE N7A N7MEB KU2O KF 2O? KUU N U 2O X 57N T TBK RRU "
                                  "IN55NNYNYBK X FB N Y T E3 N7MEB EE DMND WN7 U *MS JT NE 5NN NM* ")
    assert "NF7N" in spots_from(" CQ CQ CE A DE NF7EE NF7N T N* N7N NFMIN K NF7N DE WK0D ")


def test_no_joined_call_swallows_the_next_fragment():
    assert spots_from("CQ DE N 8 H N N 8 H N K ") == {"N8HN"}


def test_a_channel_with_clean_calls_is_not_junk_despite_qrm():
    from cwskim.skimmer import looks_like_junk
    assert not looks_like_junk(" K6DDJ E KFSWW *SWW C *SWW A6DDW K6DDJ K6DN J A6DDJ K6DDJ *4** ** ** ** ** *IIU *U T A", 22)


# --- fifth replay: calling words, glued CQ, the station answering -------------------------

def test_qst_and_slow_cq_put_a_call_in_calling_position():
    assert spots_from("QST QST QST DE WJ AW A 1AW W1AW QST DE W1AW HR PFB CW50 ") == {"W1AW"}
    assert spots_from(" T T TR Q C Q C Q C Q DE VE6 C TJ VE6C TJ K C Q C Q DE VE6 C TJ K ") == {"VE6CTJ"}


def test_cq_run_into_the_call():
    assert spots_from("CQCQKG2KJ CQCQCQKG2KJ EG2KJ KG2KW K ") == {"KG2KJ"}
    assert spots_from("CQ CQ SKCC DE JAFTIUB JR2IUB K CQ CQ SKCC DEJR2IUB JR2IUB K ") == {"JR2IUB"}


def test_the_station_answering_a_cq_is_not_spotted():
    # KU2O answering N7MEB's CQ POTA; VA3TEW calling KI5OEZ
    assert "KU2O" not in spots_from(" CQ CM PO DE N7M N7MEB KU2O KF 2O? KU2O KU2O X 57N N TBK RR ")
    assert "VA3TEW" not in spots_from("RQ CQCQN KI5O E Z VA 3TEW VA 3 ? VA3TEW AA E ER SEKIESOEZ 5NN 5NN TX TX "
                                      "CQ CQ KI5O E Z VA3TEW ")


# --- decoder: W1AW's stretched spacing and fast flutter --------------------------------

def shaped_envelope(text: str, wpm: float, char_gap: float = 3, word_gap: float = 7, flutter_db: float = 0.0,
                    level: float = 300.0, fr: float = 200.0, seed: int = 0) -> np.ndarray:
    """Envelope of `text` with chosen gaps (in dits) and a random level per element
    (uniform within +-flutter_db), over a noise floor of about 1."""
    rng = np.random.default_rng(seed)
    unit = morse.unit_seconds(wpm) * fr
    env = [np.zeros(int(4 * unit))]
    for down, n in morse.to_elements(text):
        if down:
            amp = level * 10 ** (rng.uniform(-flutter_db, flutter_db) / 20)
            env.append(np.full(int(round(n * unit)), amp))
        else:
            n = {3: char_gap, 7: word_gap}.get(n, n)
            env.append(np.zeros(int(round(n * unit))))
    env.append(np.zeros(int(20 * unit)))
    noise = np.abs(rng.standard_normal(sum(map(len, env))) + 1j * rng.standard_normal(sum(map(len, env)))) / np.sqrt(2)
    return np.concatenate(env) + noise


def decode(env: np.ndarray) -> str:
    d = CwDecoder(200.0)
    return "".join(d.feed(env[i:i + 20], noise_rms=1.0) for i in range(0, len(env), 20))


W1AW_TEXT = "THREE HAMS CROSSED LAKE SUPERIOR FOR PARKS ON THE AIR = QST DE W1AW = NOW 10 WPM"


def test_farnsworth_spacing_keeps_words_together():
    # W1AW's 10 WPM practice: 14 WPM characters, 6.6-dit character gaps, 15.5-dit word gaps
    out = decode(shaped_envelope(W1AW_TEXT + " " + W1AW_TEXT, 14, char_gap=6.6, word_gap=15.5))
    assert W1AW_TEXT in " ".join(out.split())


def test_flutter_on_a_strong_signal_loses_no_elements():
    # 50 dB, element levels jumping up to 14 dB apart
    out = decode(shaped_envelope(W1AW_TEXT + " " + W1AW_TEXT, 18, flutter_db=7.0, seed=3))
    assert W1AW_TEXT in " ".join(out.split())


# --- RBN comparison (replays of 7 Dec): stations RBN heard that we copied but didn't spot ---

def test_misread_cq_before_pota_or_de_still_calls():
    # 14068.9 N9QF: CQ copied as NQ and TRQ
    assert spots_from("NQ POTA I E N 9 Q F NQ POTA I E N 9 Q F ") == {"N9QF"}
    assert spots_from("EE TRQ POTA DE N 9 Q F EE TRQ POTA DE N 9 Q F ") == {"N9QF"}
    # 14065.0 KB5YZY: CQ copied as 6Q
    assert spots_from("6Q POTA DE KB5YZY K 6Q POTA DE KB5YZY K ") == {"KB5YZY"}
    # but a two-letter word ending in Q is not a CQ on its own
    assert spots_from("NQ W1ABC NQ W1ABC ") == set()


def test_call_glued_to_its_repeat_and_k():
    # 21042.9 KA0SIX, sent with no word gaps at all
    assert spots_from("CQCQCQCQDEKA0SIXKA0SIXK CQCQCQCQDEKA0SIXKA0SIXK ") == {"KA0SIX"}


def test_report_glued_to_the_call_after_de_is_the_sender_sending_it():
    tr = CallTracker()
    tr.add_text("CQ POTA DE KI5OEZ K SEKI5OEZ TU DEKI5OEZ5NN5NN ", 0)
    assert "KI5OEZ" not in tr.worked      # KI5OEZ sending 5NN, not receiving it
    assert spots_from("CQ POTA DE KI5OEZ K DEKI5OEZ5NN5NN ") == {"KI5OEZ"}


def test_fragment_join_does_not_take_neighbouring_letters():
    # 14052.0 N0ZB: joined into N0ZBN, SEN0ZBT and BN0ZBN
    assert spots_from("CQ CQ DE N 0ZB N *TZ DE N 0ZB N NOT B K FQ CQ CQ SE N 0ZB T 0ZB B N 0ZB N ") == {"N0ZB"}


def test_joined_call_has_at_most_two_letters_before_its_digit():
    assert is_joined_call("N9QF") and is_joined_call("VE6CTJ") and is_joined_call("5H1LM")
    assert not is_joined_call("IEN9QF") and not is_joined_call("SEN0ZB")


def qso_envelope(fr: float = 200.0) -> tuple[np.ndarray, str, str]:
    """Two stations taking turns on one frequency, 15 and 32 WPM, 1.5 s apart."""
    a, b = "W5SAR DE K1AB UR 579 579 BK", "K1AB DE W5SAR TU 599 599 BK"
    pause = np.zeros(int(1.5 * fr))
    rng = np.random.default_rng(3)
    env = np.concatenate([shaped_envelope(a, 15, fr=fr), pause, shaped_envelope(b, 32, fr=fr), pause] * 2)
    return np.abs(env + rng.normal(0, 0.7, len(env)) + 1j * rng.normal(0, 0.7, len(env))).astype(np.float32), a, b


def test_each_over_of_a_qso_decodes_at_its_own_speed():
    # the slow station's speed garbled the fast one's over ("*IS*ES*E 599 BK")
    env, a, b = qso_envelope()
    out = " ".join(decode(env).split())
    assert out.count(a) == 2 and out.count(b) == 2, out


def test_offline_decoder_splits_overs_and_finds_each_speed():
    from cwskim import offline
    env, a, b = qso_envelope()
    overs = offline.decode(env, 1.0, 200.0)
    assert [t for _, t, _ in overs] == [a, b, a, b]
    assert [round(w / 5) * 5 for _, _, w in overs] == [15, 30, 15, 30]


def test_offline_finds_a_station_keyed_for_only_part_of_a_long_recording():
    # VE3NFN: on air for a minute of a quarter-hour recording; the level taken over
    # the whole recording was the noise, and nothing was decoded
    from cwskim import offline
    env, a, b = qso_envelope()
    rng = np.random.default_rng(4)
    quiet = np.abs(rng.normal(0, 0.7, 30 * len(env)) + 1j * rng.normal(0, 0.7, 30 * len(env)))
    env = np.concatenate([quiet, env]).astype(np.float32)
    assert a in offline.text_of(offline.decode(env, 1.0, 200.0))


def test_station_working_several_callers_is_running_and_spotted():
    # 14039.9 KW5CW, running a pileup without a CQ in our copy; RBN spotted it 125 times
    assert spots_from("K0VK DEKW5CW 5NN TU N8JMHDEKW5CW5NNTBBK KQ4MVW DE KW5CW 5NN ") == {"KW5CW"}


def test_ragchew_with_one_partner_is_not_a_runner():
    assert spots_from("K1AYZ DE W5ZR GM OM K1AYZ DE W5ZR 73 W5ZR DE K1AYZ TU ") == set()


def test_call_glued_round_de_comes_apart():
    from cwskim.spotter import unglue
    assert unglue("N8JMHDEKW5CW5NN") == ["N8JMH", "DE", "KW5CW", "5NN"]
    assert unglue("KQ4MVWDEKW5CW") == ["KQ4MVW", "DE", "KW5CW"]


def test_cut_short_copy_of_a_call_spotted_nearby_is_dropped():
    # rule (b) spotted KI5O beside KI5OEZ and PY1I beside PY1LOG
    from cwskim.spotter import truncation
    assert truncation("KI5O", "KI5OEZ") and truncation("PY1I", "PY1LOG") and truncation("K1M", "K1RM")
    assert not truncation("KI5OEZ", "KI5O") and not truncation("W1A", "N1ABC") and not truncation("K1AB", "K2ABC")
    f = SpotFilter()

    def mk(call, t, hz):
        return Spot(time=t, freq_hz=hz, call=call, snr_db=20, wpm=25, kind="CQ")
    assert f.accept(mk("PY1LOG", 0, 21016900))
    assert not f.accept(mk("PY1I", 60, 21016900))
    assert f.accept(mk("PY1I", 60, 21030000))          # somewhere else: maybe another station


# --- speed work: fast paths must give the same answers as the slow ones ----------

def test_percentile_rows_matches_numpy():
    from cwskim.decoder import percentile_rows
    rng = np.random.default_rng(0)
    for n in (1, 2, 7, 250, 500):
        a = rng.random((30, n)).astype(np.float32)
        for q in (10, 90, 95):
            assert np.allclose(percentile_rows(a, q), np.percentile(a, q, axis=1), rtol=1e-6, atol=0)


def test_percentile_cols_matches_numpy():
    """Columns of every second row (the skimmer's ring), all of them or a few, with C++ and without."""
    from cwskim import decoder
    rng = np.random.default_rng(3)
    for n in (1, 2, 7, 250, 501):
        ring = rng.random((n, 300)).astype(np.float32)
        h = ring[::2]
        cols = np.array([299, 0, 64, 65, 7])
        for q in (10, 90):
            want = np.percentile(h, q, axis=0)
            assert np.allclose(decoder.percentile_cols(h, q), want, rtol=1e-6, atol=0)
            assert np.allclose(decoder.percentile_cols(h, q, cols), want[cols], rtol=1e-6, atol=0)
            assert decoder.percentile_cols(h, q, cols[:0]).shape == (0,)
            saved, decoder.accel = decoder.accel, None
            try:
                assert np.allclose(decoder.percentile_cols(h, q, cols), want[cols], rtol=1e-6, atol=0)
            finally:
                decoder.accel = saved


def test_otsu_matches_the_loop_it_replaced():
    from cwskim.decoder import otsu
    rng = np.random.default_rng(1)
    for n in range(4, 41):
        d = np.sort(rng.normal(size=n))
        for first, last in ((1, 0), (2, 1)):
            best, split = -1.0, 0
            for i in range(first, n - last):
                between = i * (n - i) * (d[:i].mean() - d[i:].mean()) ** 2
                if between > best:
                    best, split = between, i
            got, a, b = otsu(d, first, last)
            assert got == split
            assert np.isclose(a, d[:split].mean()) and np.isclose(b, d[split:].mean())
    assert otsu(np.zeros(2), 2, 1) == (0, 0.0, 0.0)


def test_smooth_keying_is_bit_identical_to_convolve():
    from cwskim.synth import _smooth_keying
    rng = np.random.default_rng(2)
    for _ in range(25):
        n, k = int(rng.integers(50, 100000)), int(rng.integers(2, 900))
        env = np.zeros(n)
        for _ in range(int(rng.integers(0, 30))):
            a = rng.integers(0, n)
            env[a:a + rng.integers(1, 4000)] = 1
        if rng.random() < 0.3:
            env[:3] = env[-2:] = 1                 # edges at the very ends
        w = np.sin(np.linspace(0, np.pi, k)) ** 2
        v = w / w.sum()
        assert np.array_equal(_smooth_keying(env, v), np.convolve(env, v, mode="same"))


def test_history_ring_gives_each_bin_oldest_first():
    from cwskim.skimmer import Skimmer
    sk = Skimmer(48000, 7.03e6, start_time=0)
    n_bins, h = sk.stft.n, sk.hist_frames
    frames = np.arange(h + 37, dtype=np.float32)[:, None] * np.ones(n_bins, np.float32)
    for i in range(0, len(frames), 23):               # blocks that straddle the wrap
        sk._push(frames[i:i + 23])
        end = min(i + 23, len(frames))
        want = frames[max(0, end - h): end, 5]
        assert np.array_equal(sk._bin_history(5), want)
    big = np.arange(3 * h, dtype=np.float32)[:, None] * np.ones(n_bins, np.float32)
    sk._push(big)                                     # more than the ring holds at once
    assert np.array_equal(sk._bin_history(0), big[2 * h:, 0])


def test_bench_runs(capsys):
    from cwskim import bench
    bench.run(fs=48000, seconds=8, stations=3, bands=1, block_s=0.1, seed=1)
    out = capsys.readouterr().out
    assert "of one core" in out and "FFT channelizer" in out and "decoders and spotting" in out


def test_render_blocks_keys_like_render():
    """Block by block, the envelope matches keying()'s, to the rounding of edge times."""
    fs = 48000
    st = synth.Station(call="K1ABC", offset_hz=0.0, wpm=30, snr_db=200, text="CQ K1ABC", jitter=0,
                       gap_s=0.5, start_s=0.3)
    ref = st.keying(fs, int(fs * 6), np.random.default_rng(0))
    blocks = list(synth.render_blocks([st], fs, 6, seed=0, block_s=0.07))
    assert all(len(b) == int(0.07 * fs) for b in blocks[:-1])
    env = np.abs(np.concatenate(blocks))
    assert len(env) == len(ref)
    assert np.abs(env / env.max() - ref / ref.max()).max() < 0.02


# --- cwskim score ------------------------------------------------------------------

def _rbn(*reports):
    """Rows of an RBN file: (call, kHz, skimmer, seconds after 20:47:39)."""
    import calendar
    import time
    t0 = calendar.timegm(time.strptime("20261207204739", "%Y%m%d%H%M%S"))
    return [dict(callsign=sk, freq=str(khz), dx=call, mode="CQ", db="20", tx_mode="CW",
                 date=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t0 + s))) for call, khz, sk, s in reports]


def _scored(rows, spots, texts=(), seconds=300):
    from cwskim import score
    from cwskim.skimmer import Skimmer
    sk = Skimmer(192000, 14.06e6, start_time=0)
    import calendar
    import time
    sk.start_time = calendar.timegm(time.strptime("20261207204739", "%Y%m%d%H%M%S"))
    sk.frames = int(seconds * sk.stft.frame_rate)
    sk.spots = [Spot(time=sk.start_time + 10, freq_hz=khz * 1e3, call=c, snr_db=20, wpm=20, kind="CQ")
                for c, khz in spots]
    tr = score.Transcript(sk)
    tr.pieces = [(sk.start_time + 10, khz * 1e3, text, junk) for khz, text, junk in texts]
    return score.score(sk, tr, rows)


def test_score_a_call_on_two_frequencies_is_two_stations():
    """N2RRA moved from 14030 to 14037: our 14037 spot is confirmed, and the 14030
    station is a miss of its own, not a median at 14033.5."""
    s = _scored(_rbn(("N2RRA", 14030.0, "A", 20), ("N2RRA", 14030.1, "B", 30),
                     ("N2RRA", 14037.0, "A", 200), ("N2RRA", 14037.0, "C", 210)),
                spots=[("N2RRA", 14037.0)])
    assert [v for _, v, _ in s.spots] == ["confirmed"]
    assert [(h.call, round(h.khz)) for h, _, _ in s.misses] == [("N2RRA", 14030)]


def test_score_busts_and_miscopy_tie_break():
    """KI5O (1 skimmer) beside KI5OEZ (3) is RBN's bust; our KI5OE is a miscopy of KI5OEZ."""
    s = _scored(_rbn(("KI5OEZ", 14036.0, "A", 20), ("KI5OEZ", 14036.0, "B", 30), ("KI5OEZ", 14036.0, "C", 40),
                     ("KI5O", 14036.0, "D", 50)),
                spots=[("KI5OE", 14036.0)])
    assert s.spots[0][1:] == ("miscopy?", "RBN has KI5OEZ here")
    assert [(b.call, g.call) for b, g in s.busts] == [("KI5O", "KI5OEZ")]


def test_score_copied_split_call_but_not_the_start_of_a_longer_one():
    from cwskim.score import copied
    assert copied("K0HHB", "CQ DE K 0 H H B K", set())
    assert not copied("K9UC", "CQ DE K 9 UC X K 9 U N X", {"K9UCX"})
    assert copied("K9UC", "CQ DE K 9 UC K", {"K9UCX"})
    assert not copied("KI5O", "CQ KI5OEZ", {"KI5OEZ"})
    assert copied("N5NLP", "TU =N5NLPDEWA5ZEG K", set())         # glued to = and DE
    assert copied("N5NLP", "CQ DEN5NLP K", set())
    assert copied("K1AYZ", "K1AYZDEW5ZR", set())
    assert copied("VP2V", "DE VP2V/EE 5NN", set())
    assert not copied("K9UC", "CQ DE K 9U C U K", {"K9UCX"})      # a lone U after it: unresolved
    assert copied("K1ABC", "CQ DE K1ABC K", set())
    assert not copied("W5EW", "CQ W5EWF K", set())                # glued to F: another call
    assert copied("N2TNN", "DEN2TTN N2TNN F T TEN", {"K9UCX"})     # a lone F is noise
    assert copied("N2TNN", "E T D N2 TNN T *E M", set())


def test_score_junk_text_and_closest_word():
    s = _scored(_rbn(("K1EC", 14050.0, "A", 20), ("K1EC", 14050.0, "B", 30),
                     ("K5UR", 14048.0, "A", 20), ("K5UR", 14048.0, "B", 30)),
                spots=[], texts=[(14050.0, "DE T 1EC K1EC TE", True), (14048.0, "CQ 5R K5FR", False)])
    reasons = {h.call: (r, d) for h, r, d in s.misses}
    assert reasons["K1EC"][0] == "copied, junk"
    assert reasons["K5UR"] == ("garbled", "closest 'K5FR'")       # not '5R': two off a 4-letter call
    s = _scored(_rbn(("K5WE", 14033.0, "A", 20), ("K5WE", 14033.0, "B", 30)), spots=[],
                texts=[(14033.0, "TU K5 TTT", False)])
    assert s.misses[0][2].startswith("no close word")


def test_score_spot_confirmed_just_after_the_recording():
    """NI4E copied in the last seconds, on RBN 4 s after the end: confirmed, not a miss."""
    s = _scored(_rbn(("NI4E", 14033.3, "A", 304), ("NI4E", 14033.3, "B", 310)), spots=[("NI4E", 14033.3)])
    assert s.spots[0][1] == "confirmed" and "just outside" in s.spots[0][2]
    assert not s.misses and not s.stations


def test_k_right_after_de_starts_the_call():
    """KD0V at 10 WPM decodes as "K M 0V" as often as "K D 0V". An earlier "M 0V" mustn't
    make the K after DE a stray piece: that gave a false M0V in calling position."""
    t = CallTracker()
    t.add_text("E E IT M 0V K ", 100.0)
    t.add_text("CQ CQ DE K M 0V K D 0V K ", 400.0)
    assert "M0V" not in [c for c, _ in t.cq_copies]
    assert t.seen.get("M0V") == [100.0]


def test_hl2_center_overrides():
    from cwskim.cli import BAND_CENTERS, _band_centers
    c = _band_centers(["40", "20"], ["20=14060"])
    assert c == {"40": BAND_CENTERS["40"], "20": 14.060e6}
    with pytest.raises(SystemExit):
        _band_centers(["40"], ["20=14060"])          # not one of the bands
    with pytest.raises(SystemExit):
        _band_centers(["20"], ["20:14060"])          # not BAND=kHz


def test_stft_accel_matches_numpy():
    """The C++ channelizer gives NumPy's powers (to float precision), block by block."""
    from cwskim import channelizer
    from cwskim.accel import accel
    if accel is None:
        pytest.skip("cwskim._accel is not built")
    rng = np.random.default_rng(3)
    for fs in (48000, 96000, 192000):
        t = np.arange(fs // 2) / fs
        x = (0.01 * (rng.standard_normal(len(t)) + 1j * rng.standard_normal(len(t)))
             + 0.5 * np.exp(2j * np.pi * 3000.3 * t)).astype(np.complex64)
        a, b = channelizer.Stft(fs), channelizer.Stft(fs)
        try:
            channelizer.accel = None
            ref = np.concatenate([a.process(x[i:i + 3333]) for i in range(0, len(x), 3333)])
        finally:
            channelizer.accel = accel
        got = np.concatenate([b.process(x[i:i + 3333]) for i in range(0, len(x), 3333)])
        assert got.shape == ref.shape and got.dtype == np.float32
        assert np.abs(got - ref).max() <= 1e-6 * ref.max()


def test_c_decoder_matches_the_python_one():
    """CwDecoder in C++ (accel.CwCore) against the Python class with the same C++ helpers: the same text and state
    after every block of uneven size, on overs that change speed (so the over is decoded again) and down to 2 dB.
    Every case has to decode something: a comparison of two silences would show nothing."""
    from cwskim import decoder, synth
    from cwskim.accel import accel
    if accel is None or not hasattr(accel, "CwCore"):
        pytest.skip("cwskim._accel is not built")

    class PyDecoder(decoder.CwDecoder):          # the Python implementation (CwDecoder() itself gives the C++ one)
        pass

    fr, fs = 200.0, 8000

    def amp_of(stations, seed):
        iq = synth.render(stations, fs, 30.0, seed=seed)
        return 40 * np.abs(iq.reshape(-1, fs // int(fr)).mean(axis=1)).astype(np.float32)

    names = ("dit", "word_dits", "frame", "last_mark", "sig", "valid", "state", "run", "symbol", "snr_db", "wpm")
    for seed, (w1, w2), snr in ((1, (32, 15), 20.0), (2, (12, 30), 8.0), (3, (25, 18), 4.0), (4, (40, 20), 2.0)):
        st = [synth.Station(call="K1ABC", offset_hz=0.0, wpm=w1, snr_db=snr, text="CQ CQ DE K1ABC K1ABC K",
                            start_s=0.5, gap_s=30),
              synth.Station(call="W9XYZ", offset_hz=0.0, wpm=w2, snr_db=snr, text="K1ABC DE W9XYZ 5NN TU",
                            start_s=12.0, gap_s=30)]
        amp = amp_of(st, seed)
        noise_rms = float(np.median(amp_of([], seed))) / decoder.RAYLEIGH_MEAN
        c, py = decoder.CwDecoder(fr), PyDecoder(fr)
        assert type(c).__name__ == "_CwDecoderC" and type(py) is PyDecoder
        text, at = "", 0
        for n in np.random.default_rng(seed).integers(1, 60, size=600):
            got = c.feed(amp[at:at + n], noise_rms)
            assert got == py.feed(amp[at:at + n], noise_rms)
            assert all(getattr(c, k) == getattr(py, k) for k in names)
            text, at = text + got, at + n
        assert len(text.split()) >= 4, text            # decoded something (garbled at low SNR is fine)


def test_feed_channels_matches_feeding_each_decoder():
    """accel.feed_channels (Skimmer's channels in one call) gives each decoder what decoder.feed(np.sqrt(p[:, bin]))
    would: the same text, block by block, and the same state, on several channels at once, uneven blocks included.
    Some text has to come out: two silent runs would agree on nothing."""
    from cwskim import decoder, synth
    from cwskim.accel import accel
    if accel is None or not hasattr(accel, "feed_channels"):
        pytest.skip("cwskim._accel is not built")
    fr, fs, nb = 200.0, 8000, 64
    rng = np.random.default_rng(7)
    bins = np.array([3, 17, 18, 40, 63], dtype=np.int64)

    def amp_of(stations, seed):
        iq = synth.render(stations, fs, 30.0, seed=seed)
        return 40 * np.abs(iq.reshape(-1, fs // int(fr)).mean(axis=1)).astype(np.float32)

    noise = amp_of([], 99)
    p = np.stack([np.roll(noise, 37 * k) for k in range(nb)], axis=1) ** 2     # noise power in every bin
    for j, k in enumerate(bins):
        st = [synth.Station(call="K1ABC", offset_hz=0.0, wpm=18 + 4 * j, snr_db=10.0 + 3 * j,
                            text="CQ CQ DE K1ABC K1ABC K", start_s=0.5 + j, gap_s=30)]
        p[:, k] = amp_of(st, j + 1) ** 2
    noise_rms = float(np.median(noise)) / decoder.RAYLEIGH_MEAN
    one = [decoder.CwDecoder(fr) for _ in bins]
    each = [decoder.CwDecoder(fr) for _ in bins]
    names = ("dit", "frame", "last_mark", "sig", "valid", "state", "run", "symbol")
    texts, at = ["" for _ in bins], 0
    for n in rng.integers(0, 60, size=200):
        block = p[at:at + n]
        got = dict(accel.feed_channels(one, bins, block, noise_rms))
        for j, (d, k) in enumerate(zip(each, bins)):
            want = d.feed(np.sqrt(block[:, k]), noise_rms)
            assert got.get(j, "") == want
            assert all(getattr(one[j], a) == getattr(d, a) for a in names)
            texts[j] += want
        at += n
    assert sum(len(t.split()) >= 3 for t in texts) >= 3, texts
    with pytest.raises(IndexError):
        accel.feed_channels(one[:1], np.array([nb], dtype=np.int64), p[:5], noise_rms)
    with pytest.raises(ValueError):
        accel.feed_channels(one, bins[:2], p[:5], noise_rms)


def test_skimmer_with_and_without_the_batched_channels():
    """Skimmer.process feeds its channels with accel.feed_channels when it can: the same spots and channel text as
    feeding them one by one, on a busy band. The calls are counted, so the batched path is known to have run."""
    import types

    from cwskim import skimmer, synth
    from cwskim.accel import accel
    if accel is None or not hasattr(accel, "feed_channels"):
        pytest.skip("cwskim._accel is not built")
    fs = 48000
    st = synth.make_stations(14, 0.4 * fs, seed=1, snr_db=(8, 25))
    iq = synth.render(st, fs, 40.0, seed=1)
    calls = [0]

    def counted(*a):
        calls[0] += 1
        return accel.feed_channels(*a)

    names = [k for k in dir(accel) if not k.startswith("__") and k != "feed_channels"]
    with_batch = types.SimpleNamespace(**{k: getattr(accel, k) for k in names}, feed_channels=counted)
    without = types.SimpleNamespace(**{k: getattr(accel, k) for k in names})
    out = []
    for use in (with_batch, without):
        skimmer.accel = use
        try:
            sk = skimmer.Skimmer(fs, 0.0, start_time=0.0)
            for i in range(0, len(iq), fs // 10):
                sk.process(iq[i:i + fs // 10])
            sk.flush()
        finally:
            skimmer.accel = accel
        out.append(([(s.call, s.freq_hz, s.time, s.snr_db, s.wpm) for s in sk.spots],
                    {b: ch.text for b, ch in sk.channels.items()}))
    assert calls[0] > 100
    assert len(out[0][0]) >= 5
    assert out[0] == out[1]


def test_wav_blocks_with_and_without_cpp(tmp_path):
    """read_iq_wav gives the same samples with accel.pcm_to_iq as with NumPy: 16, 24 and 32 bits, the extremes
    included, and with I and Q swapped."""
    import wave

    from cwskim import sources
    from cwskim.accel import accel
    if accel is None or not hasattr(accel, "pcm_to_iq"):
        pytest.skip("cwskim._accel is not built")
    rng = np.random.default_rng(9)
    for width in (2, 3, 4):
        raw = bytearray(rng.integers(0, 256, size=2 * width * 5000, dtype=np.uint8).tobytes())
        top = 2 * width * 10
        raw[:top] = (b"\xff" * (width - 1) + b"\x7f") * 10 + (b"\x00" * (width - 1) + b"\x80") * 10
        path = tmp_path / f"w{width}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(width)
            w.setframerate(48000)
            w.writeframes(bytes(raw))
        for swap in (False, True):
            got = []
            for use in (accel, None):
                sources.accel = use
                try:
                    got.append(np.concatenate(list(sources.read_iq_wav(str(path), 0.01, swap)[1])))
                finally:
                    sources.accel = accel
            assert got[0].dtype == got[1].dtype == np.complex64 and np.array_equal(got[0], got[1])


def test_keystate_percentile_matches_a_full_sort():
    """KeyState's 95th percentile, kept by merging each block into a sorted window, is the full sort's every block:
    with ties, empty blocks, and blocks longer than the window."""
    from cwskim.accel import accel
    from cwskim.decoder import percentile_rows
    if accel is None:
        pytest.skip("cwskim._accel is not built")
    rng = np.random.default_rng(5)
    for hl in (1, 7, 40, 1200):
        ks, hist = accel.KeyState(hl), np.zeros(0, np.float32)
        for _ in range(300):
            a = (rng.integers(0, 6, size=rng.integers(0, 45)) / 4).astype(np.float32)
            hist = np.concatenate([hist, a])[-hl:]
            sig = ks.step(a, 3, 4, 0.1, 2.6, 0, 0.15, 8.0)[0]
            assert sig == (float(percentile_rows(hist[None, :], 95)[0]) if len(hist) else 0.0)


def test_decoder_accel_matches_numpy():
    """The C++ array stage and splits give the NumPy decoder's text, speed and levels exactly,
    clean or noisy (where the text is garbage, it is the same garbage)."""
    from cwskim import decoder, synth
    from cwskim.accel import accel
    if accel is None:
        pytest.skip("cwskim._accel is not built")
    fr, fs = 200.0, 8000
    for seed, wpm, snr in ((1, 34.5, 25.0), (2, 13.5, 13.0), (3, 30.9, 4.6), (4, 23.0, 4.2)):
        st = [synth.Station(call="K1ABC", offset_hz=0.0, wpm=wpm, snr_db=snr,
                            text="CQ CQ DE K1ABC K1ABC TEST 5NN TU", start_s=0.5)]
        iq = synth.render(st, fs, 20.0, seed=seed)
        amp = 40 * np.abs(iq.reshape(-1, fs // int(fr)).mean(axis=1)).astype(np.float32)
        noise_rms = float(np.median(amp)) / decoder.RAYLEIGH_MEAN
        got = []
        try:
            for use in (None, accel):
                decoder.accel = use
                d = decoder.CwDecoder(fr)
                text = "".join(d.feed(amp[i:i + 97], noise_rms) for i in range(0, len(amp), 97))
                got.append((text, d.dit, d.word_dits, d.frame, d.last_mark, d.sig, d.valid, d.state, d.run))
        finally:
            decoder.accel = accel
        assert got[0] == got[1]
    assert decoder.split_log([3.0, 1.0, 9.0, 1.1, 3.2])[0] == 2


def test_stft_without_the_fabric_uses_the_cpu():
    """Off the PolarFire board (or with CWSKIM_NO_FABRIC=1) Stft runs where it always did."""
    from cwskim.channelizer import Stft
    assert Stft(192000.0).backend in ("accel", "numpy")
    assert Stft(192000.0, fabric=False).backend in ("accel", "numpy")


def test_tu_and_cq_run_into_a_call_come_apart():
    # 20 m CWT, 9 Dec 2026: runners' "TU N5EE" and "CQ N7US" sent fast
    from cwskim.spotter import unglue
    assert unglue("TUN5EE") == ["TU", "N5EE"]
    assert unglue("TUK4RUM5NN") == ["TU", "K4RUM", "5NN"]
    assert unglue("CQN7US") == ["CQ", "N7US"]
    assert unglue("TU5EE") == ["TU5EE"]             # Ivory Coast: TU then a digit
    assert unglue("CQ3W") == ["CQ3W"]               # Portugal: CQ then a digit
    assert unglue("TUTU") == ["TUTU"]
    assert spots_from("TU N7US CQN7US CQN7US CQ N7US ") == {"N7US"}


def test_roger_run_into_a_call_copied_here_comes_apart():
    tr = CallTracker(hold_s=0)
    got = tr.add_text("CQ N4ZZ CQ N4ZZ RN4ZZ CQ N4ZZ RN4ZZ CQ N4ZZ ", 0)
    got += tr.flush(5)
    assert got == [("N4ZZ", "CQ")]
    assert not tr.seen.get("RN4ZZ")
    # but R then a call nobody here has sent stays one call: RN4ZZ may be a Russian
    tr = CallTracker(hold_s=0)
    assert tr.add_text("CQ RN4ZZ CQ RN4ZZ ", 0) == [("RN4ZZ", "CQ")]


def test_roger_variant_never_wins_over_the_call():
    tr = CallTracker(hold_s=15)
    tr.add_text("CQ RW8FJ CQ RW8FJ ", 0)            # copied with the R first, both times
    tr.add_text("CQ W8FJ CQ W8FJ CQ W8FJ ", 5)
    assert tr.due(30) == [("W8FJ", "CQ")]


def test_spot_filter_drops_a_roger_variant_but_not_the_call():
    f = SpotFilter(hold_s=600, near_hz=500)
    assert f.accept(Spot(0, 14027500, "RN4ZZ", 10, 30, "CQ"))
    assert f.accept(Spot(30, 14027500, "N4ZZ", 10, 30, "CQ"))     # the real one, after
    f = SpotFilter(hold_s=600, near_hz=500)
    assert f.accept(Spot(0, 14027500, "N4ZZ", 10, 30, "CQ"))
    assert not f.accept(Spot(30, 14027500, "RN4ZZ", 10, 30, "CQ"))


def test_a_stray_letter_beside_a_short_call_copied_here_isnt_joined_on():
    # what the 9 Dec CWT recording sent: "N6NT T T N6NT", "CWT N8KH N Q", "CE T N8KH"
    tr = CallTracker(hold_s=0)
    got = tr.add_text("CQ N6NT TEST N6NT T T N6NT CQ CWT N6NT E CQ CWT N6NT N Q CWT ", 0)
    got += tr.flush(5)
    assert got == [("N6NT", "CQ")]
    assert not tr.seen.get("N6NTT") and not tr.seen.get("TN6NT") and not tr.seen.get("N6NTE") and not tr.seen.get("N6NTN")
    # but a call nobody here has copied whole still joins: "K1R M" is K1RM
    tr = CallTracker(hold_s=0)
    tr.add_text("CQ K1R M CQ K1R M ", 0)
    assert tr.seen.get("K1RM")
