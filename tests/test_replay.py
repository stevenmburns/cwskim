"""Recordings as FLAC, and played back through the stand-in radio (real time: about 20 s)."""
import socket
import wave

import numpy as np
import pytest

from cwskim import sources, synth
from cwskim.cli import BAND_CENTERS
from cwskim.fakeradio import FakeHL2, Feed, pack_packets

LSB = 1 / 2 ** 23                       # one step of the radio's 24-bit samples


def port_free(port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def band(seconds: float, fs: int, seed: int, call: str) -> np.ndarray:
    st = [synth.Station(call=call, offset_hz=-3000.0, wpm=25, snr_db=20, text=f"CQ {call}", start_s=0.1)]
    return 0.01 * synth.render(st, fs, seconds, seed=seed)


def record(path, iq: np.ndarray, fs: int) -> None:
    """As `cwskim hl2 --record` writes it: what the radio sent (24-bit), as 32-bit WAV."""
    on_grid = (np.round(iq.real / LSB) + 1j * np.round(iq.imag / LSB)) * LSB
    rec = sources.IqRecorder(str(path), fs)
    rec.write(on_grid.astype(np.complex64))
    rec.close()


def test_packets_round_trip():
    rng = np.random.default_rng(1)
    for nrx in (1, 2, 3):
        per_packet = 2 * (504 // (6 * nrx + 2))
        shape = (5 * per_packet, nrx)
        iq = (np.clip(0.5 * rng.standard_normal(shape), -0.99, 0.99)
              + 1j * np.clip(0.5 * rng.standard_normal(shape), -0.99, 0.99)).astype(np.complex64)
        pkts = pack_packets(iq, seq0=7)
        assert [int.from_bytes(p[4:8], "big") for p in pkts] == [7, 8, 9, 10, 11]
        back = np.concatenate([sources.parse_packet(p, nrx) for p in pkts])
        err = back - iq
        assert max(np.abs(err.real).max(), np.abs(err.imag).max()) <= LSB / 2 * 1.0001   # rounding to 24 bits


def test_flac_is_lossless(tmp_path):
    pytest.importorskip("soundfile")
    fs = 48000
    iq = band(1.5, fs, seed=4, call="K1ABC")
    wav, flac = tmp_path / "rec.wav", tmp_path / "rec.flac"
    record(wav, iq, fs)
    assert sources.wav_to_flac(str(wav), str(flac)) == len(iq)
    assert flac.stat().st_size < 0.8 * wav.stat().st_size
    # the FLAC holds the radio's 24-bit values exactly
    with wave.open(str(wav), "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i4").astype(np.int64)
    radio = np.round(x / 256)
    import soundfile
    y, fs2 = soundfile.read(str(flac), dtype="int32")
    assert fs2 == fs and np.array_equal(y.reshape(-1).astype(np.int64) >> 8, radio)
    # and reads as the WAV does
    _, wb = sources.read_iq_wav(str(wav))
    _, fb = sources.read_iq_wav(str(flac))
    a, b = np.concatenate(list(wb)), np.concatenate(list(fb))
    assert len(a) == len(b) and np.abs(a - b).max() < 1e-6


def test_record_flac_directly(tmp_path):
    """hl2 --record's FLAC holds what the radio sent, bit for bit, written block by block."""
    pytest.importorskip("soundfile")
    fs = 48000
    iq = band(1.5, fs, seed=5, call="K1ABC")
    on_grid = ((np.round(iq.real / LSB) + 1j * np.round(iq.imag / LSB)) * LSB).astype(np.complex64)
    on_grid[:2] = [1 - LSB + 1j * (1 - LSB), -1 - 1j]          # the radio's largest values
    path = tmp_path / "rec.flac"
    rec = sources.IqRecorder(str(path), fs)
    for i in range(0, len(on_grid), 4800):
        rec.write(on_grid[i:i + 4800])
    rec.close()
    assert sources.iq_info(str(path)) == (fs, len(on_grid))
    fs2, blocks = sources.read_iq_wav(str(path))
    back = np.concatenate(list(blocks))
    assert fs2 == fs and np.array_equal(back, on_grid)


@pytest.mark.skipif(not port_free(1024), reason="UDP port 1024 is in use")
def test_replay_through_the_stand_in_radio(tmp_path):
    """Two recordings, the host tunes only one of them: it gets that one, unchanged."""
    pytest.importorskip("soundfile")
    fs, seconds = 48000, 2.0
    paths = {}
    for b, seed, call in (("40", 1, "K1ABC"), ("20", 2, "DL2XYZ")):
        path = tmp_path / f"hl2_{b}m_{int(BAND_CENTERS[b])}Hz_48k_20261208_120000Z.wav"
        record(path, band(seconds, fs, seed, call), fs)
        flac = str(path)[:-4] + ".flac"
        sources.wav_to_flac(str(path), flac)
        paths[b] = flac
    feeds = [Feed(b, BAND_CENTERS[b], fs, lambda p=p: sources.read_iq_wav(p)[1]) for b, p in paths.items()]
    log = []
    with FakeHL2(feeds, log=log.append) as radio:
        src = sources.HL2Source("127.0.0.1", [BAND_CENTERS["20"]], rate=fs, block_s=0.1)
        src.start()
        got, have = [], 0
        for blocks in src:
            got.append(blocks[0])
            have += len(blocks[0])
            if have >= int(1.5 * fs):
                break
        src.stop()
        assert not radio.mox_seen
    assert any(m.startswith("receiver 1 at 14074.0 kHz") and m.endswith(": 20") for m in log), log
    assert src.dropped == 0 and src.lost_packets == 0
    rx = np.concatenate(got)[:int(1.5 * fs)]
    want = np.concatenate(list(sources.read_iq_wav(paths["20"])[1]))[:len(rx)]
    other = np.concatenate(list(sources.read_iq_wav(paths["40"])[1]))[:len(rx)]
    assert np.array_equal(rx, want)                         # the recording, bit for bit
    assert np.abs(rx - other).max() > 100 * LSB


@pytest.mark.skipif(not port_free(1024), reason="UDP port 1024 is in use")
def test_replay_at_half_rate_on_a_new_centre(tmp_path):
    """A 192 ksps recording at 14.060 MHz, played at 96 ksps centred on 14.050: the station
    keeps its own frequency, so the skimmer spots it where it was."""
    from cwskim.cli import replay_feeds
    from cwskim.skimmer import Skimmer
    fs, seconds = 192000, 22.0                                # the first spot comes about 16 s in
    st = [synth.Station(call="K1ABC", offset_hz=-5000.0, wpm=26, snr_db=20, text="CQ TEST K1ABC K1ABC",
                        jitter=0.0, gap_s=0.5, start_s=0.3)]
    path = tmp_path / "hl2_20m_14060000Hz_192k_20261208_120000Z.wav"
    record(path, 0.01 * synth.render(st, fs, seconds, seed=7), fs)
    feeds = replay_feeds([str(path)], rate=96000, center=["20=14050"])
    assert feeds[0].center_hz == 14.050e6 and feeds[0].fs == 96000
    with FakeHL2(feeds):
        sk = Skimmer(96000, 14.050e6)
        src = sources.HL2Source("127.0.0.1", [14.050e6], rate=96000, block_s=0.1)
        src.start()
        have = 0
        for blocks in src:
            sk.process(blocks[0])
            have += len(blocks[0])
            if sk.spots or have >= (seconds - 1) * 96000:
                break
        src.stop()
    spots = [(s.call, round(s.freq_hz / 100)) for s in sk.spots]
    assert ("K1ABC", 140550) in spots, spots                  # 14055.0 kHz, as recorded
