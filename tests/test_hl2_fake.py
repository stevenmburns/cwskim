"""The live HL2 path against a fake radio on localhost (real time: 10 to 40 s)."""
import socket
import time

import pytest

from cwskim import sources, synth
from cwskim.cli import BAND_CENTERS
from cwskim.fakeradio import FakeHL2, Feed
from cwskim.skimmer import Skimmer


def port_free(port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


@pytest.mark.skipif(not port_free(1024), reason="UDP port 1024 is in use")
def test_live_path_against_fake_radio(tmp_path):
    fs, seconds = 48000, 40
    st40 = [synth.Station(call="K1ABC", offset_hz=-2000.0, wpm=28, snr_db=20, text="CQ TEST K1ABC K1ABC",
                          jitter=0.0, gap_s=0.5, start_s=0.3)]
    st20 = [synth.Station(call="DL2XYZ", offset_hz=-6000.0, wpm=24, snr_db=20, text="CQ CQ DE DL2XYZ DL2XYZ K",
                          jitter=0.0, gap_s=0.5, start_s=0.3)]
    bands = [0.01 * synth.render(st40, fs, seconds, seed=1), 0.01 * synth.render(st20, fs, seconds, seed=2)]
    feeds = [Feed.from_array(f"{b} m", BAND_CENTERS[b], fs, x) for b, x in zip(("40", "20"), bands)]
    with FakeHL2(feeds) as radio:
        found = sources.discover(ip="127.0.0.1")
        assert found and found[0]["gateware"] == "75.50" and found[0]["receivers"] == 2
        freqs = [BAND_CENTERS["40"], BAND_CENTERS["20"]]
        sks = [Skimmer(fs, f) for f in freqs]
        rec = sources.IqRecorder(str(tmp_path / "rx.wav"), fs)
        src = sources.HL2Source("127.0.0.1", freqs, rate=fs, lna_db=20)
        assert src.first_time is None
        wall0 = time.time()
        src.start()
        t0 = time.monotonic()
        for blocks in src:
            for sk, x in zip(sks, blocks):
                sk.process(x)
            rec.write(blocks[0])
            # stop once both bands have spotted, or give up; the fake can run slower than real time
            if (all(sk.spots for sk in sks) and time.monotonic() - t0 > 10) or time.monotonic() - t0 > seconds - 1:
                break
        src.stop()
        rec.close()
        # the first sample's time: after the start command, and soon after (the
        # fake sends as soon as it is told to)
        assert wall0 - 0.05 < src.first_time < wall0 + 0.5
        # what the host told the radio
        assert not radio.mox_seen
        assert radio.regs[0x00][0] == 0                                  # 48 ksps
        assert radio.regs[0x00][3] >> 3 == 1                             # 2 receivers
        assert radio.regs[0x00][1] >> 1 == 0b1001000                     # 14.5 MHz low-pass: passes 20 m
        assert struct_freq(radio.regs[0x02]) == int(freqs[0])
        assert struct_freq(radio.regs[0x03]) == int(freqs[1])
        assert radio.regs[0x0A][3] == 0x40 | 32                          # LNA 20 dB
    spots = [(s.call, round(s.freq_hz / 100)) for sk in sks for s in sk.spots]
    assert ("K1ABC", round((freqs[0] - 2000) / 100)) in spots
    assert ("DL2XYZ", round((freqs[1] - 6000) / 100)) in spots
    fs2, blocks = sources.read_iq_wav(str(tmp_path / "rx.wav"))
    assert fs2 == fs and sum(len(b) for b in blocks) > 5 * fs


def struct_freq(b: bytes) -> int:
    return int.from_bytes(b, "big")


def test_receive_iq_into_matches_receive_iq():
    """The two C++ receive loops on the same packets (5 receivers, a gap in the sequence numbers, a stray packet):
    the same samples, a row per receiver, and the same losses."""
    import numpy as np

    from cwskim.accel import accel
    from cwskim.fakeradio import pack_packets
    if accel is None or not hasattr(accel, "receive_iq_into"):
        pytest.skip("cwskim._accel is not built, or not on Linux")
    nrx, per_packet = 5, 2 * (504 // (6 * 5 + 2))
    rng = np.random.default_rng(4)
    iq = (0.3 * (rng.standard_normal((40 * per_packet, nrx)) + 1j * rng.standard_normal((40 * per_packet, nrx))))
    pkts = pack_packets(iq.astype(np.complex64), 100)
    del pkts[17:20]                                       # three lost: one gap
    pkts.insert(5, b"not a packet")
    results = []
    for into in (False, True):
        rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        rx.bind(("127.0.0.1", 0))
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for p in pkts:
            tx.sendto(p, rx.getsockname())
        time.sleep(0.05)
        if into:
            out = np.zeros((nrx, 64 * per_packet), np.complex64)
            n, lost, gaps, last, packets = accel.receive_iq_into(rx.fileno(), out, 3, 0.05, 99)
            x = out[:, 3:3 + n].T
            assert not out[:, :3].any() and not out[:, 3 + n:].any()   # only its own columns
        else:
            x, lost, gaps, last, packets = accel.receive_iq(rx.fileno(), nrx, 64 * per_packet, 0.05, 99)
        rx.close()
        tx.close()
        results.append((np.asarray(x), lost, gaps, last, packets))
    (a, *ra), (b, *rb) = results
    assert ra == rb == [3, 1, 139, 37]
    assert a.shape == b.shape == (37 * per_packet, nrx) and np.array_equal(a, b)
