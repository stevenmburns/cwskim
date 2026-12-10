"""Several bands in worker processes (spawn, as on Windows)."""

from cwskim import synth
from cwskim.parallel import BandConfig, ParallelSkimmer


def test_two_bands_in_workers():
    fs, seconds = 48000, 35
    bands = {
        "40 m": (7.040e6, synth.Station(call="K1ABC", offset_hz=-4000.0, wpm=26, snr_db=18,
                                        text="CQ TEST K1ABC K1ABC", jitter=0.0, gap_s=0.5)),
        "20 m": (14.060e6, synth.Station(call="DL2XYZ", offset_hz=-12000.0, wpm=24, snr_db=18,
                                         text="CQ CQ DE DL2XYZ DL2XYZ K", jitter=0.0, gap_s=0.5)),
    }
    iqs = [synth.render([st], fs, seconds, seed=k) for k, (_, st) in enumerate(bands.values())]
    configs = [BandConfig(name, fs, center, rows=True) for name, (center, _) in bands.items()]
    spots, rows, chans = [], [0, 0], [None, None]
    par = ParallelSkimmer(configs, on_spot=spots.append,
                          on_row=lambda i, px: rows.__setitem__(i, rows[i] + 1),
                          on_channels=lambda i, ch: chans.__setitem__(i, ch), drop=False)
    block = int(0.1 * fs)
    for k in range(0, len(iqs[0]), block):
        par.feed([x[k:k + block] for x in iqs])
        par.poll()
    par.close()
    got = {(s.call, round(s.freq_hz / 100)) for s in spots}
    assert got == {("K1ABC", round((7.040e6 - 4000) / 100)), ("DL2XYZ", round((14.060e6 - 12000) / 100))}
    assert all(r >= 4 * seconds for r in rows)                   # about 5 waterfall rows a second each
    assert all(c and c[0][3] for c in chans)                      # each band's snapshot names its call
    assert all(b.dropped == 0 for b in par.bands)
    assert all(abs(b.done_s - seconds) < 0.5 for b in par.bands)  # the workers caught up


def test_ring_wraps_and_returns_every_sample():
    """The shared-memory ring between the main process and a worker: what goes in comes out, across the wrap."""
    import numpy as np

    from cwskim.parallel import _Ring
    ring = _Ring(1000)
    try:
        other = _Ring(1000, ring.shm.name)                        # as a worker opens it
        x = (np.arange(5000) + 1j * np.arange(5000)[::-1]).astype(np.complex64)
        at, got = 0, []
        for n in (300, 700, 999, 1, 1000, 2000 - 1000):          # ends at the wrap, and pieces as long as the ring
            for k in range(0, n, 1000):
                part = x[at + k:at + min(n, k + 1000)]
                ring.put(at + k, part)
                got += other.take(at + k, at + k + len(part))
            at += n
        assert np.array_equal(np.concatenate(got), x[:at])
        other.close()
    finally:
        ring.close(unlink=True)


def test_a_ring_shorter_than_a_block():
    """With a ring of less than a block, feed() hands each block over in pieces and waits for the worker each time
    (drop=False, as for recordings): nothing is lost, and the band still decodes."""
    fs, seconds = 48000, 20
    st = synth.Station(call="K1ABC", offset_hz=-4000.0, wpm=26, snr_db=18, text="CQ TEST K1ABC K1ABC",
                       jitter=0.0, gap_s=0.5)
    iq = synth.render([st], fs, seconds, seed=3)
    spots = []
    par = ParallelSkimmer([BandConfig("40 m", fs, 7.040e6)], on_spot=spots.append, queue_s=0.03, block_s=0.0075,
                          drop=False)
    block = int(0.1 * fs)                                         # 4800 samples; the ring holds 1440
    assert par.rings[0].cap < block
    for k in range(0, len(iq), block):
        par.feed([iq[k:k + block]])
        par.poll()
    par.close()
    assert {s.call for s in spots} == {"K1ABC"}
    assert par.bands[0].dropped == 0 and abs(par.bands[0].done_s - seconds) < 0.5


def test_timing_reports(monkeypatch, capfd):
    """CWSKIM_TIMING makes each worker report where its time went (to stderr), its band named."""
    monkeypatch.setenv("CWSKIM_TIMING", "0.05")                   # the workers inherit it when they start
    fs, seconds = 48000, 15
    iq = synth.render([], fs, seconds, seed=1)
    par = ParallelSkimmer([BandConfig("40 m", fs, 7.040e6)], drop=False)
    block = int(0.1 * fs)
    for k in range(0, len(iq), block):
        par.feed([iq[k:k + block]])
        par.poll()
    par.close()
    err = capfd.readouterr().err
    assert "40 m: " in err and "waiting for samples" in err and "skimming" in err
