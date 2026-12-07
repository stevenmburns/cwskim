"""Several bands in worker processes (spawn, as on Windows)."""
import numpy as np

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
