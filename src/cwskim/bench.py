"""How much CPU skimming takes on this computer: will it keep up with the radio?

Renders a busy synthetic band (by default 25 stations over 77 kHz at 192 ksps,
more than a contest-free afternoon on 20 m), then skims it as fast as it can.

One band runs in this process and reports CPU time by stage, as a share of one
core: under 100% keeps up with real time, and the rest is headroom. With
--bands N it also runs N copies of the band in parallel worker processes, the
way `cwskim hl2` does, and reports the wall-clock time against the signal's
length, which includes the cost of handing blocks to the workers and the
cores' contention for memory.
"""
from __future__ import annotations

import os
import platform
import time

import numpy as np

from . import synth
from .skimmer import Skimmer


def _timed(obj, name: str, totals: dict, key: str, _stack: list = []) -> None:
    """Wrap obj.name so its CPU time adds to totals[key], less the time spent in
    other wrapped calls inside it (detect opening a channel decodes its history)."""
    f = getattr(obj, name)

    def g(*args, **kw):
        _stack.append(0.0)
        t = time.process_time()
        try:
            return f(*args, **kw)
        finally:
            spent = time.process_time() - t
            inner = _stack.pop()
            totals[key] = totals.get(key, 0.0) + spent - inner
            if _stack:
                _stack[-1] += spent
    setattr(obj, name, g)


def one_band(blocks: list[np.ndarray], fs: float) -> tuple[float, dict, Skimmer]:
    """CPU seconds to skim the blocks in one process, and the split by stage."""
    sk = Skimmer(fs, 14.06e6, start_time=0)
    stages: dict[str, float] = {}
    _timed(sk.stft, "process", stages, "FFT channelizer")
    _timed(sk, "detect", stages, "finding stations")
    _timed(sk, "_feed", stages, "decoders and spotting")
    t0 = time.process_time()
    for x in blocks:
        sk.process(x)
    sk.flush()
    cpu = time.process_time() - t0
    stages["other (levels, bookkeeping)"] = cpu - sum(stages.values())
    return cpu, stages, sk


def parallel_bands(blocks: list[np.ndarray], fs: float, block_s: float, n: int) -> tuple[float, int]:
    """Wall-clock seconds for n workers to skim a copy of the blocks each, and spots found."""
    from .parallel import BandConfig, ParallelSkimmer
    spots = []
    par = ParallelSkimmer([BandConfig(f"band {i + 1}", fs, 14.06e6) for i in range(n)],
                          on_spot=spots.append, block_s=block_s, drop=False)
    try:
        t0 = time.perf_counter()
        for x in blocks:
            par.feed([x] * n)
            par.poll()
        par.close(timeout=600)
        wall = time.perf_counter() - t0
    finally:
        for p in par.procs:
            if p.is_alive():
                p.terminate()
    return wall, len(spots)


def score(sk: Skimmer, stations: list[synth.Station]) -> tuple[int, int, int]:
    """(spots, spots of a real station on its frequency, stations calling CQ)."""
    tol = 1.5 * sk.stft.bin_hz
    good = sum(any(sp.call == s.call and abs(sp.freq_hz - 14.06e6 - s.offset_hz) <= tol for s in stations)
               for sp in sk.spots)
    return len(sk.spots), good, sum(s.text.startswith("CQ") for s in stations)


def run(fs: float = 192000, seconds: float = 60, stations: int = 25, bands: int = 1,
        block_s: float = 0.1, seed: int = 3) -> None:
    print(f"{platform.machine()} {platform.processor() or ''}, {os.cpu_count()} cores, "
          f"Python {platform.python_version()}, numpy {np.__version__}".replace("  ", " "))
    st = synth.make_stations(stations, 0.4 * fs, seed=seed, snr_db=(0, 25))
    t = time.perf_counter()
    blocks = list(synth.render_blocks(st, fs, seconds, seed=seed, block_s=block_s))
    print(f"rendered {len(st)} stations, {seconds:g} s at {fs / 1e3:g} ksps in {time.perf_counter() - t:.1f} s; "
          f"blocks of {block_s:g} s\n")

    cpu, stages, sk = one_band(blocks, fs)
    n, good, cq = score(sk, st)
    print(f"one band, in this process: {cpu:.2f} s CPU for {seconds:g} s of signal = "
          f"{100 * cpu / seconds:.1f}% of one core")
    for name, s in sorted(stages.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<28} {s:6.2f} s  {100 * s / seconds:5.1f}%")
    print(f"  spots: {n} ({good} correct); {cq} of the stations call CQ\n")

    if bands > 1:
        wall, nspots = parallel_bands(blocks, fs, block_s, bands)
        load = wall / seconds
        print(f"{bands} bands in parallel workers: {wall:.1f} s wall clock for {seconds:g} s of signal "
              f"({nspots} spots)")
        print(f"  {'keeps up' if load < 1 else 'does NOT keep up'} with real time"
              + (f", using {100 * load:.0f}% of the time" if load < 1 else f": {load:.1f}x too slow"))
        return
    load = cpu / seconds
    print(f"{'keeps up' if load < 1 else 'does NOT keep up'} with one band in real time on one core "
          f"({100 * load:.0f}% busy). Live, each band gets its own worker process, so N bands need "
          f"N cores like this one, plus a little for the radio; --bands N measures that.")
