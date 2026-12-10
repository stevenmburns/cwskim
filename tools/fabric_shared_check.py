"""On a PolarFire SoC Discovery Kit with the channelizer in its fabric: checks that bands sharing it (Stft with
fabric_shared, as `hl2` with several bands does) get exactly the frames each gets with the fabric to itself.

    python3 tools/fabric_shared_check.py        # on the board, with the overlay loaded

Two busy 192k bands are run through the fabric one after the other, each holding it (the reference). Then the same two
take turns a frame at a time, in one process, fed in blocks of uneven size; then in two processes at once, which is
how `hl2` runs its bands. Every power must equal the reference's, bit for bit, and the frame counts must agree.
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fabric_check import FS, band  # noqa: E402

from cwskim.channelizer import Stft  # noqa: E402

SECONDS = 3.0


def frames(x: np.ndarray, shared: bool, seed: int) -> tuple[np.ndarray, dict]:
    """Stft's frames of x in blocks of uneven size, and the fabric's timing."""
    st = Stft(FS, fabric_shared=shared)
    assert st.backend == "fabric", "the fabric is not in use: is the overlay loaded, or another process holding it?"
    sizes = np.random.default_rng(seed).integers(100, 30000, size=len(x) // 100)
    out, at = [], 0
    for n in sizes:
        if at >= len(x):
            break
        out.append(st.process(x[at:at + n]))
        at += n
    timing = st._fabric.timing()
    timing["band"] = st._fabric.band                                # -1: the channelizer has no bands, or not shared
    return np.concatenate(out), timing


def interleaved(xs: list[np.ndarray]) -> list[np.ndarray]:
    """The bands as shared users in one process, fed in turn."""
    sts = [Stft(FS, fabric_shared=True) for _ in xs]
    print(f"  bands of the channelizer: {sts[0]._fabric.bands}; these users' bands: {[st._fabric.band for st in sts]}")
    rngs = [np.random.default_rng(10 + k) for k in range(len(xs))]
    outs: list[list[np.ndarray]] = [[] for _ in xs]
    ats = [0] * len(xs)
    while any(at < len(x) for at, x in zip(ats, xs)):
        for k, (st, x) in enumerate(zip(sts, xs)):
            if ats[k] < len(x):
                n = int(rngs[k].integers(100, 30000))
                outs[k].append(st.process(x[ats[k]:ats[k] + n]))
                ats[k] += n
    return [np.concatenate(o) for o in outs]


def _child(k: int, q) -> None:
    x = band(SECONDS, seed=20 + k)
    got, timing = frames(x, True, 30 + k)
    q.put((k, got.view(np.uint32).tobytes(), got.shape, timing))


def main() -> None:
    xs = [band(SECONDS, seed=20 + k) for k in range(2)]
    refs = []
    for k, x in enumerate(xs):
        got, _ = frames(x, False, 40 + k)
        refs.append(got)
    print(f"reference: {', '.join(str(len(r)) for r in refs)} frames, each band with the fabric to itself")
    ok = True

    t0 = time.perf_counter()
    for k, got in enumerate(interleaved(xs)):
        same = got.shape == refs[k].shape and np.array_equal(got.view(np.uint32), refs[k].view(np.uint32))
        ok &= same
        print(f"one process, taking turns: band {k}: {len(got)} frames, {'every power the same' if same else 'DIFFERENT'}")
    print(f"  ({time.perf_counter() - t0:.1f} s)")

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_child, args=(k, q)) for k in range(2)]
    for p in procs:
        p.start()
    results = dict()
    for _ in procs:
        k, raw, shape, timing = q.get(timeout=120)
        results[k] = (np.frombuffer(raw, dtype=np.uint32).reshape(shape), timing)
    for p in procs:
        p.join()
    for k in range(2):
        got, timing = results[k]
        same = got.shape == refs[k].shape and np.array_equal(got, refs[k].view(np.uint32))
        ok &= same
        waited = timing["lock"]
        print(f"two processes at once: band {k}: {len(got)} frames, {'every power the same' if same else 'DIFFERENT'}"
              f" (band {timing['band']}, waited {1e3 * waited:.0f} ms for the other in all, DMA {1e3 * timing['dma']:.0f} ms)")
    print("all the same" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
