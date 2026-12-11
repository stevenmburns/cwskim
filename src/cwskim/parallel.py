"""Skim several bands at once, one worker process per band.

Each band's work is independent, but Python runs one thread of Python code at
a time, so bands skimmed in one process share one core. Here the main process
keeps the radio and hands each band's IQ to its own worker through a ring in
shared memory, queue_s seconds long: it copies each block in and sends the
worker only where the samples now end (pickling the blocks themselves, and the
queue's feeder threads, took a third of a core at five 192k bands on a
PolarFire board). Workers send back spots as they happen, plus once a second a
snapshot of their channels and how far behind real time they are, and (for
the browser view) waterfall rows.

A full ring drops that band's block, not the others', so one slow band
can't hold up the rest.

CWSKIM_TIMING=<seconds> makes each worker report, that often, where its time
went (printed to stderr): waiting for samples, skimming, and of the skimming,
how long the thread ran on a core and how long it was ready to run but waited
for one (Linux's schedstat), the fabric's lock, DMA and frame waits, and the
skimmer's stages (Skimmer.stages: the STFT, the noise estimate, the channels'
decoding, detection). Workers start with the "spawn" method, the only one
Windows has, and the same everywhere else.
"""
from __future__ import annotations

import dataclasses
import multiprocessing as mp
import os
import queue
import sys
import time
from multiprocessing import shared_memory
from typing import Callable

import numpy as np


@dataclasses.dataclass
class BandConfig:
    name: str
    fs: float
    center_hz: float
    all_calls: bool = False
    exclude: list | None = None
    rows: bool = False                 # send waterfall rows (for the browser view)


@dataclasses.dataclass
class BandState:
    """What the main process knows about a band, from its worker's messages."""
    config: BandConfig
    sent_s: float = 0.0                # stream time that arrived for this band
    done_s: float = 0.0                # stream time the worker has processed
    dropped: int = 0                   # blocks dropped because the worker's queue was full
    dropped_s: float = 0.0             # their length
    channels: list = dataclasses.field(default_factory=list)   # web.channel_rows() snapshot
    spots: int = 0

    @property
    def behind_s(self) -> float:
        return max(0.0, self.sent_s - self.dropped_s - self.done_s)


class _Ring:
    """A band's samples in shared memory: the main process writes them, the worker reads them. The first 64 bytes
    hold how far the worker has read (an int64); then cap complex64 samples, sample k of the stream at k % cap."""
    HEAD = 64

    def __init__(self, cap: int, name: str | None = None):
        self.cap = cap
        self.shm = (shared_memory.SharedMemory(create=True, size=self.HEAD + 8 * cap) if name is None
                    else shared_memory.SharedMemory(name=name))
        self.read = np.ndarray((1,), dtype=np.int64, buffer=self.shm.buf)          # samples the worker has taken
        self.data = np.ndarray((cap,), dtype=np.complex64, buffer=self.shm.buf, offset=self.HEAD)
        if name is None:
            self.read[0] = 0

    def put(self, at: int, x: np.ndarray) -> None:
        """Writes x as samples at..at + len(x) of the stream (the caller has checked there is room)."""
        pos = at % self.cap
        first = min(len(x), self.cap - pos)
        self.data[pos:pos + first] = x[:first]
        self.data[:len(x) - first] = x[first:]

    def take(self, at: int, end: int) -> list[np.ndarray]:
        """Copies of samples at..end, in at most two pieces (the ring may wrap between them)."""
        out = []
        while at < end:
            pos = at % self.cap
            k = min(end - at, self.cap - pos)
            out.append(self.data[pos:pos + k].copy())
            at += k
        return out

    def close(self, unlink: bool = False) -> None:
        del self.read, self.data             # the views must go before the mapping can close
        self.shm.close()
        if unlink:
            self.shm.unlink()


class _Timing:
    """A worker's account of its time between reports (CWSKIM_TIMING): wall time waiting for samples and skimming,
    the thread's time on a core and waiting for one (/proc/thread-self/schedstat, Linux only), and the deltas of the
    fabric's own timing (FabricStft.timing) when the band uses it."""

    def __init__(self, name: str, every: float, fabric, stages: dict[str, float] | None = None):
        self.name, self.every, self.fabric, self.stages = name, every, fabric, stages
        self.idle = self.busy = 0.0
        self._mark()

    @staticmethod
    def _sched() -> tuple[float, float] | None:
        try:
            with open("/proc/thread-self/schedstat") as f:
                run, wait, _ = f.read().split()
            return int(run) / 1e9, int(wait) / 1e9
        except (OSError, ValueError):
            return None

    def _mark(self) -> None:
        self.t0 = time.monotonic()
        self.sched0 = self._sched()
        self.fab0 = dict(self.fabric.timing()) if self.fabric is not None else None
        self.stages0 = dict(self.stages) if self.stages is not None else None
        self.idle = self.busy = 0.0

    def due(self) -> bool:
        return time.monotonic() - self.t0 >= self.every

    def line(self) -> str:
        dt = time.monotonic() - self.t0
        out = f"{self.name}: {dt:.1f} s: waiting for samples {self.idle:.2f}, skimming {self.busy:.2f}"
        sched = self._sched()
        if sched is not None and self.sched0 is not None:
            out += (f" (of all of it: on a core {sched[0] - self.sched0[0]:.2f}, ready but waiting for a core "
                    f"{sched[1] - self.sched0[1]:.2f})")
        if self.fab0 is not None:
            fab = self.fabric.timing()
            d = {k: fab[k] - self.fab0.get(k, 0) for k in ("lock", "dma", "wait", "convert", "sink") if k in fab}
            out += "; fabric " + " ".join(f"{k} {v:.2f}" for k, v in d.items())
        if self.stages0 is not None:
            d = {k: v - self.stages0.get(k, 0.0) for k, v in self.stages.items()}
            parts = [k for k in ("stft", "noise", "rows", "channels", "detect") if k in d]
            out += "; stages " + " ".join(f"{k} {d[k]:.2f}" for k in parts)
            if "total" in d:
                out += f" (process {d['total']:.2f})"
            if d.get("feeds"):
                out += f"; of the channels, decoding {d['decode']:.2f} in {d['feeds']:.0f} channel blocks"
        self._mark()
        return out


def _worker(i: int, cfg: BandConfig, ring_name: str, cap: int, inq, outq, fabric_shared: bool = False) -> None:
    """One band: take its samples from the ring as the main process announces them (the end of what it has
    written, through inq), feed them to a Skimmer, report spots, snapshots and rows. fabric_shared: the bands take
    turns with a PolarFire board's channelizer, a frame at a time."""
    import signal

    from .skimmer import Skimmer
    from .web import RowMaker, channel_rows

    # Ctrl-C reaches every process in the console on Windows (and the process group
    # elsewhere). The main process stops the workers itself, so they ignore it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = mp.parent_process()

    sk = Skimmer(cfg.fs, cfg.center_hz, all_calls=cfg.all_calls, exclude=cfg.exclude,
                 on_spot=lambda s: outq.put(("spot", i, s)), fabric_shared=fabric_shared)
    if cfg.rows:
        sk.on_frames = RowMaker(sk, lambda px: outq.put(("row", i, px)))
    ring = _Ring(cap, ring_name)
    last = 0.0
    at = 0
    every = float(os.environ.get("CWSKIM_TIMING") or 0)
    if every > 0:
        sk.stages = {}
    timing = _Timing(cfg.name, every, getattr(sk.stft, "_fabric", None), sk.stages) if every > 0 else None
    while True:
        t0 = time.monotonic()
        try:
            end = inq.get(timeout=2.0)
        except queue.Empty:
            if timing is not None:
                timing.idle += time.monotonic() - t0
            if parent is not None and not parent.is_alive():   # main process killed: don't linger
                ring.close()
                return
            continue
        if end is None:
            break
        # The samples are copied out first, and only then is the read position given back (after the skimming):
        # the main process writes over a part of the ring only once the worker has said it is done with it.
        t1 = time.monotonic()
        for x in ring.take(at, end):
            sk.process(x)
        at = end
        ring.read[0] = at
        if timing is not None:
            t2 = time.monotonic()
            timing.idle += t1 - t0
            timing.busy += t2 - t1
            if timing.due():
                outq.put(("timing", i, timing.line()))
        outq.put(("prog", i, sk.now))
        if sk.now - last >= 1.0:
            last = sk.now
            outq.put(("snap", i, sk.now, channel_rows(sk)))
    sk.flush()
    ring.close()
    outq.put(("snap", i, sk.now, channel_rows(sk)))
    outq.put(("done", i, len(sk.spots)))


class ParallelSkimmer:
    """Runs one worker per band. Call feed() with each list of per-band blocks,
    and poll() often to handle what the workers send back."""

    def __init__(self, configs: list[BandConfig], on_spot: Callable | None = None,
                 on_row: Callable[[int, bytes], None] | None = None,
                 on_channels: Callable[[int, list], None] | None = None,
                 queue_s: float = 5.0, block_s: float = 0.1, drop: bool = True):
        """drop: when a worker's queue is full, drop its block (live radio) or wait for it
        (recordings and tests, which arrive faster than real time)."""
        ctx = mp.get_context("spawn")
        self.bands = [BandState(c) for c in configs]
        self.on_spot, self.on_row, self.on_channels = on_spot, on_row, on_channels
        # each band's ring holds queue_s seconds (and at least a few blocks)
        self.rings = [_Ring(max(int(queue_s * c.fs), int(4 * block_s * c.fs), 1)) for c in configs]
        self.written = [0] * len(configs)
        self.inqs = [ctx.Queue() for _ in configs]          # the ends of what is written: small, and few
        self.outq = ctx.Queue()
        # with more than one band, every band can use a PolarFire board's channelizer in turn
        shared = len(configs) > 1
        self.procs = [ctx.Process(target=_worker, args=(i, c, r.shm.name, r.cap, self.inqs[i], self.outq, shared),
                                  daemon=True)
                      for i, (c, r) in enumerate(zip(configs, self.rings))]
        for p in self.procs:
            p.start()
        self._done = set()
        self.drop = drop

    def feed(self, blocks: list[np.ndarray]) -> None:
        for i, (b, x) in enumerate(zip(self.bands, blocks)):
            ring = self.rings[i]
            b.sent_s += len(x) / b.config.fs
            for at in range(0, len(x), ring.cap):           # a block longer than the ring goes in pieces
                part = x[at:at + ring.cap]
                n = len(part)
                if not self.drop:
                    while self.written[i] + n - int(ring.read[0]) > ring.cap:
                        if not self.procs[i].is_alive():
                            raise RuntimeError(f"the {b.config.name} worker stopped")
                        self.poll(timeout=0.01)    # keep draining results while we wait
                elif self.written[i] + n - int(ring.read[0]) > ring.cap:
                    b.dropped += 1
                    b.dropped_s += n / b.config.fs
                    continue
                ring.put(self.written[i], part)
                self.written[i] += n
                self.inqs[i].put(self.written[i])

    def poll(self, timeout: float = 0.0) -> None:
        """Handle every message waiting from the workers."""
        end = time.monotonic() + timeout
        while True:
            try:
                msg = self.outq.get(timeout=max(0.0, end - time.monotonic())) if timeout else self.outq.get_nowait()
            except queue.Empty:
                return
            kind, i = msg[0], msg[1]
            b = self.bands[i]
            if kind == "spot":
                b.spots += 1
                if self.on_spot:
                    self.on_spot(msg[2])
            elif kind == "row":
                if self.on_row:
                    self.on_row(i, msg[2])
            elif kind == "prog":
                b.done_s = msg[2]
            elif kind == "snap":
                b.done_s = msg[2]
                b.channels = msg[3]
                if self.on_channels:
                    self.on_channels(i, msg[3])
            elif kind == "timing":
                print(msg[2], file=sys.stderr, flush=True)
            elif kind == "done":
                self._done.add(i)

    def close(self, timeout: float = 10.0) -> None:
        """Let the workers finish what they have queued, then stop them."""
        for q in self.inqs:
            try:
                q.put(None, timeout=1.0)
            except queue.Full:
                pass
        end = time.monotonic() + timeout
        while len(self._done) < len(self.procs) and time.monotonic() < end:
            self.poll(timeout=0.2)
        for p in self.procs:
            p.join(timeout=max(0.1, end - time.monotonic()))
            if p.is_alive():
                p.terminate()
        for r in self.rings:
            r.close(unlink=True)
        self.rings = []

    def status(self) -> str:
        return "  ".join(f"{b.config.name}: {b.behind_s:.1f} s behind, {b.dropped} dropped" for b in self.bands)
