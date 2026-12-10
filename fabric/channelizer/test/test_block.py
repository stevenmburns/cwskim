"""cocotb tests of chan_block: the channelizer behind its AXI4 window, as the DMA controller and the processor use it.

LOG2N and HOP come from the environment (the Makefile sets them). Samples go in as DMA bursts (two beats a sample),
powers come out as DMA bursts, the window and the settings go through the registers, and every frame must be the
model's bit for bit. The bus master here stalls at random on every channel, as the interconnect may.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, ReadOnly, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import channelizer_model as m

LOG2N = int(os.environ.get("LOG2N", "8"))
HOP = int(os.environ.get("HOP", "60"))
N = 1 << LOG2N
IN_W, KEEP = 18, 2
SAMPLES, POWERS, REGS, NOWHERE = 0x0000, 0x1000, 0x2000, 0x3000
CONTROL, R_HOP, WIN_ADDR, WIN_DATA, STATUS, FRAMES, PARAMS, BAND = (REGS + 4 * k for k in range(8))
BANDS = 8                                                            # chan_block's default
OKAY, SLVERR, DECERR = 0, 2, 3


class Axi:
    """An AXI4 master for 32-bit bursts, one at a time, with random gaps on W and R and slow B and R readiness."""

    def __init__(self, dut, rng: random.Random, stall: float = 0.2):
        self.d, self.rng, self.stall = dut, rng, stall
        for name in ("awvalid", "wvalid", "bready", "arvalid", "rready", "wlast"):
            getattr(dut, name).value = 0
        for name in ("awid", "awaddr", "awlen", "arid", "araddr", "arlen", "wdata"):
            getattr(dut, name).value = 0
        dut.awsize.value = dut.arsize.value = 2
        dut.awburst.value = dut.arburst.value = 1
        dut.wstrb.value = 0xF

    async def _handshake(self, valid: str, ready: str) -> None:
        getattr(self.d, valid).value = 1
        while True:
            await ReadOnly()
            done = int(getattr(self.d, ready).value)
            await RisingEdge(self.d.aclk)
            if done:
                break
        getattr(self.d, valid).value = 0

    async def write(self, addr: int, words: list[int], size: int = 2, burst: int = 1, strb: int = 0xF) -> int:
        """One burst; returns BRESP."""
        d = self.d
        d.awaddr.value, d.awlen.value, d.awsize.value, d.awburst.value = addr, len(words) - 1, size, burst
        d.awid.value = self.rng.randrange(512)
        await self._handshake("awvalid", "awready")
        for k, w in enumerate(words):
            while self.rng.random() < self.stall:
                await RisingEdge(d.aclk)
            d.wdata.value, d.wlast.value, d.wstrb.value = w & 0xFFFFFFFF, int(k == len(words) - 1), strb
            await self._handshake("wvalid", "wready")
        d.wlast.value = 0
        while True:
            d.bready.value = int(self.rng.random() >= self.stall)
            await ReadOnly()
            got = d.bvalid.value and d.bready.value
            resp = int(d.bresp.value)
            await RisingEdge(d.aclk)
            if got:
                break
        d.bready.value = 0
        return resp

    async def read(self, addr: int, count: int, size: int = 2, burst: int = 1) -> tuple[list[int], list[int]]:
        """One burst; returns the data and the RRESP of each beat, and checks RLAST."""
        d = self.d
        d.araddr.value, d.arlen.value, d.arsize.value, d.arburst.value = addr, count - 1, size, burst
        d.arid.value = self.rng.randrange(512)
        await self._handshake("arvalid", "arready")
        data, resp = [], []
        while len(data) < count:
            d.rready.value = int(self.rng.random() >= self.stall)
            await ReadOnly()
            if d.rvalid.value and d.rready.value:
                data.append(int(d.rdata.value))
                resp.append(int(d.rresp.value))
                assert int(d.rlast.value) == int(len(data) == count), "RLAST on the last beat only"
            await RisingEdge(d.aclk)
        d.rready.value = 0
        return data, resp

    async def wreg(self, addr: int, value: int) -> None:
        assert await self.write(addr, [value]) == OKAY

    async def rreg(self, addr: int) -> int:
        data, resp = await self.read(addr, 1)
        assert resp == [OKAY]
        return data[0]


async def start(dut, rng: random.Random) -> Axi:
    cocotb.start_soon(Clock(dut.aclk, 8, unit="ns").start())         # the FIC0 clock, 125 MHz
    axi = Axi(dut, rng)
    dut.aresetn.value = 0
    await ClockCycles(dut.aclk, 4)
    dut.aresetn.value = 1
    await ClockCycles(dut.aclk, 2)
    return axi


async def setup(axi: Axi, window: np.ndarray, hop: int) -> None:
    """What the processor does: the hop, the window (through WIN_ADDR and WIN_DATA), a reset of the stream."""
    await axi.wreg(R_HOP, hop)
    await axi.wreg(WIN_ADDR, 0)
    coeffs = m.window_coefficients(window)
    for k in range(0, N, 64):                                       # a burst of WIN_DATA writes (FIXED: one register)
        assert await axi.write(WIN_DATA, [c & 0x3FFFF for c in coeffs[k:k + 64]], burst=0) == OKAY
    assert await axi.rreg(WIN_ADDR) == N % (1 << LOG2N)
    await axi.wreg(CONTROL, 1)
    await ClockCycles(axi.d.aclk, 4)


def band(count: int, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    t = np.arange(count)
    x = (6 * (rng.standard_normal(count) + 1j * rng.standard_normal(count))
         + 90000 * np.exp(2j * np.pi * (-0.21 * t)) + 40 * np.exp(2j * np.pi * (0.3333 * t)))
    re = np.clip(np.round(x.real), -(1 << 17), (1 << 17) - 1).astype(int)
    im = np.clip(np.round(x.imag), -(1 << 17), (1 << 17) - 1).astype(int)
    return re.tolist(), im.tolist()


async def read_frame(axi: Axi, burst: int = 256) -> np.ndarray:
    """A frame of powers in DMA bursts, once STATUS says one is ready."""
    for _ in range(100 * N):
        if await axi.rreg(STATUS) & 1:
            break
    else:
        raise AssertionError("no frame became ready")
    words: list[int] = []
    while len(words) < N:
        data, resp = await axi.read(POWERS, min(burst, N - len(words)))
        assert all(r == OKAY for r in resp)
        words += data
    assert not (await axi.rreg(STATUS) & 2), "no power read came up empty"
    return np.array(words, dtype=np.uint32).view(np.float32)


@cocotb.test()
async def test_registers_and_errors(dut):
    """PARAMS, HOP and WIN_ADDR read back; unsupported bursts get SLVERR, the fourth window DECERR; an empty power read
    returns 0 and sets UNDERFLOW, which a write of bit 1 clears."""
    axi = await start(dut, random.Random(1))
    assert await axi.rreg(PARAMS) == LOG2N | (IN_W << 8) | (KEEP << 16) | (BANDS << 24)
    await axi.wreg(BAND, 5)
    assert await axi.rreg(BAND) == 5
    await axi.wreg(BAND, BANDS)                                     # no such band: kept
    assert await axi.rreg(BAND) == 5
    await axi.wreg(BAND, 0)
    await axi.wreg(R_HOP, 123)
    assert await axi.rreg(R_HOP) == 123
    await axi.wreg(WIN_ADDR, 5)
    assert await axi.rreg(WIN_ADDR) == 5
    assert await axi.rreg(STATUS) == 0b100                         # paired, nothing ready, no underflow
    assert await axi.write(NOWHERE, [1, 2]) == DECERR
    assert (await axi.read(NOWHERE, 2))[1] == [DECERR, DECERR]
    assert await axi.write(REGS, [1], size=1) == SLVERR             # 16-bit beats
    assert (await axi.read(REGS, 2, burst=2))[1] == [SLVERR, SLVERR]  # WRAP
    assert await axi.write(POWERS, [1]) == SLVERR
    assert (await axi.read(SAMPLES, 1))[1] == [SLVERR]
    assert await axi.write(R_HOP, [77], strb=0x3) == SLVERR         # a partial strobe writes nothing
    assert await axi.rreg(R_HOP) == 123
    assert await axi.write(R_HOP, [77], strb=0x0) == OKAY           # an empty strobe: dropped quietly
    assert await axi.rreg(R_HOP) == 123
    data, resp = await axi.read(POWERS, 2)
    assert data == [0, 0] and resp == [OKAY, OKAY]
    assert await axi.rreg(STATUS) & 2
    await axi.wreg(STATUS, 2)
    assert not (await axi.rreg(STATUS) & 2)


@cocotb.test()
async def test_dma_stream(dut):
    """Samples in bursts of up to 256 beats as fast as the bus takes them, frames read in bursts as they become ready,
    at once (the DMA controller runs a write and a read descriptor together): every frame is the model's, FRAMES
    counts them, and the stream stays paired."""
    rng = random.Random(2)
    axi = await start(dut, rng)
    window = np.hanning(N)
    await setup(axi, window, HOP)
    frames = 3 if LOG2N >= 12 else 6
    re, im = band(N + (frames - 1) * HOP + HOP // 2, seed=LOG2N)
    beats = [w for r, i in zip(re, im) for w in (r & 0x3FFFF, i)]  # im sign-extended to 32 bits: high bits ignored
    got: list[np.ndarray] = []

    async def writer():                                             # AW, W and B, while the reader uses AR and R
        k = 0
        while k < len(beats):
            n = rng.choice([16, 64, 256])
            assert await axi.write(SAMPLES, beats[k:k + n], burst=rng.choice([0, 1])) == OKAY
            k += n

    task = cocotb.start_soon(writer())
    while len(got) < frames:
        got.append(await read_frame(axi))
    await task
    want = m.channelize(re, im, N, HOP, m.window_coefficients(window), KEEP)
    assert len(want) == frames
    for f, (g, w) in enumerate(zip(got, want)):
        assert np.array_equal(g.view(np.uint32), w.view(np.uint32)), f"frame {f} differs from the model"
    assert await axi.rreg(FRAMES) == frames
    assert await axi.rreg(STATUS) & 0b100, "the stream ends between samples"


@cocotb.test()
async def test_writes_wait_for_reads(dut):
    """All the samples written before any power is read: the sample writes wait (WREADY low) once two frames are
    waiting, so the writer must read between bursts. Nothing is lost, and a reset clears the stream."""
    rng = random.Random(3)
    axi = await start(dut, rng)
    window = np.hanning(N)
    hop = max(1, N // 8)
    await setup(axi, window, hop)
    frames = 5
    re, im = band(N + (frames - 1) * hop, seed=7)
    beats = [w for r, i in zip(re, im) for w in (r & 0x3FFFF, i & 0x3FFFF)]
    writer_done = []

    async def writer():
        for k in range(0, len(beats), 32):
            assert await axi_w.write(SAMPLES, beats[k:k + 32]) == OKAY
        writer_done.append(True)

    # the writer uses AW, W and B, the reader AR and R: they run at once, as the DMA controller's two descriptors do
    axi_w = axi
    task = cocotb.start_soon(writer())
    await ClockCycles(dut.aclk, 40 * N)
    assert not writer_done, "the writer must be held back while no one reads"
    assert int(dut.wready.value) == 0
    # read with the AR/R channels while the writer waits on W
    got = []
    while len(got) < frames:
        got.append(await read_frame(axi))
    await task
    want = m.channelize(re, im, N, hop, m.window_coefficients(window), KEEP)
    for f, (g, w) in enumerate(zip(got, want)):
        assert np.array_equal(g.view(np.uint32), w.view(np.uint32)), f"frame {f} differs from the model"
    await axi.wreg(CONTROL, 1)
    await ClockCycles(dut.aclk, 4)
    assert await axi.rreg(FRAMES) == 0 and await axi.rreg(STATUS) == 0b100


def beats_of(re: list[int], im: list[int]) -> list[int]:
    return [w for r, i in zip(re, im) for w in (r & 0x3FFFF, i & 0x3FFFF)]


async def write_samples(axi: Axi, re: list[int], im: list[int]) -> None:
    """Samples in bursts of at most 256 beats, as the DMA controller sends them."""
    beats = beats_of(re, im)
    for k in range(0, len(beats), 256):
        assert await axi.write(SAMPLES, beats[k:k + 256]) == OKAY


def frames_due(sent: int, more: int, hop: int) -> int:
    """Frames a band makes while its samples sent so far go from sent to sent + more."""
    def made(k: int) -> int:
        return 0 if k < N else 1 + (k - N) // hop
    return made(sent + more) - made(sent)


@cocotb.test(timeout_time=10, timeout_unit="ms")                 # passing takes 0.2 ms at 256 points, 2.5 at 4096
async def test_bands_take_turns(dut):
    """Three bands take turns, as cwskim's bands do on the board: in its turn a band selects itself (BAND), sends a
    run of its samples of random length and reads the frames that run completes. Each band's frames are the model's
    for that band alone, bit for bit, however the turns fall. Then CONTROL bit 1 clears one band's stream and no
    other's: that band starts again from its first sample, the others carry on."""
    rng = random.Random(5)
    axi = await start(dut, rng)
    window = np.hanning(N)
    await setup(axi, window, HOP)
    coeffs = m.window_coefficients(window)
    nb, frames = 3, 4 if LOG2N >= 12 else 7
    count = N + (frames - 1) * HOP + HOP // 3
    more = [band(count + 2 * HOP, seed=30 + b) for b in range(nb)]  # the whole of each stream; the first count first
    streams = more
    sent = [0] * nb
    got: list[list[np.ndarray]] = [[] for _ in range(nb)]

    async def turn(b: int, n: int) -> None:
        re, im = streams[b]
        n = min(n, count - sent[b])
        await axi.wreg(BAND, b)
        k = frames_due(sent[b], n, HOP)
        await write_samples(axi, re[sent[b]:sent[b] + n], im[sent[b]:sent[b] + n])
        sent[b] += n
        for _ in range(k):
            got[b].append(await read_frame(axi))
        assert not (await axi.rreg(STATUS) & 1), "no frame of this band is left for the next"

    while any(s < count for s in sent):
        b = rng.choice([b for b in range(nb) if sent[b] < count])
        await turn(b, rng.choice([1, 17, HOP // 2, HOP, HOP + 3, 120]))
    for b in range(nb):
        want = m.channelize(streams[b][0][:count], streams[b][1][:count], N, HOP, coeffs, KEEP)
        assert len(got[b]) == len(want) == frames, (b, len(got[b]))
        for f, (g, w) in enumerate(zip(got[b], want)):
            assert np.array_equal(g.view(np.uint32), w.view(np.uint32)), f"band {b} frame {f} differs from the model"

    # band 1 starts again; bands 0 and 2 go on with more samples
    await axi.wreg(BAND, 1)
    await axi.wreg(CONTROL, 2)
    await ClockCycles(dut.aclk, 4)
    streams = [more[0], band(N + HOP, seed=77), more[2]]
    sent, got = [count, 0, count], [[] for _ in range(nb)]
    ends = [count + 2 * HOP, N + HOP, count + 2 * HOP]
    while any(s < e for s, e in zip(sent, ends)):
        b = rng.choice([b for b in range(nb) if sent[b] < ends[b]])
        n = min(rng.choice([HOP // 2, HOP, 200]), ends[b] - sent[b])
        re, im = streams[b]
        await axi.wreg(BAND, b)
        k = frames_due(sent[b], n, HOP)
        await write_samples(axi, re[sent[b]:sent[b] + n], im[sent[b]:sent[b] + n])
        sent[b] += n
        for _ in range(k):
            got[b].append(await read_frame(axi))
    for b in range(nb):
        want = m.channelize(*streams[b][:2], N, HOP, coeffs, KEEP) if b == 1 else \
            m.channelize(*more[b], N, HOP, coeffs, KEEP)[frames:]
        assert len(got[b]) == len(want), (b, len(got[b]), len(want))
        for f, (g, w) in enumerate(zip(got[b], want)):
            assert np.array_equal(g.view(np.uint32), w.view(np.uint32)), f"after the reset: band {b} frame {f} differs"
