"""cocotb tests of fft_r2sdf: bit for bit against the model, in every way frames can arrive.

LOG2N comes from the environment (the Makefile sets it); IN_W is the core's default, 18.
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
N = 1 << LOG2N
IN_W = 18
LO, HI = -(1 << (IN_W - 1)), (1 << (IN_W - 1)) - 1
MASK = (1 << IN_W) - 1


async def start(dut) -> None:
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.in_re.value = 0
    dut.in_im.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst.value = 0


class Bins:
    """Collects the core's outputs: (index, re, im, last) for every clock with out_valid."""

    def __init__(self, dut):
        self.dut, self.got = dut, []
        cocotb.start_soon(self._run())

    async def _run(self):
        d = self.dut
        while True:
            await RisingEdge(d.clk)
            await ReadOnly()
            if d.out_valid.value:
                self.got.append((int(d.out_index.value), d.out_re.value.to_signed(), d.out_im.value.to_signed(),
                                 int(d.out_last.value)))


async def send(dut, frames, rng: random.Random, gap: float = 0.0, idle: int = 0) -> int:
    """Offer the frames' samples; in_valid drops with probability `gap` inside a frame, and up to
    `idle` clocks pass between frames. Returns how many clocks in_ready was low while offered."""
    refused = 0
    for re, im in frames:
        i = 0
        while i < N:
            offer = rng.random() >= gap
            dut.in_valid.value = int(offer)
            dut.in_re.value = re[i] & MASK
            dut.in_im.value = im[i] & MASK
            await ReadOnly()
            ready = int(dut.in_ready.value)
            await RisingEdge(dut.clk)
            if offer and ready:
                i += 1
            elif offer:
                refused += 1
        dut.in_valid.value = 0
        if idle:
            await ClockCycles(dut.clk, rng.randrange(idle + 1))
    dut.in_valid.value = 0
    return refused


async def collect(dut, bins: Bins, count: int) -> None:
    for _ in range(20 * N * max(1, count // N) + 1000):
        if len(bins.got) >= count:
            break
        await RisingEdge(dut.clk)
    await ClockCycles(dut.clk, 3 * N)                    # and nothing more comes
    assert len(bins.got) == count, f"{len(bins.got)} bins, expected {count}"


def check(frames, got) -> None:
    order = [m.bitrev(p, LOG2N) for p in range(N)]
    for f, (re, im) in enumerate(frames):
        br, bi = m.fft(re, im)
        chunk = got[f * N:(f + 1) * N]
        assert [g[0] for g in chunk] == order, f"frame {f}: bins out of order"
        assert [g[3] for g in chunk] == [0] * (N - 1) + [1], f"frame {f}: out_last"
        for idx, r, i, _ in chunk:
            assert (r, i) == (br[idx], bi[idx]), f"frame {f} bin {idx}: {(r, i)} != {(br[idx], bi[idx])}"


def random_frame(rng: random.Random):
    return [rng.randint(LO, HI) for _ in range(N)], [rng.randint(LO, HI) for _ in range(N)]


@cocotb.test()
async def test_known_frames(dut):
    """An impulse, a tone on a bin, the extreme inputs (the most growth), back to back."""
    await start(dut)
    bins = Bins(dut)
    n = np.arange(N)
    tone = (HI - 1) * np.exp(2j * np.pi * 3 * n / N)
    frames = [
        ([HI] + [0] * (N - 1), [0] * N),                                  # impulse: flat spectrum
        (np.round(tone.real).astype(int).tolist(), np.round(tone.imag).astype(int).tolist()),
        ([LO] * N, [LO] * N),                                             # bin 0 = N * LO * (1 + i)
        ([HI if k % 2 else LO for k in range(N)], [LO if k % 2 else HI for k in range(N)]),   # all in bin N/2
        ([LO if (k // (N // 4)) % 2 else HI for k in range(N)], [HI] * N),
    ]
    await send(dut, frames, random.Random(1))
    await collect(dut, bins, len(frames) * N)
    check(frames, bins.got)
    # the impulse really is flat, and the tone really is in bin 3
    assert all(g[1] == HI and g[2] == 0 for g in bins.got[:N])
    peak = max(bins.got[N:2 * N], key=lambda g: g[1] ** 2 + g[2] ** 2)
    assert peak[0] == 3


@cocotb.test()
async def test_random_back_to_back(dut):
    """Full-scale random frames with no gap between them."""
    await start(dut)
    bins = Bins(dut)
    rng = random.Random(2)
    frames = [random_frame(rng) for _ in range(6)]
    refused = await send(dut, frames, rng)
    assert refused == 0, "frames back to back never wait"
    await collect(dut, bins, len(frames) * N)
    check(frames, bins.got)


@cocotb.test()
async def test_gaps_and_idle(dut):
    """Samples with gaps inside frames, and idle time between frames: the core waits inside a frame
    and feeds itself zeros between them; only the frames' bins come out, in order."""
    await start(dut)
    bins = Bins(dut)
    rng = random.Random(3)
    frames = [random_frame(rng) for _ in range(8)]
    refused = await send(dut, frames, rng, gap=0.3, idle=3 * N)
    await collect(dut, bins, len(frames) * N)
    check(frames, bins.got)
    dut._log.info("in_ready was low for %d offered samples (a frame waits for the core's next block)", refused)
