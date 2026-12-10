"""cocotb tests of the whole channelizer: samples in at a radio's pace, float32 powers out.

LOG2N and HOP come from the environment (the Makefile sets them). The powers must equal the model's
bit for bit, and be close to the ideal (double-precision) short-time FFT of the same samples.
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
MASK = (1 << IN_W) - 1
# Clocks between samples. The FFT needs about 3N clocks a frame here (the frame, then the zeros that
# push its last bins out), so a frame every HOP samples needs more than 3N / HOP clocks a sample. On
# the board it is about 500 (100 MHz / 192 ksps).
SPACING = max(4, (3 * N + 100) // HOP + 2)


async def start(dut, window: np.ndarray, hop: int = HOP) -> None:
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.s_valid.value = 0
    dut.band.value = 0                                             # one band (BANDS = 1)
    dut.band_rst.value = 0
    dut.s_re.value = 0
    dut.s_im.value = 0
    dut.hop.value = hop
    dut.win_we.value = 0
    dut.p_ready.value = 1
    await ClockCycles(dut.clk, 3)
    dut.rst.value = 0
    for k, w in enumerate(m.window_coefficients(window)):         # the processor loads the window
        dut.win_we.value = 1
        dut.win_addr.value = k
        dut.win_data.value = w & ((1 << 18) - 1)
        await RisingEdge(dut.clk)
    dut.win_we.value = 0


class Powers:
    """Takes the power stream, with out_ready low at random (probability `stall`), into frames."""

    def __init__(self, dut, rng: random.Random, stall: float = 0.0):
        self.dut, self.rng, self.stall = dut, rng, stall
        self.frames: list[np.ndarray] = []
        self._cur: list[int] = []
        cocotb.start_soon(self._run())

    async def _run(self):
        d = self.dut
        while True:
            d.p_ready.value = int(self.rng.random() >= self.stall)
            await ReadOnly()
            took = d.p_valid.value and d.p_ready.value
            if took:
                self._cur.append(int(d.p_data.value))
                if d.p_last.value:
                    assert len(self._cur) == N, f"a frame of {len(self._cur)} powers"
                    self.frames.append(np.array(self._cur, dtype=np.uint32).view(np.float32))
                    self._cur = []
            await RisingEdge(d.clk)


async def stream(dut, re, im, rng: random.Random, spacing: int) -> int:
    """Offers one sample every `spacing` clocks or so (it varies by up to a quarter; spacing 1: every
    clock). A sample is taken on a clock where s_valid and s_ready are both high; until then it stays
    offered. Returns the clocks that an offered sample waited."""
    waited = 0
    for r, i in zip(re, im):
        dut.s_valid.value = 1
        dut.s_re.value = r & MASK
        dut.s_im.value = i & MASK
        while True:
            await ReadOnly()
            ready = int(dut.s_ready.value)
            await RisingEdge(dut.clk)
            if ready:
                break
            waited += 1
        dut.s_valid.value = 0
        if spacing > 1:
            await ClockCycles(dut.clk, max(1, spacing + rng.randrange(-(spacing // 4), spacing // 4 + 1) - 1))
    dut.s_valid.value = 0
    return waited


def band(count: int, seed: int) -> tuple[list[int], list[int]]:
    """Noise a few counts above the LSB, a strong carrier and a weak one, as 18-bit integers."""
    rng = np.random.default_rng(seed)
    t = np.arange(count)
    x = (6 * (rng.standard_normal(count) + 1j * rng.standard_normal(count))
         + 90000 * np.exp(2j * np.pi * (-0.21 * t))
         + 40 * np.exp(2j * np.pi * (0.3333 * t)))
    re = np.clip(np.round(x.real), -(1 << 17), (1 << 17) - 1).astype(int)
    im = np.clip(np.round(x.imag), -(1 << 17), (1 << 17) - 1).astype(int)
    return re.tolist(), im.tolist()


async def wait_frames(dut, powers: Powers, count: int, spacing: int) -> None:
    for _ in range(count * (HOP * spacing + 4 * N) + 20 * N):
        if len(powers.frames) >= count:
            break
        await RisingEdge(dut.clk)
    await ClockCycles(dut.clk, 4 * N)
    assert len(powers.frames) == count, f"{len(powers.frames)} frames, expected {count}"


@cocotb.test()
async def test_frames_match_model(dut):
    """Every frame equals the model's, bit for bit, and is close to the exact transform; the
    consumer stalls at random. Frame f covers samples f*HOP .. f*HOP + N - 1."""
    rng = random.Random(1)
    window = np.hanning(N)
    await start(dut, window)
    powers = Powers(dut, rng, stall=0.3)
    frames = 3 if LOG2N >= 12 else 6
    count = N + (frames - 1) * HOP + HOP // 2              # and half a hop more, which makes no frame
    re, im = band(count, seed=LOG2N)
    await stream(dut, re, im, rng, SPACING)
    await wait_frames(dut, powers, frames, SPACING)
    want = m.channelize(re, im, N, HOP, m.window_coefficients(window), KEEP)
    assert len(want) == frames
    x = np.array(re) + 1j * np.array(im)
    for f, (got, exp) in enumerate(zip(powers.frames, want)):
        assert np.array_equal(got.view(np.uint32), exp.view(np.uint32)), f"frame {f} differs from the model"
        ideal = m.reference_powers(x[f * HOP:f * HOP + N], window, KEEP)
        # a weak carrier 67 dB under the strong one is still where it should be
        k_weak = round(0.3333 * N) + N // 2
        assert got[k_weak] > 20 * np.median(got), "the weak carrier stands out of the noise"
        assert np.abs(got - ideal).max() < 1e-5 * ideal.max(), f"frame {f}: far from the exact transform"
    assert not dut.framer_overrun.value and not dut.power_overrun.value


@cocotb.test()
async def test_backpressure(dut):
    """Samples offered every clock (as a DMA burst offers them) and a consumer that stalls most of the
    time: s_ready holds the samples back, nothing is lost or dropped, and every frame is still the
    model's, bit for bit."""
    rng = random.Random(2)
    window = np.hanning(N)
    hop = max(1, N // 8)
    await start(dut, window, hop=hop)
    powers = Powers(dut, rng, stall=0.8)
    frames = 6 if LOG2N < 12 else 3
    re, im = band(N + (frames - 1) * hop, seed=9)
    waited = await stream(dut, re, im, rng, spacing=1)
    assert waited > 0, "the samples came faster than the frames: s_ready must have held them back"
    for _ in range(200 * N):
        if len(powers.frames) >= frames:
            break
        await RisingEdge(dut.clk)
    await ClockCycles(dut.clk, 4 * N)
    want = m.channelize(re, im, N, hop, m.window_coefficients(window), KEEP)
    assert len(powers.frames) == len(want) == frames
    for f, (got, exp) in enumerate(zip(powers.frames, want)):
        assert np.array_equal(got.view(np.uint32), exp.view(np.uint32)), f"frame {f} differs from the model"
    assert not dut.framer_overrun.value and not dut.power_overrun.value
    dut._log.info("samples waited %d clocks for s_ready", waited)
