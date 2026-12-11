# fabric/channelizer: the CW skimmer's short-time FFT, in the fabric

The CW skimmer ([cwskim](../../README.md)) splits each receiver's IQ stream into thousands of narrow
channels with a short-time [FFT](../PolarFire-Discovery/Acronyms.md#fft): every `hop` samples, a Hann-windowed frame of N samples is transformed,
and the power in each bin, frame after frame, is that channel's envelope. On the board's U54 cores this is the largest
single cost of the skimmer: about 30% of a core for each receiver at 192 ksps (N = 4096), even in single-precision C++.
This folder does the same work in the fabric: IQ samples in, a frame of N float32 powers out every `hop` samples, in the
layout cwskim already uses.

On the board it sits behind an AXI4 window on the FIC0 bus (`make board` in `..`, which builds PolarFire-Discovery's base design with `board/` as its FIC0 add-on), and the fabric
DMA controller streams samples into it and powers out of it, through DDR ([The DMA window](#the-dma-window)). cwskim's `FabricStft` runs its bands through it
([On the board](#on-the-board)).

| File | What it is |
|---|---|
| `rtl/channelizer.sv` | The top: framer, FFT and power stage in a row |
| `rtl/stft_framer.sv` | Keeps the last 2N samples, starts a frame every `hop` samples, applies the window (a RAM the processor loads) |
| `rtl/fft_r2sdf.sv` | A streaming N-point FFT: radix-2 single-path delay feedback, decimation in frequency, one sample a clock, full bit growth |
| `rtl/fft_r2sdf_stage.sv` | One stage of it: a delay line of half its block, a butterfly, a twiddle multiplier |
| `rtl/fft_twiddle_rom.sv` | The stages' twiddle tables as ROMs, for 2^4 to 2^13 points. Not in git: `model/gen_twiddles.py` writes it (17,000 lines) when a build needs it, with Python 3 alone |
| `rtl/ram_sdp.sv` | A simple dual-port block RAM (the framer's sample ring and window) |
| `rtl/power_reorder.sv` | re² + im², to float32, into one of two frame buffers in shifted order (bin 0 is -fs/2), read out as a stream |
| `model/channelizer_model.py` | A bit-exact model in Python integers, written the textbook way (in-place transform), not as a copy of the pipeline |
| `test/` | cocotb tests with Verilator, and the model's own tests against NumPy |
| `syn/` | Synthesis alone with Libero's Synplify Pro, for the size and a first timing estimate |

## What it computes

Frame f is samples `f*hop .. f*hop + N - 1`, as cwskim frames them. For each frame the output is N float32 values
`P[k] = |X[k]|^2`, k from -N/2 to N/2 - 1 (the order of `np.fft.fftshift`), where X is the transform of the windowed
samples:

- **Window.** The processor loads `round(2^16 * w[n])` into the window RAM (18 bits, so 1.0 is exact). Each sample is
  multiplied by its coefficient and rounded once, keeping `KEEP` (2) more fraction bits than the input: 18-bit samples
  become 20-bit windowed samples.
- **FFT.** Decimation in frequency, radix 2. The data path grows a bit a stage, `IN_W + LOG2N + 1` bits in all (33 at
  N = 4096), so no input can overflow, and there is no scaling schedule to choose: a weak signal keeps every bit of
  precision, which is what a skimmer looking for stations near the noise needs. The only rounding is once per twiddle
  multiplication; twiddles are `round(2^16 * exp(-2 pi i j / N))`, so 1, -1 and -j are exact.
- **Power.** `re^2 + im^2` exactly (up to 66 bits), converted to float32, rounded to nearest (ties up).

The powers are unscaled. cwskim's are `|FFT(x w)|^2 / sum(w^2)` on samples scaled to ±1, so the processor multiplies by
one constant, `1 / (2^(2 * (IN_W - 1 + KEEP)) * sum(w^2))` for full-scale ±1 at `IN_W` bits.

Against the exact transform (double precision, same samples and window), the powers of a 4096-point frame differ by
under 1e-5 of the frame's peak, and a carrier 67 dB under a strong one, a few counts above the noise, stands where it
should (`test_channelizer.py`).

## The interfaces

`channelizer` (parameters `LOG2N` = 12, `IN_W` = 18, `KEEP` = 2, `HOP_W` = 16):

| Port | What it does |
|---|---|
| `s_valid`, `s_ready`, `s_re`, `s_im` | A sample, taken on a clock with `s_valid` and `s_ready` both high. `s_ready` is low while the sample would make a frame due that cannot start: the power stage has two frames already (one being read out) |
| `hop` | Samples between frames (960 at 192 ksps for cwskim's 200 frames a second) |
| `win_we`, `win_addr`, `win_data` | Load window coefficient `win_addr` |
| `p_valid`, `p_ready`, `p_data`, `p_last` | The powers, a stream with backpressure: N float32 values a frame, `p_last` on the last |
| `framer_overrun`, `power_overrun` | Sticky flags of the framer and the power stage for a lost frame. Behind `s_ready` neither can happen; they stay as checks |

`fft_r2sdf` on its own takes frames on `in_valid`/`in_ready` and puts out bins on `out_valid` with their index (bit-reversed
order) and `out_last`. `in_ready` is high at the start of each of the core's N-clock blocks and through a frame; once a
frame has started, the core takes each sample as it is offered and waits when `in_valid` drops. The bins come out
N - 2 + 2 LOG2N clocks of work after the frame's first sample (each stage takes two: its products, then its sum). When no frame follows, the core feeds itself zeros, in
whole blocks, to push the last frame's bins out; their own bins are not flagged.

## The DMA window

`chan_block` (and `chan_top`, the same with the FIC0 interconnect's port widths, for the board) is the channelizer
behind an AXI4 slave of 16 KB, on the FIC0 clock (125 MHz). On the board it is slave 2 of the FIC0 interconnect at
`0x6002_0000` (the window that `DSP_DMA=yes` gives the DSP port). Address bits 13 to 12 choose:

| Offset | Window | What a beat does |
|---|---|---|
| `0x0000` | samples, write | Two beats a sample: the real part, then the imaginary part, each in the low 18 bits. The imaginary beat waits (WREADY low) while the channelizer cannot take the sample |
| `0x1000` | powers, read | Takes the next power (float32; a frame is N of them, from -fs/2 up). With none for 64 clocks it returns 0 and sets UNDERFLOW |
| `0x2000` | registers | `+0x00` CONTROL (write 1: reset the stream; window and hop stay), `+0x04` HOP, `+0x08` WIN_ADDR, `+0x0C` WIN_DATA (writes coefficient WIN_ADDR, which then goes up by one), `+0x10` STATUS (bit 0 a frame is ready, bit 1 UNDERFLOW, write 1 to clear; bit 2 between samples), `+0x14` FRAMES (frames read out), `+0x18` PARAMS (LOG2N, IN_W, KEEP in bytes 0 to 2) |
| `0x3000` | none | DECERR |

Beats are 32 bits, INCR or FIXED (others get SLVERR); a write beat with a partial strobe is dropped with SLVERR, and an
empty strobe is dropped quietly. One burst at a time in each direction; writes and reads run at once.

Nothing is lost however the two sides are paced. The framer starts a frame only while the power stage has a buffer
free (at most two frames in flight), and the window holds back the sample that would make a frame due before it can
start. So the writer of samples must also read powers: a sample burst stalls once two frames are waiting. With the
DMA controller that is two descriptors running together, one copying samples in from DDR and one copying powers out to
DDR, as PolarFire-Discovery's `Apps/dsp` streams already do. Into the cached view of a `u-dma-buf` buffer, the copies cost the processor
almost nothing (`Board/Peripherals.md` in `../PolarFire-Discovery`, memory section).

## Running the tests

They need cocotb 2.x, NumPy and pytest (`test/requirements-cocotb.txt`) in the cwskim repository's `.venv` (or another, with `VENV=`), and Verilator 5.036
or newer on `PATH`.

```sh
make -C fabric/channelizer/test                 # everything, a few minutes
make -C fabric/channelizer/test fft LOG2N=8     # the FFT alone, at 256 points
make -C fabric/channelizer/test chan LOG2N=12 HOP=960
make -C fabric/channelizer/test block LOG2N=8 HOP=60   # the DMA window
make -C fabric/channelizer/test model           # the model against NumPy
```

`VENV=/path/to/venv` uses another virtual environment.

| Test | What it checks |
|---|---|
| `test_model.py` | The model's FFT against NumPy (16 to 4096 points), its float32 rounding, and its whole channelizer against the double-precision transform |
| `test_block.py` (N = 256 hop 60, N = 4096 hop 960) | The DMA window with a bus master that stalls at random on every channel: the registers and the error responses; samples in bursts as fast as the bus takes them while frames are read in bursts at the same time, every frame equal to the model's; writes that wait while no one reads, and lose nothing |
| `test_fft.py` (N = 16, 256) | Bit for bit against the model: an impulse (flat), a tone (in its bin), the inputs that grow the most (no overflow), random full-scale frames back to back, and frames with gaps inside and idle time between (the core waits and drains; only frames' bins come out, in order, with `out_last`) |
| `test_channelizer.py` (N = 256 hop 60, N = 4096 hop 960) | Samples at a radio's pace with jitter, a consumer that stalls at random: every frame equals the model's bit for bit and is close to the exact transform; samples offered every clock with a consumer that stalls most of the time: `s_ready` holds them back, and every frame is still the model's |

Each bit-exact check was seen to fail when the model's rounding was changed by half a count.

## Size and speed

**In the board design** (`make board` in `..`, Libero 2026.1, N = 4096): the
flow finishes, timing is met in all three corners, and the programming job is exported. The table is the first build,
with one band; the channelizer's share of the placed MPFS095T:

| | Channelizer | Whole design | Of the device's |
|---|---|---|---|
| Math blocks | 98 (34%) | 98 | 292 |
| LSRAM (20 kbit) | 53 (17%) | 76 | 308 |
| µSRAM (768 bit) | 40 (5%) | 100 | 876 |
| 4-input LUTs, fabric and interface | 18,935 (20%) | 34,393 | 93,516 |
| Flip-flops, fabric and interface | 8,681 (9%) | 19,351 | 93,516 |

The FIC0 clock (125 MHz) has 0.275 ns of slack at the slow corner; the base design alone has 3.89 ns. The build that
`make board` makes now, with eight bands (`BANDS = 8` in `chan_block`), has 0.218 ns, and the whole design takes 39,402
LUTs and 24,238 flip-flops (the channelizer's share of it is not broken out). The worst paths
are in the power stage: Synplify folds the squares' registers into the math blocks, so the 66-bit sum of the two
squares follows a math block's output in one clock. Another register there would buy back margin, if a later change
needs it.

**Alone** (`make -C fabric/channelizer/syn synth`, on the machine with Libero; `LOG2N=` and `MHZ=` choose the size and the
clock) synthesizes the channelizer with Synplify Pro, for its size and a first estimate. Its top's ports are not pins,
so Libero's compile step stops after synthesis (123 ports, 80 pins); the report is complete by then.

- **Math blocks.** Each of the 12 stages has a complex multiplier of 33 x 18 bits: four products, two math blocks each.
  The last stage multiplies only by 1 and the one before by 1 or -j, so 16 of them could go; a radix-2² FFT would
  take out half the rest.
- **Memory.** Delay lines of 2048 and more samples are LSRAM, the short ones µSRAM; twiddle tables of 256 entries and
  more are LSRAM (a quarter of each would do, by symmetry), the small ones logic.
- **Timing.** Each FFT stage takes two clocks (its products are registered), the power stage registers the squares,
  and its float conversion takes two clocks: at first the conversion alone missed 100 MHz.
- Synthesis needed three changes to the RTL, each checked by the bit-exact tests:
  - **Twiddle ROMs:** the twiddles are generated ROMs (`fft_twiddle_rom.sv`), not `$cos` in an `initial` block.
  - **Registered reads:** the delay lines and twiddle tables read with a clock. Their addresses run a clock ahead, so
    the latency is unchanged.
  - **Sample ring:** the ring and the window are instances of `ram_sdp`; inferred inside the framer, the ring went to
    516 µSRAMs.
- Libero's default maps every ROM to logic: `syn/synth.tcl` turns that off (`ROM_TO_LOGIC:false`) so the tables'
  `syn_romstyle` holds. The board build keeps Libero's default, which probably explains why the channelizer there has 12
  fewer LSRAMs and more logic than the synthesis alone (not checked).

Time: 4096 clocks a frame, plus up to two blocks of zeros when frames are far apart. At 100 MHz and 200 frames a second
that is about 1% busy per receiver.

## On the board

The board runs the design that `make board` builds, with eight bands. `chan_test` (`../app`) checks it bit for bit
against the model. cwskim's `FabricStft` (`../../src/cwskim/_accel.cpp`) uses it for the 192 ksps bands at 4096 points:
the skimmer's processes take turns under a lock, a frame at a time, and each band keeps its own stream of samples in
the framer (`BAND`, at `0x2000 + 0x1C`). The DMA controller copies the samples in and the powers out, through the cached
view of a `u-dma-buf` buffer. Other rates, and everything with `CWSKIM_NO_FABRIC=1`, stay on the processor.

Still open:

- **An interrupt.** The window has none; software polls STATUS (bit 0) for a frame. A spare `MSS_INT_F2M` line would
  do, as the DSP port's does.
- **The drain.** When frames are far apart the framer sends up to two blocks of zeros after a frame, which costs
  throughput once several bands take turns (not measured).
