# cwskim: a small CW skimmer in Python

A CW skimmer listens to a whole stretch of band at once, decodes every Morse
signal in it, and reports the stations calling CQ as spots. The well-known
ones (CW Skimmer, the skimmers behind the Reverse Beacon Network) are closed
source. This one is about 1,300 lines of plain Python and NumPy (plus 200 of
tests), meant to be
read as much as run, to show that the basic idea is not hard.

It reads a wideband IQ stream from a WAV recording or live from a
Hermes-Lite 2, and puts out spots in the usual DX-cluster format, on the
screen and over telnet:

```
DX de KK7KNB-#:   14020.6  9A9AMZ       CW  23 dB 31 WPM  CQ     1842Z
DX de KK7KNB-#:   14023.4  M5WYV        CW  20 dB 16 WPM  CQ     1842Z
```

## How it works

```
IQ ─> short-time FFT ─> power per bin, 200 frames/s ─┬─> detector (each second): which bins hold keyed signals?
                                                      └─> one decoder per signal ─> text ─> call tracker ─> spots
```

1. **Channelizer** (`channelizer.py`). One FFT per 5 ms frame splits the
   band into 47 Hz bins. A bin's power over successive frames is the
   envelope of whatever signal sits in it, so one FFT serves every signal.
2. **Detector** (`skimmer.py`). Once a second it looks at the last 2.5 s.
   A bin whose 90th-percentile power is well above the band's noise floor,
   and well above its own 10th percentile (it switches on and off, so it is
   keyed, not a carrier), opens a channel. Weaker peaks right next to a much
   stronger signal are its keying sidebands, not stations.
3. **Decoder** (`decoder.py`), one per channel.
   - Thresholds sit between the noise and the signal's recent peak, which
     follows fading.
   - Hysteresis turns the envelope into key down and key up.
   - Very short runs are merged away as glitches.
   - The marks fall into two groups, dits and dahs. Splitting them gives the
     speed, which keeps adapting.
   - Marks and gaps become dots, dashes and letters.
4. **Spotter** (`spotter.py`).
   - A call is only spotted once the same channel has decoded it twice
     within a minute; a single misread letter would otherwise make a wrong
     ("busted") spot.
   - Like the Reverse Beacon Network, it only spots stations calling CQ:
     CQ, TEST or DE before the call, or TEST right after it ("TU K1ABC
     TEST").
   - The same call near the same frequency is spotted at most once every
     ten minutes.

The detector leaves the FT8, FT4, WSPR and JS8 windows alone (`bandplan.py`).
An FT8 or FT4 signal is a steady tone that transmits for one 15 s or 7.5 s
slot and stops for the next, so it would otherwise look like a keyed signal,
open a channel and decode as nonsense. `--keep-digital` turns this off.

## Try it

```sh
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/cwskim demo            # make a synthetic band, skim it, score it
.venv/bin/cwskim demo --plot wf.png   # ... and draw it
.venv/bin/cwskim demo --web 8080      # ... or watch it live in a browser
.venv/bin/cwskim sweep           # decode quality against SNR
.venv/bin/cwskim synth band.wav  # write a synthetic band as an IQ WAV (and its answers as JSON)
.venv/bin/cwskim file band.wav --center 14.025e6 --call N0CALL --text
.venv/bin/cwskim hl2 --ip 169.254.19.221 --bands 40,30,20 --call N0CALL --telnet 7300 --record rec
.venv/bin/cwskim score rec/*.wav --rbn 20261207.zip   # against the Reverse Beacon Network's spots
.venv/bin/cwskim bench --bands 3  # will this computer keep up? CPU per band on a busy synthetic band
.venv/bin/cwskim flac rec/*.wav   # recordings to FLAC, losing nothing (needs pip install -e '.[flac]')
.venv/bin/cwskim replay rec/*.flac   # act as an HL2 that plays them, for hl2 --ip on another computer
.venv/bin/cwskim ft8 rec/*.flac -v  # FT8 (or --mode ft4) in a recording, decoded by WSJT-X's jt9
.venv/bin/pytest
```

## Seeing it

- `--plot out.png` (on `demo` and `file`) draws a waterfall of the run: the
  band over time, each station's call where it was spotted, and every
  channel's decoded text underneath. Needs matplotlib
  (`pip install -e '.[plot]'`).
- `--web 8080` (on `demo`, `file` and `hl2`) serves a live view at
  `http://this-computer:8080/`. It shows a scrolling waterfall for each band,
  call tags over the stations, a table of what every channel is decoding, and
  recent spots. `demo` and `file` play at real time, so you can watch it
  without a radio. It uses only the standard library: a small HTTP server
  sending Server-Sent Events to one HTML page (`web.py`).

![waterfall](docs/waterfall.png)

![live view](docs/live_view.png)

`demo` and `sweep` need no radio. `synth.py` builds a band of stations with
known calls, speeds, keying jitter, sloppy dah ratios, fading and noise. The
skimmer runs on it, and `evaluate.py` scores what it decoded against the
truth.

`hl2` talks openHPSDR Protocol 1 to a Hermes-Lite 2, one receiver per band
(up to 12 with 12-receiver gateware), at 192 ksps by default. It never sets
MOX, so it cannot transmit. Give the radio's address with `--ip` if it is on
a link-local (169.254.x.x) network. `--record DIR` also saves each band's IQ
to a 24-bit FLAC (it needs `pip install -e '.[flac]'`), which `cwskim file` can
replay later. The file name gives the centre frequency and the UTC time of
the first sample to the millisecond, as the PC's clock had it
(`hl2_20m_14074000Hz_192k_20261209_203634.912Z.flac`); older recordings are
named to the second. The live path is tested against a stand-in radio on
localhost (`fakeradio.py`). **It hasn't been tried on a real radio yet.**

## Recordings: FLAC, and playing them back as a radio

`--record` writes the HL2's 24-bit samples straight to FLAC, exactly as the
radio sent them. `--record-wav` writes 32-bit WAV instead, as it used to; a
quarter of such a file holds nothing, and a WAV stops being valid past 4 GB
(about 46 minutes of one band at 192 ksps). `cwskim flac rec/*.wav` writes each WAV as a 24-bit FLAC
next to it, rounds back to exactly the values the radio sent, then reads the
FLAC back and checks every sample against the WAV. It leaves the WAVs for you to
delete. `file`, `score`, `offline` and `replay` read either.

`cwskim replay rec/*.flac` makes this computer act as an HL2 that plays the
recordings in real time. On another computer, `cwskim hl2 --ip <this computer>`
then runs exactly as it would on the air: discovery, the registers, the stream.
Each receiver gets the recording whose centre matches the frequency it was
tuned to (the name gives it), and one with no recording gets silence. It is for
trying a slow computer, such as a single-board one, on a real band without the
radio: streamed back, the samples arrive bit for bit as recorded.

## How well it works

All of these are on synthetic bands. SNR is the key-down power over the noise
in 500 Hz.

| | Stations found | Character errors | CQers spotted | Spots right | CPU |
|---|---|---|---|---|---|
| 14 stations, 0 to 25 dB, 48 ksps, 60 s | 14/14 | 4.1% | 13/13 | 13/13 | 4 s |
| 40 stations, 6 to 25 dB, 192 ksps, 30 s | 40/40 | 1.2% | 37/37 | 37/37 | 7 s |

Against SNR (12 stations, 40 s, two runs each):

| SNR (500 Hz) | Found | Character errors | CQers spotted | Spots right |
|---|---|---|---|---|
| 0 dB | 62% | 55% | 5% | 100% |
| 2 dB | 96% | 38% | 50% | 100% |
| 4 dB | 100% | 26% | 55% | 83% |
| 6 dB | 100% | 14% | 75% | 94% |
| 8 dB | 100% | 8% | 95% | 100% |
| 12 dB | 100% | 2% | 95% | 100% |

Signals are found from about 0 to 2 dB, and decode cleanly from about 8 dB.
Commercial skimmers decode several dB lower. The difference is mostly in step
3: this decoder makes a hard dot-or-dash decision on every element. Keeping
soft decisions and choosing the most likely letters (a Viterbi or Bayesian
decoder, as CW Skimmer does) is the obvious next step, and every other part
stays the same.

`hl2` runs each band in its own worker process (`parallel.py`): the bands
share nothing, and Python runs one thread of Python code at a time, so one
process would use one core however many the machine has. The main process
keeps the radio and the recording, and hands each band's blocks to its
worker over a bounded queue. If a worker falls behind, only that band's
blocks are dropped. The `--text` header shows how far each band is behind
real time, and a warning appears if any band falls more than 3 s behind.
On an 8-core machine, four 96 ksps bands ran 2.6 times faster than in one
process, with the same spots. On a 4-core Intel N150, one band at 96 ksps
takes about half a core and one at 192 ksps about a whole core.

### The channelizer in a PolarFire board's fabric

On a PolarFire SoC Discovery Kit whose FPGA holds the channelizer
([`fabric/`](fabric/README.md): built into the board with `make board`, its
overlay loaded with `make load` in `fabric/app`), the 192 ksps bands' short-time
FFTs run in the fabric. The fabric DMA controller copies the samples in and
the powers out. With more than one band, the bands take turns with the
channelizer a frame at a time, each with its own stream of samples in it
(`CWSKIM_FABRIC_SHARED=1` makes a single band take turns too); while a band
waits for and holds it, its worker runs at real-time priority
(`CWSKIM_FABRIC_RT=0` turns that off). Every other rate (the fabric does 4096
points only) stays on the CPU, and so does everything with
`CWSKIM_NO_FABRIC=1`. `Stft.backend` says which one a band got.

The fabric takes the samples as 18-bit integers, the HL2's 24-bit values
without their 6 low bits (its noise floor is still several steps of the 18),
and works in fixed point. Against the CPU (`tools/fabric_check.py` on the
board) every frame agrees to a few millionths of its peak, the noise floor is
0.1 dB higher, and tones 91 dB under a full-scale carrier stand within 0.1 dB
of where they do on the CPU. The 328 s 20 m recording of 2026-12-07 20:47Z
gave the same seven spots both ways; one opened a bin over and a minute later,
at a lower SNR. The band took 330 s of CPU, against 410 s with the FFT on the
CPU: the fabric saves about a quarter of a core a band.

Since then each frame's DMA copies run as one chain with one interrupt, and
the frames go straight into the skimmer's history, so the fabric's path takes
about 7% of a core against 28% for the C++ FFT. With the decoders in C++ too,
the board keeps up with a live 192 ksps band (that recording, played to it by
`cwskim replay` on another computer) with room to spare: the band's worker
takes about 42% of one of its four cores, and the main process, receiving the
radio's packets and handing them over, about 35% of another. `file` skims the
recording in 142 s.

## Files

| File | What |
|---|---|
| `morse.py` | The Morse table and timing |
| `synth.py` | Synthetic bands with known answers; IQ WAV writer |
| `channelizer.py` | Short-time FFT: wideband IQ to per-bin envelopes, on the CPU or in a PolarFire board's fabric |
| `decoder.py` | One signal's envelope to text |
| `spotter.py` | Callsigns in the text to spots; spot format and duplicate filter |
| `skimmer.py` | Ties it together: detection, channels, decoding, spotting |
| `bandplan.py` | Digital-mode windows (FT8, FT4, WSPR, JS8) that aren't skimmed |
| `evaluate.py` | Scores a run against a synthetic band's answers |
| `sources.py` | IQ WAV and FLAC reader, lossless WAV-to-FLAC, Hermes-Lite 2 Protocol 1 receiver |
| `telnet.py` | Minimal DX-cluster style spot server |
| `plot.py` | Waterfall picture of a run |
| `web.py` | Live browser view: waterfall, calls, decoded text, spots |
| `parallel.py` | One worker process per band for `hl2` |
| `fakeradio.py` | A stand-in HL2 that plays recordings (`replay`), and the tests' radio |
| `offline.py` | Whole-over decoding, a yardstick for the live decoder |
| `score.py` | A recording's spots and misses against the Reverse Beacon Network |
| `bench.py` | CPU per band on this computer, by stage |
| `ft8.py` | FT8 and FT4 in a recording: USB audio per UTC slot, decoded by WSJT-X's `jt9`, and the recording's true start time from the decodes' DT |
| `cli.py` | `cwskim demo / sweep / synth / file / offline / hl2 / score / bench` |

MIT licensed. Written by Steve KK7KNB with Claude Code.
