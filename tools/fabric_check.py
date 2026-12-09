"""On a PolarFire SoC Discovery Kit with the channelizer in its fabric (see channelizer.fabric_stft): feeds a busy 192k
band through Stft in the fabric and in C++ at once, in blocks of uneven size, and compares every frame.

    python3 tools/fabric_check.py        # on the board, with the overlay loaded

It should print the same frame count both ways, differences of a few millionths of a frame's peak, the noise floor
within a few percent and the weak tones within about 0.1 dB; the bins that differ more are spurs of the fabric's 16-bit
twiddles, 94 dB or more under the strong carrier.
"""
from __future__ import annotations

import time

import numpy as np

from cwskim.channelizer import Stft

FS = 192000.0
CARRIER, TONE, KEYED = -31000.0, 12345.6, 40007.0


def band(seconds: float, seed: int = 5) -> np.ndarray:
    """The HL2's noise floor (about 540 counts rms at 192k), a carrier near full scale, a tone 67 dB under it and a
    keyed one 91 dB under it."""
    rng = np.random.default_rng(seed)
    m = int(FS * seconds)
    t = np.arange(m)
    noise = 540 / 2**23 / np.sqrt(2)
    x = (noise * (rng.standard_normal(m) + 1j * rng.standard_normal(m))
         + 0.7 * np.exp(2j * np.pi * CARRIER / FS * t)
         + 3e-4 * np.exp(2j * np.pi * TONE / FS * t)
         + 2e-5 * np.exp(2j * np.pi * KEYED / FS * t) * (np.sin(2 * np.pi * 8 * t / FS) > 0))
    return x.astype(np.complex64)


def main() -> None:
    x = band(3.0)
    fab, cpu = Stft(FS), Stft(FS, fabric=False)
    if fab.backend != "fabric":
        raise SystemExit(f"the fabric is not available here (Stft runs on {fab.backend})")
    n = fab.n

    def bin_of(hz: float) -> int:
        return int(round(hz / FS * n + n / 2))

    rng = np.random.default_rng(1)
    got_fab, got_cpu, at, t_fab, t_cpu = [], [], 0, 0.0, 0.0
    for size in rng.integers(1, 40000, size=400):
        block = x[at:at + size]
        if not len(block):
            break
        c0 = time.process_time()
        got_fab.append(fab.process(block))
        c1 = time.process_time()
        got_cpu.append(cpu.process(block))
        t_fab += c1 - c0
        t_cpu += time.process_time() - c1
        at += size
    pa, pb = np.concatenate(got_fab), np.concatenate(got_cpu)
    print(f"{at} samples ({at / FS:.2f} s) in blocks of 1 to 40000: frames fabric {len(pa)}, cpu {len(pb)}")
    if pa.shape != pb.shape:
        raise SystemExit("FAIL: the frame counts differ")

    rel = np.abs(pa - pb) / pb.max(axis=1, keepdims=True)
    print(f"largest difference / frame peak: {rel.max():.2e}")
    print(f"noise floor (median bin): fabric {np.median(pa):.4g}, cpu {np.median(pb):.4g}")
    for hz, name in ((TONE, "-67 dB tone"), (KEYED, "-91 dB keyed tone")):
        k = bin_of(hz)
        print(f"{name}: fabric {10 * np.log10(pa[:, k].max() / np.median(pa)):.2f} dB over the floor, "
              f"cpu {10 * np.log10(pb[:, k].max() / np.median(pb)):.2f} dB")
    floor = np.median(pb, axis=1, keepdims=True)
    differ = (pb > 10 * floor) & (np.abs(np.log10(pa / np.maximum(pb, 1e-30))) > 0.05)
    kc = bin_of(CARRIER)
    if differ.any():
        print(f"bins 10 dB over the floor that differ by over 0.5 dB: {differ.sum()} of {(pb > 10 * floor).sum()}, "
              f"all {-10 * np.log10(pb[differ] / pb[:, kc].max()).min():.0f} dB or more under the carrier")
    print(f"CPU time: fabric {t_fab:.2f} s, C++ {t_cpu:.2f} s, for {at / FS:.2f} s of signal")
    ok = rel.max() < 1e-4 and abs(np.median(pa) / np.median(pb) - 1) < 0.1
    print("ok" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
