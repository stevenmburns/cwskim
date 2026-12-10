"""Writes the test vectors of chan_test: a Hann window, IQ samples (a strong carrier, a weak one, noise) and the powers that the
channelizer's model gives for them, bit for bit.

    python tools/export_vectors.py build/chan_vectors.bin [LOG2N] [HOP] [FRAMES]

The file is little-endian 32-bit words: magic 'CHN1', LOG2N, HOP, FRAMES, SAMPLES; then N window coefficients; then SAMPLES pairs (re, im);
then FRAMES * N powers (float32 bits).
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Channelizer.hdl" / "model"))
import channelizer_model as m  # noqa: E402

KEEP = 2


def main() -> None:
    out = Path(sys.argv[1])
    log2n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    hop = int(sys.argv[3]) if len(sys.argv) > 3 else 960
    frames = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    n = 1 << log2n
    count = n + (frames - 1) * hop
    rng = np.random.default_rng(1)
    t = np.arange(count)
    x = (6 * (rng.standard_normal(count) + 1j * rng.standard_normal(count))
         + 90000 * np.exp(2j * np.pi * (-0.21 * t)) + 40 * np.exp(2j * np.pi * (0.3333 * t)))
    re = np.clip(np.round(x.real), -(1 << 17), (1 << 17) - 1).astype(int).tolist()
    im = np.clip(np.round(x.imag), -(1 << 17), (1 << 17) - 1).astype(int).tolist()
    win = m.window_coefficients(np.hanning(n))
    want = m.channelize(re, im, n, hop, win, KEEP)
    assert len(want) == frames
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(b"CHN1" + struct.pack("<4I", log2n, hop, frames, count))
        f.write(struct.pack(f"<{n}i", *win))
        f.write(struct.pack(f"<{2 * count}i", *[v for pair in zip(re, im) for v in pair]))
        for p in want:
            f.write(np.asarray(p, dtype=np.float32).view(np.uint32).astype("<u4").tobytes())
    print(f"wrote {out}: N={n} hop={hop} frames={frames} samples={count}")


if __name__ == "__main__":
    main()
