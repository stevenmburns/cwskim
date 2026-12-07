"""Waterfall picture of a skim: the band over time, calls where they were spotted,
and each channel's decoded text underneath. Needs matplotlib (pip install
'cwskim[plot]').
"""
from __future__ import annotations

import numpy as np

from .skimmer import Skimmer


def pool_bins(p: np.ndarray, width: int) -> np.ndarray:
    """Reduce the bin count to at most `width` by taking the max of neighbours (narrow signals stay visible)."""
    f = max(1, p.shape[-1] // width)
    n = p.shape[-1] // f * f
    return p[..., :n].reshape(*p.shape[:-1], n // f, f).max(axis=-1)


class WaterfallRecorder:
    """Collects FFT frames from a Skimmer (its on_frames hook) as rows of a waterfall."""

    def __init__(self, frame_rate: float, rows_per_s: float = 10, width: int = 1600):
        self.k = max(1, int(round(frame_rate / rows_per_s)))
        self.width = width
        self.rows: list[np.ndarray] = []
        self._acc: list[np.ndarray] = []
        self._have = 0
        self.rows_per_s = frame_rate / self.k

    def __call__(self, p: np.ndarray) -> None:
        self._acc.append(p)
        self._have += len(p)
        if self._have < self.k:
            return
        x = np.concatenate(self._acc)
        full = len(x) // self.k * self.k
        for r in x[:full].reshape(-1, self.k, x.shape[1]).mean(axis=1):
            self.rows.append(pool_bins(r, self.width))
        self._acc, self._have = [x[full:]], len(x) - full


def plot(sk: Skimmer, wf: WaterfallRecorder, path: str, title: str = "", text_rows: int = 18) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = np.array(wf.rows)
    if not len(img):
        raise ValueError("no waterfall rows: was the recorder passed as on_frames?")
    floor = np.median(img)
    db = 10 * np.log10(np.maximum(img, 1e-12) / floor)
    fs = sk.stft.fs
    f0 = (sk.center_hz - fs / 2) / 1e3
    f1 = (sk.center_hz + fs / 2) / 1e3
    t1 = len(img) / wf.rows_per_s

    chans = sorted((c for c in sk.channels.values() if c.text.strip() and not c.junk), key=lambda c: c.offset_hz)
    shown = min(len(chans), text_rows) + (len(chans) > text_rows)
    text_h = 0.2 * max(shown, 2) + 0.3
    fig = plt.figure(figsize=(13, 6.2 + text_h), facecolor="#101418")
    gs = fig.add_gridspec(2, 1, height_ratios=[6.2, text_h], hspace=0.12)
    ax = fig.add_subplot(gs[0])
    ax.imshow(db, aspect="auto", cmap="magma", vmin=-2, vmax=30, extent=[f0, f1, t1, 0],
              interpolation="nearest")
    ax.set_facecolor("#101418")
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_color("#5a6570")
    ax.tick_params(colors="#c8d0d8", labelsize=9)
    ax.set_xlabel("frequency, kHz", color="#c8d0d8")
    ax.set_ylabel("time, s", color="#c8d0d8")
    ax.set_title(title or "cwskim waterfall", color="#e8eef4", loc="left", fontsize=12, fontweight="bold")
    for sp in sk.spots:
        t = sp.time - sk.start_time
        ax.annotate(sp.call, (sp.freq_hz / 1e3, t), xytext=(4, 0), textcoords="offset points",
                    color="#ffffff", fontsize=8.5, fontweight="bold", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="#1f6f5c", ec="none", alpha=0.9))
    for c in chans:
        ax.plot([(sk.center_hz + c.offset_hz) / 1e3], [0], marker="v", color="#7fd3ff", ms=5, clip_on=False)
    if chans:          # zoom to the occupied part of the band when the signals don't fill it
        lo = (sk.center_hz + chans[0].offset_hz) / 1e3
        hi = (sk.center_hz + chans[-1].offset_hz) / 1e3
        if hi - lo < 0.6 * (f1 - f0):
            pad = max(1.0, 0.08 * (hi - lo))
            ax.set_xlim(max(f0, lo - pad), min(f1, hi + pad))

    tx = fig.add_subplot(gs[1])
    tx.axis("off")
    lines = []
    for c in chans[:text_rows]:
        text = " ".join(c.text.split())[-92:]
        lines.append(f"{(sk.center_hz + c.offset_hz) / 1e3:9.1f}  {c.decoder.wpm:3.0f} WPM  {text}")
    if len(chans) > text_rows:
        lines.append(f"... and {len(chans) - text_rows} more channels")
    tx.text(0, 1, "\n".join(lines) or "(nothing decoded)", family="monospace", fontsize=8.6,
            color="#d8e0e8", va="top", ha="left", transform=tx.transAxes)
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
