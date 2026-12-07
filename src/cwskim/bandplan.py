"""Digital-mode windows the skimmer leaves alone.

FT8 and FT4 signals are steady tones that transmit for one slot (15 s or
7.5 s) and stop for the next. That passes the detector's "keyed, not a
carrier" test, so without these windows it would open channels on them and
decode nonsense. WSPR and JS8 get the same treatment. Frequencies are USB
dial frequencies; the signals sit 0 to 3 kHz above them (WSPR: 1.4 to 1.6 kHz).
"""
from __future__ import annotations

FT8 = [1.840e6, 3.573e6, 5.357e6, 7.074e6, 10.136e6, 14.074e6, 18.100e6, 21.074e6, 24.915e6, 28.074e6]
FT4 = [3.5755e6, 7.0475e6, 10.140e6, 14.080e6, 18.104e6, 21.140e6, 24.919e6, 28.180e6]
WSPR = [1.8366e6, 3.5686e6, 5.2872e6, 7.0386e6, 10.1387e6, 14.0956e6, 18.1046e6, 21.0946e6, 24.9246e6, 28.1246e6]
# JS8Call's usual dial frequencies (from memory of its defaults; check before relying on them)
JS8 = [3.578e6, 7.078e6, 10.130e6, 14.078e6, 18.104e6, 21.078e6, 28.078e6]


def digital_windows(margin_hz: float = 100.0) -> list[tuple[str, float, float]]:
    """(name, low Hz, high Hz) for every window, padded by margin_hz each side."""
    out = []
    for name, dials, lo, hi in (("FT8", FT8, 0, 3000), ("FT4", FT4, 0, 3000),
                                ("JS8", JS8, 0, 3000), ("WSPR", WSPR, 1400, 1600)):
        out += [(name, d + lo - margin_hz, d + hi + margin_hz) for d in dials]
    return sorted(out, key=lambda w: w[1])


def windows_in(center_hz: float, span_hz: float, windows=None) -> list[tuple[str, float, float]]:
    """The windows that overlap center +- span/2."""
    lo, hi = center_hz - span_hz / 2, center_hz + span_hz / 2
    return [w for w in (windows if windows is not None else digital_windows()) if w[2] > lo and w[1] < hi]
