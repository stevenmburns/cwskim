"""A stand-in Hermes-Lite 2: answers discovery and streams Protocol 1 IQ from recordings.

`cwskim replay rec/*.flac` plays recordings that `cwskim hl2 --record` made, in real
time, to whichever program starts the stream, so `cwskim hl2 --ip <this computer>`
on another machine runs just as it would against the radio. Each receiver the host
tunes gets the recording whose centre frequency matches its tuning, and one with no
recording gets silence. Like the real radio, it sends the spectrum mirrored. It
never transmits, and it ignores MOX, but it records whether the host set it.

The tests use it with synthetic bands on localhost.
"""
from __future__ import annotations

import select
import socket
import struct
import threading
import time
from typing import Callable, Iterator

import numpy as np

from .sources import FREQ_ADDR, RATE_CODES

RATES = {code: rate for rate, code in RATE_CODES.items()}
SCALE = 1 << 23                         # 24-bit samples: the inverse of sources.parse_packet


class Feed:
    """One receiver's worth of IQ: a recording, or an array, at its centre frequency.

    open_blocks returns a fresh iterator of complex blocks each time it is called,
    so a feed can start again from the beginning (loop).
    """

    def __init__(self, name: str, center_hz: float, fs: float, open_blocks: Callable[[], Iterator[np.ndarray]],
                 loop: bool = False):
        self.name, self.center_hz, self.fs, self.loop = name, center_hz, fs, loop
        self._open = open_blocks
        self.rewind()

    @classmethod
    def from_array(cls, name: str, center_hz: float, fs: float, iq: np.ndarray, block: int = 4800,
                   loop: bool = False) -> "Feed":
        return cls(name, center_hz, fs, lambda: (iq[i:i + block] for i in range(0, len(iq), block)), loop)

    def rewind(self) -> None:
        self._blocks = self._open()
        self._buf = np.zeros(0, np.complex64)
        self.ended = False

    def read(self, n: int) -> np.ndarray:
        """The next n samples; zeros past the end, unless the feed loops."""
        parts, have = [self._buf], len(self._buf)
        while have < n and not self.ended:
            block = next(self._blocks, None)
            if block is None:
                if self.loop:
                    self._blocks = self._open()
                    continue
                self.ended = True
                break
            parts.append(np.asarray(block, np.complex64))
            have += len(block)
        x = np.concatenate(parts) if len(parts) > 1 else parts[0]
        self._buf = x[n:]
        if len(x) < n:
            x = np.concatenate([x, np.zeros(n - len(x), np.complex64)])
        return x[:n]


def pack_packets(iq: np.ndarray, seq0: int) -> list[bytes]:
    """IQ of shape (n, nrx) to Protocol 1 data packets: two 512-byte frames each, every
    sample being 24-bit I and Q for each receiver and two bytes of microphone audio.
    n must fill whole packets."""
    n, nrx = iq.shape
    step = 6 * nrx + 2
    nsamp = 504 // step
    frames = n // nsamp
    assert frames * nsamp == n and frames % 2 == 0, "whole packets only"
    x = np.conj(iq)                                          # the radio's spectrum is mirrored
    v = np.empty((n, nrx, 2), np.int32)
    v[..., 0] = np.clip(np.round(x.real.astype(np.float64) * SCALE), -SCALE, SCALE - 1)
    v[..., 1] = np.clip(np.round(x.imag.astype(np.float64) * SCALE), -SCALE, SCALE - 1)
    b = np.empty((n, nrx, 2, 3), np.uint8)
    b[..., 0], b[..., 1], b[..., 2] = (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF
    samples = np.zeros((n, step), np.uint8)                  # the last two bytes: microphone, silent
    samples[:, :6 * nrx] = b.reshape(n, 6 * nrx)
    body = np.zeros((frames, 512), np.uint8)
    body[:, :3] = 0x7F                                       # sync; the five control bytes stay zero
    body[:, 8:8 + nsamp * step] = samples.reshape(frames, nsamp * step)
    body = body.reshape(frames // 2, 1024)
    return [b"\xef\xfe\x01\x06" + struct.pack("!I", (seq0 + k) & 0xFFFFFFFF) + body[k].tobytes()
            for k in range(len(body))]


class FakeHL2:
    """Answers on UDP port 1024 as an HL2 does, and streams the feeds while the host asks.

    receivers is what the gateware claims to have (by default one per feed). The host
    chooses the rate, the number of receivers and their frequencies with the registers
    it writes before starting the stream, as for the real radio.
    """

    def __init__(self, feeds: list[Feed], bind: str = "127.0.0.1", port: int = 1024,
                 receivers: int | None = None, gateware=(75, 50), log: Callable[[str], None] | None = None):
        self.feeds = feeds
        self.receivers = receivers or max(1, len(feeds))
        self.gateware = gateware
        self.log = log or (lambda msg: None)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
        self.sock.bind((bind, port))
        self.host = None
        self.streaming = False
        self.regs: dict[int, bytes] = {}
        self.mox_seen = False
        self.packets_sent = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.close()

    def serve_forever(self) -> None:
        try:
            self._run()
        finally:
            self.sock.close()

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        self.sock.close()

    # --- what the host sends ---

    def _discovery_reply(self) -> bytes:
        r = bytearray(60)
        r[0:3] = bytes([0xEF, 0xFE, 3 if self.streaming else 2])
        r[9], r[0x15] = self.gateware
        r[10] = 6                                # board id: Hermes-Lite
        r[0x13] = self.receivers
        return bytes(r)

    def _host_packet(self, pkt: bytes) -> None:
        for f in (pkt[8:520], pkt[520:1032]):
            if f[:3] == b"\x7f\x7f\x7f":
                c0 = f[3]
                self.mox_seen |= bool(c0 & 1)
                self.regs[c0 >> 1] = bytes(f[4:8])

    def host_settings(self) -> tuple[int, list[int]]:
        """The rate and the receivers' frequencies that the host has set."""
        c = self.regs.get(0x00, bytes(4))
        nrx = (c[3] >> 3) + 1
        freqs = [int.from_bytes(self.regs.get(FREQ_ADDR[k], bytes(4)), "big") for k in range(nrx)]
        return RATES[c[0] & 0x03], freqs

    def _start(self, addr) -> None:
        rate, freqs = self.host_settings()
        chosen = []
        for k, f in enumerate(freqs):
            feed = next((fd for fd in self.feeds if abs(fd.center_hz - f) <= 1), None)
            if feed is None:
                self.log(f"receiver {k + 1} at {f / 1e3:.1f} kHz: no recording there, so it gets silence")
            elif feed.fs != rate:
                self.log(f"receiver {k + 1}: {feed.name} is {feed.fs / 1e3:g} ksps but the host asked for "
                         f"{rate / 1e3:g} ksps, so it gets silence (use hl2 --rate {int(feed.fs)})")
                feed = None
            else:
                feed.rewind()
                self.log(f"receiver {k + 1} at {f / 1e3:.1f} kHz: {feed.name}")
            chosen.append(feed)
        self.host, self.rate, self.chosen = addr, rate, chosen
        self.streaming, self._t0, self._pos, self._seq, self._ended = True, time.monotonic(), 0, 0, False
        self.log(f"streaming to {addr[0]}:{addr[1]}, {rate / 1e3:g} ksps, {len(freqs)} receivers")

    # --- the loop ---

    def _run(self) -> None:
        while not self._stop.is_set():
            r, _, _ = select.select([self.sock], [], [], 0.005)
            try:
                while r:
                    pkt, addr = self.sock.recvfrom(2048)
                    if pkt[:3] == b"\xef\xfe\x02":
                        self.sock.sendto(self._discovery_reply(), addr)
                    elif pkt[:3] == b"\xef\xfe\x04" and len(pkt) > 3:
                        if pkt[3] & 1:
                            self._start(addr)
                        elif self.streaming:
                            self.streaming = False
                            self.log(f"the host stopped the stream after {self._pos / self.rate:.1f} s")
                    elif pkt[:4] == b"\xef\xfe\x01\x02":
                        self._host_packet(pkt)
                    r, _, _ = select.select([self.sock], [], [], 0)
                if self.streaming:
                    self._send_due()
            except OSError:
                if self._stop.is_set():                  # socket closed at teardown
                    return
                raise

    def _send_due(self) -> None:
        nrx = len(self.chosen)
        per_packet = 2 * (504 // (6 * nrx + 2))
        due = int((time.monotonic() - self._t0) * self.rate)
        count = (due - self._pos) // per_packet
        if count <= 0:
            return
        count = min(count, max(1, self.rate // (10 * per_packet)))   # at most 0.1 s at a time
        n = count * per_packet
        iq = np.zeros((n, nrx), np.complex64)
        for k, feed in enumerate(self.chosen):
            if feed is not None:
                iq[:, k] = feed.read(n)
        for pkt in pack_packets(iq, self._seq):
            self.sock.sendto(pkt, self.host)
        self._seq += count
        self._pos += n
        self.packets_sent += count
        playing = [f for f in self.chosen if f is not None]
        if playing and all(f.ended for f in playing) and not self._ended:
            self._ended = True
            self.log(f"end of the recordings at {self._pos / self.rate:.1f} s: sending silence")
