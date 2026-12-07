"""A fake Hermes-Lite 2 on localhost: answers discovery and streams Protocol 1 IQ.

It plays the part of the radio closely enough to exercise the live path:
discovery, the start command, the registers the host writes, and data
packets with 24-bit samples for each receiver. Each receiver carries a
synthetic band. Like the real radio, it sends the spectrum mirrored.
"""
from __future__ import annotations

import socket
import struct
import threading
import time

import numpy as np


class FakeHL2:
    def __init__(self, bands: list[np.ndarray], fs: int = 48000, nrx: int | None = None,
                 port: int = 1024, gateware=(75, 50)):
        self.bands = bands                      # one complex array per receiver, |x| < 1
        self.fs = fs
        self.nrx = nrx or len(bands)
        self.gateware = gateware
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.settimeout(0.05)
        self.host = None
        self.streaming = False
        self.regs: dict[int, bytes] = {}
        self.mox_seen = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)
        self.sock.close()

    def _discovery_reply(self) -> bytes:
        r = bytearray(60)
        r[0:3] = bytes([0xEF, 0xFE, 3 if self.streaming else 2])
        r[9], r[0x15] = self.gateware
        r[10] = 6                                # board id: Hermes-Lite
        r[0x13] = self.nrx
        return bytes(r)

    def _host_packet(self, pkt: bytes) -> None:
        for f in (pkt[8:520], pkt[520:1032]):
            if f[:3] == b"\x7f\x7f\x7f":
                c0 = f[3]
                self.mox_seen |= bool(c0 & 1)
                self.regs[c0 >> 1] = bytes(f[4:8])

    def _run(self) -> None:
        step = 6 * self.nrx + 2
        nsamp = 504 // step
        pos, seq, t0 = 0, 0, None
        n = min(len(b) for b in self.bands)
        while not self._stop.is_set():
            try:
                pkt, addr = self.sock.recvfrom(2048)
                if pkt[:3] == b"\xef\xfe\x02":
                    self.sock.sendto(self._discovery_reply(), addr)
                elif pkt[:4] == b"\xef\xfe\x04\x01":
                    self.host, self.streaming, t0 = addr, True, time.monotonic()
                elif pkt[:4] == b"\xef\xfe\x04\x00":
                    self.streaming = False
                elif pkt[:4] == b"\xef\xfe\x01\x02":
                    self._host_packet(pkt)
            except socket.timeout:
                pass
            except OSError:
                if self._stop.is_set():
                    return
                raise
            if not self.streaming or self.host is None:
                continue
            # keep up with real time
            due = int((time.monotonic() - t0) * self.fs)
            while pos + 2 * nsamp <= min(due, n) and not self._stop.is_set():
                frames = []
                for _ in range(2):
                    body = bytearray()
                    for i in range(pos, pos + nsamp):
                        for b in self.bands:
                            x = np.conj(b[i])            # the radio's spectrum is mirrored
                            body += int(round(x.real * 8388607)).to_bytes(3, "big", signed=True)
                            body += int(round(x.imag * 8388607)).to_bytes(3, "big", signed=True)
                        body += b"\x00\x00"
                    frames.append(b"\x7f\x7f\x7f" + bytes(5) + bytes(body) + bytes(504 - len(body)))
                    pos += nsamp
                try:
                    self.sock.sendto(b"\xef\xfe\x01\x06" + struct.pack("!I", seq) + frames[0] + frames[1], self.host)
                except OSError:                  # socket closed at teardown (WinError 10038 on Windows)
                    if self._stop.is_set():
                        return
                    raise
                seq += 1
