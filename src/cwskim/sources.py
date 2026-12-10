"""Where IQ comes from: a WAV recording, or a Hermes-Lite 2 over the network.

Both give blocks of complex samples. The HL2 source talks openHPSDR
Protocol 1 directly, with one receiver per band, and never sets MOX, so it
cannot key the transmitter.
"""
from __future__ import annotations

import os
import queue
import re
import select
import socket
import struct
import threading
import time
import wave
from typing import Iterator

import numpy as np

from .accel import accel

# --- WAV ---------------------------------------------------------------------

def read_iq_wav(path: str, block_s: float = 0.1, swap_iq: bool = False) -> tuple[float, Iterator[np.ndarray]]:
    """Open a two-channel IQ WAV (16, 24 or 32-bit PCM) or FLAC. Returns (sample rate, block iterator)."""
    if path.lower().endswith(".flac"):
        return _read_iq_flac(path, block_s, swap_iq)
    w = wave.open(path, "rb")
    if w.getnchannels() != 2:
        raise ValueError(f"{path}: need 2 channels (I and Q), found {w.getnchannels()}")
    fs, width = w.getframerate(), w.getsampwidth()

    def blocks() -> Iterator[np.ndarray]:
        n = max(1, int(block_s * fs))
        while True:
            raw = w.readframes(n)
            if not raw:
                break
            if accel is not None and hasattr(accel, "pcm_to_iq"):
                yield accel.pcm_to_iq(raw, width, swap_iq)
                continue
            x = _pcm_to_float(raw, width).reshape(-1, 2)
            i, q = (x[:, 1], x[:, 0]) if swap_iq else (x[:, 0], x[:, 1])
            yield (i + 1j * q).astype(np.complex64)
        w.close()

    return float(fs), blocks()


def _soundfile():
    try:
        import soundfile
    except ImportError:
        raise SystemExit("FLAC needs soundfile: pip install -e '.[flac]'") from None
    return soundfile


def _read_iq_flac(path: str, block_s: float, swap_iq: bool) -> tuple[float, Iterator[np.ndarray]]:
    f = _soundfile().SoundFile(path)
    if f.channels != 2:
        raise ValueError(f"{path}: need 2 channels (I and Q), found {f.channels}")
    fs = f.samplerate

    def blocks() -> Iterator[np.ndarray]:
        n = max(1, int(block_s * fs))
        with f:
            for x in f.blocks(n, dtype="float32"):
                i, q = (x[:, 1], x[:, 0]) if swap_iq else (x[:, 0], x[:, 1])
                yield (i + 1j * q).astype(np.complex64)

    return float(fs), blocks()


def iq_info(path: str) -> tuple[float, int]:
    """(sample rate, samples) of a WAV or FLAC recording."""
    if path.lower().endswith(".flac"):
        i = _soundfile().info(path)
        return float(i.samplerate), i.frames
    with wave.open(path, "rb") as w:
        return float(w.getframerate()), w.getnframes()


def wav_to_flac(wav: str, flac: str, block: int = 1 << 18) -> int:
    """Write a WAV recording as a FLAC, losing nothing the radio sent, and check it.

    The HL2's samples are 24-bit, and `hl2 --record` writes them as 32-bit WAV,
    scaled by 2**31 - 1, so each holds a 24-bit value times very nearly 256. Rounding
    to 24 bits gets the radio's values back exactly; FLAC stores at most 24 bits.
    16 and 24-bit WAVs are copied unchanged. Reads the FLAC back and compares it with
    the WAV, sample for sample; raises ValueError if they differ. Returns the samples.
    """
    sf = _soundfile()
    with wave.open(wav, "rb") as w:
        width, fs, channels = w.getsampwidth(), w.getframerate(), w.getnchannels()
    if channels != 2:
        raise ValueError(f"{wav}: need 2 channels (I and Q), found {channels}")
    if width not in (2, 3, 4):
        raise ValueError(f"{wav}: unsupported sample width {width} bytes")
    subtype = "PCM_16" if width == 2 else "PCM_24"

    def wav_values() -> Iterator[np.ndarray]:
        """The WAV's samples as the integers the FLAC holds, at the top of an int32."""
        with wave.open(wav, "rb") as w:
            while raw := w.readframes(block):
                if width == 4:
                    x = np.frombuffer(raw, "<i4").astype(np.int64)
                    v = np.clip(np.round(x / 256), -(1 << 23), (1 << 23) - 1).astype(np.int32) << 8
                elif width == 3:
                    v = np.round(_pcm_to_float(raw, 3).astype(np.float64) * 2 ** 23).astype(np.int32) << 8
                else:
                    v = np.frombuffer(raw, "<i2").astype(np.int32) << 16
                yield v.reshape(-1, 2)

    with sf.SoundFile(flac, "w", samplerate=fs, channels=2, format="FLAC", subtype=subtype) as out:
        for v in wav_values():
            out.write(v)
    total = 0
    with sf.SoundFile(flac) as back:
        for v in wav_values():
            got = back.read(len(v), dtype="int32")
            if not np.array_equal(got, v):
                raise ValueError(f"{flac} does not match {wav} from sample {total}")
            total += len(v)
        if back.read(1, dtype="int32").size:
            raise ValueError(f"{flac} is longer than {wav}")
    return total


def _pcm_to_float(raw: bytes, width: int) -> np.ndarray:
    if width == 2:
        return np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    if width == 4:
        return np.frombuffer(raw, "<i4").astype(np.float32) / 2 ** 31
    if width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        return v.astype(np.float32) / 2 ** 23
    raise ValueError(f"unsupported sample width {width} bytes")


def stamp(t: float) -> str:
    """A recording's start for its file name, UTC to the millisecond:
    20261209_203634.912Z."""
    ms = int((t % 1.0) * 1000)
    return time.strftime("%Y%m%d_%H%M%S", time.gmtime(t)) + f".{ms:03d}Z"


def stamp_time(path: str) -> float | None:
    """Unix time from a name `stamp` made, or from an older one to the second
    (20261207_213940Z); None if the name has neither."""
    import calendar
    m = re.search(r"(\d{8})_(\d{6})(\.\d+)?Z", os.path.basename(path))
    if not m:
        return None
    t = float(calendar.timegm(time.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")))
    return t + (float(m.group(3)) if m.group(3) else 0.0)


class IqRecorder:
    """Write IQ as it arrives (samples in +-1): a 24-bit FLAC if the path ends in
    .flac, else a two-channel 32-bit WAV.

    The HL2's samples are 24-bit, so the FLAC holds exactly what the radio sent,
    in much less space than the WAV, and has no size limit; a WAV's header cannot
    count past 4 GB (about 46 minutes of one band at 192 ksps).
    """

    def __init__(self, path: str, fs: float):
        self.flac = path.lower().endswith(".flac")
        if self.flac:
            self.f = _soundfile().SoundFile(path, "w", samplerate=int(fs), channels=2,
                                            format="FLAC", subtype="PCM_24")
        else:
            self.w = wave.open(path, "wb")
            self.w.setnchannels(2)
            self.w.setsampwidth(4)
            self.w.setframerate(int(fs))

    def write(self, iq: np.ndarray) -> None:
        if self.flac:
            # 24-bit values at the top of an int32, as soundfile takes them
            d = np.empty((len(iq), 2), dtype=np.int32)
            d[:, 0] = np.clip(np.round(iq.real * float(1 << 23)), -(1 << 23), (1 << 23) - 1)
            d[:, 1] = np.clip(np.round(iq.imag * float(1 << 23)), -(1 << 23), (1 << 23) - 1)
            self.f.write(d << 8)
            return
        d = np.empty(2 * len(iq), dtype="<i4")
        d[0::2] = np.clip(np.round(iq.real * 2147483647.0), -2147483647, 2147483647)
        d[1::2] = np.clip(np.round(iq.imag * 2147483647.0), -2147483647, 2147483647)
        self.w.writeframes(d.tobytes())

    def close(self) -> None:
        if self.flac:
            self.f.close()
        else:
            self.w.close()


# --- Hermes-Lite 2 -------------------------------------------------------------

RATE_CODES = {48000: 0, 96000: 1, 192000: 2, 384000: 3}
FREQ_ADDR = [0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x12, 0x13, 0x14, 0x15, 0x16]
# N2ADR filter board low-pass bits. One low-pass serves every receiver, so it is
# chosen to pass the highest band in use.
FILTERS = [(2.0e6, 0b0000001), (4.0e6, 0b1000010), (7.5e6, 0b1000100), (14.5e6, 0b1001000),
           (21.5e6, 0b1010000), (30.0e6, 0b1100000)]
TX_PACKETS_PER_S = 48000 / 126      # the radio expects this many host packets a second


def discover(timeout: float = 1.0, ip: str | None = None) -> list[dict]:
    """Broadcast (or ask one address) for HL2s; return what answered."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.bind(("", 0))
    s.sendto(bytes([0xEF, 0xFE, 0x02]) + bytes(60), (ip or "255.255.255.255", 1024))
    found, end = [], time.monotonic() + timeout
    while time.monotonic() < end:
        r, _, _ = select.select([s], [], [], max(0.0, end - time.monotonic()))
        if not r:
            break
        data, addr = s.recvfrom(1500)
        if len(data) >= 0x16 and data[0] == 0xEF and data[1] == 0xFE:
            found.append(dict(ip=addr[0], busy=data[2] == 3, gateware=f"{data[9]}.{data[0x15]}",
                              receivers=data[0x13], board=data[10]))
    s.close()
    return found


def parse_packet(pkt: bytes, nrx: int) -> np.ndarray | None:
    """One Protocol 1 data packet (two 512-byte frames) to samples, shape (n, nrx).

    Each sample holds 24-bit I and Q for every receiver, then 2 bytes of
    microphone audio. Values are scaled to +-1. The HL2's spectrum is
    mirrored, so Q is negated.
    """
    if len(pkt) != 1032 or pkt[:4] != b"\xef\xfe\x01\x06":
        return None
    x = parse_packets([pkt], nrx)
    return x if len(x) else None


def parse_packets(pkts: list[bytes], nrx: int) -> np.ndarray:
    """Many data packets at once (see parse_packet), shape (n, nrx). Packets that
    aren't IQ data are skipped. One NumPy pass for the lot: on a slow processor,
    NumPy's cost per call, not per sample, is what limits a packet at a time."""
    pkts = [p for p in pkts if len(p) == 1032 and p[:4] == b"\xef\xfe\x01\x06"]
    if not pkts:
        return np.zeros((0, nrx), np.complex64)
    step = 6 * nrx + 2
    nsamp = 504 // step
    frames = np.frombuffer(b"".join(pkts), np.uint8).reshape(-1, 1032)[:, 8:].reshape(-1, 512)
    frames = frames[(frames[:, 0] == 0x7F) & (frames[:, 1] == 0x7F) & (frames[:, 2] == 0x7F)]
    b = frames[:, 8:8 + nsamp * step].reshape(-1, step)[:, :6 * nrx].reshape(-1, nrx, 2, 3).astype(np.int32)
    v = (b[..., 0] << 16) | (b[..., 1] << 8) | b[..., 2]
    v = ((v ^ 0x800000) - 0x800000).astype(np.float32) * np.float32(1 / 2 ** 23)    # sign-extend 24 bits
    out = np.empty(v.shape[:2], np.complex64)
    out.real, out.imag = v[..., 0], -v[..., 1]
    return out


class HL2Source:
    """Stream several receivers from an HL2, one frequency each.

    Iterating gives lists of arrays, one per receiver, about block_s long.
    """

    def __init__(self, ip: str, freqs_hz: list[float], rate: int = 192000, lna_db: int = 20,
                 block_s: float = 0.1):
        if rate not in RATE_CODES:
            raise ValueError(f"rate must be one of {sorted(RATE_CODES)}")
        if not 1 <= len(freqs_hz) <= len(FREQ_ADDR):
            raise ValueError("1 to 12 receivers")
        if not -12 <= lna_db <= 48:
            raise ValueError("LNA gain is -12 to 48 dB")
        self.ip, self.freqs, self.rate, self.nrx = ip, list(freqs_hz), rate, len(freqs_hz)
        self.block = int(block_s * rate)
        lpf = next((bits for top, bits in FILTERS if max(freqs_hz) <= top), FILTERS[-1][1])
        self.regs = {
            # C1 rate, C2 open-collector (filter) bits, C4 receivers - 1 and duplex. C0 bit 0 (MOX) stays 0.
            0x00: bytes([RATE_CODES[rate], lpf << 1, 0, ((self.nrx - 1) << 3) | 0x04]),
            0x01: struct.pack("!I", int(freqs_hz[0])),          # TX frequency; never transmitted
            0x0A: bytes([0, 0, 0, 0x40 | (lna_db + 12)]),
        }
        for k, f in enumerate(freqs_hz):
            self.regs[FREQ_ADDR[k]] = struct.pack("!I", int(round(f)))
        self.cycle = [a for a in sorted(self.regs) if a != 0x00]
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
        self.sock.bind(("", 0))
        self.seq = 0
        self.dropped = 0             # gaps in the stream (each may be many packets)
        self.lost_packets = 0        # IQ packets that never arrived, or were dropped here
        # Wall-clock time of the first IQ sample: when the first packets arrived,
        # less the time their samples span. None until they do.
        self.first_time: float | None = None
        self.q: queue.Queue = queue.Queue(maxsize=200)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _frame(self, addr: int) -> bytes:
        return bytes([0x7F, 0x7F, 0x7F, addr << 1]) + self.regs[addr] + bytes(504)

    def _send(self) -> None:
        addr = self.cycle[self.seq % len(self.cycle)]
        pkt = struct.pack("!BBBBI", 0xEF, 0xFE, 0x01, 0x02, self.seq) + self._frame(0x00) + self._frame(addr)
        self.sock.sendto(pkt, (self.ip, 1024))
        self.seq += 1

    def start(self) -> None:
        for _ in range(2 * len(self.cycle)):       # load every register before streaming
            self._send()
        self.sock.sendto(bytes([0xEF, 0xFE, 0x04, 0x01]) + bytes(60), (self.ip, 1024))
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self.sock.sendto(bytes([0xEF, 0xFE, 0x04, 0x00]) + bytes(60), (self.ip, 1024))
        self.sock.close()

    def _run(self) -> None:
        step = 6 * self.nrx + 2
        per_packet = 2 * (504 // step)
        raw: list[bytes] = []
        last_seq, sent, t0 = None, 0, time.monotonic()
        self.sock.setblocking(False)
        if accel is not None and hasattr(accel, "receive_iq"):     # Linux only (recvmmsg)
            return self._run_accel(per_packet)
        while not self._stop.is_set():
            now = time.monotonic() - t0
            while sent < now * TX_PACKETS_PER_S:
                self._send()
                sent += 1
            r, _, _ = select.select([self.sock], [], [], 0.002)
            if not r:
                continue
            while True:                                  # every packet waiting, not one per wake-up
                try:
                    pkt = self.sock.recv(2048)
                except BlockingIOError:
                    break
                if len(pkt) != 1032 or pkt[:4] != b"\xef\xfe\x01\x06":
                    continue
                seq = struct.unpack("!I", pkt[4:8])[0]
                if last_seq is not None and seq != (last_seq + 1) & 0xFFFFFFFF:
                    self.lost_packets += (seq - last_seq - 1) & 0xFFFFFFFF
                    self.dropped += 1
                last_seq = seq
                raw.append(pkt)
            if self.first_time is None and raw:
                self.first_time = time.time() - len(raw) * per_packet / self.rate
            if len(raw) * per_packet >= self.block:
                x = parse_packets(raw, self.nrx)
                raw = []
                try:
                    self.q.put_nowait([np.ascontiguousarray(x[:, k]) for k in range(self.nrx)])
                except queue.Full:
                    self.dropped += 1
                    self.lost_packets += len(x) // per_packet

    def _run_accel(self, per_packet: int) -> None:
        """_run with the receiving and unpacking in C++ (accel.receive_iq), which takes
        every waiting packet in one call; this loop sends the host's packets between calls."""
        parts: list[np.ndarray] = []
        have, last_seq, sent, t0 = 0, -1, 0, time.monotonic()
        room = -(-self.block // per_packet) * per_packet             # whole packets, at least a block
        # receive_iq_into fills a block allocated once, a row per receiver (receive_iq, in an older build of the
        # extension, allocates an array a call, and the blocks are cut out of them)
        into = hasattr(accel, "receive_iq_into")
        buf = np.empty((self.nrx, room), dtype=np.complex64) if into else None
        # With several receivers the radio sends thousands of packets a second, and a few hundred milliseconds
        # without a core fill the socket's buffer (4 MB at most, net.core.rmem_max): busy skimmer workers did that
        # on a 4-core board, losing 2% of the packets at five bands. Real-time priority for this thread alone (it
        # waits in the kernel between batches) stopped 97% of the loss there. Where it is not allowed, carry on.
        try:
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(10))   # 0: this thread
        except (AttributeError, OSError):
            pass
        while not self._stop.is_set():
            now = time.monotonic() - t0
            while sent < now * TX_PACKETS_PER_S:
                self._send()
                sent += 1
            if into:
                n, lost, gaps, last_seq, _ = accel.receive_iq_into(self.sock.fileno(), buf, have, 0.002, last_seq)
            else:
                x, lost, gaps, last_seq, _ = accel.receive_iq(self.sock.fileno(), self.nrx, room - have, 0.002,
                                                              last_seq)
                n = len(x)
                if n:
                    parts.append(x)
            self.lost_packets += lost
            self.dropped += gaps
            if n:
                if self.first_time is None:
                    self.first_time = time.time() - n / self.rate
                have += n
            if have >= self.block or room - have < per_packet:
                if into:
                    blocks = [buf[k, :have] for k in range(self.nrx)]     # each receiver's row: contiguous
                    buf = np.empty((self.nrx, room), dtype=np.complex64)   # the next block's own
                else:
                    x = np.concatenate(parts) if len(parts) > 1 else parts[0]
                    parts = []
                    blocks = [np.ascontiguousarray(x[:, k]) for k in range(self.nrx)]
                try:
                    self.q.put_nowait(blocks)
                except queue.Full:
                    self.dropped += 1
                    self.lost_packets += have // per_packet
                have = 0

    def __iter__(self) -> Iterator[list[np.ndarray]]:
        while not self._stop.is_set():
            try:
                yield self.q.get(timeout=1.0)
            except queue.Empty:
                continue
