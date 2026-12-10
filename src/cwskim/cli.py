"""Command line.

  cwskim demo                          synthetic band, decode it, score it
  cwskim sweep                         decode quality against SNR
  cwskim synth band.wav                write a synthetic band as an IQ WAV (+ truth JSON)
  cwskim file band.wav --center 14.025e6
  cwskim hl2 --bands 40,20,15          live from a Hermes-Lite 2, one receiver per band
  cwskim score rec/*.wav --rbn 20261207.zip   score recordings against the Reverse Beacon Network
  cwskim bench --bands 2               will this computer keep up? CPU per band, on a busy synthetic band
  cwskim replay rec/*.flac             act as an HL2 that plays recordings, for `hl2 --ip` on another computer
  cwskim flac rec/*.wav                convert recordings to FLAC (lossless, checked); file, score and replay read either

  --plot out.png (demo, file)          waterfall picture with the spotted calls and decoded text
  --web 8080 (demo, file, hl2)         live view in a browser at http://this-computer:8080/
                                       (demo and file then play in real time)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time

from . import bandplan, evaluate, sources, synth
from .skimmer import Skimmer
from .spotter import Spot
from .web import channel_rows

# Receiver centre per band: the band's FT8 dial frequency. The CW segment then sits
# inside the usable +-88 kHz at 192 ksps, and the centre, where the receiver's DC
# offset lands, is in a window the skimmer skips anyway, where nobody sends CW.
# The old centres (14.060, 21.060, 28.060...) were the QRP calling frequencies:
# QRP stations sat at zero beat, on top of the DC offset.
BAND_CENTERS = {"160": 1.840e6, "80": 3.573e6, "40": 7.074e6, "30": 10.136e6, "20": 14.074e6,
                "17": 18.100e6, "15": 21.074e6, "12": 24.915e6, "10": 28.074e6}


def _printer(call: str, server=None, web=None):
    def on_spot(spot: Spot) -> None:
        line = spot.format(call)
        print(line, flush=True)
        if server:
            server.send(line)
        if web:
            web.spot(spot)
    return on_spot


def _web(a: argparse.Namespace, bands: list[tuple[str, Skimmer]]):
    """Start the browser view and hook it to the skimmers; None without --web."""
    if not getattr(a, "web", 0):
        return None
    from .web import WebView, band_info
    view = WebView(a.web, [band_info(name, sk) for name, sk in bands], spotter=getattr(a, "call", "N0CALL"))
    for i, (_, sk) in enumerate(bands):
        sk.on_frames = _chain(sk.on_frames, view.attach(i, sk))
        sk.on_spot = _printer(getattr(a, "call", "N0CALL"), getattr(a, "_telnet_server", None), view)
    print(f"live view: http://localhost:{a.web}/  (or this computer's address)", flush=True)
    return view


def _chain(first, second):
    """Call both frame hooks (a waterfall picture and the browser view can share a skimmer)."""
    if first is None:
        return second
    def both(p):
        first(p)
        second(p)
    return both


def _paced(blocks, fs: float):
    """Yield blocks no faster than real time, for watching a recording live."""
    t0, n = time.monotonic(), 0
    for b in blocks:
        n += len(b)
        ahead = n / fs - (time.monotonic() - t0)
        if ahead > 0:
            time.sleep(ahead)
        yield b


def _channel_table(rows: list[list]) -> str:
    """Rows as made by web.channel_rows: freq kHz, WPM, SNR, call, text, Farnsworth WPM (shown as 15/10 WPM)."""
    return "\n".join(f"{f:9.1f} {f'{wpm:.0f}/{eff}' if eff else f'{wpm:.0f}':>5} WPM {snr:3.0f} dB  {text}"
                     for f, wpm, snr, _, text, eff in rows)


def cmd_demo(a: argparse.Namespace) -> None:
    st = synth.make_stations(a.stations, 0.4 * a.fs, seed=a.seed, snr_db=(a.snr_min, a.snr_max))
    print(f"Synthetic band: {len(st)} stations over {0.4 * a.fs / 1e3:.0f} kHz, SNR {a.snr_min:g} to "
          f"{a.snr_max:g} dB in 500 Hz, {a.seconds:g} s at {a.fs / 1e3:g} ksps\n")
    if a.web:
        return _demo_live(a, st)
    wf = None
    if a.plot:
        from .plot import WaterfallRecorder
        wf = WaterfallRecorder(200.0)
    r = evaluate.run(st, a.fs, a.seconds, seed=a.seed, on_frames=wf)
    if a.plot:
        from .plot import plot
        plot(r.skimmer, wf, a.plot, f"cwskim demo: {len(st)} synthetic stations, offsets from the band centre")
        print(f"wrote {a.plot}")
    print(f"{'offset':>8} {'call':<9} {'SNR':>4} {'WPM':>4}  {'found':<5} {'CER':>5} {'spot':<5} decoded (last 80 characters)")
    for row in sorted(r.rows, key=lambda x: x["offset_hz"]):
        print(f"{row['offset_hz']:8.0f} {row['call']:<9} {row['snr_db']:4.0f} {row['wpm']:4.0f}  "
              f"{'yes' if row['found'] else 'NO':<5} {100 * row['cer']:4.0f}% "
              f"{'yes' if row['spotted'] else ('-' if not row['cq'] else 'no'):<5} {row['decoded']}")
    print("\n" + r.summary())


def _demo_live(a: argparse.Namespace, st: list) -> None:
    """Play the synthetic band in real time, over and over, for the browser view."""
    iq = synth.render(st, a.fs, a.seconds, a.seed)
    sk = Skimmer(a.fs, a.center, on_spot=_printer(a.call))
    view = _web(a, [("synthetic band", sk)])
    print(f"playing {a.seconds:g} s of synthetic band in a loop; Ctrl-C to stop")
    block = int(0.1 * a.fs)
    try:
        while True:
            for b in _paced((iq[i:i + block] for i in range(0, len(iq), block)), a.fs):
                sk.process(b)
                view.tick()
    except KeyboardInterrupt:
        view.close()


def cmd_sweep(a: argparse.Namespace) -> None:
    snrs = [float(x) for x in a.snr.split(",")]
    print(f"{a.stations} stations, {a.seconds:g} s, {a.trials} trials per SNR (SNR in 500 Hz)\n")
    print(f"{'SNR dB':>6} {'found':>6} {'char err':>9} {'spotted':>8} {'spots right':>12}")
    for snr, found, cer, rec, prec in evaluate.sweep(snrs, a.stations, a.fs, a.seconds, a.trials):
        print(f"{snr:6.0f} {found:5.0f}% {cer:8.1f}% {rec:7.0f}% {prec:11.0f}%", flush=True)


def cmd_synth(a: argparse.Namespace) -> None:
    st = synth.make_stations(a.stations, 0.4 * a.fs, seed=a.seed, snr_db=(a.snr_min, a.snr_max))
    iq = synth.render(st, a.fs, a.seconds, a.seed)
    synth.write_iq_wav(a.out, iq, int(a.fs))
    truth = os.path.splitext(a.out)[0] + ".json"
    with open(truth, "w") as f:
        json.dump([vars(s) for s in st], f, indent=1)
    print(f"wrote {a.out} ({len(iq) / a.fs:g} s, {len(st)} stations) and {truth}")


def _recording_start(path: str) -> float:
    """Unix time a recording started: from the name `cwskim hl2 --record` gives it
    (..._20261207_213940Z.wav), else the file's modification time (when it ended)
    less its length."""
    t = sources.stamp_time(path)
    if t is not None:
        return t
    fs, frames = sources.iq_info(path)
    return os.path.getmtime(path) - frames / fs


def _center_of(wav: str, center: float | None) -> float:
    """--center, else the centre in the name `cwskim hl2 --record` gives a recording."""
    if center is not None:
        return center
    m = re.search(r"_(\d{6,9})Hz_", os.path.basename(wav))
    if not m:
        sys.exit(f"--center is needed: the name {os.path.basename(wav)} doesn't give the centre frequency")
    return float(m.group(1))


def cmd_file(a: argparse.Namespace) -> None:
    a.center = _center_of(a.wav, a.center)
    fs, blocks = sources.read_iq_wav(a.wav, swap_iq=a.swap_iq)
    a._telnet_server = server = _server(a)
    sk = Skimmer(fs, a.center, start_time=_recording_start(a.wav), on_spot=_printer(a.call, server),
                 all_calls=a.all_calls, exclude=_exclude(a))
    _say_excluded(a, a.center, fs)
    wf = None
    if a.plot:
        from .plot import WaterfallRecorder
        wf = WaterfallRecorder(sk.stft.frame_rate)
        sk.on_frames = wf
    view = _web(a, [(os.path.basename(a.wav), sk)])
    if view:
        blocks = _paced(blocks, fs)
    t0 = time.time()
    try:
        for b in blocks:
            sk.process(b)
            if view:
                view.tick()
    except KeyboardInterrupt:
        pass
    sk.flush()
    print(f"\n{sk.now:.0f} s of IQ at {fs / 1e3:g} ksps in {time.time() - t0:.1f} s; "
          f"{len(sk.channels)} channels open ({sum(c.junk for c in sk.channels.values())} judged not CW), "
          f"{len(sk.spots)} spots")
    if a.text:
        print(_channel_table(channel_rows(sk)))
    if a.plot:
        from .plot import plot
        plot(sk, wf, a.plot, os.path.basename(a.wav))
        print(f"wrote {a.plot}")


def cmd_offline(a: argparse.Namespace) -> None:
    """Decode chosen frequencies of a recording twice, online (CwDecoder, as live) and
    offline (offline.py, seeing each whole over first), to see what online costs."""
    import numpy as np

    from . import offline
    from .decoder import CwDecoder
    from .spotter import CallTracker
    if a.center is None:
        m = re.search(r"_(\d{6,9})Hz_", os.path.basename(a.wav))
        if not m:
            sys.exit("--center is needed: the file name doesn't give the centre frequency")
        a.center = float(m.group(1))
    fs, blocks = sources.read_iq_wav(a.wav, swap_iq=a.swap_iq)
    sk = Skimmer(fs, a.center, start_time=0, exclude=[])
    sk.detect = lambda: None                         # only the channelizer (and its DC removal) is needed
    freqs = [float(f) * 1e3 for f in a.freq]
    k0 = [sk.stft.offset_to_bin(f - a.center) for f in freqs]
    cols, noise = [], []
    lo, hi = min(k0) - 2, max(k0) + 3

    def grab(p):
        cols.append(p[:, lo:hi].copy())
        noise.append(np.full(len(p), np.median(p[:, sk.usable].mean(axis=0))))
    sk.on_frames = grab
    for b in blocks:
        sk.process(b)
    p = np.concatenate(cols)
    noise_rms = float(np.sqrt(np.median(np.concatenate(noise))))
    fr = sk.stft.frame_rate
    for f, k in zip(freqs, k0):
        # the strongest bin within one of the frequency asked for
        cand = [k - 1, k, k + 1]
        best = max(cand, key=lambda b: np.percentile(p[:, b - lo], 90))
        amp = np.sqrt(p[:, best - lo])
        dec = CwDecoder(fr)
        online = "".join(dec.feed(amp[i:i + 20], noise_rms) for i in range(0, len(amp), 20))
        overs = offline.decode(amp, noise_rms, fr, wpm=a.wpm)
        calls = {}
        for name, pieces in (("online", [(0.0, online)]), ("offline", [(t, x) for t, x, _ in overs])):
            tr = CallTracker()
            got = []
            for t, x in pieces:
                got += tr.add_text(x + " ", t)
            got += tr.flush(len(amp) / fr)
            calls[name] = sorted({c for c, _ in got})
        print(f"=== {f / 1e3:.1f} kHz (bin {best}, {sk.stft.bin_offset_hz(best) + a.center:.0f} Hz)")
        print(f"online  spots {calls['online']}: {' '.join(online.split())}")
        print(f"offline spots {calls['offline']}:")
        for t, x, w in overs:
            print(f"  {t:6.1f}s {w:3.0f} WPM  {x}")


def _heard_json(h, reason: str, detail: str) -> dict:
    return {"call": h.call, "khz": round(h.khz, 2), "reports": len(h.times), "skimmers": len(h.skimmers),
            "best_db": h.best_db, "reason": reason, "detail": detail}


def cmd_score(a: argparse.Namespace) -> None:
    from . import score
    totals: dict = {}
    results = []
    for wav in a.wav:
        start = _recording_start(wav)
        rbn = a.rbn or score.rbn_file_for(wav, start)
        if not rbn:
            day = time.strftime("%Y%m%d", time.gmtime(start))
            sys.exit(f"No RBN file for {wav}: download {score.URL.format(date=day)} and give it with --rbn "
                     f"(or put it next to the recording)")
        fs, blocks = sources.read_iq_wav(wav, swap_iq=a.swap_iq)
        sk = Skimmer(fs, _center_of(wav, a.center), start_time=start, all_calls=a.all_calls, exclude=_exclude(a))
        transcript = score.Transcript(sk)
        sk.on_text = transcript
        t0 = time.time()
        for b in blocks:
            sk.process(b)
        sk.flush()
        s = score.score(sk, transcript, score.rbn_rows(rbn), os.path.basename(wav))
        print(score.report(s) + f"\n({sk.now:.0f} s of IQ skimmed in {time.time() - t0:.0f} s)\n", flush=True)
        for k, v in s.counts().items():
            totals[k] = totals.get(k, 0) + v
        results.append({"wav": wav, "rbn": rbn, "counts": s.counts(),
                        "spots": [{"call": sp.call, "khz": round(sp.freq_hz / 1e3, 2), "snr_db": round(sp.snr_db),
                                   "wpm": round(sp.wpm), "time": sp.time, "verdict": v, "detail": d}
                                  for sp, v, d in s.spots],
                        "misses": [_heard_json(h, r, d) for h, r, d in s.misses],
                        "one_skimmer": [_heard_json(h, r, d) for h, r, d in s.single],
                        "busts": [{"call": b.call, "khz": round(b.khz, 2), "of": g.call} for b, g in s.busts]})
    if len(a.wav) > 1:
        print("== all: " + score.summary_line(totals))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"totals": totals, "recordings": results}, f, indent=1)
        print(f"wrote {a.json}")


def cmd_bench(a: argparse.Namespace) -> None:
    from . import bench
    bench.run(fs=a.rate, seconds=a.seconds, stations=a.stations, bands=a.bands, block_s=a.block, seed=a.seed)


def _band_centers(bands: list[str], overrides: list[str]) -> dict[str, float]:
    """Each band's receiver centre: BAND_CENTERS, or --center BAND=kHz for that band."""
    centers = {b: BAND_CENTERS[b] for b in bands}
    for o in overrides or []:
        band, _, khz = o.partition("=")
        if band not in centers:
            sys.exit(f"--center {o}: band {band} is not in --bands")
        try:
            centers[band] = float(khz) * 1e3
        except ValueError:
            sys.exit(f"--center {o}: give BAND=kHz, such as 20=14060")
    return centers


def cmd_hl2(a: argparse.Namespace) -> None:
    bands = [b.strip() for b in a.bands.split(",")]
    bad = [b for b in bands if b not in BAND_CENTERS]
    if bad:
        sys.exit(f"unknown band {bad}; choose from {', '.join(BAND_CENTERS)}")
    centers = _band_centers(bands, a.center)
    radios = sources.discover(ip=a.ip)
    if not radios:
        sys.exit("No Hermes-Lite 2 answered. Use --ip if it is on another subnet.")
    r = radios[0]
    if r["busy"]:
        sys.exit(f"The HL2 at {r['ip']} is already streaming to another program.")
    if len(bands) > r["receivers"]:
        sys.exit(f"{len(bands)} bands but the gateware has {r['receivers']} receivers")
    print(f"HL2 {r['ip']} gateware {r['gateware']}, {r['receivers']} receivers; bands {', '.join(bands)} m")
    a._telnet_server = server = _server(a)
    from .parallel import BandConfig, ParallelSkimmer
    configs = [BandConfig(f"{b} m", float(a.rate), centers[b], all_calls=a.all_calls, exclude=_exclude(a),
                          rows=bool(a.web)) for b in bands]
    for b in bands:
        _say_excluded(a, centers[b], a.rate)
    view = None
    if a.web:
        from .web import WebView
        view = WebView(a.web, [{"name": c.name, "center": c.center_hz, "fs": c.fs} for c in configs], spotter=a.call)
        print(f"live view: http://localhost:{a.web}/  (or this computer's address)", flush=True)
    # One worker process per band: the bands share nothing, and one process would use one core.
    par = ParallelSkimmer(configs, on_spot=_printer(a.call, server, view),
                          on_row=view.row if view else None, on_channels=view.channels if view else None,
                          block_s=a.block)
    src = sources.HL2Source(r["ip"], [centers[b] for b in bands], a.rate, a.lna, block_s=a.block)
    recorders = []
    if a.record:
        os.makedirs(a.record, exist_ok=True)

    def open_recorders(n: int) -> None:
        # Named for the first sample's arrival, to the millisecond: the files
        # open once the radio has sent it.
        t = src.first_time if src.first_time is not None else time.time() - n / a.rate
        for b in bands:
            ext = "wav" if a.record_wav else "flac"
            path = os.path.join(a.record, f"hl2_{b}m_{int(centers[b])}Hz_{a.rate // 1000}k_{sources.stamp(t)}.{ext}")
            recorders.append(sources.IqRecorder(path, a.rate))
            print(f"recording {path}", flush=True)

    src.start()
    last = last_warn = time.time()
    samples, stop_at = 0, a.seconds * a.rate if a.seconds else None
    try:
        for blocks in src:
            par.feed(blocks)
            if a.record and not recorders:
                open_recorders(len(blocks[0]))
            for rec, x in zip(recorders, blocks):
                rec.write(x)
            samples += len(blocks[0])
            if stop_at is not None and samples >= stop_at:
                break
            par.poll()
            now = time.time()
            if a.text and now - last > a.text:
                last = now
                rows = [row for b in par.bands for row in b.channels]
                print(f"--- {time.strftime('%H:%M:%S')}  radio lost {src.lost_packets} packets  |  {par.status()}\n"
                      f"{_channel_table(rows)}", flush=True)
            slow = [b for b in par.bands if b.behind_s > 3.0]
            if slow and now - last_warn > 30:
                last_warn = now
                print(f"falling behind real time ({par.status()}): fewer bands or a lower --rate would keep up",
                      flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()
        for rec in recorders:
            rec.close()
        par.close()
        print(f"stopped; {sum(b.spots for b in par.bands)} spots, radio lost {src.lost_packets} packets; {par.status()}")


def _exclude(a: argparse.Namespace):
    """None: the default digital windows. []: nothing excluded."""
    return [] if getattr(a, "keep_digital", False) else None


def _say_excluded(a: argparse.Namespace, center: float, fs: float) -> None:
    if getattr(a, "keep_digital", False):
        return
    w = bandplan.windows_in(center, 0.92 * fs)
    if w:
        print("not skimming " + ", ".join(f"{n} {lo / 1e3:.1f}-{hi / 1e3:.1f}" for n, lo, hi in w) + " kHz")


def replay_feeds(paths: list[str], rate: int = 0, center: list[str] | None = None, swap_iq: bool = False,
                 loop: bool = False) -> list:
    """The feeds `replay` plays: each recording at its own rate, or at half of it, moved to a new centre
    with --center BAND=kHz."""
    from .fakeradio import Feed
    from .resample import Decimator2
    recentre = {}
    for o in center or []:
        band, _, khz = o.partition("=")
        try:
            recentre[band] = float(khz) * 1e3
        except ValueError:
            sys.exit(f"--center {o}: give BAND=kHz, such as 20=14050")
    feeds = []
    for path in paths:
        name = os.path.basename(path)
        old = _center_of(path, None)
        fs, _ = sources.iq_info(path)
        m = re.match(r"hl2_(\d+)m_", name)
        new = recentre.get(m.group(1) if m else "", old)
        out = rate or fs
        if out == fs and new != old:
            sys.exit(f"--center {name}: moving the centre needs --rate {int(fs // 2)} (half of {fs / 1e3:g} ksps)")
        if out not in (fs, fs / 2):
            sys.exit(f"{name} is {fs / 1e3:g} ksps: --rate can be that or half of it")

        def blocks(path=path, fs=fs, out=out, shift=old - new):
            x = sources.read_iq_wav(path, swap_iq=swap_iq)[1]
            if out == fs:
                return x
            # Halve the rate, shifting first so the new centre lands at 0 Hz: a signal at
            # offset f from the old centre is at f + (old - new) from the new one.
            d = Decimator2(fs, shift_hz=shift)
            return (d.process(b) for b in x)

        feeds.append(Feed(name, new, out, blocks, loop=loop))
        print(f"{name}: {old / 1e3:.1f} kHz, {fs / 1e3:g} ksps"
              + (f", played at {new / 1e3:.1f} kHz, {out / 1e3:g} ksps" if (out, new) != (fs, old) else ""))
    return feeds


def cmd_replay(a: argparse.Namespace) -> None:
    from .fakeradio import FakeHL2
    feeds = replay_feeds(a.recordings, a.rate, a.center, a.swap_iq, a.loop)
    radio = FakeHL2(feeds, bind=a.bind, port=a.port, receivers=a.receivers,
                    log=lambda msg: print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True))
    rates = sorted({int(f.fs) for f in feeds})
    bands, centers = [], []
    for f in feeds:
        m = re.match(r"hl2_(\d+)m_", f.name)
        if m and m.group(1) in BAND_CENTERS and m.group(1) not in bands:
            bands.append(m.group(1))
            if abs(f.center_hz - BAND_CENTERS[m.group(1)]) > 1:
                centers.append(f" --center {m.group(1)}={f.center_hz / 1e3:g}")
    print(f"a stand-in Hermes-Lite 2 on {a.bind}:{a.port}, {radio.receivers} receivers. On the other computer:\n"
          f"  cwskim hl2 --ip <this computer> --rate {rates[0]}" + (f" --bands {','.join(bands)}" if bands else "")
          + "".join(centers), flush=True)
    try:
        radio.serve_forever()
    except KeyboardInterrupt:
        pass


def cmd_flac(a: argparse.Namespace) -> None:
    before = after = 0
    for wav in a.wavs:
        if not wav.lower().endswith(".wav"):
            sys.exit(f"{wav} is not a .wav")
        flac = wav[:-4] + ".flac"
        if os.path.exists(flac) and not a.force:
            print(f"{flac} is there already; skipped (--force writes it again)")
            continue
        t0 = time.monotonic()
        try:
            samples = sources.wav_to_flac(wav, flac)
        except ValueError as e:
            if os.path.exists(flac):
                os.remove(flac)
            sys.exit(f"stopped: {e}")
        w, f = os.path.getsize(wav), os.path.getsize(flac)
        before, after = before + w, after + f
        print(f"{flac}: {f / 2**20:.0f} MB, {100 * f / w:.0f}% of the WAV, {samples} samples checked "
              f"({time.monotonic() - t0:.0f} s)", flush=True)
    if before:
        print(f"{before / 2**30:.2f} GB of WAV in {after / 2**30:.2f} GB of FLAC. The WAVs are left in place: "
              f"every FLAC matched its WAV, so they can be deleted.")


def _server(a: argparse.Namespace):
    if not getattr(a, "telnet", 0):
        return None
    from .telnet import SpotServer
    print(f"spots also on telnet port {a.telnet}")
    return SpotServer(a.telnet)


def cmd_ft8(a: argparse.Namespace) -> None:
    from . import ft8
    out = open(a.out, "w") if a.out else None
    for path in a.wav:
        start = ft8.recording_start(path)
        if start is None:
            start = _recording_start(path)
        rec = ft8.Recording(path, _center_of(path, a.center), start, swap_iq=a.swap_iq)
        dial = a.dial * 1e3 if a.dial else ft8.dial_for(rec, a.mode)
        print(f"{os.path.basename(path)}: {rec.length_s:.0f} s, {a.mode.upper()} at {dial / 1e3:.3f} kHz")
        if a.sweep:
            print("  offset  decodes  median DT   (offset: seconds the recording really started after its name)")
            for off, n, dt in ft8.sweep(rec, a.mode, dial, slots_per_try=a.sweep_slots):
                print(f"  {off:+6.2f}  {n:7d}  {dt:+9.2f}", flush=True)
            continue
        if a.offset == "auto":
            offset, n = ft8.estimate_offset(rec, a.mode, dial)
            print(f"  offset {offset:+.2f} s (median DT of {n} decodes in the first slots; --offset to set it)")
        else:
            offset = float(a.offset)

        def slot(t, got):
            print(f"  {time.strftime('%H:%M:%S', time.gmtime(t))}  {len(got)} decodes", flush=True)
            for d in got:
                if out:
                    out.write(str(d) + "\n")
                if a.verbose:
                    print("   ", d)
        d = ft8.decode(rec, a.mode, dial, offset, a.depth, max_slots=a.slots, on_slot=slot)
        calls = {w for x in d for w in x.message.split()[1:2] if not w.startswith("<")}
        dts = [x.dt for x in d]
        print(f"  {len(d)} decodes, {len(calls)} calls; DT median {statistics.median(dts) if dts else float('nan'):+.2f} s")
        rec.close()
    if out:
        out.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="cwskim", description="A small CW skimmer.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def band_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--stations", type=int, default=14)
        p.add_argument("--seconds", type=float, default=60)
        p.add_argument("--fs", type=float, default=48000)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--snr-min", type=float, default=0)
        p.add_argument("--snr-max", type=float, default=25)

    def spot_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--call", default="N0CALL", help="your call, shown as the spotter")
        p.add_argument("--telnet", type=int, default=0, help="also serve spots on this TCP port")
        p.add_argument("--all-calls", action="store_true", help="spot every repeated call, not only CQs")
        p.add_argument("--keep-digital", action="store_true",
                       help="also look for CW in the FT8/FT4/WSPR/JS8 windows (skipped by default)")

    p = sub.add_parser("demo", help="decode a synthetic band and score the result")
    band_args(p)
    p.add_argument("--plot", default="", help="write a waterfall picture to this PNG")
    p.add_argument("--web", type=int, default=0, help="instead, play the band in real time to a browser on this port")
    p.add_argument("--center", type=float, default=14.025e6, help="with --web: frequency to show as the band centre")
    p.add_argument("--call", default="N0CALL", help="with --web: your call, shown as the spotter")
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("sweep", help="decode quality against SNR, on synthetic bands")
    p.add_argument("--snr", default="-4,-2,0,2,4,6,8,12")
    p.add_argument("--stations", type=int, default=12)
    p.add_argument("--seconds", type=float, default=45)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--fs", type=float, default=48000)
    p.set_defaults(fn=cmd_sweep)

    p = sub.add_parser("synth", help="write a synthetic band to an IQ WAV")
    p.add_argument("out")
    band_args(p)
    p.set_defaults(fn=cmd_synth)

    p = sub.add_parser("file", help="skim an IQ WAV recording")
    p.add_argument("wav")
    p.add_argument("--center", type=float, default=None,
                   help="frequency of the recording's centre, Hz (read from the name of `hl2 --record` files)")
    p.add_argument("--swap-iq", action="store_true", help="the recording has Q on the left")
    p.add_argument("--text", action="store_true", help="print each channel's decoded text at the end")
    p.add_argument("--plot", default="", help="write a waterfall picture to this PNG")
    p.add_argument("--web", type=int, default=0, help="play in real time to a browser on this port")
    spot_args(p)
    p.set_defaults(fn=cmd_file)

    p = sub.add_parser("offline", help="compare online and whole-over decoding at chosen frequencies of a recording")
    p.add_argument("wav")
    p.add_argument("--freq", action="append", required=True, help="kHz; repeat for several")
    p.add_argument("--center", type=float, default=None, help="as for `file`")
    p.add_argument("--swap-iq", action="store_true")
    p.add_argument("--wpm", type=float, default=None, help="decode offline at this speed (an oracle), not estimated")
    p.set_defaults(fn=cmd_offline)

    p = sub.add_parser("hl2", help="skim live from a Hermes-Lite 2")
    p.add_argument("--bands", default="40,20", help=f"comma-separated, from {','.join(BAND_CENTERS)}")
    p.add_argument("--ip", default=None, help="the radio's address; give it for a link-local (169.254.x.x) radio, "
                   "since a plain broadcast may leave on another interface")
    p.add_argument("--record", default="", help="also save each band's IQ to a 24-bit FLAC in this folder "
                   "(needs pip install -e '.[flac]')")
    p.add_argument("--record-wav", action="store_true",
                   help="record 32-bit WAV instead of FLAC (a WAV stops being valid past 4 GB)")
    p.add_argument("--center", action="append", default=[], metavar="BAND=kHz",
                   help="tune a band's receiver here instead of its usual centre, such as 20=14060 "
                        "(to replay a recording made there); repeat for several bands")
    p.add_argument("--rate", type=int, default=192000, choices=sorted(sources.RATE_CODES))
    p.add_argument("--lna", type=int, default=20, help="LNA gain, -12 to 48 dB")
    p.add_argument("--seconds", type=float, default=0,
                   help="stop after this many seconds of IQ, closing any recordings (default: run until Ctrl+C)")
    p.add_argument("--text", type=float, default=0, help="print decoded text every this many seconds")
    p.add_argument("--web", type=int, default=0, help="live view in a browser on this port")
    p.add_argument("--block", type=float, default=0.1,
                   help="seconds of IQ handled at a time; longer blocks cost less CPU on a slow computer, "
                        "and spots come a little later")
    spot_args(p)
    p.set_defaults(fn=cmd_hl2)

    p = sub.add_parser("score", help="score recordings against the Reverse Beacon Network's spots")
    p.add_argument("wav", nargs="+", help="recordings from `cwskim hl2 --record` (or give --center)")
    p.add_argument("--rbn", default="", help="RBN's file for the day (YYYYMMDD.zip or .csv, from "
                   "data.reversebeacon.net/rbn_history/); by default looked for next to the recording")
    p.add_argument("--center", type=float, default=None, help="centre frequency, Hz, if the name doesn't give it")
    p.add_argument("--swap-iq", action="store_true", help="the recording has I and Q swapped")
    p.add_argument("--json", default="", help="also write the results to this JSON file")
    p.add_argument("--all-calls", action="store_true", help="spot every repeated call, not only CQs")
    p.add_argument("--keep-digital", action="store_true", help="also skim the FT8/FT4/WSPR/JS8 windows")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("replay", help="act as a Hermes-Lite 2 that plays recordings, for hl2 on another computer")
    p.add_argument("recordings", nargs="+", help="recordings from `cwskim hl2 --record` (WAV or FLAC), one per band")
    p.add_argument("--bind", default="0.0.0.0", help="address to answer on (default: every interface)")
    p.add_argument("--port", type=int, default=1024)
    p.add_argument("--receivers", type=int, default=None, help="receivers the gateware claims (default: one per recording)")
    p.add_argument("--loop", action="store_true", help="start each recording again when it ends")
    p.add_argument("--rate", type=int, default=0,
                   help="play at this rate: the recordings' own, or half of it (filtered, then every second sample)")
    p.add_argument("--center", action="append", default=[], metavar="BAND=kHz",
                   help="with --rate at half, also move a band's centre here, such as 20=14050, "
                        "so the narrower band keeps the part you want; repeat for several bands")
    p.add_argument("--swap-iq", action="store_true", help="the recordings have I and Q swapped")
    p.set_defaults(fn=cmd_replay)

    p = sub.add_parser("flac", help="convert recordings to FLAC, losing nothing, and check them")
    p.add_argument("wavs", nargs="+")
    p.add_argument("--force", action="store_true", help="write a FLAC that is there already again")
    p.set_defaults(fn=cmd_flac)

    p = sub.add_parser("bench", help="how much CPU skimming takes here: skim a busy synthetic band, timed")
    p.add_argument("--rate", type=int, default=192000, choices=sorted(sources.RATE_CODES))
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--stations", type=int, default=25)
    p.add_argument("--bands", type=int, default=1, help="also run this many copies in parallel workers, as hl2 does")
    p.add_argument("--block", type=float, default=0.1, help="seconds of IQ handled at a time (hl2 --block)")
    p.add_argument("--seed", type=int, default=3)
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("ft8", help="decode FT8 or FT4 in a recording with WSJT-X's jt9")
    p.add_argument("wav", nargs="+", help="IQ recordings (WAV or FLAC) from `cwskim hl2 --record`")
    p.add_argument("--mode", choices=["ft8", "ft4"], default="ft8")
    p.add_argument("--dial", type=float, default=None, help="dial frequency, kHz (default: the standard one in the band)")
    p.add_argument("--offset", default="auto",
                   help="seconds the recording really started after the time in its name, or 'auto' (default)")
    p.add_argument("--sweep", action="store_true", help="decode a few slots at a range of offsets and print the table")
    p.add_argument("--sweep-slots", type=int, default=3, help="slots per offset for --sweep")
    p.add_argument("--slots", type=int, default=None, help="decode only the first N slots")
    p.add_argument("--depth", type=int, default=3, choices=[1, 2, 3], help="jt9 decoding depth")
    p.add_argument("--center", type=float, default=None, help="centre frequency, Hz, if the name doesn't give it")
    p.add_argument("--swap-iq", action="store_true", help="the recording has I and Q swapped")
    p.add_argument("--out", default="", help="also write the decodes to this file")
    p.add_argument("-v", "--verbose", action="store_true", help="print every decode")
    p.set_defaults(fn=cmd_ft8)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
