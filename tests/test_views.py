"""The waterfall picture and the browser view."""
import json
import socket
import urllib.request

import pytest

from cwskim import evaluate, synth


def stations():
    return [synth.Station(call="K1ABC", offset_hz=1500.0, wpm=26, snr_db=20, text="CQ TEST K1ABC K1ABC",
                          jitter=0.0, gap_s=0.5, start_s=0.3)]


def test_waterfall_png(tmp_path):
    pytest.importorskip("matplotlib")
    from cwskim.plot import WaterfallRecorder, plot
    wf = WaterfallRecorder(200.0)
    r = evaluate.run(stations(), fs=48000, seconds=30, seed=1, on_frames=wf)
    assert len(wf.rows) >= 290                                   # 10 rows a second
    out = tmp_path / "wf.png"
    plot(r.skimmer, wf, str(out), "test")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 20000


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_web_view_streams_rows_channels_and_spots():
    from cwskim.skimmer import Skimmer
    from cwskim.web import WebView, band_info
    fs = 48000
    sk = Skimmer(fs, 7.03e6, start_time=0)
    port = free_port()
    view = WebView(port, [band_info("40 m", sk)], spotter="KK7KNB", host="127.0.0.1")
    sk.on_frames = view.attach(0, sk)
    sk.on_spot = view.spot
    try:
        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode()
        assert "EventSource" in page
        events = urllib.request.urlopen(f"http://127.0.0.1:{port}/events", timeout=5)
        init = json.loads(events.readline().decode()[len("data: "):])
        assert init["t"] == "init" and init["bands"][0]["name"] == "40 m"
        iq = synth.render(stations(), fs, 30, seed=1)
        for i in range(0, len(iq), 4800):
            sk.process(iq[i:i + 4800])
            if i % 48000 == 0:
                view._last_tick = 0                 # let tick() send once a second of signal
                view.tick()
        kinds, spot_calls = set(), set()
        for _ in range(400):
            line = events.readline().decode().strip()
            if not line.startswith("data: "):
                continue
            m = json.loads(line[6:])
            kinds.add(m["t"])
            if m["t"] == "spot":
                spot_calls.add(m["call"])
            if {"row", "chan", "spot"} <= kinds:
                break
        assert {"row", "chan", "spot"} <= kinds
        assert spot_calls == {"K1ABC"}
    finally:
        view.close()
