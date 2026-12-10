"""Live view in a browser: a scrolling waterfall per band, calls over the
stations, each channel's decoded text, and recent spots.

Standard library only. The page gets its data as Server-Sent Events from
/events: an `init` message with the bands, then waterfall rows (5 a second
per band, one byte per pixel), channel lists (once a second) and spots.

The server only needs band metadata and those three kinds of message, so the
skimmers can run in this process (`attach` and `tick`) or in worker processes
that send rows (`RowMaker`), channel lists (`channel_rows`) and spots back.
"""
from __future__ import annotations

import base64
import json
import math
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

import numpy as np

from .plot import pool_bins
from .skimmer import Skimmer
from .spotter import Spot

WIDTH = 1024                    # waterfall pixels across, per band
ROWS_PER_S = 5


# --- band side: runs wherever the Skimmer runs ----------------------------------

class RowMaker:
    """An on_frames hook that turns FFT frames into waterfall rows of WIDTH bytes."""

    def __init__(self, sk: Skimmer, emit: Callable[[bytes], None]):
        self.sk = sk
        self.emit = emit
        self.k = max(1, int(round(sk.stft.frame_rate / ROWS_PER_S)))
        self.acc: list[np.ndarray] = []

    def __call__(self, p: np.ndarray) -> None:
        self.acc.append(p)
        x = np.concatenate(self.acc)
        full = len(x) // self.k * self.k
        for row in x[:full].reshape(-1, self.k, x.shape[1]).mean(axis=1):
            db = 10 * np.log10(np.maximum(pool_bins(row, WIDTH), 1e-12) / max(self.sk.noise_power, 1e-12))
            self.emit(np.clip((db + 3) * (255 / 38), 0, 255).astype(np.uint8).tobytes())
        self.acc = [x[full:]]


def farnsworth_wpm(dec) -> int:
    """The effective speed, rounded, if the gaps make it clearly slower than the characters (code
    practice: 15 WPM characters spaced out to 10 WPM); else 0."""
    eff = dec.effective_wpm
    return round(eff) if eff <= dec.wpm - 2 else 0


def channel_rows(sk: Skimmer, width: int = 70) -> list[list]:
    """[freq kHz, WPM, SNR in 500 Hz, call, recent text, Farnsworth WPM or 0] for each channel worth showing."""
    enbw = 10 * math.log10(sk.stft.enbw_hz / 500)
    return [[round((sk.center_hz + c.offset_hz) / 1e3, 2), round(c.decoder.wpm), round(c.decoder.snr_db + enbw),
             c.call, " ".join(c.text.split())[-width:], farnsworth_wpm(c.decoder)]
            for c in sorted(sk.channels.values(), key=lambda c: c.offset_hz)
            if c.decoder.valid and not c.junk and c.text.strip()]


def band_info(name: str, sk: Skimmer) -> dict:
    return {"name": name, "center": sk.center_hz, "fs": sk.stft.fs}


# --- server side ------------------------------------------------------------------

class WebView:
    def __init__(self, port: int, bands: list[dict], spotter: str = "N0CALL", host: str = "0.0.0.0"):
        """bands: [{"name", "center", "fs"}, ...] in receiver order."""
        self.bands = bands
        self.spotter = spotter
        self.clients: list[queue.Queue] = []
        self.lock = threading.Lock()
        self.recent_spots: list[dict] = []
        self._local: list[tuple[int, Skimmer]] = []
        self._last_tick = 0.0
        view = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):          # quiet
                pass

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    body = PAGE.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    view._stream(self.wfile)
                else:
                    self.send_error(404)

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def _init_msg(self) -> dict:
        return {"t": "init", "spotter": self.spotter,
                "bands": [{**b, "width": WIDTH, "rows_per_s": ROWS_PER_S} for b in self.bands],
                "spots": self.recent_spots[-30:]}

    def _stream(self, out) -> None:
        q: queue.Queue = queue.Queue(maxsize=400)
        with self.lock:
            self.clients.append(q)
        try:
            out.write(f"data: {json.dumps(self._init_msg())}\n\n".encode())
            out.flush()
            while True:
                try:
                    msg = q.get(timeout=15)
                except queue.Empty:
                    msg = ": keepalive"
                out.write((msg if msg.startswith(":") else f"data: {msg}").encode() + b"\n\n")
                out.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with self.lock:
                self.clients.remove(q)

    def _send(self, obj: dict) -> None:
        msg = json.dumps(obj, separators=(",", ":"))
        with self.lock:
            for q in self.clients:
                try:
                    q.put_nowait(msg)
                except queue.Full:            # a slow client misses rows rather than holding everyone up
                    pass

    # --- what bands send ----------------------------------------------------------
    def row(self, i: int, px: bytes) -> None:
        self._send({"t": "row", "b": i, "d": base64.b64encode(px).decode()})

    def channels(self, i: int, rows: list[list]) -> None:
        self._send({"t": "chan", "b": i, "ch": rows})

    def spot(self, s: Spot) -> None:
        d = {"freq": round(s.freq_hz / 1e3, 1), "call": s.call, "snr": round(s.snr_db), "wpm": round(s.wpm),
             "kind": s.kind, "time": time.strftime("%H%M", time.gmtime(s.time)), "line": s.format(self.spotter)}
        self.recent_spots = (self.recent_spots + [d])[-100:]
        self._send({"t": "spot", **d})

    # --- skimmers in this process ----------------------------------------------
    def attach(self, i: int, sk: Skimmer) -> Callable[[np.ndarray], None]:
        """Return an on_frames hook for band i's skimmer; tick() then sends its channels."""
        self._local.append((i, sk))
        return RowMaker(sk, lambda px: self.row(i, px))

    def tick(self) -> None:
        """Send the attached skimmers' channel lists, at most once a second."""
        if time.monotonic() - self._last_tick < 1.0:
            return
        self._last_tick = time.monotonic()
        for i, sk in self._local:
            self.channels(i, channel_rows(sk))

    def close(self) -> None:
        self.httpd.shutdown()


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>cwskim</title>
<style>
:root { --bg:#0e1216; --panel:#161c22; --fg:#dbe3ea; --muted:#8996a3; --line:#27313a; --accent:#5fbfa4; --call:#1f6f5c; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
header { display:flex; gap:16px; align-items:baseline; padding:10px 16px; border-bottom:1px solid var(--line); }
header h1 { font-size:15px; margin:0; letter-spacing:.04em; }
#status { color:var(--muted); font-size:13px; }
main { display:grid; grid-template-columns:minmax(0,1fr) 340px; gap:12px; padding:12px 16px; }
@media (max-width:900px) { main { grid-template-columns:1fr; } }
.band { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:8px; margin-bottom:12px; }
.band h2 { font-size:13px; margin:0 0 6px; color:var(--muted); font-weight:600; }
.wf { position:relative; }
.wf canvas { display:block; width:100%; height:260px; image-rendering:pixelated; border-radius:4px; }
.axis { position:relative; height:16px; font:11px ui-monospace,Menlo,monospace; color:var(--muted); }
.axis span { position:absolute; transform:translateX(-50%); }
.labels { position:absolute; left:0; right:0; top:0; height:0; }
.labels span { position:absolute; transform:translateX(-50%); top:2px; background:var(--call); color:#fff;
  font:600 11px ui-monospace,Menlo,monospace; padding:0 4px; border-radius:3px; white-space:nowrap; }
.labels i { position:absolute; top:0; width:1px; height:8px; background:#7fd3ff; }
table { width:100%; border-collapse:collapse; font:12px/1.5 ui-monospace,Menlo,monospace; }
td { padding:1px 6px; border-top:1px solid var(--line); vertical-align:top; white-space:nowrap; }
td.text { white-space:normal; color:var(--muted); width:100%; }
td.call { color:#9fe7cf; font-weight:600; }
aside .band { max-height:calc(100vh - 90px); overflow:auto; }
#spots div { font:12px/1.6 ui-monospace,Menlo,monospace; border-top:1px solid var(--line); padding:2px 0; }
#spots b { color:#9fe7cf; }
</style></head><body>
<header><h1>cwskim</h1><span id="status">connecting...</span></header>
<main><section id="bands"></section>
<aside><div class="band"><h2>Spots</h2><div id="spots"></div></div></aside></main>
<script>
const bandsEl = document.getElementById('bands'), spotsEl = document.getElementById('spots');
const statusEl = document.getElementById('status');
let bands = [];
const PAL = (() => {               // dark blue -> teal -> yellow -> white
  const stops = [[0,[8,12,22]],[0.35,[20,70,110]],[0.6,[40,170,150]],[0.8,[240,210,80]],[1,[255,255,255]]];
  const p = new Uint8Array(256*3);
  for (let i=0;i<256;i++){ const x=i/255; let j=0; while(stops[j+1][0]<x) j++;
    const [x0,c0]=stops[j],[x1,c1]=stops[j+1], f=(x-x0)/(x1-x0);
    for (let k=0;k<3;k++) p[i*3+k]=Math.round(c0[k]+f*(c1[k]-c0[k])); }
  return p; })();
function setupBands(list) {
  bandsEl.innerHTML = '';
  bands = list.map((b, i) => {
    const el = document.createElement('div'); el.className = 'band';
    el.innerHTML = `<h2>${b.name} &middot; ${(b.center/1e3).toFixed(1)} kHz centre &middot; ${(b.fs/1e3).toFixed(0)} kHz wide</h2>
      <div class="axis"></div><div class="wf"><canvas width="${b.width}" height="260"></canvas><div class="labels"></div></div>
      <table><tbody></tbody></table>`;
    bandsEl.appendChild(el);
    const lo = (b.center - b.fs/2)/1e3, hi = (b.center + b.fs/2)/1e3, axis = el.querySelector('.axis');
    const step = [1,2,5,10,20,25,50][[1,2,5,10,20,25,50].findIndex(s => (hi-lo)/s <= 10)] || 50;
    for (let f = Math.ceil(lo/step)*step; f <= hi; f += step) {
      const s = document.createElement('span'); s.textContent = f.toFixed(0);
      s.style.left = ((f-lo)/(hi-lo)*100)+'%'; axis.appendChild(s); }
    const cv = el.querySelector('canvas');
    return {...b, el, cv, ctx: cv.getContext('2d'), lo, hi, labels: el.querySelector('.labels'), tbody: el.querySelector('tbody')};
  });
}
function addRow(b, data) {
  const px = Uint8Array.from(atob(data), c => c.charCodeAt(0));
  const {ctx, cv} = b, w = px.length;
  ctx.drawImage(cv, 0, 0, cv.width, cv.height - 1, 0, 1, cv.width, cv.height - 1);   // scroll down one row
  const img = ctx.createImageData(w, 1);
  for (let i=0;i<w;i++){ const v=px[i]*3; img.data[i*4]=PAL[v]; img.data[i*4+1]=PAL[v+1]; img.data[i*4+2]=PAL[v+2]; img.data[i*4+3]=255; }
  if (w !== cv.width) cv.width = w;
  ctx.putImageData(img, 0, 0);
}
function showChannels(b, ch) {
  b.labels.innerHTML = ''; b.tbody.innerHTML = '';
  const W = b.cv.clientWidth, lanes = [-1e9, -1e9, -1e9];      // right edge of the last tag in each lane, px
  for (const [f, wpm, snr, call, text, eff] of ch) {
    const xf = (f - b.lo)/(b.hi - b.lo), x = (xf*100) + '%';
    const tick = document.createElement('i'); tick.style.left = x; b.labels.appendChild(tick);
    if (call) {
      const s = document.createElement('span'); s.textContent = call; s.style.left = x; b.labels.appendChild(s);
      const w = s.offsetWidth + 4, left = xf*W - w/2;
      let lane = lanes.findIndex(r => r <= left);              // first lane with room, else the emptiest
      if (lane < 0) lane = lanes.indexOf(Math.min(...lanes));
      lanes[lane] = left + w; s.style.top = (10 + 17*lane) + 'px';
    }
    const tr = document.createElement('tr');
    const speed = (eff ? wpm + '/' + eff : wpm) + ' WPM';      // 15/10 WPM: Farnsworth spacing
    for (const [cls, v] of [['', f.toFixed(1)], ['', speed], ['', snr + ' dB'], ['call', call || ''], ['text', text]]) {
      const td = document.createElement('td'); td.className = cls; td.textContent = v; tr.appendChild(td); }
    b.tbody.appendChild(tr);
  }
}
function addSpot(s) {
  const d = document.createElement('div');
  d.innerHTML = `${s.time}Z ${s.freq.toFixed(1)} <b></b> ${s.snr} dB ${s.wpm} WPM ${s.kind}`;
  d.querySelector('b').textContent = s.call;
  spotsEl.prepend(d);
  while (spotsEl.childElementCount > 100) spotsEl.lastChild.remove();
}
function connect() {
  const es = new EventSource('events');
  es.onopen = () => statusEl.textContent = 'live';
  es.onerror = () => statusEl.textContent = 'reconnecting...';
  es.onmessage = ev => {
    const m = JSON.parse(ev.data);
    if (m.t === 'init') { setupBands(m.bands); spotsEl.innerHTML=''; m.spots.forEach(addSpot);
      statusEl.textContent = 'live, spotter ' + m.spotter; }
    else if (m.t === 'row' && bands[m.b]) addRow(bands[m.b], m.d);
    else if (m.t === 'chan' && bands[m.b]) showChannels(bands[m.b], m.ch);
    else if (m.t === 'spot') addSpot(m);
  };
}
connect();
</script></body></html>
"""
