import collections
import json
import queue
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn

import cv2

from tracker import compute_sector, get_risk_tier


DASHBOARD_HTML = """<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ErgeneCore Edge AI FOD Radar</title>
<style>
body{margin:0;padding:16px;font-family:system-ui,sans-serif;background:rgb(14,18,26);color:rgb(236,240,248);}
.wrap{max-width:1320px;margin:0 auto;display:grid;grid-template-columns:1.65fr 1fr;gap:16px;}
.card{background:rgb(23,29,41);border:1px solid rgb(44,54,74);border-radius:10px;padding:14px;margin-bottom:14px;}
.hdr{display:flex;align-items:center;justify-content:space-between;gap:12px;margin:0 0 10px 0;}
.hdr h2{margin:0;font-size:19px;}
.conn{font-size:11px;font-weight:700;padding:4px 9px;border-radius:999px;letter-spacing:0.4px;}
.conn-ok{background:rgb(19,88,52);color:rgb(212,252,226);}
.conn-err{background:rgb(153,27,27);color:rgb(254,226,226);}
.banner{padding:12px 16px;border-radius:8px;font-weight:700;font-size:18px;margin-bottom:12px;text-align:center;}
.CLEAR{background:rgb(19,88,52);color:rgb(212,252,226);}
.CAUTION_HIGH{background:rgb(146,84,12);color:rgb(255,238,205);}
.CLOSED_CRITICAL{background:rgb(153,27,27);color:rgb(254,226,226);}
.stats{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-bottom:12px;}
.stat{background:rgb(16,21,31);padding:8px 6px;border-radius:8px;text-align:center;}
.stat span{font-size:11px;color:rgb(156,163,175);display:block;}
.stat b{display:block;font-size:15px;color:rgb(96,165,250);margin-top:2px;}
.stat small{display:block;font-size:10px;color:rgb(148,163,184);margin-top:2px;}
img{width:100%;border-radius:8px;background:rgb(0,0,0);display:block;}
h3{margin:12px 0 6px 0;font-size:14px;color:rgb(191,219,254);text-transform:uppercase;letter-spacing:0.4px;}
.sector-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-bottom:12px;}
.sector-cell{background:rgb(16,21,31);border:1px solid rgb(44,54,74);border-radius:6px;padding:8px 4px;text-align:center;font-size:11px;color:rgb(148,163,184);}
.sector-cell.s-CRITICAL{background:rgb(127,29,29);border-color:rgb(248,113,113);color:rgb(254,226,226);font-weight:700;}
.sector-cell.s-HIGH{background:rgb(124,45,18);border-color:rgb(251,146,60);color:rgb(255,237,213);font-weight:700;}
.sector-cell.s-MODERATE{background:rgb(113,63,18);border-color:rgb(250,204,21);color:rgb(254,249,195);font-weight:700;}
table{width:100%;border-collapse:collapse;font-size:12px;}
th,td{padding:6px 5px;border-bottom:1px solid rgb(40,49,68);text-align:left;}
.empty-row{color:rgb(148,163,184);text-align:center;font-style:italic;}
.t-CRITICAL{color:rgb(248,113,113);font-weight:700;}
.t-HIGH{color:rgb(251,146,60);font-weight:700;}
.t-MODERATE{color:rgb(250,204,21);font-weight:700;}
.shake-WARN{color:rgb(248,113,113)!important;}
a.snap-link{color:rgb(96,165,250);text-decoration:none;font-weight:600;}
@media(max-width:960px){.wrap{grid-template-columns:1fr;}.stats{grid-template-columns:repeat(2,1fr);}}
</style>
</head>
<body>
<div class="wrap">
  <div>
    <div class="card">
      <div class="hdr">
        <h2>ErgeneCore · T3 Gemstone O1 Canli FOD Radar</h2>
        <span id="conn" class="conn conn-ok">CANLI</span>
      </div>
      <img id="stream" src="/stream.mjpg" alt="Canli Akis" onerror="setTimeout(()=>{this.src='/stream.mjpg?t='+Date.now()},700)">
    </div>
    <div class="card">
      <h3>Kalici Yakalama Gecmisi (Son Tespitler)</h3>
      <table>
        <thead><tr><th>Saat</th><th>ID</th><th>Sinif</th><th>Bolge</th><th>Risk</th><th>Sure</th><th>Kanit</th></tr></thead>
        <tbody id="events"></tbody>
      </table>
    </div>
  </div>
  <div>
    <div class="card">
      <div id="banner" class="banner CLEAR">PIST TEMIZ (CLEAR)</div>
      <div class="stats">
        <div class="stat"><span>Akis Hizi</span><b id="fps">0.0 FPS</b><small id="cap">Kapasite: -</small></div>
        <div class="stat"><span>Cikarim</span><b id="lat">0.0 ms</b><small>Toplam</small></div>
        <div class="stat"><span>C7x DSP</span><b id="c7x">-</b><small id="cores">-</small></div>
        <div class="stat"><span>Motor</span><b id="prov">-</b><small id="zoom">-</small></div>
        <div class="stat"><span>Kart IMU</span><b id="imu">Pasif</b><small id="imu_d">-</small></div>
      </div>
      <h3>3x3 Pist Bolge Haritasi</h3>
      <div class="sector-grid" id="sectors">
        <div class="sector-cell" id="sec-A1">A1 · SOL-UZAK</div>
        <div class="sector-cell" id="sec-A2">A2 · ORTA-UZAK</div>
        <div class="sector-cell" id="sec-A3">A3 · SAG-UZAK</div>
        <div class="sector-cell" id="sec-B1">B1 · SOL-ORTA</div>
        <div class="sector-cell" id="sec-B2">B2 · ORTA-ORTA</div>
        <div class="sector-cell" id="sec-B3">B3 · SAG-ORTA</div>
        <div class="sector-cell" id="sec-C1">C1 · SOL-YAKIN</div>
        <div class="sector-cell" id="sec-C2">C2 · ORTA-YAKIN</div>
        <div class="sector-cell" id="sec-C3">C3 · SAG-YAKIN</div>
      </div>
      <h3>Aktif Tespitler</h3>
      <table>
        <thead><tr><th>ID</th><th>Sinif</th><th>Bolge</th><th>Risk</th><th>Durum</th><th>Guven</th><th>Sure</th></tr></thead>
        <tbody id="rows"></tbody>
      </table>
    </div>
  </div>
</div>
<script>
const labels = {CLEAR:"PIST TEMIZ (CLEAR)",CAUTION_HIGH:"DIKKAT · YUKSEK RISK",CLOSED_CRITICAL:"ALARM · PIST KAPALI (KRITIK FOD)"};
const secNames = {"A1":"SOL-UZAK","A2":"ORTA-UZAK","A3":"SAG-UZAK","B1":"SOL-ORTA","B2":"ORTA-ORTA","B3":"SAG-ORTA","C1":"SOL-YAKIN","C2":"ORTA-YAKIN","C3":"SAG-YAKIN"};
const tierClass = {CRITICAL:"CRITICAL",HIGH:"HIGH",MODERATE:"MODERATE"};
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
let streamDown = false;
let lastFrame = -1;
async function poll(){
  const connEl = document.getElementById("conn");
  try{
    const r = await fetch("/api/status");
    if(!r.ok) throw new Error("http");
    const d = await r.json();
    connEl.textContent = "CANLI";
    connEl.className = "conn conn-ok";
    const curFrame = d.frame_idx || 0;
    if(streamDown || (lastFrame >= 0 && curFrame < lastFrame)){
      document.getElementById("stream").src = "/stream.mjpg?t=" + Date.now();
      streamDown = false;
    }
    lastFrame = curFrame;
    const b = document.getElementById("banner");
    const stKey = ["CLEAR","CAUTION_HIGH","CLOSED_CRITICAL"].includes(d.runway_status) ? d.runway_status : "CLEAR";
    b.className = "banner " + stKey;
    b.textContent = labels[d.runway_status] || d.runway_status || "CLEAR";
    document.getElementById("fps").textContent = (d.fps || 0).toFixed(1) + " FPS";
    document.getElementById("cap").textContent = "Kapasite: " + (d.npu_fps_cap || 0).toFixed(0) + " FPS";
    document.getElementById("lat").textContent = (d.latency_ms || 0).toFixed(1) + " ms";
    document.getElementById("c7x").textContent = d.c7x_ms > 0 ? d.c7x_ms.toFixed(2) + " ms" : "-";
    document.getElementById("cores").textContent = (d.active_cores || 0) > 0 ? (d.active_cores + " Cekirdek") : "CPU";
    document.getElementById("prov").textContent = d.provider || "-";
    document.getElementById("zoom").textContent = d.dual_zoom ? "ZOOM AKTIF" : "Tam Kare";
    const imu = d.imu || {};
    const imuEl = document.getElementById("imu");
    if(imu.available){
      imuEl.textContent = imu.shaking ? "SARSINTI!" : "SABIT";
      imuEl.className = imu.shaking ? "shake-WARN" : "";
      document.getElementById("imu_d").textContent = (imu.gyro_dps || 0).toFixed(1) + " deg/s";
    }else{
      imuEl.textContent = "Pasif";
      imuEl.className = "";
      document.getElementById("imu_d").textContent = "SPI yok";
    }
    const secMap = d.active_sectors || {};
    for(const code in secNames){
      const el = document.getElementById("sec-" + code);
      if(!el) continue;
      const tier = tierClass[secMap[code]] || "";
      el.className = "sector-cell" + (tier ? (" s-" + tier) : "");
      el.textContent = code + " · " + secNames[code] + (tier ? (" [" + tier + "]") : "");
    }
    const fodRows = d.confirmed_fod || [];
    document.getElementById("rows").innerHTML = fodRows.length ? fodRows.map(x => {
      const rt = tierClass[x.risk_tier] || "MODERATE";
      return "<tr><td>ID-" + esc(x.track_id) + "</td><td>" + esc(x.class_name) + "</td><td>" + esc(x.sector || "-") + "</td><td class='t-" + rt + "'>" + rt + "</td><td>" + esc(x.state) + "</td><td>" + Number(x.score || 0).toFixed(2) + "</td><td>" + Number(x.dwell_sec || 0).toFixed(1) + "s</td></tr>";
    }).join("") : "<tr><td colspan='7' class='empty-row'>Aktif FOD yok</td></tr>";
    const evRows = (d.recent_events || []).slice(0, 15);
    document.getElementById("events").innerHTML = evRows.length ? evRows.map(e => {
      const rt = tierClass[e.risk_tier] || "MODERATE";
      const snapOk = typeof e.snapshot_url === "string" && e.snapshot_url.startsWith("/snapshots/");
      const snapCell = snapOk ? ("<a class='snap-link' href='" + esc(e.snapshot_url) + "' target='_blank'>Kanit</a>") : "-";
      return "<tr><td>" + esc(e.time_str) + "</td><td>ID-" + esc(e.track_id) + "</td><td>" + esc(e.class_name) + "</td><td>" + esc(e.sector) + "</td><td class='t-" + rt + "'>" + rt + "</td><td>" + Number(e.dwell_sec || 0).toFixed(1) + "s</td><td>" + snapCell + "</td></tr>";
    }).join("") : "<tr><td colspan='7' class='empty-row'>Henuz kayitli olay yok</td></tr>";
  }catch(e){
    streamDown = true;
    connEl.textContent = "BAGLANTI KESILDI";
    connEl.className = "conn conn-err";
  }
}
setInterval(poll, 400);
poll();
</script>
</body>
</html>
"""


class AsyncSnapshotWriter:
    def __init__(self, snapshot_dir, max_snapshots, rec_lock):
        self._dir = Path(snapshot_dir)
        self._max_snapshots = max(1, int(max_snapshots))
        self._rec_lock = rec_lock
        self._params = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
        self._queue = queue.Queue(maxsize=4)
        self._stopped = False
        try:
            existing = sorted(self._dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
        except OSError:
            existing = []
        self._saved_files = collections.deque(existing)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, fpath, frame_copy, rec, snapshot_url):
        if self._stopped:
            return False
        try:
            self._queue.put_nowait((fpath, frame_copy, rec, snapshot_url))
            return True
        except queue.Full:
            return False

    def _loop(self):
        while not self._stopped:
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            fpath, frm, rec, snapshot_url = item
            try:
                ok_save = cv2.imwrite(str(fpath), frm, self._params)
                if ok_save:
                    with self._rec_lock:
                        rec["snapshot_url"] = snapshot_url
                    self._saved_files.append(fpath)
                    while len(self._saved_files) > self._max_snapshots:
                        oldest = self._saved_files.popleft()
                        try:
                            oldest.unlink(missing_ok=True)
                        except OSError:
                            pass
            except (OSError, cv2.error):
                pass

    def stop(self):
        if self._stopped:
            return
        self._stopped = True
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=1.5)


class IncidentManager:
    def __init__(self, snapshot_dir="/tmp/ergene-fod-snapshots", max_events=50, max_snapshots=20):
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self.max_events = int(max_events)
        self.max_snapshots = int(max_snapshots)
        self.max_tracks = max(200, self.max_events * 4)
        self.events = collections.deque(maxlen=self.max_events)
        self.by_track = collections.OrderedDict()
        self.next_event_id = 1
        self._rec_lock = threading.Lock()
        self._snap_writer = None
        if self.snapshot_dir is not None:
            try:
                self.snapshot_dir.mkdir(parents=True, exist_ok=True)
                self._snap_writer = AsyncSnapshotWriter(self.snapshot_dir, self.max_snapshots, self._rec_lock)
            except OSError:
                self.snapshot_dir = None

    def update(self, confirmed_tracks, classes, frame_wh, frame, imu_shaking=False):
        active_sectors = {}
        telemetry_list = []
        tier_rank = {"CRITICAL": 3, "HIGH": 2, "MODERATE": 1}

        for trk in confirmed_tracks:
            tid = int(trk["track_id"])
            cname = classes[trk["class_id"]]
            tier = get_risk_tier(cname)
            sec_code, sec_label, _ = compute_sector(trk["box"], frame_wh)
            prev_tier = active_sectors.get(sec_code)
            if prev_tier is None or tier_rank[tier] > tier_rank[prev_tier]:
                active_sectors[sec_code] = tier

            with self._rec_lock:
                rec = self.by_track.get(tid)
                if rec is None:
                    rec = {
                        "event_id": self.next_event_id,
                        "track_id": tid,
                        "time_str": time.strftime("%H:%M:%S"),
                        "class_name": cname,
                        "risk_tier": tier,
                        "sector": f"{sec_code} ({sec_label})",
                        "sector_code": sec_code,
                        "score": round(float(trk["score"]), 3),
                        "dwell_sec": float(trk["dwell_sec"]),
                        "state": trk["state"],
                        "snapshot_url": None,
                    }
                    self.next_event_id += 1
                    self.by_track[tid] = rec
                    while len(self.by_track) > self.max_tracks:
                        self.by_track.popitem(last=False)
                    self.events.appendleft(rec)
                else:
                    rec["class_name"] = cname
                    rec["risk_tier"] = tier
                    rec["sector"] = f"{sec_code} ({sec_label})"
                    rec["sector_code"] = sec_code
                    rec["score"] = round(float(trk["score"]), 3)
                    rec["dwell_sec"] = float(trk["dwell_sec"])
                    rec["state"] = trk["state"]
                    self.by_track.move_to_end(tid)

            if (
                self._snap_writer is not None
                and tier in ("CRITICAL", "HIGH")
                and trk["state"] == "STATIONARY"
                and not imu_shaking
                and not trk.get("snapshot_saved")
            ):
                fname = f"fod_id{tid}_{int(time.time())}.jpg"
                fpath = self.snapshot_dir / fname
                if self._snap_writer.submit(fpath, frame.copy(), rec, f"/snapshots/{fname}"):
                    trk["snapshot_saved"] = True

            telemetry_list.append(
                {
                    "track_id": tid,
                    "class_name": cname,
                    "risk_tier": tier,
                    "sector": f"{sec_code} ({sec_label})",
                    "sector_code": sec_code,
                    "state": trk["state"],
                    "score": round(float(trk["score"]), 3),
                    "dwell_sec": float(trk["dwell_sec"]),
                }
            )

        return telemetry_list, active_sectors

    def snapshot_events(self):
        with self._rec_lock:
            return [dict(e) for e in self.events]

    def stop(self):
        if self._snap_writer is not None:
            self._snap_writer.stop()


class AsyncJpegEncoder:
    def __init__(self, web_state, quality=80):
        self._state = web_state
        self._params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        self._cond = threading.Condition()
        self._pending_frame = None
        self._pending_idx = -1
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, frame, frame_idx):
        with self._cond:
            self._pending_frame = frame
            self._pending_idx = frame_idx
            self._cond.notify()

    def _loop(self):
        last_encoded = -1
        while not self._stopped:
            with self._cond:
                while not self._stopped and self._pending_idx == last_encoded:
                    self._cond.wait(timeout=0.2)
                if self._stopped:
                    break
                frm = self._pending_frame
                idx = self._pending_idx
                self._pending_frame = None
            if frm is None:
                continue
            last_encoded = idx
            ok_jpg, jpg_buf = cv2.imencode(".jpg", frm, self._params)
            if ok_jpg:
                jpg_bytes = jpg_buf.tobytes()
                with self._state["cond"]:
                    self._state["jpeg"] = jpg_bytes
                    self._state["jpeg_idx"] = idx
                    self._state["cond"].notify_all()

    def stop(self):
        with self._cond:
            self._stopped = True
            self._pending_frame = None
            self._cond.notify_all()
        self._thread.join(timeout=1.0)


class UdpTelemetryEmitter:
    """Non-blocking UDP-JSON telemetry emitter for ground-control / runway sweeper integration."""

    def __init__(self, target_spec):
        self.enabled = False
        self.host = None
        self.port = None
        self._sock = None
        if not target_spec:
            return
        spec = str(target_spec).strip()
        if ":" not in spec:
            raise ValueError(f"Gecersiz --udp-json adresi (host:port beklenir): {spec}")
        host, port_s = spec.rsplit(":", 1)
        self.host = host.strip() or "127.0.0.1"
        self.port = int(port_s)
        if not (1 <= self.port <= 65535):
            raise ValueError(f"Gecersiz UDP portu: {self.port}")
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self.enabled = True
        print(f"UDP-JSON telemetri aktif: udp://{self.host}:{self.port}")

    def emit(self, payload):
        if not self.enabled or self._sock is None:
            return False
        try:
            data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._sock.sendto(data, (self.host, self.port))
            return True
        except OSError:
            return False

    def close(self):
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self.enabled = False


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    block_on_close = False


def start_web_server(port, state):
    _sock_errors = (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError)

    class RadarHandler(BaseHTTPRequestHandler):
        timeout = 3.0

        def log_message(self, format, *args):
            return

        def _send_bytes(self, code, content_type, body, cache_control=None):
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                if cache_control:
                    self.send_header("Cache-Control", cache_control)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except _sock_errors:
                pass

        def do_GET(self):
            req_path = self.path.split("?", 1)[0]
            if req_path == "/" or req_path == "/index.html":
                self._send_bytes(200, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8"))
                return

            if req_path == "/api/status":
                with state["lock"]:
                    payload = json.dumps(state["status"], ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", payload, cache_control="no-store")
                return

            if req_path == "/api/events":
                with state["lock"]:
                    payload = json.dumps(state["events"], ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", payload, cache_control="no-store")
                return

            if req_path == "/api/calibrate_bg":
                cal = state.get("bg_calibrator")
                query = self.path.split("?", 1)[1] if "?" in self.path else ""
                params = {}
                for part in query.split("&"):
                    if "=" in part:
                        k, v = part.split("=", 1)
                        params[k] = v
                if cal is not None:
                    if params.get("action") == "clear":
                        cal.clear()
                    elif "sec" in params:
                        try:
                            cal.start(float(params["sec"]))
                        except ValueError:
                            pass
                    snap = cal.snapshot()
                else:
                    snap = {"calibrating": False, "remaining_sec": 0.0, "masked_zones": 0, "suppressed_total": 0}
                payload = json.dumps(snap, ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", payload, cache_control="no-store")
                return

            if req_path.startswith("/snapshots/"):
                fname = req_path[len("/snapshots/"):]
                snap_dir = state.get("snapshot_dir")
                if snap_dir and fname == Path(fname).name and fname.endswith(".jpg"):
                    fpath = Path(snap_dir) / fname
                    if fpath.is_file():
                        data = fpath.read_bytes()
                        self._send_bytes(200, "image/jpeg", data, cache_control="no-store")
                        return
                try:
                    self.send_response(404)
                    self.end_headers()
                except _sock_errors:
                    pass
                return

            if req_path == "/stream.mjpg":
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                except _sock_errors:
                    return
                with state["cond"]:
                    state["stream_clients"] += 1
                try:
                    last_idx = -1
                    while state["running"]:
                        with state["cond"]:
                            while state["running"] and state["jpeg_idx"] == last_idx:
                                state["cond"].wait(timeout=0.3)
                            if not state["running"]:
                                break
                            jpg = state["jpeg"]
                            cur_idx = state["jpeg_idx"]
                        if jpg is not None and cur_idx != last_idx:
                            last_idx = cur_idx
                            header = (
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode("ascii")
                                + b"\r\n\r\n"
                            )
                            self.wfile.write(header)
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                except _sock_errors:
                    return
                finally:
                    with state["cond"]:
                        state["stream_clients"] = max(0, state["stream_clients"] - 1)
                return

            try:
                self.send_response(404)
                self.end_headers()
            except _sock_errors:
                pass

    server = ThreadedHTTPServer(("0.0.0.0", int(port)), RadarHandler)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"Canli FOD Web Radar aktif: http://0.0.0.0:{actual_port}")
    return server, actual_port
