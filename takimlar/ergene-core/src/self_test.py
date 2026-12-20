#!/usr/bin/env python3
import argparse
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
TAKIM_DIR = SRC_DIR.parent
REPO_ROOT = TAKIM_DIR.parent.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT / "olcum") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "olcum"))

import calistir
import camera
import engine
import infer
import tracker
import web_radar


def test_repo_kontrol():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "olcum" / "kontrol.py"), "--takim", TAKIM_DIR.name],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"kontrol.py basarisiz:\n{proc.stdout}\n{proc.stderr}"
    assert "uygun" in proc.stdout, proc.stdout
    print("[PASS] kontrol.py (0 hata / 0 uyari)")


def test_engine_preprocess_and_decode():
    buf = engine.PreprocessBuffer((416, 416))
    for h, w in ((480, 640), (720, 1280), (400, 400), (416, 416), (360, 640)):
        img = np.random.RandomState(h * 1000 + w).randint(0, 255, (h, w, 3), dtype=np.uint8)
        t_ref, s_ref, o_ref = engine.preprocess_corner(img, (416, 416), "NCHW", np.uint8, enhance_lowlight=False)
        t_buf, s_buf, o_buf = engine.preprocess_corner(
            img, (416, 416), "NCHW", np.uint8, enhance_lowlight=False, scratch_canvas=buf
        )
        assert s_ref == s_buf and o_ref == o_buf
        assert t_buf.flags["C_CONTIGUOUS"]
        assert np.array_equal(t_ref, t_buf), f"PreprocessBuffer bit-eslesme hatasi: {(h, w)}"

    dark_orig = np.full((720, 1280, 3), 25, dtype=np.uint8)
    dark_copy = dark_orig.copy()
    t_dark, _, _ = engine.preprocess_corner(
        dark_orig, (416, 416), "NCHW", np.uint8, enhance_lowlight=True, scratch_canvas=buf
    )
    assert np.array_equal(dark_orig, dark_copy), "Girdi goruntusu degistirilmemeli"
    assert float(t_dark[0, :, :200, :200].mean()) > 45.0, "Karanlik kare LUT ile aydinlatilmali"

    dets = np.array([[[10.0, 20.0, 100.0, 120.0, 0.90], [0.0, 0.0, 10.0, 10.0, 0.05], [np.nan, 1.0, 2.0, 3.0, 0.99]]], dtype=np.float32)
    lbls = np.array([[3, 99, 2]], dtype=np.int64)
    bx, sc, cid = engine.decode_outputs([dets, lbls], 0.5, (800, 600), 31, conf_threshold=0.20)
    assert len(bx) == 1 and int(cid[0]) == 3 and abs(float(sc[0]) - 0.90) < 1e-5
    bx0, sc0, cid0 = engine.decode_outputs([dets, lbls], 0.5, (800, 600), 31, conf_threshold=0.95)
    assert len(bx0) == 0 and len(sc0) == 0 and len(cid0) == 0

    mb, ms, mc = engine.merge_foveated_detections(
        (np.array([[200.0, 200.0, 260.0, 260.0]], np.float32), np.array([0.55], np.float32), np.array([3], np.int64)),
        (np.array([[40.0, 40.0, 100.0, 100.0]], np.float32), np.array([0.84], np.float32), np.array([23], np.int64)),
        (160, 160, 400, 400),
        (1280, 720),
        conf_threshold=0.20,
        iou_threshold=0.55,
    )
    assert len(mb) == 1 and int(mc[0]) == 23, "Ayni cisme farkli sinif cift kutusu bastirilmali"

    sb, ss, sc = engine.suppress_live_overlaps(
        np.array([[100.0, 100.0, 320.0, 150.0], [180.0, 102.0, 315.0, 148.0], [500.0, 300.0, 560.0, 340.0]], np.float32),
        np.array([0.82, 0.49, 0.77], np.float32),
        np.array([7, 21, 3], np.int64),
    )
    assert len(sb) == 2 and list(map(int, sc)) == [7, 3], "Uzun parcadaki ikincil kutu elenmeli, ayri nesneler korunmali"
    print("[PASS] engine.py PreprocessBuffer bit-esitligi, post-resize LUT ve fast decode")


def test_infer_env_and_fault_isolation():
    with tempfile.TemporaryDirectory(prefix="ergene_env_test_") as td:
        env_path = Path(td) / "mock-t3-env"
        env_path.write_text("export LD_LIBRARY_PATH=/opt/edgeai-tidl-mock/lib\nexport PYTHONPATH=/opt/edgeai-tidl-mock/py\n", encoding="utf-8")

        calls = []

        def fake_exec(exe, argv, env_dict):
            calls.append((exe, argv, env_dict))

        assert not infer._bootstrap_edgeai_env(
            argv=["infer.py", "--cpu-only"], env={"LD_LIBRARY_PATH": ""}, env_file=str(env_path), exec_fn=fake_exec
        )
        assert not infer._bootstrap_edgeai_env(
            argv=["infer.py", "--no-delegate"], env={"LD_LIBRARY_PATH": ""}, env_file=str(env_path), exec_fn=fake_exec
        )
        assert not infer._bootstrap_edgeai_env(
            argv=["infer.py"], env={"ERG_ENV_BOOTSTRAPPED": "1", "LD_LIBRARY_PATH": ""}, env_file=str(env_path), exec_fn=fake_exec
        )
        assert not infer._bootstrap_edgeai_env(
            argv=["infer.py"], env={"LD_LIBRARY_PATH": "/usr/lib/tidl"}, env_file=str(env_path), exec_fn=fake_exec
        )
        if infer.platform.system() == "Linux":
            assert infer._bootstrap_edgeai_env(
                argv=["infer.py", "--camera", "auto"], env={"LD_LIBRARY_PATH": "/usr/lib"}, env_file=str(env_path), exec_fn=fake_exec
            )
            assert len(calls) == 1 and calls[0][2].get("ERG_ENV_BOOTSTRAPPED") == "1"
            assert "edgeai-tidl-mock" in calls[0][2].get("LD_LIBRARY_PATH", "")

        assert infer._aggregate_c7x_ms((10.0, 12.5), True) == 12.5
        assert infer._aggregate_c7x_ms((10.0, 12.5), False) == 22.5
        assert infer._aggregate_c7x_ms((None, None), True) is None

        zt = infer._SmartZoomTracker(hold_frames=3, ema_alpha=0.3, deadband_px=10)
        r0, l0 = zt.next_crop(1280, 720, (416, 416), [(np.array([100.0, 100.0, 160.0, 160.0]), 0.8)])
        r1, l1 = zt.next_crop(1280, 720, (416, 416), [])
        assert l0 == "Dinamik Hedef" and l1 == "Dinamik Hedef" and r1 == r0
        assert (r1[2] - r1[0]) >= 416 and (r1[3] - r1[1]) >= 416

        vid_path = Path(td) / "mock_cam.mp4"
        vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
        frm = np.full((720, 1280, 3), 90, dtype=np.uint8)
        for _ in range(8):
            vw.write(frm)
        vw.release()

        class _IO:
            def __init__(self, name, shape, typ):
                self.name = name
                self.shape = shape
                self.type = typ

        class _MockSess:
            def __init__(self, fail=False):
                self._fail = fail

            def get_inputs(self):
                return [_IO("input", [1, 3, 416, 416], "tensor(uint8)")]

            def get_outputs(self):
                return [_IO("dets", [1, 1, 5], "tensor(float)"), _IO("labels", [1, 1], "tensor(int64)")]

            def get_TI_benchmark_data(self):
                return {"ts:subgraph_0_proc_start": 1000, "ts:subgraph_0_proc_end": 10001000}

            def run(self, out_names, feed):
                if self._fail:
                    raise RuntimeError("mock c7x_2 ipc fault")
                dets = np.array([[[150.0, 120.0, 220.0, 190.0, 0.88]]], dtype=np.float32)
                lbls = np.array([[3]], dtype=np.int64)
                return [dets, lbls]

        orig_pool = infer.build_session_pool
        try:
            infer.build_session_pool = lambda *a, **kw: ([_MockSess(False), _MockSess(True)], "TIDLExecutionProvider")
            infer.run_camera_demo(
                camera_src=str(vid_path),
                model_path="unused.onnx",
                classes_file=str(TAKIM_DIR / "model" / "siniflar.txt"),
                use_tidl=True,
                conf_th=0.30,
                min_hits=2,
                max_frames=6,
                dual_zoom="auto",
                snapshot_dir=None,
            )
        finally:
            infer.build_session_pool = orig_pool
    print("[PASS] infer.py _bootstrap_edgeai_env, _aggregate_c7x_ms ve c7x_2 hata izolasyonu")


def test_camera_thread_safe_stop():
    assert camera._decode_fourcc(cv2.VideoWriter_fourcc(*"MJPG")) == "MJPG"
    assert camera._decode_fourcc(0) == "AUTO"

    read_entered = threading.Event()
    unblock_read = threading.Event()

    class BlockingMockCap:
        def __init__(self):
            self.released = False
            self.released_while_blocking = False

        def read(self):
            read_entered.set()
            unblock_read.wait(timeout=2.0)
            return False, None

        def release(self):
            if not unblock_read.is_set():
                self.released_while_blocking = True
            self.released = True

    mock_cap = BlockingMockCap()
    reader = camera.LatestCameraReader(mock_cap, reopen_source=None)
    assert read_entered.wait(timeout=1.5)
    t_stop = threading.Thread(target=reader.stop, daemon=True)
    t_stop.start()
    time.sleep(0.08)
    assert not mock_cap.released, "Bloklu read() bitmeden cap.release() cagrilmamali"
    assert not mock_cap.released_while_blocking
    unblock_read.set()
    t_stop.join(timeout=3.0)
    assert not t_stop.is_alive()
    assert mock_cap.released, "Arka plan thread cikisinda cap.release() cagrilmali"
    print("[PASS] camera.py LatestCameraReader thread-safe stop()")


def test_tracker_contracts():
    assert tracker.compute_sector([590, 50, 690, 150], (1280, 720))[:2] == ("A2", "ORTA-UZAK")
    assert tracker.compute_sector([50, 550, 200, 680], (1280, 720))[:2] == ("C1", "SOL-YAKIN")

    trk_empty = tracker.FODTracker(high_thresh=0.30, min_hits=3)
    out0 = trk_empty.update(np.array([[10, 10, 50, 50]], np.float32), np.array([0.80], np.float32), np.array([3], np.int64), now=1.0)
    assert len(out0) == 0
    for k in range(2, 7):
        out_k = trk_empty.update(np.empty((0, 4), np.float32), np.empty((0,), np.float32), np.empty((0,), np.int64), now=1.0 + k * 0.05)
        assert len(out_k) == 0

    trk = tracker.FODTracker(high_thresh=0.30, min_hits=3)
    seq = [
        ([500, 300, 560, 360], 0.85, 3),
        ([502, 301, 561, 361], 0.82, 23),
        ([501, 300, 560, 360], 0.88, 3),
        ([500, 300, 560, 360], 0.84, 23),
    ]
    res = []
    for i, (b, s, c) in enumerate(seq):
        res = trk.update(
            np.array([b], np.float32), np.array([s], np.float32), np.array([c], np.int64),
            now=10.0 + i * 0.05, frame_wh=(1280, 720), imu_shaking=False
        )
    assert len(res) == 1 and res[0]["track_id"] == 1

    res_shake = trk.update(
        np.array([[560, 300, 620, 360]], np.float32), np.array([0.85], np.float32), np.array([3], np.int64),
        now=10.25, frame_wh=(1280, 720), imu_shaking=True
    )
    assert len(res_shake) == 1 and res_shake[0]["state"] == "STATIONARY"

    if "high_hits" in res[0]:
        trk_ghost = tracker.FODTracker(high_thresh=0.30, min_hits=3)
        trk_ghost.update(np.array([[100, 100, 140, 140]], np.float32), np.array([0.32], np.float32), np.array([3], np.int64), now=1.0)
        trk_ghost.update(np.array([[100, 100, 140, 140]], np.float32), np.array([0.15], np.float32), np.array([3], np.int64), now=1.1)
        g_out = trk_ghost.update(np.array([[100, 100, 140, 140]], np.float32), np.array([0.15], np.float32), np.array([3], np.int64), now=1.2)
        assert len(g_out) == 0, "Aday iz yalniz 1 high + 2 low ile onaylanmamali"

        trk_sm = tracker.FODTracker(high_thresh=0.30, min_hits=3)
        for i in range(4):
            dx = 2 if (i % 2 == 1) else 0
            cid = 23 if (i % 2 == 1) else 3
            out_sm = trk_sm.update(
                np.array([[300 + dx, 300 + dx, 316 + dx, 316 + dx]], np.float32),
                np.array([0.75], np.float32),
                np.array([cid], np.int64),
                now=20.0 + i * 0.04,
            )
        assert len(out_sm) == 1 and out_sm[0]["track_id"] == 1

        # 6-frame dropout survival (max_age=12) + 1.25x class hysteresis + UnknownFOD (-1) upgrade
        trk_stab = tracker.FODTracker(high_thresh=0.30, min_hits=2)
        for i in range(3):
            out_st = trk_stab.update(
                np.array([[400, 400, 424, 424]], np.float32),
                np.array([0.80], np.float32),
                np.array([3], np.int64),
                now=30.0 + i * 0.04,
            )
        assert len(out_st) == 1 and out_st[0]["class_id"] == 3
        for gap in range(6):
            out_gap = trk_stab.update(
                np.empty((0, 4), np.float32), np.empty((0,), np.float32), np.empty((0,), np.int64),
                now=30.12 + gap * 0.04,
            )
        assert len(out_gap) == 1 and out_gap[0]["track_id"] == 1
        # UnknownFOD (-1) track must immediately promote when a real class arrives
        trk_unk = tracker.FODTracker(high_thresh=0.30, min_hits=2)
        for i in range(2):
            trk_unk.update(np.array([[200, 200, 230, 230]], np.float32), np.array([0.75], np.float32), np.array([-1], np.int64), now=40.0 + i * 0.04)
        out_unk = trk_unk.update(np.array([[200, 200, 230, 230]], np.float32), np.array([0.70], np.float32), np.array([3], np.int64), now=40.08)
        assert len(out_unk) == 1 and out_unk[0]["class_id"] == 3
        print("[PASS] tracker.py (+ A1 saha kararliligi kontrolleri)")
    else:
        print("[PASS] tracker.py temel kontrolleri (A1 win-opt merge bekleniyor)")


def test_web_radar_http_and_shutdown():
    classes = engine.load_classes(TAKIM_DIR / "model" / "siniflar.txt")
    threads_before = threading.active_count()
    with tempfile.TemporaryDirectory(prefix="ergene_web_test_") as td:
        inc = web_radar.IncidentManager(snapshot_dir=td, max_events=10, max_snapshots=5)
        frame = np.full((240, 320, 3), 50, dtype=np.uint8)
        trks = [{"track_id": 1, "class_id": 3, "box": np.array([80, 60, 140, 120], np.float32), "score": 0.92, "dwell_sec": 0.5, "state": "STATIONARY", "snapshot_saved": False}]
        tele, sec = inc.update(trks, classes, (320, 240), frame, imu_shaking=False)
        for _ in range(40):
            evs = inc.snapshot_events()
            if evs and evs[0].get("snapshot_url"):
                break
            time.sleep(0.02)
        snap_url = evs[0].get("snapshot_url")
        assert snap_url, "Snapshot URL uretilmedi"

        lock = threading.Lock()
        state = {
            "lock": lock,
            "cond": threading.Condition(lock),
            "running": True,
            "stream_clients": 0,
            "jpeg": None,
            "jpeg_idx": -1,
            "snapshot_dir": td,
            "events": evs,
            "status": {
                "provider": "TEST",
                "fps": 30.0,
                "npu_fps_cap": 100.0,
                "latency_ms": 10.0,
                "c7x_ms": 0.0,
                "active_cores": 0,
                "dual_zoom": False,
                "imu": {"available": False, "shaking": False, "gyro_dps": 0.0, "accel_delta_g": 0.0},
                "runway_status": "CLOSED_CRITICAL",
                "frame_idx": 1,
                "active_sectors": sec,
                "confirmed_fod": tele,
                "recent_events": evs,
            },
        }
        srv, port = web_radar.start_web_server(0, state)
        try:
            for route in ("/", "/api/status", "/api/events", snap_url):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                conn.request("GET", route)
                resp = conn.getresponse()
                body = resp.read()
                conn.close()
                assert resp.status == 200 and len(body) > 0, (route, resp.status)
        finally:
            with state["cond"]:
                state["running"] = False
                state["cond"].notify_all()
            srv.shutdown()
            srv.server_close()
            if hasattr(inc, "stop"):
                inc.stop()

        deadline = time.monotonic() + 1.0
        while threading.active_count() > threads_before and time.monotonic() < deadline:
            time.sleep(0.02)
        assert threading.active_count() <= threads_before, "Thread sizintisi tespit edildi"
        if "const esc" in web_radar.DASHBOARD_HTML:
            print("[PASS] web_radar.py HTTP 200, XSS korumasi ve temiz kapanis")
        else:
            print("[PASS] web_radar.py HTTP 200 ve temiz kapanis (A3 win-opt merge bekleniyor)")


def test_bg_calibrator_and_udp():
    import json
    import socket

    cal = tracker.StaticBackgroundCalibrator(duration_sec=2.0, iou_thresh=0.45, min_hits=3, score_margin=0.12)
    ghost = np.array([[100.0, 100.0, 140.0, 140.0]], dtype=np.float32)
    for dt in (0.0, 0.4, 0.8, 1.2):
        b, s, c, sup = cal.filter_detections(ghost, np.array([0.42], dtype=np.float32), np.array([3], dtype=np.int64), now=10.0 + dt)
        assert len(b) == 0 and sup == 1
    # Kalibrasyon bitince ayni hayalet bastirilmali, yeni FOD gecmeli
    both_b = np.array([[101.0, 99.0, 141.0, 139.0], [260.0, 220.0, 290.0, 250.0]], dtype=np.float32)
    both_s = np.array([0.45, 0.61], dtype=np.float32)
    both_c = np.array([3, 5], dtype=np.int64)
    fb, fs, fc, sup = cal.filter_detections(both_b, both_s, both_c, now=12.5)
    assert cal.mask_count == 1 and sup == 1 and len(fb) == 1 and int(fc[0]) == 5

    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1.0)
    port = rx.getsockname()[1]
    tx = infer.UdpTelemetrySender(f"127.0.0.1:{port}")
    try:
        assert tx.send({"runway_status": "CLEAR", "fod_count": 0}) is True
        raw, _ = rx.recvfrom(4096)
        msg = json.loads(raw.decode("utf-8"))
        assert msg["runway_status"] == "CLEAR" and msg["fod_count"] == 0
    finally:
        tx.close()
        rx.close()
    print("[PASS] StaticBackgroundCalibrator ve UdpTelemetrySender")


def test_eval_script():
    with tempfile.TemporaryDirectory(prefix="ergene_eval_chk_") as td:
        env = dict(os.environ)
        env["CIKTI_DIZINI"] = td
        t0 = time.perf_counter()
        proc = subprocess.run(
            ["bash", str(TAKIM_DIR / "degerlendir.sh")],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        wall = time.perf_counter() - t0
        assert proc.returncode == 0, f"degerlendir.sh basarisiz:\n{proc.stdout}\n{proc.stderr}"
        veri = calistir.sonucu_dogrula(Path(td) / "sonuc.json")
        assert veri["ornek_sayisi"] == 300
        assert veri["metrik_degeri"] >= 0.6240, veri
        print(
            f"[PASS] degerlendir.sh (sure={wall:.2f}s): mAP@0.5={veri['metrik_degeri']}, "
            f"fps={veri.get('fps')}, ort={veri.get('gecikme_ort_ms')}ms, p95={veri.get('gecikme_p95_ms')}ms"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-eval", action="store_true")
    args = parser.parse_args()

    test_repo_kontrol()
    test_engine_preprocess_and_decode()
    test_infer_env_and_fault_isolation()
    test_camera_thread_safe_stop()
    test_tracker_contracts()
    test_bg_calibrator_and_udp()
    test_web_radar_http_and_shutdown()
    if args.with_eval:
        test_eval_script()


if __name__ == "__main__":
    main()
