import argparse
import gc
import json
import os
import platform
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _bootstrap_edgeai_env(argv=None, env=None, env_file="/opt/t3-edgeai-env", exec_fn=None):
    argv_list = list(sys.argv if argv is None else argv)
    env_map = os.environ if env is None else env
    if platform.system() != "Linux":
        return False
    if env_map.get("ERG_ENV_BOOTSTRAPPED"):
        return False
    if "--cpu-only" in argv_list or "--no-delegate" in argv_list:
        return False
    ld_cur = env_map.get("LD_LIBRARY_PATH", "")
    if "edgeai" in ld_cur.lower() or "tidl" in ld_cur.lower():
        return False
    if not Path(env_file).is_file():
        return False
    try:
        proc = subprocess.run(
            ["bash", "-c", f"source {shlex.quote(str(env_file))} >/dev/null 2>&1 && env -0"],
            capture_output=True,
            timeout=5,
        )
    except Exception:
        return False
    if proc.returncode != 0 or not proc.stdout:
        return False
    new_env = dict(env_map)
    for entry in proc.stdout.split(b"\x00"):
        if b"=" not in entry:
            continue
        k, v = entry.split(b"=", 1)
        new_env[k.decode("utf-8", errors="replace")] = v.decode("utf-8", errors="replace")
    new_env["ERG_ENV_BOOTSTRAPPED"] = "1"
    changed = (
        new_env.get("LD_LIBRARY_PATH", "") != env_map.get("LD_LIBRARY_PATH", "")
        or new_env.get("PYTHONPATH", "") != env_map.get("PYTHONPATH", "")
    )
    if not changed:
        return False
    launcher = os.execvpe if exec_fn is None else exec_fn
    launcher(sys.executable, [sys.executable] + argv_list, new_env)
    return True


if __name__ == "__main__":
    _bootstrap_edgeai_env()

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import cv2
import numpy as np

from camera import LatestCameraReader, _tune_v4l2_uvc, _v4l2_device_index, open_video_source
from engine import (
    HAS_PYCOCO,
    LOWLIGHT_LUT,
    PreprocessBuffer,
    _build_yolox_grids,
    _decode_multiscale_heads,
    _run_single_infer,
    _sigmoid,
    _warmup_session,
    apply_lowlight_lut,
    build_session,
    build_session_pool,
    compute_iou_matrix,
    compute_zoom_crop,
    configure_runtime_threads,
    decode_outputs,
    evaluate_coco_map,
    evaluate_coco_map_numpy,
    extract_ti_c7x_ms,
    fast_nms,
    load_classes,
    merge_foveated_detections,
    parse_input_spec,
    prepare_frame,
    preprocess_corner,
    run_benchmark,
)
from tracker import (
    CRITICAL_CLASSES,
    HIGH_CLASSES,
    FODTracker,
    ICM20948Monitor,
    StaticBackgroundCalibrator,
    box_center,
    compute_iou_xyxy,
    compute_runway_status,
    compute_sector,
    get_risk_tier,
    risk_color,
)
from web_radar import (
    DASHBOARD_HTML,
    AsyncJpegEncoder,
    IncidentManager,
    ThreadedHTTPServer,
    start_web_server,
)


def _aggregate_c7x_ms(c7x_vals, parallel_dual):
    vals = [v for v in c7x_vals if v is not None]
    if not vals:
        return None
    return max(vals) if parallel_dual else sum(vals)


class UdpTelemetrySender:
    """Non-blocking UDP JSON telemetry broadcaster for runway control / sweeper."""

    def __init__(self, target_spec):
        self.target = None
        self._sock = None
        if not target_spec:
            return
        host, sep, port_str = str(target_spec).rpartition(":")
        if not sep or not host:
            raise ValueError(f"Gecersiz --udp-json hedefi (ip:port beklenir): {target_spec}")
        port = int(port_str)
        if not (1 <= port <= 65535):
            raise ValueError(f"Gecersiz UDP port: {port}")
        self.target = (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)

    def send(self, payload):
        if self._sock is None or self.target is None:
            return False
        try:
            data = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            self._sock.sendto(data, self.target)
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


def run_camera_demo(
    camera_src,
    model_path,
    classes_file,
    use_tidl=True,
    artifacts_dir=None,
    conf_th=0.30,
    min_hits=3,
    enhance_lowlight=False,
    save_video=None,
    display=False,
    max_frames=None,
    web_port=0,
    cores="auto",
    dual_zoom="auto",
    snapshot_dir="/tmp/ergene-fod-snapshots",
    cam_width=640,
    cam_height=480,
    cam_fourcc="auto",
    calibrate_bg_sec=0.0,
    udp_json=None,
):
    classes = load_classes(classes_file)
    num_classes = len(classes)

    sessions, active_provider = build_session_pool(
        model_path, use_tidl=use_tidl, artifacts_dir=artifacts_dir, cores=cores
    )
    sess0 = sessions[0]
    sess1 = sessions[1] if len(sessions) >= 2 else None
    active_cores = len(sessions) if active_provider == "TIDLExecutionProvider" else 0
    in0 = sess0.get_inputs()[0]
    input_name, target_hw, layout, dtype = parse_input_spec(in0)
    output_names0 = [o.name for o in sess0.get_outputs()]
    in1_name = sess1.get_inputs()[0].name if sess1 is not None else None
    output_names1 = [o.name for o in sess1.get_outputs()] if sess1 is not None else None

    cap, resolved_cam = open_video_source(
        camera_src, cam_width=cam_width, cam_height=cam_height, cam_fourcc=cam_fourcc
    )
    if cap is None:
        in0 = None
        sess1 = None
        sess0 = None
        sessions.clear()
        gc.collect()
        raise RuntimeError(f"Kamera/video acilamadi: {camera_src}")
    print(f"Kamera acildi: {resolved_cam}")

    low_thresh = max(0.12, float(conf_th) * 0.45)
    tracker = FODTracker(high_thresh=conf_th, low_thresh=low_thresh, alpha=0.65, min_hits=min_hits, max_age=5)
    incidents = IncidentManager(snapshot_dir=snapshot_dir, max_events=50, max_snapshots=20)
    imu_monitor = ICM20948Monitor()

    writer = None
    fps_out = 30.0
    if save_video:
        Path(save_video).parent.mkdir(parents=True, exist_ok=True)
        fps_out = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps_out <= 0.0 or fps_out > 120.0:
            fps_out = 30.0

    dz_mode = str(dual_zoom).lower()
    use_zoom = (dz_mode == "on") or (dz_mode == "auto" and sess1 is not None)
    zoom_executor = ThreadPoolExecutor(max_workers=1) if (use_zoom and sess1 is not None) else None
    display_infer_exec = ThreadPoolExecutor(max_workers=1) if display else None
    zoom_disabled = False
    zoom_errors = 0

    provider_tag = "TIDL 2xC7x" if active_cores >= 2 else ("TIDL C7x" if active_provider == "TIDLExecutionProvider" else "ARM CPU")
    state_lock = threading.Lock()
    web_state = {
        "lock": state_lock,
        "cond": threading.Condition(state_lock),
        "running": True,
        "stream_clients": 0,
        "jpeg": None,
        "jpeg_idx": -1,
        "snapshot_dir": str(incidents.snapshot_dir) if incidents.snapshot_dir is not None else None,
        "events": [],
        "status": {
            "provider": provider_tag,
            "fps": 0.0,
            "npu_fps_cap": 0.0,
            "latency_ms": 0.0,
            "c7x_ms": 0.0,
            "active_cores": active_cores,
            "dual_zoom": False,
            "imu": imu_monitor.snapshot(),
            "runway_status": "CLEAR",
            "frame_idx": 0,
            "active_sectors": {},
            "confirmed_fod": [],
            "recent_events": [],
        },
    }
    web_server = None
    jpeg_encoder = None
    if web_port and int(web_port) > 0:
        web_server, _ = start_web_server(int(web_port), web_state)
        jpeg_encoder = AsyncJpegEncoder(web_state, quality=80)

    is_video_file = Path(str(resolved_cam)).is_file()
    cam_reader = (
        None
        if is_video_file
        else LatestCameraReader(
            cap,
            reopen_source=camera_src,
            cam_width=cam_width,
            cam_height=cam_height,
            cam_fourcc=cam_fourcc,
        )
    )
    cam_seq = 0
    buf_full = PreprocessBuffer(target_hw)
    buf_zoom = PreprocessBuffer(target_hw)

    bg_calibrator = StaticBackgroundCalibrator(duration_sec=calibrate_bg_sec)
    bg_cal_announced = not bg_calibrator.enabled
    udp_sender = UdpTelemetrySender(udp_json) if udp_json else None
    if bg_calibrator.enabled:
        print(f"Bos pist kalibrasyonu aktif: ilk {calibrate_bg_sec:.1f}s statik hayalet bolgeleri ogrenilecek.")
    if udp_sender is not None and udp_sender.target is not None:
        print(f"UDP JSON telemetri aktif: {udp_sender.target[0]}:{udp_sender.target[1]}")

    stop_event = threading.Event()
    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint = prev_sigterm = None

    def handle_stop(signum, frame_obj):
        stop_event.set()
        web_state["running"] = False

    if is_main_thread:
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, handle_stop)
        signal.signal(signal.SIGTERM, handle_stop)

    def _infer_frame_package(frm, orig_wh, crop_rect):
        nonlocal zoom_disabled, zoom_errors, zoom_executor
        zoom_future = None
        if crop_rect is not None and not zoom_disabled and zoom_executor is not None and sess1 is not None:
            cx1, cy1, cx2, cy2 = crop_rect
            zoom_future = zoom_executor.submit(
                _run_single_infer,
                sess1,
                in1_name,
                output_names1,
                frm[cy1:cy2, cx1:cx2],
                target_hw,
                layout,
                dtype,
                num_classes,
                low_thresh,
                enhance_lowlight,
                buf_zoom,
            )

        full_dets, c7x_ms0 = _run_single_infer(
            sess0,
            input_name,
            output_names0,
            frm,
            target_hw,
            layout,
            dtype,
            num_classes,
            low_thresh,
            enhance_lowlight,
            buf_full,
        )

        c7x_ms1 = None
        zoom_dets = None
        parallel_dual = zoom_future is not None
        if zoom_future is not None:
            try:
                zoom_dets, c7x_ms1 = zoom_future.result()
                zoom_errors = 0
            except Exception as exc:
                zoom_errors += 1
                if zoom_errors == 1 or zoom_errors >= 3:
                    print(f"Uyari: c7x_2 zoom hatasi ({zoom_errors}/3): {exc}")
                if zoom_errors >= 3:
                    zoom_disabled = True
                    if zoom_executor is not None:
                        zoom_executor.shutdown(wait=False)
                        zoom_executor = None
                    print("c7x_2 ardisik hata verdi, tek C7x tam-kare moduna geciliyor.")
        elif crop_rect is not None and not zoom_disabled:
            cx1, cy1, cx2, cy2 = crop_rect
            zoom_dets, c7x_ms1 = _run_single_infer(
                sess0,
                input_name,
                output_names0,
                frm[cy1:cy2, cx1:cx2],
                target_hw,
                layout,
                dtype,
                num_classes,
                low_thresh,
                enhance_lowlight,
                buf_zoom,
            )

        if zoom_dets is not None and crop_rect is not None:
            boxes, scores, class_ids = merge_foveated_detections(
                full_dets, zoom_dets, crop_rect, orig_wh, conf_threshold=low_thresh, iou_threshold=0.55
            )
            zoom_active = True
        else:
            boxes, scores, class_ids = full_dets
            zoom_active = False

        c7x_ms = _aggregate_c7x_ms((c7x_ms0, c7x_ms1), parallel_dual)
        return boxes, scores, class_ids, c7x_ms, zoom_active

    frame_idx = 0
    prev_frame_ts = None
    stream_fps_ema = 0.0
    infer_ms_ema = 0.0
    pending_display_frame = None
    user_quit = False
    last_log_ts = 0.0
    last_log_sig = None

    try:
        while not stop_event.is_set():
            if max_frames is not None and frame_idx >= max_frames:
                break
            if cam_reader is not None:
                ok_cam, frame, cam_seq = cam_reader.read_fresh(cam_seq, stop_event)
                if not ok_cam:
                    break
                if frame is None:
                    continue
            else:
                ret, frame = cap.read()
                if not ret:
                    break

            frame_idx += 1
            now_mono = time.monotonic()
            if prev_frame_ts is not None:
                dt_frame = max(now_mono - prev_frame_ts, 1e-4)
                inst_fps = min(120.0, 1.0 / dt_frame)
                stream_fps_ema = inst_fps if stream_fps_ema <= 0.0 else (0.88 * stream_fps_ema + 0.12 * inst_fps)
            prev_frame_ts = now_mono

            orig_h, orig_w = frame.shape[:2]
            orig_wh = (orig_w, orig_h)
            imu_state = imu_monitor.snapshot()
            imu_shaking = bool(imu_state["shaking"])
            crop_rect = compute_zoom_crop(orig_w, orig_h, target_hw) if (use_zoom and not zoom_disabled) else None

            t0 = time.perf_counter()
            if display and display_infer_exec is not None:
                infer_future = display_infer_exec.submit(_infer_frame_package, frame, orig_wh, crop_rect)
                if pending_display_frame is not None:
                    try:
                        cv2.imshow("ErgeneCore FOD Edge AI", pending_display_frame)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            user_quit = True
                    except cv2.error:
                        display = False
                boxes, scores, class_ids, c7x_ms, zoom_active = infer_future.result()
                if user_quit:
                    break
            else:
                boxes, scores, class_ids, c7x_ms, zoom_active = _infer_frame_package(frame, orig_wh, crop_rect)

            boxes, scores, class_ids, _ = bg_calibrator.filter_detections(boxes, scores, class_ids, now=now_mono)
            if bg_calibrator.enabled and not bg_cal_announced and not bg_calibrator.is_calibrating(now_mono):
                bg_cal_announced = True
                print(f"Bos pist kalibrasyonu tamamlandi: {bg_calibrator.mask_count} statik hayalet bolgesi maskelendi.")

            confirmed = tracker.update(boxes, scores, class_ids, now=now_mono, frame_wh=orig_wh, imu_shaking=imu_shaking)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            infer_ms_ema = infer_ms if infer_ms_ema <= 0.0 else (0.85 * infer_ms_ema + 0.15 * infer_ms)
            npu_cap_fps = 1000.0 / max(infer_ms_ema, 0.1)
            display_fps = stream_fps_ema if stream_fps_ema > 0.0 else npu_cap_fps
            runway_status = compute_runway_status(confirmed, classes)

            has_viewers = False
            if web_server is not None:
                with web_state["lock"]:
                    has_viewers = web_state["stream_clients"] > 0

            need_render = (
                display
                or bool(save_video)
                or (writer is not None)
                or has_viewers
                or (incidents.snapshot_dir is not None and len(confirmed) > 0)
            )

            if need_render:
                if zoom_active and crop_rect is not None:
                    zx1, zy1, zx2, zy2 = crop_rect
                    bl = 20
                    zc = (220, 190, 60)
                    cv2.line(frame, (zx1, zy1), (zx1 + bl, zy1), zc, 2)
                    cv2.line(frame, (zx1, zy1), (zx1, zy1 + bl), zc, 2)
                    cv2.line(frame, (zx2, zy1), (zx2 - bl, zy1), zc, 2)
                    cv2.line(frame, (zx2, zy1), (zx2, zy1 + bl), zc, 2)
                    cv2.line(frame, (zx1, zy2), (zx1 + bl, zy2), zc, 2)
                    cv2.line(frame, (zx1, zy2), (zx1, zy2 - bl), zc, 2)
                    cv2.line(frame, (zx2, zy2), (zx2 - bl, zy2), zc, 2)
                    cv2.line(frame, (zx2, zy2), (zx2, zy2 - bl), zc, 2)

                for trk in confirmed:
                    x1, y1, x2, y2 = [int(round(v)) for v in trk["box"]]
                    cname = classes[trk["class_id"]]
                    tier = get_risk_tier(cname)
                    sec_code, _, _ = compute_sector(trk["box"], orig_wh)
                    color = risk_color(tier)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"[{tier}] {cname} {trk['score']:.2f} #{trk['track_id']} {sec_code} {trk['state']} {trk['dwell_sec']:.1f}s"
                    cv2.putText(frame, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                hud_color = (0, 220, 0) if runway_status == "CLEAR" else ((0, 140, 255) if runway_status == "CAUTION_HIGH" else (0, 0, 255))
                c7x_tag = f" | C7x:{c7x_ms:.1f}ms" if c7x_ms is not None else ""
                imu_tag = " | IMU:SARSINTI!" if imu_shaking else ""
                zoom_tag = " | ZOOM" if zoom_active else ""
                cal_tag = (
                    f" | KALIBRASYON:{bg_calibrator.remaining_sec(now_mono):.1f}s"
                    if bg_calibrator.is_calibrating(now_mono)
                    else (f" | BG-MASK:{bg_calibrator.mask_count}" if bg_calibrator.mask_count > 0 else "")
                )
                hud = f"{provider_tag}{zoom_tag}{cal_tag} | Akis:{display_fps:.1f} FPS | Cikarim:{infer_ms:.1f}ms{c7x_tag}{imu_tag} | {runway_status} | FOD:{len(confirmed)}"
                cv2.putText(frame, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, hud_color, 2)

            telemetry_list, active_sectors = incidents.update(confirmed, classes, orig_wh, frame, imu_shaking=imu_shaking)
            recent_events = incidents.snapshot_events()

            if udp_sender is not None:
                udp_sender.send(
                    {
                        "frame_idx": frame_idx,
                        "ts": round(time.time(), 3),
                        "runway_status": runway_status,
                        "fps": round(display_fps, 1),
                        "latency_ms": round(infer_ms, 1),
                        "active_sectors": active_sectors,
                        "fod_count": len(telemetry_list),
                        "fod": telemetry_list,
                    }
                )

            if web_server is not None:
                with web_state["lock"]:
                    web_state["events"] = recent_events
                    web_state["status"] = {
                        "provider": provider_tag,
                        "fps": round(display_fps, 1),
                        "npu_fps_cap": round(npu_cap_fps, 1),
                        "latency_ms": round(infer_ms, 1),
                        "c7x_ms": round(c7x_ms, 2) if c7x_ms is not None else 0.0,
                        "active_cores": active_cores,
                        "dual_zoom": zoom_active,
                        "imu": imu_state,
                        "runway_status": runway_status,
                        "frame_idx": frame_idx,
                        "active_sectors": active_sectors,
                        "confirmed_fod": telemetry_list,
                        "recent_events": recent_events,
                    }
                    has_viewers = web_state["stream_clients"] > 0
                if has_viewers and jpeg_encoder is not None:
                    enc_frame = frame.copy() if (save_video or display) else frame
                    jpeg_encoder.submit(enc_frame, frame_idx)

            if save_video and writer is None:
                fh, fw = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(save_video), fourcc, fps_out, (fw, fh))

            if writer is not None:
                writer.write(frame)

            if display:
                if display_infer_exec is not None:
                    pending_display_frame = frame
                else:
                    try:
                        cv2.imshow("ErgeneCore FOD Edge AI", frame)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            break
                    except cv2.error:
                        display = False

            log_sig = (
                runway_status,
                tuple((x["track_id"], x["class_name"], x["sector_code"], x["state"]) for x in telemetry_list),
            )
            if log_sig != last_log_sig or (now_mono - last_log_ts) >= 1.0:
                summary = [f"{x['class_name']}@{x['sector_code']}:{x['risk_tier']}({x['score']:.2f})" for x in telemetry_list]
                print(f"Frame {frame_idx} | Akis {display_fps:.1f} FPS ({infer_ms:.1f}ms) | {runway_status} | {summary}")
                last_log_ts = now_mono
                last_log_sig = log_sig
    finally:
        if is_main_thread:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
        with web_state["cond"]:
            web_state["running"] = False
            web_state["cond"].notify_all()
        if jpeg_encoder is not None:
            jpeg_encoder.stop()
        if web_server is not None:
            web_server.shutdown()
            web_server.server_close()
        if hasattr(incidents, "stop"):
            incidents.stop()
        if udp_sender is not None:
            udp_sender.close()
        imu_monitor.stop()
        if zoom_executor is not None:
            zoom_executor.shutdown(wait=True)
        if display_infer_exec is not None:
            display_infer_exec.shutdown(wait=True)
        if cam_reader is not None:
            cam_reader.stop()
        else:
            cap.release()
        if writer is not None:
            writer.release()
        if display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        pending_display_frame = None
        in0 = None
        sess1 = None
        sess0 = None
        sessions.clear()
        gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--classes", required=True)
    parser.add_argument("--artifacts", default=None)
    parser.add_argument("--test-seti", default=None)
    parser.add_argument("--sonuc", default=None)
    parser.add_argument("--camera", default=None)
    parser.add_argument("--save-video", default=None)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--min-hits", type=int, default=3)
    parser.add_argument("--enhance-lowlight", action="store_true")
    parser.add_argument("--web-port", type=int, default=0)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--cores", choices=["auto", "1", "2"], default="auto")
    parser.add_argument("--dual-zoom", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--snapshot-dir", default="/tmp/ergene-fod-snapshots")
    parser.add_argument("--cam-width", type=int, default=640)
    parser.add_argument("--cam-height", type=int, default=480)
    parser.add_argument("--cam-fourcc", default="auto")
    parser.add_argument("--calibrate-bg", type=float, default=0.0)
    parser.add_argument("--udp-json", default=None)
    parser.add_argument("--no-delegate", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()

    use_tidl = not (args.no_delegate or args.cpu_only)

    if args.camera is not None:
        cam_conf = args.conf if args.conf is not None else 0.30
        run_camera_demo(
            camera_src=args.camera,
            model_path=args.model,
            classes_file=args.classes,
            use_tidl=use_tidl,
            artifacts_dir=args.artifacts,
            conf_th=cam_conf,
            min_hits=args.min_hits,
            enhance_lowlight=args.enhance_lowlight,
            save_video=args.save_video,
            display=args.display,
            max_frames=args.max_frames,
            web_port=args.web_port,
            cores=args.cores,
            dual_zoom=args.dual_zoom,
            snapshot_dir=args.snapshot_dir,
            cam_width=args.cam_width,
            cam_height=args.cam_height,
            cam_fourcc=args.cam_fourcc,
            calibrate_bg_sec=args.calibrate_bg,
            udp_json=args.udp_json,
        )
        return

    if not args.test_seti or not args.sonuc:
        parser.error("--test-seti ve --sonuc (veya --camera) gereklidir.")

    eval_conf = args.conf if args.conf is not None else 0.01
    result = run_benchmark(
        model_path=args.model,
        test_seti=args.test_seti,
        classes_file=args.classes,
        use_tidl=use_tidl,
        artifacts_dir=args.artifacts,
        conf_th=eval_conf,
        enhance_lowlight=args.enhance_lowlight,
        cores=args.cores,
    )

    Path(args.sonuc).parent.mkdir(parents=True, exist_ok=True)
    with open(args.sonuc, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
