import argparse
import gc
import json
import math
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

from camera import CameraISPController, LatestCameraReader, Ov5647CsiCapture, _tune_v4l2_uvc, _v4l2_device_index, open_video_source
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
    filter_hand_transient_boxes,
    is_probable_hand_roi,
    load_classes,
    merge_foveated_detections,
    parse_input_spec,
    prepare_frame,
    preprocess_corner,
    run_benchmark,
    suppress_live_overlaps,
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
    resolve_class_name,
    risk_color,
)
from web_radar import (
    DASHBOARD_HTML,
    AsyncJpegEncoder,
    AsyncVideoRecorder,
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


def _chams_palette(tier):
    """Vibrant CS2-style illuminated Chams base/rim colors (BGR)."""
    if tier == "CRITICAL":
        return (16, 18, 235), (85, 95, 255)
    if tier == "HIGH":
        return (0, 128, 245), (80, 195, 255)
    return (0, 215, 235), (120, 255, 255)


def _build_chams_luts():
    luts = {}
    shade = 0.55 + 0.55 * (np.arange(256, dtype=np.float32) / 255.0)
    for tier in ("CRITICAL", "HIGH", "MODERATE"):
        fill_col, _ = _chams_palette(tier)
        lut = np.empty((1, 256, 3), dtype=np.uint8)
        for ch in range(3):
            lut[0, :, ch] = np.clip(float(fill_col[ch]) * shade, 0, 255).astype(np.uint8)
        luts[tier] = lut
    return luts


_CHAMS_LUTS = _build_chams_luts()


def _select_primary_chams_contours(contours, sw, sh):
    """Selects a single centered object silhouette so multiple stray Chams never form inside one box."""
    if not contours:
        return []
    cx_roi = 0.5 * float(sw)
    cy_roi = 0.5 * float(sh)
    max_dist = max(1.0, math.hypot(cx_roi, cy_roi))
    scored = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < 8.0:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        ccx = bx + 0.5 * bw
        ccy = by + 0.5 * bh
        dist = math.hypot(ccx - cx_roi, ccy - cy_roi)
        center_w = max(0.0, 1.0 - dist / max_dist)
        score = area * (0.35 + 0.65 * center_w)
        scored.append((score, area, (bx, by, bx + bw, by + bh), c))
    if not scored:
        return []
    scored.sort(key=lambda item: item[0], reverse=True)
    _, p_area, (px1, py1, px2, py2), p_cnt = scored[0]
    chosen = [p_cnt]
    # Keep a nearby glare-split fragment only if nearly touching the primary silhouette (<= 3 px gap)
    for _, area, (bx1, by1, bx2, by2), cnt in scored[1:]:
        if area < p_area * 0.25:
            continue
        gap_x = max(0, max(px1 - bx2, bx1 - px2))
        gap_y = max(0, max(py1 - by2, by1 - py2))
        if gap_x <= 3 and gap_y <= 3:
            chosen.append(cnt)
    return chosen


def _extract_chams_contours(roi_bgr, box_orig_xyxy, orig_wh, bg_diff_map=None):
    """Extracts a single smooth, hole-free object silhouette inside a FOD ROI (<2ms on ARM CPU)."""
    rh, rw = roi_bgr.shape[:2]
    if rh < 6 or rw < 6:
        return [], None, (0, 0, rw, rh)

    # Work at capped 96px side for fast morphology and smooth anti-aliased contours
    scale = min(1.0, 96.0 / float(max(rh, rw)))
    sw = max(8, int(round(rw * scale)))
    sh = max(8, int(round(rh * scale)))
    small = cv2.resize(roi_bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else roi_bgr

    mask = None
    if bg_diff_map is not None:
        dh, dw = bg_diff_map.shape[:2]
        ow = max(1.0, float(orig_wh[0]))
        oh = max(1.0, float(orig_wh[1]))
        dx1 = max(0, min(dw - 1, int(math.floor(box_orig_xyxy[0] * dw / ow))))
        dy1 = max(0, min(dh - 1, int(math.floor(box_orig_xyxy[1] * dh / oh))))
        dx2 = max(dx1 + 1, min(dw, int(math.ceil(box_orig_xyxy[2] * dw / ow))))
        dy2 = max(dy1 + 1, min(dh, int(math.ceil(box_orig_xyxy[3] * dh / oh))))
        d_roi = bg_diff_map[dy1:dy2, dx1:dx2]
        if d_roi.size > 0:
            d_up = cv2.resize(d_roi, (sw, sh), interpolation=cv2.INTER_LINEAR)
            d_up = cv2.GaussianBlur(d_up, (3, 3), 0)
            peak98 = float(np.percentile(d_up, 98))
            bg_thr = max(12.0, min(28.0, peak98 * 0.28))
            m_bg = (d_up >= bg_thr).astype(np.uint8) * 255
            cov = float(np.count_nonzero(m_bg)) / float(sw * sh)
            if 0.025 <= cov <= 0.85:
                mask = m_bg

    if mask is None:
        blur = cv2.GaussianBlur(small, (3, 3), 0)
        border_px = np.concatenate(
            [blur[0, :, :], blur[-1, :, :], blur[:, 0, :], blur[:, -1, :]],
            axis=0,
        )
        bg_med = np.median(border_px, axis=0).astype(np.int16)
        delta = np.max(np.abs(blur.astype(np.int16) - bg_med), axis=2).astype(np.uint8)
        otsu_thr, _ = cv2.threshold(delta, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(16, min(55, int(round(float(otsu_thr) * 0.80))))
        m_col = (delta >= thr).astype(np.uint8) * 255

        gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 28, 85)
        k_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m_edge = cv2.dilate(edges, k_edge, iterations=1)
        mask = cv2.bitwise_or(m_col, m_edge)

    is_thin = (min(sw, sh) < 42) or (float(max(sw, sh)) / float(max(1, min(sw, sh))) >= 2.2)
    k_sz = max(3, min(11, (min(sw, sh) // 8) | 1))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    if not is_thin:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.GaussianBlur(mask, (3, 3) if is_thin else (5, 5), 0)
    mask = (mask >= (95 if is_thin else 110)).astype(np.uint8) * 255

    # Reject full-box noise floods that would paint an ugly glowing rectangle
    if float(np.count_nonzero(mask)) / float(sw * sh) > 0.90:
        return [], None, (0, 0, rw, rh)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    primary_cnts = _select_primary_chams_contours(contours, sw, sh)
    if not primary_cnts:
        return [], None, (0, 0, rw, rh)

    sx_up = float(rw) / float(sw)
    sy_up = float(rh) / float(sh)
    keep_cnts = []
    for c in primary_cnts:
        eps = 0.008 * cv2.arcLength(c, True)
        poly = cv2.approxPolyDP(c, eps, True).astype(np.float32)
        poly[:, 0, 0] = np.clip(np.round(poly[:, 0, 0] * sx_up), 0, rw - 1)
        poly[:, 0, 1] = np.clip(np.round(poly[:, 0, 1] * sy_up), 0, rh - 1)
        keep_cnts.append(poly.astype(np.int32))
    clean_mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.drawContours(clean_mask, keep_cnts, -1, 255, cv2.FILLED)
    mx, my, mw, mh = cv2.boundingRect(np.vstack(keep_cnts))
    return keep_cnts, clean_mask, (mx, my, mw, mh)


def render_chams_overlay(
    frame, trk, cname, tier, sec_code, orig_wh, bg_diff_map=None, box_scale=1.0, chams_cache=None, frame_idx=0, is_occluded=False
):
    """Paints a single stable CS2-style metallic Chams silhouette with track-anchored anti-flicker caching."""
    fh, fw = frame.shape[:2]
    bx1, by1, bx2, by2 = [float(v) for v in trk["box"]]
    x1 = max(0, min(fw - 1, int(round(bx1 * box_scale))))
    y1 = max(0, min(fh - 1, int(round(by1 * box_scale))))
    x2 = max(x1 + 1, min(fw, int(round(bx2 * box_scale))))
    y2 = max(y1 + 1, min(fh, int(round(by2 * box_scale))))
    roi = frame[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    fill_col, rim_col = _chams_palette(tier)
    lut = _CHAMS_LUTS.get(tier, _CHAMS_LUTS["MODERATE"])

    tid = int(trk.get("track_id", 0))
    has_bg = bg_diff_map is not None
    cur_box = (x1, y1, x2, y2)
    cnts = mask = mrect = None
    entry = chams_cache.get(tid) if (chams_cache is not None and tid > 0) else None
    need_refresh = entry is None
    if isinstance(entry, dict):
        px1, py1, px2, py2 = entry["box"]
        box_in_bounds = (0 <= px1 < px2 <= fw) and (0 <= py1 < py2 <= fh)
        pw = max(1, px2 - px1)
        ph = max(1, py2 - py1)
        moved = max(abs(x1 - px1), abs(y1 - py1), abs(x2 - px2), abs(y2 - py2)) >= 8
        resized = (abs(rw - pw) / float(pw) >= 0.10) or (abs(rh - ph) / float(ph) >= 0.10)
        stale = (int(frame_idx) - int(entry["frame_idx"])) >= 24
        changed_meta = (entry["cname"] != cname) or (entry["has_bg"] != has_bg)
        need_refresh = (not box_in_bounds) or ((not is_occluded) and (moved or resized or stale or changed_meta))
        if not need_refresh:
            cnts, mask, mrect = entry["cnts"], entry["mask"], entry["mrect"]
            # Anchor drawing to the cached pixel rectangle so 1-7px box jitter causes zero wobble or recompute
            x1, y1, x2, y2 = px1, py1, px2, py2
            roi = frame[y1:y2, x1:x2]
            rh, rw = roi.shape[:2]
    elif entry is not None:
        entry = None
        need_refresh = True

    if need_refresh or cnts is None:
        if is_occluded and isinstance(entry, dict) and (0 <= entry["box"][0] < entry["box"][2] <= fw) and (0 <= entry["box"][1] < entry["box"][3] <= fh):
            cnts, mask, mrect = entry["cnts"], entry["mask"], entry["mrect"]
            x1, y1, x2, y2 = entry["box"]
            roi = frame[y1:y2, x1:x2]
            rh, rw = roi.shape[:2]
        else:
            new_cnts, new_mask, new_mrect = _extract_chams_contours(
                roi, (bx1, by1, bx2, by2), orig_wh, bg_diff_map=bg_diff_map
            )
            use_prev = False
            if isinstance(entry, dict) and (0 <= entry["box"][0] < entry["box"][2] <= fw) and (0 <= entry["box"][1] < entry["box"][3] <= fh):
                prev_area = max(1.0, float(entry["area"]))
                new_area = float(np.count_nonzero(new_mask)) if new_mask is not None else 0.0
                wild_jump = (not new_cnts) or (new_area > prev_area * 1.90) or (new_area < prev_area * 0.35)
                if wild_jump and entry.get("bad_streak", 0) < 2 and entry["cname"] == cname:
                    entry["bad_streak"] = entry.get("bad_streak", 0) + 1
                    cnts, mask, mrect = entry["cnts"], entry["mask"], entry["mrect"]
                    x1, y1, x2, y2 = entry["box"]
                    roi = frame[y1:y2, x1:x2]
                    rh, rw = roi.shape[:2]
                    use_prev = True
            if not use_prev:
                cnts, mask, mrect = new_cnts, new_mask, new_mrect
                if chams_cache is not None and tid > 0 and cnts and mask is not None:
                    if tid not in chams_cache:
                        while len(chams_cache) >= 36:
                            chams_cache.pop(next(iter(chams_cache)), None)
                    chams_cache[tid] = {
                        "cnts": cnts,
                        "mask": mask,
                        "mrect": mrect,
                        "area": int(np.count_nonzero(mask)),
                        "box": cur_box,
                        "frame_idx": int(frame_idx),
                        "cname": cname,
                        "has_bg": has_bg,
                        "bad_streak": 0,
                    }

    lx_anchor = x1
    ly_anchor = y1
    if cnts and mask is not None:
        mx, my, mw, mh = mrect
        if mw > 0 and mh > 0:
            sub_roi = roi[my : my + mh, mx : mx + mw]
            sub_mask = mask[my : my + mh, mx : mx + mw]
            gray = cv2.cvtColor(sub_roi, cv2.COLOR_BGR2GRAY)
            gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            tint = cv2.LUT(gray3, lut)
            blended = cv2.addWeighted(sub_roi, 0.28, tint, 0.72, 0.0)
            cv2.copyTo(blended, sub_mask, sub_roi)
            cv2.drawContours(roi, cnts, -1, rim_col, 2, cv2.LINE_AA)
            lx_anchor = x1 + mx
            ly_anchor = y1 + my
    else:
        overlay = roi.copy()
        overlay[:] = fill_col
        cv2.addWeighted(overlay, 0.35, roi, 0.65, 0.0, roi)
        cv2.rectangle(frame, (x1, y1), (x2, y2), rim_col, 1, cv2.LINE_AA)

    label = f"{cname} {trk['score']:.2f} #{trk['track_id']} {sec_code}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
    lx = max(4, min(fw - tw - 12, lx_anchor))
    ly = max(th + 36, ly_anchor - 5)
    cv2.rectangle(frame, (lx, ly - th - 6), (lx + tw + 10, ly + 3), (10, 14, 22), -1)
    cv2.rectangle(frame, (lx, ly - th - 6), (lx + 3, ly + 3), rim_col, -1)
    cv2.putText(frame, label, (lx + 6, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 244, 248), 1, cv2.LINE_AA)


def _compute_smart_zoom_crop(orig_w, orig_h, target_hw, change_boxes, target_idx=0):
    if change_boxes:
        idx = int(target_idx) % len(change_boxes)
        bx1, by1, bx2, by2 = [float(v) for v in change_boxes[idx][0]]
        cx = 0.5 * (bx1 + bx2)
        cy = 0.5 * (by1 + by2)
        bw = max(1.0, bx2 - bx1)
        bh = max(1.0, by2 - by1)
        crop_w = int(max(target_hw[1], min(orig_w, max(bw * 2.8, orig_w * 0.34))))
        crop_h = int(max(target_hw[0], min(orig_h, max(bh * 2.8, orig_h * 0.42))))
        x1 = int(round(max(0.0, min(orig_w - crop_w, cx - crop_w * 0.5))))
        y1 = int(round(max(0.0, min(orig_h - crop_h, cy - crop_h * 0.5))))
        mode_lbl = f"Dinamik Hedef ({idx + 1}/{len(change_boxes)})" if len(change_boxes) > 1 else "Dinamik Hedef"
        return (x1, y1, min(orig_w, x1 + crop_w), min(orig_h, y1 + crop_h)), mode_lbl
    rect = compute_zoom_crop(orig_w, orig_h, target_hw)
    return rect, ("Merkez Zoom" if rect is not None else "Tam Kare")


class _SmartZoomTracker:
    """Round-robin multi-target zoom controller for c7x_2 so every FOD on the runway gets high-res inspection."""

    def __init__(self, hold_frames=10, ema_alpha=0.28, deadband_px=12, dwell_frames=3):
        self._hold_frames = int(hold_frames)
        self._ema_alpha = float(ema_alpha)
        self._deadband_px = int(deadband_px)
        self._dwell_frames = max(1, int(dwell_frames))
        self._rect = None
        self._hold_left = 0
        self._rr_step = 0

    def next_crop(self, orig_w, orig_h, target_hw, change_boxes):
        if change_boxes and len(change_boxes) > 1:
            t_idx = (self._rr_step // self._dwell_frames) % len(change_boxes)
            self._rr_step += 1
            raw_rect, raw_lbl = _compute_smart_zoom_crop(orig_w, orig_h, target_hw, change_boxes, target_idx=t_idx)
            self._rect = raw_rect
            self._hold_left = self._hold_frames
            return raw_rect, raw_lbl

        self._rr_step = 0
        raw_rect, raw_lbl = _compute_smart_zoom_crop(orig_w, orig_h, target_hw, change_boxes, target_idx=0)
        if raw_rect is None:
            self._rect = None
            self._hold_left = 0
            return None, "Tam Kare"

        if raw_lbl.startswith("Dinamik Hedef"):
            self._hold_left = self._hold_frames
        elif self._hold_left > 0 and self._rect is not None:
            self._hold_left -= 1
            return self._rect, "Dinamik Hedef"

        if self._rect is None or len(self._rect) != 4:
            self._rect = raw_rect
            return raw_rect, raw_lbl

        px1, py1, px2, py2 = self._rect
        rx1, ry1, rx2, ry2 = raw_rect
        if max(abs(rx1 - px1), abs(ry1 - py1), abs(rx2 - px2), abs(ry2 - py2)) <= self._deadband_px:
            return self._rect, ("Dinamik Hedef" if self._hold_left > 0 else raw_lbl)

        a = self._ema_alpha
        nw = int(round(min(orig_w, max(target_hw[1], a * (rx2 - rx1) + (1.0 - a) * (px2 - px1)))))
        nh = int(round(min(orig_h, max(target_hw[0], a * (ry2 - ry1) + (1.0 - a) * (py2 - py1)))))
        nx1 = int(round(max(0.0, min(orig_w - nw, a * rx1 + (1.0 - a) * px1))))
        ny1 = int(round(max(0.0, min(orig_h - nh, a * ry1 + (1.0 - a) * py1))))
        self._rect = (nx1, ny1, nx1 + nw, ny1 + nh)
        return self._rect, ("Dinamik Hedef" if self._hold_left > 0 else raw_lbl)


def run_camera_demo(
    camera_src,
    model_path,
    classes_file,
    use_tidl=True,
    artifacts_dir=None,
    conf_th=0.25,
    min_hits=3,
    enhance_lowlight=False,
    save_video=None,
    display=False,
    max_frames=None,
    web_port=0,
    cores="auto",
    dual_zoom="auto",
    snapshot_dir="/tmp/ergene-fod-snapshots",
    cam_width=1280,
    cam_height=720,
    cam_fourcc="auto",
    calibrate_bg_sec=0.0,
    udp_json=None,
    hybrid_fod=False,
):
    cv2.setNumThreads(2)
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

    isp_cfg_path = (Path(snapshot_dir) / "camera_isp.json") if snapshot_dir else None
    camera_isp = CameraISPController(config_path=isp_cfg_path)
    cap, resolved_cam = open_video_source(
        camera_src, cam_width=cam_width, cam_height=cam_height, cam_fourcc=cam_fourcc, isp=camera_isp
    )
    is_csi_cam = isinstance(cap, Ov5647CsiCapture)
    camera_isp.set_source_type(is_csi_cam)
    if cap is None:
        in0 = None
        sess1 = None
        sess0 = None
        sessions.clear()
        gc.collect()
        raise RuntimeError(f"Kamera/video acilamadi: {camera_src}")
    print(f"Kamera acildi: {resolved_cam}")

    low_thresh = max(0.10, float(conf_th) * 0.45)
    tracker = FODTracker(high_thresh=conf_th, low_thresh=low_thresh, alpha=0.45, min_hits=min_hits, max_age=10)
    incidents = IncidentManager(snapshot_dir=snapshot_dir, max_events=60, max_snapshots=40)
    video_dir = (incidents.snapshot_dir / "videos") if incidents.snapshot_dir is not None else None
    video_recorder = AsyncVideoRecorder(video_dir=video_dir) if video_dir is not None else None
    imu_monitor = ICM20948Monitor()

    bg_ref_path = (Path(snapshot_dir) / "bg_ref.npz") if snapshot_dir else None
    bg_calibrator = StaticBackgroundCalibrator(duration_sec=calibrate_bg_sec, save_path=bg_ref_path)
    bg_cal_announced = (not bg_calibrator.enabled) or bg_calibrator.has_pixel_reference
    if bg_calibrator.has_pixel_reference:
        print(f"Kayitli bos pist kalibrasyonu yuklendi: {bg_ref_path} ({bg_calibrator.mask_count} maske)")
    runtime_cfg = {
        "conf_th": float(conf_th),
        "low_thresh": float(low_thresh),
        "hybrid_enabled": bool(hybrid_fod),
        "overlay_mode": "chams",
        "align_grid": False,
        "chams_dirty": False,
        "latest_frame": None,
        "latest_raw_frame": None,
        "latest_auto_boxes": [],
        "display_fps": 18.0,
    }
    runtime_lock = threading.Lock()
    dataset_root = (incidents.snapshot_dir / "dataset_v3") if incidents.snapshot_dir is not None else Path("/tmp/ergene-dataset-v3")

    def _dataset_counts():
        lbl_dir = dataset_root / "labels"
        counts = {}
        total = 0
        if lbl_dir.is_dir():
            for p in lbl_dir.glob("*.txt"):
                total += 1
                stem = p.stem
                parts = stem.split("_")
                cname = parts[1] if len(parts) >= 3 else "EMPTY"
                counts[cname] = counts.get(cname, 0) + 1
        return {"total": total, "by_class": counts, "dir": str(dataset_root)}

    def _handle_web_control(action, body):
        if action == "calibrate_bg":
            dur = max(0.5, min(15.0, float(body.get("duration", 2.0))))
            bg_calibrator.trigger_calibration(duration_sec=dur)
            with runtime_lock:
                tracker.tracks.clear()
                runtime_cfg["chams_dirty"] = True
            return {"ok": True, "duration": dur}
        if action == "clear_bg":
            bg_calibrator.clear_calibration()
            return {"ok": True}
        if action == "set_align_grid":
            en = bool(body.get("enabled", False))
            with runtime_lock:
                runtime_cfg["align_grid"] = en
            return {"ok": True, "align_grid": en}
        if action == "dataset_stats":
            return {"ok": True, "classes": list(classes), **_dataset_counts()}
        if action == "capture_labeled":
            cls_name = str(body.get("class_name", "EMPTY_BG")).strip()
            with runtime_lock:
                raw_f = runtime_cfg["latest_raw_frame"]
                raw_copy = raw_f.copy() if raw_f is not None else None
                auto_boxes = list(runtime_cfg["latest_auto_boxes"])
            if raw_copy is None:
                return {"ok": False, "error": "Henuz ham kamera karesi yok"}
            img_dir = dataset_root / "images"
            lbl_dir = dataset_root / "labels"
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            rh, rw = raw_copy.shape[:2]
            ts_tag = time.strftime("%Y%m%d_%H%M%S") + f"_{int((time.time() % 1.0) * 1000):03d}"
            lines = []
            if cls_name != "EMPTY_BG":
                if cls_name not in classes:
                    return {"ok": False, "error": f"Gecersiz sinif: {cls_name}"}
                cid = classes.index(cls_name)
                if not auto_boxes:
                    return {"ok": False, "error": "Piste yeni cisim bulunamadi (once Bos Pisti Ogren yapip tek parca birakin)"}
                bx1, by1, bx2, by2 = [float(v) for v in auto_boxes[0]]
                xc = max(0.0, min(1.0, ((bx1 + bx2) * 0.5) / float(rw)))
                yc = max(0.0, min(1.0, ((by1 + by2) * 0.5) / float(rh)))
                bw = max(0.002, min(1.0, (bx2 - bx1) / float(rw)))
                bh = max(0.002, min(1.0, (by2 - by1) / float(rh)))
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            safe_cls = "EMPTY" if cls_name == "EMPTY_BG" else cls_name
            stem = f"saha_{safe_cls}_{ts_tag}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), raw_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            return {"ok": True, "file": f"{stem}.jpg", "boxes": len(lines), **_dataset_counts()}
        if action == "set_conf":
            val = max(0.10, min(0.85, float(body.get("value", 0.30))))
            lt = max(0.08, val * 0.45)
            with runtime_lock:
                runtime_cfg["conf_th"] = val
                runtime_cfg["low_thresh"] = lt
                tracker.high_thresh = val
                tracker.low_thresh = lt
            return {"ok": True, "conf_th": val}
        if action == "set_hybrid":
            en = bool(body.get("enabled", True))
            with runtime_lock:
                runtime_cfg["hybrid_enabled"] = en
            return {"ok": True, "hybrid_enabled": en}
        if action == "set_overlay_mode":
            mode = str(body.get("mode", "chams")).strip().lower()
            if mode not in ("chams", "box"):
                return {"ok": False, "error": f"Gecersiz overlay modu: {mode}"}
            with runtime_lock:
                runtime_cfg["overlay_mode"] = mode
            return {"ok": True, "overlay_mode": mode}
        if action == "clear_events":
            incidents.clear_events()
            return {"ok": True}
        if action == "snapshot":
            with runtime_lock:
                frm = runtime_cfg["latest_frame"]
                frm_copy = frm.copy() if frm is not None else None
            if frm_copy is None:
                return {"ok": False, "error": "Henuz kare yok"}
            url = incidents.capture_manual_snapshot(frm_copy)
            return {"ok": bool(url), "snapshot_url": url}
        if action == "record_start":
            if video_recorder is None:
                return {"ok": False, "error": "Video kayit dizini pasif"}
            with runtime_lock:
                cur_fps = runtime_cfg["display_fps"]
            ok, info = video_recorder.start(fps=cur_fps)
            return {"ok": ok, "file": info if ok else None, "error": None if ok else info}
        if action == "get_camera_isp":
            return {"ok": True, **camera_isp.snapshot()}
        if action == "set_camera_isp":
            patch = body.get("settings") if isinstance(body.get("settings"), dict) else body
            persist = bool(body.get("save", False))
            geom_keys = ("flip_h", "flip_v", "rotate_deg", "digital_zoom", "roi_x1", "roi_y1", "roi_x2", "roi_y2")
            prev_geom = {k: camera_isp.snapshot()["settings"].get(k) for k in geom_keys}
            snap = camera_isp.update(patch, persist=persist)
            new_geom = {k: snap["settings"].get(k) for k in geom_keys}
            bg_cleared = prev_geom != new_geom
            if bg_cleared:
                bg_calibrator.clear_calibration()
            return {"ok": True, "saved": persist, "bg_cleared": bg_cleared, **snap}
        if action == "apply_camera_preset":
            pname = str(body.get("preset", "siyah_pist"))
            persist = bool(body.get("save", False))
            snap = camera_isp.apply_preset(pname, persist=persist)
            if snap is None:
                return {"ok": False, "error": f"Bilinmeyen profil: {pname}"}
            return {"ok": True, "preset": pname, "saved": persist, **snap}
        if action == "auto_awb":
            with runtime_lock:
                rf = runtime_cfg["latest_raw_frame"]
                rf_copy = rf.copy() if rf is not None else None
            snap = camera_isp.auto_awb_from_frame(rf_copy, persist=bool(body.get("save", False)))
            return {"ok": True, **snap}
        if action == "reset_camera_isp":
            geom_keys = ("flip_h", "flip_v", "rotate_deg", "digital_zoom", "roi_x1", "roi_y1", "roi_x2", "roi_y2")
            prev_geom = {k: camera_isp.snapshot()["settings"].get(k) for k in geom_keys}
            snap = camera_isp.reset(persist=True)
            new_geom = {k: snap["settings"].get(k) for k in geom_keys}
            bg_cleared = prev_geom != new_geom
            if bg_cleared:
                bg_calibrator.clear_calibration()
            return {"ok": True, "bg_cleared": bg_cleared, **snap}
        if action == "record_stop":
            if video_recorder is None:
                return {"ok": False, "error": "Video kayit dizini pasif"}
            fname = video_recorder.stop_recording()
            return {"ok": True, "file": fname}
        return {"ok": False, "error": f"Bilinmeyen komut: {action}"}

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

    def _get_raw_frame_jpeg():
        with runtime_lock:
            rf = runtime_cfg["latest_raw_frame"]
            rf_copy = rf.copy() if rf is not None else None
        if rf_copy is None:
            return None
        ok, enc = cv2.imencode(".jpg", rf_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return enc.tobytes() if ok else None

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
        "video_dir": str(video_dir) if video_dir is not None else None,
        "control_handler": _handle_web_control,
        "csv_exporter": incidents.export_csv,
        "raw_frame_getter": _get_raw_frame_jpeg,
        "video_lister": video_recorder.list_videos if video_recorder is not None else (lambda: []),
        "events": [],
        "status": {
            "provider": provider_tag,
            "camera_res": f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or cam_width)}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or cam_height)}",
            "fps": 0.0,
            "npu_fps_cap": 0.0,
            "latency_ms": 0.0,
            "c7x_ms": 0.0,
            "active_cores": active_cores,
            "dual_zoom": False,
            "zoom_mode": "Tam Kare",
            "conf_th": float(conf_th),
            "hybrid_enabled": bool(hybrid_fod),
            "overlay_mode": "chams",
            "bg": bg_calibrator.status_snapshot(),
            "camera_isp": camera_isp.snapshot(),
            "recording": video_recorder.status() if video_recorder is not None else {"recording": False, "video_count": 0},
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
        jpeg_encoder = AsyncJpegEncoder(web_state, quality=88)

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
            isp=camera_isp,
        )
    )
    cam_seq = 0
    buf_full = PreprocessBuffer(target_hw)
    buf_zoom = PreprocessBuffer(target_hw)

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

    def _infer_frame_package(frm, orig_wh, crop_rect, cur_low_th, use_lowlight=enhance_lowlight):
        nonlocal zoom_disabled, zoom_errors, zoom_executor
        zoom_future = None
        if crop_rect is not None and not zoom_disabled and zoom_executor is not None and sess1 is not None:
            cx1, cy1, cx2, cy2 = crop_rect
            zoom_crop_img = frm[cy1:cy2, cx1:cx2]
            zoom_future = zoom_executor.submit(
                _run_single_infer,
                sess1,
                in1_name,
                output_names1,
                zoom_crop_img,
                target_hw,
                layout,
                dtype,
                num_classes,
                cur_low_th,
                use_lowlight,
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
            cur_low_th,
            use_lowlight,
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
            zoom_crop_img = frm[cy1:cy2, cx1:cx2]
            zoom_dets, c7x_ms1 = _run_single_infer(
                sess0,
                input_name,
                output_names0,
                zoom_crop_img,
                target_hw,
                layout,
                dtype,
                num_classes,
                cur_low_th,
                use_lowlight,
                buf_zoom,
            )

        if zoom_dets is not None and crop_rect is not None:
            boxes, scores, class_ids = merge_foveated_detections(
                full_dets, zoom_dets, crop_rect, orig_wh, conf_threshold=cur_low_th, iou_threshold=0.55, zoom_score_boost=1.18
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
    last_change_boxes = []
    last_confirmed_boxes = []
    zoom_smoother = _SmartZoomTracker(hold_frames=10, ema_alpha=0.28, deadband_px=12, dwell_frames=2)
    chams_cache = {}
    lowlight_active = False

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

            if not is_csi_cam:
                frame = camera_isp.apply_to_frame(frame, is_raw_csi=False)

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
            with runtime_lock:
                cur_low_th = runtime_cfg["low_thresh"]
                cur_conf_th = runtime_cfg["conf_th"]
                cur_hybrid = runtime_cfg["hybrid_enabled"]
                cur_overlay_mode = runtime_cfg["overlay_mode"]
                cur_align_grid = runtime_cfg["align_grid"]
            if enhance_lowlight:
                luma_sample = frame[::16, ::16] if (orig_h >= 32 and orig_w >= 32) else frame
                mean_luma = float(luma_sample.mean())
                if not lowlight_active and mean_luma < 70.0:
                    lowlight_active = True
                elif lowlight_active and mean_luma > 82.0:
                    lowlight_active = False
            use_lowlight_frame = bool(enhance_lowlight and lowlight_active)
            zoom_targets = last_change_boxes if last_change_boxes else last_confirmed_boxes
            # Conditional c7x_2 Zoom: sleep on clean empty calibrated runway to maximize FPS, wake instantly on any FOD/change
            want_zoom_now = (not bg_calibrator.has_pixel_reference) or bool(zoom_targets)
            if use_zoom and not zoom_disabled and want_zoom_now:
                crop_rect, zoom_mode_lbl = zoom_smoother.next_crop(orig_w, orig_h, target_hw, zoom_targets)
            else:
                crop_rect, zoom_mode_lbl = None, ("Hazir (Bekleme)" if (use_zoom and not zoom_disabled) else "Tam Kare")

            def _timed_infer(frm, wh, crect, lth, ull):
                ti0 = time.perf_counter()
                res = _infer_frame_package(frm, wh, crect, lth, ull)
                return (*res, (time.perf_counter() - ti0) * 1000.0)

            if display and display_infer_exec is not None:
                infer_future = display_infer_exec.submit(_timed_infer, frame, orig_wh, crop_rect, cur_low_th, use_lowlight_frame)
                if pending_display_frame is not None:
                    try:
                        cv2.imshow("ErgeneCore FOD Edge AI", pending_display_frame)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            user_quit = True
                    except cv2.error:
                        display = False
                boxes, scores, class_ids, c7x_ms, zoom_active, infer_ms = infer_future.result()
                if user_quit:
                    break
            else:
                boxes, scores, class_ids, c7x_ms, zoom_active, infer_ms = _timed_infer(frame, orig_wh, crop_rect, cur_low_th, use_lowlight_frame)

            boxes, scores, class_ids = suppress_live_overlaps(boxes, scores, class_ids)
            boxes, scores, class_ids, hand_boxes = filter_hand_transient_boxes(frame, boxes, scores, class_ids)

            boxes, scores, class_ids, _, change_boxes = bg_calibrator.filter_with_frame(
                frame, boxes, scores, class_ids, now=now_mono
            )
            bg_snap = bg_calibrator.status_snapshot(now_mono)
            # Suppress widespread lighting floods (>55% of frame) and border-touching hands from UnknownFOD / zoom
            frame_area = float(max(1, orig_w * orig_h))
            changed_area_ratio = sum(
                max(0.0, float(cb[2] - cb[0])) * max(0.0, float(cb[3] - cb[1]))
                for cb, _ in change_boxes
            ) / frame_area
            if len(change_boxes) <= 14 and changed_area_ratio < 0.55:
                stable_changes = [(cb, csc) for cb, csc in change_boxes if not is_probable_hand_roi(frame, cb)]
            else:
                stable_changes = []
            last_change_boxes = stable_changes
            if bg_snap["enabled"] and not bg_cal_announced and not bg_snap["calibrating"]:
                bg_cal_announced = True
                print(f"Bos pist kalibrasyonu tamamlandi: {bg_snap['mask_count']} statik hayalet bolgesi + piksel referansi aktif.")

            # Hybrid FOD: if calibrated runway has a newly dropped object missed by 31-class AI, inject UnknownFOD
            if cur_hybrid and bg_snap["has_reference"] and stable_changes and not imu_shaking:
                extra_b, extra_s, extra_c = [], [], []
                unk_min_sc = max(cur_conf_th, 0.52)
                for cb, csc in stable_changes:
                    overlapped = any(compute_iou_xyxy(cb, b) >= 0.15 for b in boxes)
                    if not overlapped and csc >= unk_min_sc:
                        extra_b.append(cb)
                        extra_s.append(csc)
                        extra_c.append(-1)
                if extra_b:
                    eb = np.asarray(extra_b, dtype=np.float32)
                    es = np.asarray(extra_s, dtype=np.float32)
                    ec = np.asarray(extra_c, dtype=np.int64)
                    if len(boxes) > 0:
                        boxes = np.concatenate([boxes, eb], axis=0)
                        scores = np.concatenate([scores, es], axis=0)
                        class_ids = np.concatenate([class_ids, ec], axis=0)
                    else:
                        boxes, scores, class_ids = eb, es, ec

            with runtime_lock:
                if runtime_cfg["chams_dirty"]:
                    chams_cache.clear()
                    runtime_cfg["chams_dirty"] = False
                empty_cb = (lambda box: bg_calibrator.region_looks_empty(box, orig_wh)) if bg_snap["has_reference"] else None
                confirmed = tracker.update(
                    boxes,
                    scores,
                    class_ids,
                    now=now_mono,
                    frame_wh=orig_wh,
                    imu_shaking=imu_shaking,
                    empty_checker=empty_cb,
                    occluded_boxes=hand_boxes,
                )
                if cur_align_grid:
                    runtime_cfg["latest_raw_frame"] = frame.copy()
                elif web_server is not None:
                    if runtime_cfg["latest_raw_frame"] is None or (frame_idx % 10) == 1:
                        runtime_cfg["latest_raw_frame"] = frame.copy()
                else:
                    runtime_cfg["latest_raw_frame"] = None
                auto_b = [cb for cb, _ in stable_changes] if stable_changes else [trk["box"] for trk in confirmed]
                runtime_cfg["latest_auto_boxes"] = auto_b
            # Prioritize unclassified / unboxed change blobs first so c7x_2 round-robin zoom inspects them rapidly
            if stable_changes:
                real_boxes = [trk["box"] for trk in confirmed if trk["class_id"] >= 0]
                unclassified_changes = [
                    item for item in stable_changes if not any(compute_iou_xyxy(item[0], rb) >= 0.25 for rb in real_boxes)
                ]
                classified_changes = [
                    item for item in stable_changes if any(compute_iou_xyxy(item[0], rb) >= 0.25 for rb in real_boxes)
                ]
                last_change_boxes = unclassified_changes + classified_changes
            last_confirmed_boxes = [(trk["box"], float(trk["score"])) for trk in confirmed[:6]]
            infer_ms_ema = infer_ms if infer_ms_ema <= 0.0 else (0.85 * infer_ms_ema + 0.15 * infer_ms)
            npu_cap_fps = 1000.0 / max(infer_ms_ema, 0.1)
            display_fps = stream_fps_ema if stream_fps_ema > 0.0 else npu_cap_fps
            runway_status = compute_runway_status(confirmed, classes)

            has_viewers = False
            if web_server is not None:
                with web_state["lock"]:
                    has_viewers = web_state["stream_clients"] > 0

            rec_status = video_recorder.status() if video_recorder is not None else {"recording": False, "video_count": 0}
            is_web_rec = bool(rec_status["recording"])
            need_render = (
                display
                or bool(save_video)
                or (writer is not None)
                or has_viewers
                or is_web_rec
                or (incidents.snapshot_dir is not None and len(confirmed) > 0)
            )

            vis_frame = frame
            if need_render:
                # Render Web Radar / snapshot overlays directly at 960px width (4x fewer pixels than 1080p -> 2x faster Chams & JPEG while AI keeps full 1080p)
                vis_scale = 1.0
                if (not display) and (not save_video) and writer is None and orig_w > 960:
                    vis_w = 960
                    vis_h = max(1, int(round(orig_h * (960.0 / float(orig_w)))))
                    vis_frame = cv2.resize(frame, (vis_w, vis_h), interpolation=cv2.INTER_LINEAR)
                    vis_scale = vis_w / float(orig_w)
                vh, vw = vis_frame.shape[:2]

                if cur_align_grid:
                    gx1, gx2 = vw // 3, (2 * vw) // 3
                    gy1, gy2 = vh // 3, (2 * vh) // 3
                    gc_col = (0, 230, 180)
                    cv2.line(vis_frame, (gx1, 0), (gx1, vh), gc_col, 1)
                    cv2.line(vis_frame, (gx2, 0), (gx2, vh), gc_col, 1)
                    cv2.line(vis_frame, (0, gy1), (vw, gy1), gc_col, 1)
                    cv2.line(vis_frame, (0, gy2), (vw, gy2), gc_col, 1)
                    cxm, cym = vw // 2, vh // 2
                    cv2.line(vis_frame, (cxm - 22, cym), (cxm + 22, cym), (0, 255, 255), 2)
                    cv2.line(vis_frame, (cxm, cym - 22), (cxm, cym + 22), (0, 255, 255), 2)
                    cv2.rectangle(vis_frame, (int(vw * 0.08), int(vh * 0.08)), (int(vw * 0.92), int(vh * 0.92)), gc_col, 1)
                    if stable_changes:
                        abx1, aby1, abx2, aby2 = [int(round(v * vis_scale)) for v in stable_changes[0][0]]
                        cv2.rectangle(vis_frame, (abx1, aby1), (abx2, aby2), (0, 255, 120), 2)
                        cv2.putText(vis_frame, "OTO-ETIKET KUTUSU", (abx1, max(24, aby1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2)
                if zoom_active and crop_rect is not None:
                    zx1, zy1, zx2, zy2 = [int(round(v * vis_scale)) for v in crop_rect]
                    bl = 18
                    zc = (255, 200, 60) if zoom_mode_lbl == "Dinamik Hedef" else (200, 175, 60)
                    cv2.line(vis_frame, (zx1, zy1), (zx1 + bl, zy1), zc, 2)
                    cv2.line(vis_frame, (zx1, zy1), (zx1, zy1 + bl), zc, 2)
                    cv2.line(vis_frame, (zx2, zy1), (zx2 - bl, zy1), zc, 2)
                    cv2.line(vis_frame, (zx2, zy1), (zx2, zy1 + bl), zc, 2)
                    cv2.line(vis_frame, (zx1, zy2), (zx1 + bl, zy2), zc, 2)
                    cv2.line(vis_frame, (zx1, zy2), (zx1, zy2 - bl), zc, 2)
                    cv2.line(vis_frame, (zx2, zy2), (zx2 - bl, zy2), zc, 2)
                    cv2.line(vis_frame, (zx2, zy2), (zx2, zy2 - bl), zc, 2)

                bg_diff_for_chams = bg_calibrator.get_last_diff_map() if cur_overlay_mode == "chams" else None
                for trk in confirmed:
                    cname = resolve_class_name(classes, trk["class_id"])
                    tier = get_risk_tier(cname)
                    sec_code, _, _ = compute_sector(trk["box"], orig_wh)
                    if cur_overlay_mode == "chams":
                        is_trk_occluded = FODTracker._is_occluded_by(trk["box"], hand_boxes)
                        render_chams_overlay(
                            vis_frame,
                            trk,
                            cname,
                            tier,
                            sec_code,
                            orig_wh,
                            bg_diff_map=bg_diff_for_chams,
                            box_scale=vis_scale,
                            chams_cache=chams_cache,
                            frame_idx=frame_idx,
                            is_occluded=is_trk_occluded,
                        )
                    else:
                        x1, y1, x2, y2 = [int(round(v * vis_scale)) for v in trk["box"]]
                        color = risk_color(tier)
                        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                        label = f"[{tier}] {cname} {trk['score']:.2f} #{trk['track_id']} {sec_code} {trk['dwell_sec']:.1f}s"
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
                        ly = max(th + 8, y1 - 4)
                        cv2.rectangle(vis_frame, (x1, ly - th - 6), (x1 + tw + 8, ly + 2), (10, 14, 22), -1)
                        cv2.putText(vis_frame, label, (x1 + 4, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)

                hud_color = (
                    (80, 235, 120)
                    if runway_status == "CLEAR"
                    else ((60, 220, 255) if runway_status == "CAUTION_MODERATE" else ((40, 175, 255) if runway_status == "CAUTION_HIGH" else (70, 70, 255)))
                )
                c7x_tag = f" | C7x:{c7x_ms:.1f}ms" if c7x_ms is not None else ""
                imu_tag = " | IMU:SARSINTI!" if imu_shaking else ""
                cal_tag = (
                    f" | KALIBRASYON:{bg_snap['remaining_sec']:.1f}s"
                    if bg_snap["calibrating"]
                    else (" | BG-REF" if bg_snap["has_reference"] else "")
                )
                hud = f"{provider_tag}{cal_tag} | {orig_w}x{orig_h} | {display_fps:.1f} FPS{c7x_tag}{imu_tag} | {runway_status} | FOD:{len(confirmed)}"
                cv2.rectangle(vis_frame, (0, 0), (vw, 32), (8, 12, 20), -1)
                cv2.putText(vis_frame, hud, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, hud_color, 2)

            with runtime_lock:
                runtime_cfg["latest_frame"] = vis_frame
                runtime_cfg["display_fps"] = display_fps

            if video_recorder is not None and is_web_rec:
                video_recorder.submit(vis_frame)

            telemetry_list, active_sectors = incidents.update(confirmed, classes, orig_wh, vis_frame, imu_shaking=imu_shaking)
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
                        "camera_res": f"{orig_w}x{orig_h}",
                        "fps": round(display_fps, 1),
                        "npu_fps_cap": round(npu_cap_fps, 1),
                        "latency_ms": round(infer_ms, 1),
                        "c7x_ms": round(c7x_ms, 2) if c7x_ms is not None else 0.0,
                        "active_cores": active_cores,
                        "dual_zoom": zoom_active,
                        "zoom_mode": zoom_mode_lbl,
                        "conf_th": round(cur_conf_th, 2),
                        "hybrid_enabled": cur_hybrid,
                        "overlay_mode": cur_overlay_mode,
                        "bg": bg_snap,
                        "camera_isp": camera_isp.snapshot(),
                        "recording": rec_status,
                        "imu": imu_state,
                        "runway_status": runway_status,
                        "frame_idx": frame_idx,
                        "active_sectors": active_sectors,
                        "confirmed_fod": telemetry_list,
                        "recent_events": recent_events,
                    }
                    has_viewers = web_state["stream_clients"] > 0
                if has_viewers and jpeg_encoder is not None:
                    enc_frame = vis_frame.copy() if (save_video or display or is_web_rec) else vis_frame
                    jpeg_encoder.submit(enc_frame, frame_idx)

            if save_video and writer is None:
                fh, fw = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(save_video), fourcc, fps_out, (fw, fh))

            if writer is not None:
                writer.write(vis_frame)

            if display:
                if display_infer_exec is not None:
                    pending_display_frame = vis_frame
                else:
                    try:
                        cv2.imshow("ErgeneCore FOD Edge AI", vis_frame)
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
        if video_recorder is not None:
            video_recorder.close()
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
    parser.add_argument("--cam-width", type=int, default=1280)
    parser.add_argument("--cam-height", type=int, default=720)
    parser.add_argument("--cam-fourcc", default="auto")
    parser.add_argument("--calibrate-bg", type=float, default=0.0)
    parser.add_argument("--hybrid-fod", action="store_true", help="Bilinmeyen cisimler icin BG-REF UnknownFOD enjeksiyonunu ac")
    parser.add_argument("--no-hybrid-fod", action="store_true", help="Geriye donuk uyumluluk (varsayilan olarak kapali)")
    parser.add_argument("--udp-json", default=None)
    parser.add_argument("--no-delegate", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()

    use_tidl = not (args.no_delegate or args.cpu_only)

    if args.camera is not None:
        cam_conf = args.conf if args.conf is not None else 0.25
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
            hybrid_fod=bool(args.hybrid_fod and not args.no_hybrid_fod),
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
