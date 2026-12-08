import argparse
import collections
import ctypes
import fcntl
import gc
import glob
import json
import math
import os
import platform
import queue
import signal
import struct
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn

import cv2
import numpy as np
import onnxruntime as ort

try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    HAS_PYCOCO = True
except ImportError:
    HAS_PYCOCO = False


LOWLIGHT_LUT = (((np.arange(256, dtype=np.float32) / 255.0) ** 0.65) * 255.0).clip(0, 255).astype(np.uint8)

CRITICAL_CLASSES = {
    "Bolt",
    "BoltNutSet",
    "BoltWasher",
    "Nut",
    "Washer",
    "Screw",
    "Nail",
    "Wire",
    "MetalPart",
    "MetalSheet",
    "Pliers",
    "Wrench",
    "AdjustableWrench",
    "Cutter",
    "Screwdriver",
    "Hammer",
    "FuelCap",
}

HIGH_CLASSES = {
    "AdjustableClamp",
    "ClampPart",
    "Battery",
    "Rock",
    "Hose",
    "LuggagePart",
    "Wood",
}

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
      <h2 style="margin:0 0 10px 0;">ErgeneCore · T3 Gemstone O1 Canli FOD Radar</h2>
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
let streamDown = false;
let lastFrame = -1;
async function poll(){
  try{
    const r = await fetch("/api/status");
    const d = await r.json();
    const curFrame = d.frame_idx || 0;
    if(streamDown || (lastFrame >= 0 && curFrame < lastFrame)){
      document.getElementById("stream").src = "/stream.mjpg?t=" + Date.now();
      streamDown = false;
    }
    lastFrame = curFrame;
    const b = document.getElementById("banner");
    b.className = "banner " + d.runway_status;
    b.textContent = labels[d.runway_status] || d.runway_status;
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
      const tier = secMap[code] || "";
      el.className = "sector-cell" + (tier ? (" s-" + tier) : "");
      el.textContent = code + " · " + secNames[code] + (tier ? (" [" + tier + "]") : "");
    }
    document.getElementById("rows").innerHTML = (d.confirmed_fod || []).map(x =>
      "<tr><td>ID-" + x.track_id + "</td><td>" + x.class_name + "</td><td>" + (x.sector || "-") + "</td><td class='t-" + x.risk_tier + "'>" + x.risk_tier + "</td><td>" + x.state + "</td><td>" + x.score.toFixed(2) + "</td><td>" + x.dwell_sec.toFixed(1) + "s</td></tr>"
    ).join("");
    document.getElementById("events").innerHTML = (d.recent_events || []).slice(0, 15).map(e =>
      "<tr><td>" + e.time_str + "</td><td>ID-" + e.track_id + "</td><td>" + e.class_name + "</td><td>" + e.sector + "</td><td class='t-" + e.risk_tier + "'>" + e.risk_tier + "</td><td>" + e.dwell_sec.toFixed(1) + "s</td><td>" + (e.snapshot_url ? ("<a class='snap-link' href='" + e.snapshot_url + "' target='_blank'>Kanit</a>") : "-") + "</td></tr>"
    ).join("");
  }catch(e){streamDown = true;}
}
setInterval(poll, 400);
poll();
</script>
</body>
</html>
"""


def get_risk_tier(class_name):
    if class_name in CRITICAL_CLASSES:
        return "CRITICAL"
    if class_name in HIGH_CLASSES:
        return "HIGH"
    return "MODERATE"


def risk_color(tier):
    if tier == "CRITICAL":
        return (0, 0, 255)
    if tier == "HIGH":
        return (0, 140, 255)
    return (0, 220, 220)


def load_classes(classes_file):
    with open(classes_file, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def parse_input_spec(input_meta):
    shape = list(input_meta.shape)
    type_str = str(input_meta.type)
    if "uint8" in type_str:
        dtype = np.uint8
    elif "int8" in type_str:
        dtype = np.int8
    elif "float16" in type_str:
        dtype = np.float16
    else:
        dtype = np.float32

    if len(shape) == 4 and shape[1] == 3:
        layout = "NCHW"
        h = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else 416
        w = shape[3] if isinstance(shape[3], int) and shape[3] > 0 else 416
    elif len(shape) == 4 and shape[3] == 3:
        layout = "NHWC"
        h = shape[1] if isinstance(shape[1], int) and shape[1] > 0 else 416
        w = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else 416
    else:
        layout = "NCHW"
        h = 416
        w = 416

    return input_meta.name, (int(h), int(w)), layout, dtype


_YOLOX_GRID_CACHE = {}


def apply_lowlight_lut(image):
    h, w = image.shape[:2]
    sample = image[::8, ::8] if (h >= 16 and w >= 16) else image
    if float(sample.mean()) < 75.0:
        return cv2.LUT(image, LOWLIGHT_LUT)
    return image


def preprocess_corner(image, target_hw, layout, dtype, enhance_lowlight=False, scratch_canvas=None):
    if enhance_lowlight:
        image = apply_lowlight_lut(image)

    orig_h, orig_w = image.shape[:2]
    target_h, target_w = target_hw
    scale = min(target_h / float(orig_h), target_w / float(orig_w))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    if new_w == target_w and new_h == target_h:
        if (orig_w, orig_h) == (target_w, target_h):
            canvas = image
        elif scratch_canvas is not None and scratch_canvas.shape[:2] == (target_h, target_w):
            cv2.resize(image, (target_w, target_h), dst=scratch_canvas, interpolation=cv2.INTER_LINEAR)
            canvas = scratch_canvas
        else:
            canvas = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    else:
        if scratch_canvas is not None and scratch_canvas.shape[:2] == (target_h, target_w):
            canvas = scratch_canvas
        else:
            canvas = np.empty((target_h, target_w, 3), dtype=np.uint8)

        if (orig_w, orig_h) != (new_w, new_h):
            if new_w == target_w:
                cv2.resize(image, (new_w, new_h), dst=canvas[0:new_h, :], interpolation=cv2.INTER_LINEAR)
            else:
                canvas[0:new_h, 0:new_w] = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            canvas[0:new_h, 0:new_w] = image

        if new_h < target_h:
            canvas[new_h:target_h, :] = 114
        if new_w < target_w:
            canvas[0:new_h, new_w:target_w] = 114

    if dtype == np.float32 and layout == "NCHW":
        tensor = cv2.dnn.blobFromImage(canvas, scalefactor=1.0, size=(target_w, target_h), swapRB=False, crop=False)
        return tensor, scale, (orig_w, orig_h)

    if dtype == np.uint8:
        if layout == "NCHW":
            tensor = np.ascontiguousarray(np.transpose(canvas, (2, 0, 1))[None])
        else:
            base = canvas.copy() if canvas is scratch_canvas else canvas
            tensor = np.ascontiguousarray(base[None])
        return tensor, scale, (orig_w, orig_h)

    tensor = canvas.astype(dtype)
    if layout == "NCHW":
        tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.ascontiguousarray(tensor[None])
    return tensor, scale, (orig_w, orig_h)


def fast_nms(boxes_xyxy, scores, class_ids, conf_threshold=0.25, iou_threshold=0.65, max_candidates=400):
    n = len(boxes_xyxy)
    if n == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)

    if max_candidates and n > max_candidates:
        top_idx = np.argpartition(-scores, max_candidates)[:max_candidates]
        boxes_xyxy = boxes_xyxy[top_idx]
        scores = scores[top_idx]
        class_ids = class_ids[top_idx]

    max_offset = 7680.0
    offsets = class_ids.astype(np.float32) * max_offset
    bboxes_xywh = np.column_stack([
        boxes_xyxy[:, 0] + offsets,
        boxes_xyxy[:, 1] + offsets,
        boxes_xyxy[:, 2] - boxes_xyxy[:, 0],
        boxes_xyxy[:, 3] - boxes_xyxy[:, 1],
    ]).tolist()

    indices = cv2.dnn.NMSBoxes(
        bboxes=bboxes_xywh,
        scores=scores.tolist(),
        score_threshold=float(conf_threshold),
        nms_threshold=float(iou_threshold),
    )

    if len(indices) == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)

    keep = np.array(indices).flatten()
    return boxes_xyxy[keep], scores[keep], class_ids[keep]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _build_yolox_grids(target_hw, strides=(8, 16, 32)):
    cache_key = (int(target_hw[0]), int(target_hw[1]), tuple(strides))
    cached = _YOLOX_GRID_CACHE.get(cache_key)
    if cached is not None:
        return cached
    target_h, target_w = cache_key[0], cache_key[1]
    grids = []
    expanded_strides = []
    for s in strides:
        fh, fw = int(target_h // s), int(target_w // s)
        gy, gx = np.meshgrid(np.arange(fh, dtype=np.float32), np.arange(fw, dtype=np.float32), indexing="ij")
        grid = np.stack([gx, gy], axis=-1).reshape(-1, 2)
        grids.append(grid)
        expanded_strides.append(np.full((fh * fw, 1), float(s), dtype=np.float32))
    res = (np.concatenate(grids, axis=0), np.concatenate(expanded_strides, axis=0))
    _YOLOX_GRID_CACHE[cache_key] = res
    return res


def _decode_multiscale_heads(outputs, target_hw, scale, orig_wh, num_classes, conf_threshold, iou_threshold):
    orig_w, orig_h = orig_wh
    target_h, target_w = target_hw
    expected_cols = 5 + num_classes
    valid_channels = {1, 4, 5, num_classes, expected_cols}
    by_hw = {}

    for arr in outputs:
        a = np.asarray(arr)
        if a.ndim == 3:
            a = np.expand_dims(a, axis=0)
        if a.ndim != 4:
            return None
        if int(a.shape[1]) in valid_channels:
            nchw = a
        elif int(a.shape[3]) in valid_channels:
            nchw = np.transpose(a, (0, 3, 1, 2))
        else:
            return None
        hw = (int(nchw.shape[2]), int(nchw.shape[3]))
        by_hw.setdefault(hw, []).append(nchw[0].astype(np.float32))

    all_boxes = []
    all_scores = []
    all_cids = []

    for (feat_h, feat_w), tensors in sorted(by_hw.items(), key=lambda kv: -(kv[0][0] * kv[0][1])):
        reg = obj = cls_t = None
        if len(tensors) == 1 and tensors[0].shape[0] == expected_cols:
            merged = tensors[0]
            reg, obj, cls_t = merged[0:4], merged[4:5], merged[5:expected_cols]
        else:
            for t in tensors:
                c = int(t.shape[0])
                if c == num_classes and cls_t is None:
                    cls_t = t
                elif c == 4 and reg is None:
                    reg = t
                elif c == 1 and obj is None:
                    obj = t
                elif c == 5 and reg is None and obj is None:
                    reg, obj = t[0:4], t[4:5]
        if reg is None or obj is None or cls_t is None:
            return None

        obj_map = obj[0]
        if obj_map.min() < 0.0 or obj_map.max() > 1.0:
            obj_map = _sigmoid(obj_map)

        gy_idx, gx_idx = np.where(obj_map >= conf_threshold)
        if len(gy_idx) == 0:
            continue

        obj_cand = obj_map[gy_idx, gx_idx]
        cls_cand = cls_t[:, gy_idx, gx_idx].T
        if cls_cand.min() < 0.0 or cls_cand.max() > 1.0:
            cls_cand = _sigmoid(cls_cand)

        cids = cls_cand.argmax(axis=1).astype(np.int64)
        scores = obj_cand * cls_cand.max(axis=1)
        keep = scores >= conf_threshold
        if not keep.any():
            continue

        gy_idx = gy_idx[keep]
        gx_idx = gx_idx[keep]
        scores = scores[keep]
        cids = cids[keep]
        reg_cand = reg[:, gy_idx, gx_idx].T

        stride_y = float(target_h) / float(feat_h)
        stride_x = float(target_w) / float(feat_w)
        cx = (reg_cand[:, 0] + gx_idx.astype(np.float32)) * stride_x
        cy = (reg_cand[:, 1] + gy_idx.astype(np.float32)) * stride_y
        bw = np.exp(np.clip(reg_cand[:, 2], -10.0, 10.0)) * stride_x
        bh = np.exp(np.clip(reg_cand[:, 3], -10.0, 10.0)) * stride_y

        x1 = np.clip((cx - bw * 0.5) / float(scale), 0.0, float(orig_w))
        y1 = np.clip((cy - bh * 0.5) / float(scale), 0.0, float(orig_h))
        x2 = np.clip((cx + bw * 0.5) / float(scale), 0.0, float(orig_w))
        y2 = np.clip((cy + bh * 0.5) / float(scale), 0.0, float(orig_h))
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        area_ok = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        if area_ok.any():
            all_boxes.append(boxes[area_ok])
            all_scores.append(scores[area_ok])
            all_cids.append(cids[area_ok])

    if not all_boxes:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)

    return fast_nms(
        np.concatenate(all_boxes, axis=0),
        np.concatenate(all_scores, axis=0),
        np.concatenate(all_cids, axis=0),
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )


def decode_outputs(outputs, scale, orig_wh, num_classes, conf_threshold=0.01, iou_threshold=0.65, target_hw=(416, 416)):
    orig_w, orig_h = orig_wh
    if len(outputs) == 2:
        out0 = np.asarray(outputs[0])
        out1 = np.asarray(outputs[1])
        dets_raw = labels_raw = None
        if out0.ndim >= 2 and out0.shape[-1] == 5 and (out0.size // 5) == out1.size:
            dets_raw, labels_raw = out0, out1
        elif out1.ndim >= 2 and out1.shape[-1] == 5 and (out1.size // 5) == out0.size:
            dets_raw, labels_raw = out1, out0

        if dets_raw is not None:
            dets = dets_raw.reshape(-1, 5).astype(np.float32)
            labels = np.rint(labels_raw.reshape(-1)).astype(np.int64)

            valid = (
                np.isfinite(dets).all(axis=1)
                & (dets[:, 4] >= conf_threshold)
                & (labels >= 0)
                & (labels < num_classes)
            )
            if not valid.any():
                return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)

            dets = dets[valid]
            labels = labels[valid]
            boxes = dets[:, :4] / float(scale)
            boxes[:, 0] = np.clip(boxes[:, 0], 0.0, float(orig_w))
            boxes[:, 1] = np.clip(boxes[:, 1], 0.0, float(orig_h))
            boxes[:, 2] = np.clip(boxes[:, 2], 0.0, float(orig_w))
            boxes[:, 3] = np.clip(boxes[:, 3], 0.0, float(orig_h))
            area_ok = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            return boxes[area_ok], dets[area_ok, 4], labels[area_ok]

    if len(outputs) >= 2:
        multi = _decode_multiscale_heads(
            outputs, target_hw, scale, orig_wh, num_classes, conf_threshold, iou_threshold
        )
        if multi is not None:
            return multi
        raise ValueError(f"Beklenmeyen coklu cikis sekilleri: {[np.asarray(o).shape for o in outputs]}")

    raw0 = np.asarray(outputs[0])
    if raw0.ndim == 4:
        multi = _decode_multiscale_heads(
            outputs, target_hw, scale, orig_wh, num_classes, conf_threshold, iou_threshold
        )
        if multi is not None:
            return multi

    preds = (np.squeeze(raw0, axis=0) if raw0.ndim == 3 and raw0.shape[0] == 1 else raw0).astype(np.float32)
    expected_cols = 5 + num_classes
    if preds.ndim != 2 or preds.shape[1] != expected_cols:
        raise ValueError(f"Beklenmeyen cikis sekli: {preds.shape}, beklenen [N, {expected_cols}]")
    if preds.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)

    grid_xy, exp_stride = _build_yolox_grids(target_hw)
    needs_grid_decode = preds.shape[0] == grid_xy.shape[0] and float(preds[:, 2:4].max()) < 15.0

    obj_scores = preds[:, 4]
    if obj_scores.min() < 0.0 or obj_scores.max() > 1.0:
        obj_scores = _sigmoid(obj_scores)

    obj_mask = obj_scores >= conf_threshold
    if not obj_mask.any():
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)

    cand = preds[obj_mask]
    obj_cand = obj_scores[obj_mask]
    cls_conf = cand[:, 5:]
    if cls_conf.min() < 0.0 or cls_conf.max() > 1.0:
        cls_conf = _sigmoid(cls_conf)
    class_ids = cls_conf.argmax(axis=1).astype(np.int64)
    scores = obj_cand * cls_conf.max(axis=1)

    score_mask = scores >= conf_threshold
    if not score_mask.any():
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)

    cand = cand[score_mask]
    scores = scores[score_mask]
    class_ids = class_ids[score_mask]

    if needs_grid_decode:
        g_sub = grid_xy[obj_mask][score_mask]
        s_sub = exp_stride[obj_mask][score_mask, 0]
        cx = (cand[:, 0] + g_sub[:, 0]) * s_sub
        cy = (cand[:, 1] + g_sub[:, 1]) * s_sub
        bw = np.exp(np.clip(cand[:, 2], -10.0, 10.0)) * s_sub
        bh = np.exp(np.clip(cand[:, 3], -10.0, 10.0)) * s_sub
    else:
        cx, cy, bw, bh = cand[:, 0], cand[:, 1], cand[:, 2], cand[:, 3]

    x1 = np.clip((cx - bw / 2.0) / float(scale), 0.0, float(orig_w))
    y1 = np.clip((cy - bh / 2.0) / float(scale), 0.0, float(orig_h))
    x2 = np.clip((cx + bw / 2.0) / float(scale), 0.0, float(orig_w))
    y2 = np.clip((cy + bh / 2.0) / float(scale), 0.0, float(orig_h))
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    return fast_nms(boxes, scores, class_ids, conf_threshold=conf_threshold, iou_threshold=iou_threshold)


def compute_iou_xyxy(box_a, box_b):
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def box_center(box):
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def compute_sector(box, frame_wh):
    w = max(float(frame_wh[0]), 1.0)
    h = max(float(frame_wh[1]), 1.0)
    cx = min(max((float(box[0]) + float(box[2])) * 0.5, 0.0), w - 1e-3)
    cy = min(max((float(box[1]) + float(box[3])) * 0.5, 0.0), h - 1e-3)
    col = min(2, max(0, int((cx / w) * 3.0)))
    row = min(2, max(0, int((cy / h) * 3.0)))
    cols = ("SOL", "ORTA", "SAG")
    rows = ("UZAK", "ORTA", "YAKIN")
    code = f"{'ABC'[row]}{col + 1}"
    label = f"{cols[col]}-{rows[row]}"
    return code, label, row * 3 + col


def compute_zoom_crop(orig_w, orig_h, target_hw):
    target_h, target_w = target_hw
    if orig_w <= int(target_w * 1.25) and orig_h <= int(target_h * 1.25):
        return None
    min_dim = min(orig_w, orig_h)
    side = min(min_dim, max(min(target_w, target_h), int(round(min_dim * 0.72))))
    cx1 = (orig_w - side) // 2
    cy1 = (orig_h - side) // 2
    return (cx1, cy1, cx1 + side, cy1 + side)


def merge_foveated_detections(full_dets, zoom_dets, crop_rect, orig_wh, conf_threshold, iou_threshold=0.55):
    f_boxes, f_scores, f_cids = full_dets
    z_boxes, z_scores, z_cids = zoom_dets
    if crop_rect is None or len(z_boxes) == 0:
        return full_dets

    cx1, cy1, cx2, cy2 = crop_rect
    orig_w, orig_h = orig_wh
    cw = float(cx2 - cx1)
    ch = float(cy2 - cy1)
    margin = 6.0

    keep_z = np.ones(len(z_boxes), dtype=bool)
    if cx1 > 0:
        keep_z &= z_boxes[:, 0] > margin
    if cy1 > 0:
        keep_z &= z_boxes[:, 1] > margin
    if cx2 < orig_w:
        keep_z &= z_boxes[:, 2] < (cw - margin)
    if cy2 < orig_h:
        keep_z &= z_boxes[:, 3] < (ch - margin)

    if not keep_z.any():
        return full_dets

    z_boxes_s = z_boxes[keep_z].copy()
    z_boxes_s[:, [0, 2]] += float(cx1)
    z_boxes_s[:, [1, 3]] += float(cy1)
    z_scores_s = z_scores[keep_z]
    z_cids_s = z_cids[keep_z]

    if len(f_boxes) == 0:
        return z_boxes_s, z_scores_s, z_cids_s

    all_boxes = np.concatenate([f_boxes, z_boxes_s], axis=0)
    all_scores = np.concatenate([f_scores, z_scores_s], axis=0)
    all_cids = np.concatenate([f_cids, z_cids_s], axis=0)

    boxes, scores, cids = fast_nms(
        all_boxes, all_scores, all_cids, conf_threshold=conf_threshold, iou_threshold=iou_threshold
    )
    if len(boxes) <= 1:
        return boxes, scores, cids

    order = np.argsort(-scores)
    boxes = boxes[order]
    scores = scores[order]
    cids = cids[order]
    areas = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    suppressed = np.zeros(len(boxes), dtype=bool)
    for i in range(len(boxes)):
        if suppressed[i]:
            continue
        for j in range(i + 1, len(boxes)):
            if suppressed[j] or cids[i] != cids[j]:
                continue
            ix1 = max(boxes[i, 0], boxes[j, 0])
            iy1 = max(boxes[i, 1], boxes[j, 1])
            ix2 = min(boxes[i, 2], boxes[j, 2])
            iy2 = min(boxes[i, 3], boxes[j, 3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter > 0.0 and (inter / min(areas[i], areas[j])) >= 0.82:
                suppressed[j] = True
    keep = ~suppressed
    return boxes[keep], scores[keep], cids[keep]


class FODTracker:
    def __init__(self, high_thresh=0.30, low_thresh=None, alpha=0.65, min_hits=3, max_age=5):
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh) if low_thresh is not None else max(0.12, self.high_thresh * 0.45)
        self.alpha = alpha
        self.min_hits = min_hits
        self.max_age = max_age
        self.next_id = 1
        self.tracks = []

    def _match_stage(
        self, indices, boxes, scores, class_ids, iou_thr, matched_tracks, now, diag, imu_shaking, same_class=True, is_low_stage=False
    ):
        matched_dets = set()
        for det_idx in indices:
            box = boxes[det_idx].astype(np.float32)
            score = float(scores[det_idx])
            cid = int(class_ids[det_idx])

            best_iou = iou_thr
            best_trk_idx = -1
            for trk_idx, trk in enumerate(self.tracks):
                if trk_idx in matched_tracks:
                    continue
                if same_class and trk["class_id"] != cid:
                    continue
                iou = compute_iou_xyxy(box, trk["box"])
                if iou >= best_iou:
                    best_iou = iou
                    best_trk_idx = trk_idx

            if best_trk_idx >= 0:
                trk = self.tracks[best_trk_idx]
                trk["box"] = self.alpha * box + (1.0 - self.alpha) * trk["box"]
                new_cx, new_cy = box_center(trk["box"])
                old_cx, old_cy = trk["prev_center"]
                disp = float(((new_cx - old_cx) ** 2 + (new_cy - old_cy) ** 2) ** 0.5)
                dt = min(1.0, max(1.0 / 120.0, now - trk["last_seen_ts"]))
                norm_vel = (disp / diag) / dt
                trk["norm_speed"] = 0.5 * norm_vel + 0.5 * trk["norm_speed"]
                trk["prev_center"] = (new_cx, new_cy)
                trk["score"] = 0.7 * score + 0.3 * trk["score"]
                votes = trk["class_votes"]
                for k in list(votes.keys()):
                    votes[k] *= 0.85
                votes[cid] = votes.get(cid, 0.0) + score
                trk["class_id"] = max(votes, key=votes.get)
                trk["hits"] += 1
                trk["misses"] = 0
                trk["low_hits"] = (trk.get("low_hits", 0) + 1) if is_low_stage else 0
                trk["last_seen_ts"] = now
                if not trk["confirmed"] and trk["hits"] >= self.min_hits:
                    trk["confirmed"] = True
                    if trk["track_id"] == 0:
                        trk["track_id"] = self.next_id
                        self.next_id += 1
                if not imu_shaking:
                    trk["state"] = "STATIONARY" if trk["norm_speed"] < 0.035 else "MOVING"
                trk["dwell_sec"] = round(max(0.0, now - trk["first_seen_ts"]), 1)
                matched_tracks.add(best_trk_idx)
                matched_dets.add(det_idx)
        return matched_dets

    def update(self, boxes, scores, class_ids, now=None, frame_wh=(1280, 720), imu_shaking=False):
        now = time.monotonic() if now is None else float(now)
        diag = max(100.0, math.hypot(float(frame_wh[0]), float(frame_wh[1])))
        matched_tracks = set()
        scores_arr = np.asarray(scores, dtype=np.float32)

        order = np.argsort(-scores_arr) if len(scores_arr) > 0 else []
        high_indices = [int(i) for i in order if scores_arr[i] >= self.high_thresh]
        low_indices = [int(i) for i in order if self.low_thresh <= scores_arr[i] < self.high_thresh]

        matched_high = self._match_stage(
            high_indices, boxes, scores_arr, class_ids, 0.30, matched_tracks, now, diag, imu_shaking, same_class=True, is_low_stage=False
        )
        rem_high = [i for i in high_indices if i not in matched_high]
        if rem_high:
            matched_high |= self._match_stage(
                rem_high, boxes, scores_arr, class_ids, 0.65, matched_tracks, now, diag, imu_shaking, same_class=False, is_low_stage=False
            )

        matched_low = self._match_stage(
            low_indices, boxes, scores_arr, class_ids, 0.35, matched_tracks, now, diag, imu_shaking, same_class=True, is_low_stage=True
        )
        rem_low = [i for i in low_indices if i not in matched_low]
        if rem_low:
            self._match_stage(
                rem_low, boxes, scores_arr, class_ids, 0.70, matched_tracks, now, diag, imu_shaking, same_class=False, is_low_stage=True
            )

        surviving = []
        for trk_idx, trk in enumerate(self.tracks):
            if trk_idx not in matched_tracks:
                trk["misses"] += 1
            if trk.get("low_hits", 0) > 8 or trk["score"] < self.high_thresh * 0.80:
                trk["misses"] = self.max_age + 1
            if trk["misses"] <= self.max_age:
                surviving.append(trk)

        for det_idx in high_indices:
            if det_idx not in matched_high:
                box = boxes[det_idx].astype(np.float32)
                cid = int(class_ids[det_idx])
                sc = float(scores_arr[det_idx])
                confirmed_now = self.min_hits <= 1
                tid = 0
                if confirmed_now:
                    tid = self.next_id
                    self.next_id += 1
                surviving.append(
                    {
                        "track_id": tid,
                        "box": box,
                        "prev_center": box_center(box),
                        "norm_speed": 0.0,
                        "state": "STATIONARY",
                        "first_seen_ts": now,
                        "last_seen_ts": now,
                        "dwell_sec": 0.0,
                        "score": sc,
                        "class_id": cid,
                        "class_votes": {cid: sc},
                        "hits": 1,
                        "low_hits": 0,
                        "misses": 0,
                        "confirmed": confirmed_now,
                        "snapshot_saved": False,
                    }
                )

        self.tracks = surviving
        return [t for t in self.tracks if t["confirmed"]]


def compute_runway_status(confirmed_tracks, classes):
    if not confirmed_tracks:
        return "CLEAR"
    for trk in confirmed_tracks:
        if get_risk_tier(classes[trk["class_id"]]) == "CRITICAL":
            return "CLOSED_CRITICAL"
    return "CAUTION_HIGH"


def configure_runtime_threads(tidl_active):
    if tidl_active:
        cv2.setNumThreads(1)
        return 1
    return os.cpu_count() or 4


def extract_ti_c7x_ms(session):
    if not hasattr(session, "get_TI_benchmark_data"):
        return None
    try:
        data = session.get_TI_benchmark_data()
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    subgraphs = sorted(
        {
            k[len("ts:subgraph_") : -len("_proc_start")]
            for k in data
            if k.startswith("ts:subgraph_") and k.endswith("_proc_start")
        }
    )
    total_ns = 0.0
    for sg in subgraphs:
        end_k = f"ts:subgraph_{sg}_proc_end"
        start_k = f"ts:subgraph_{sg}_proc_start"
        if end_k in data and start_k in data:
            diff = float(data[end_k]) - float(data[start_k])
            if diff > 0.0:
                total_ns += diff
    return (total_ns / 1e6) if total_ns > 0.0 else None


def build_session(model_path, use_tidl=True, artifacts_dir=None, core_number=1):
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Model dosyasi bulunamadi: {model_path}")

    avail = ort.get_available_providers()
    resolved_artifacts = Path(artifacts_dir) if artifacts_dir else Path(model_path).parent / "artifacts"
    tidl_ready = (
        use_tidl
        and "TIDLExecutionProvider" in avail
        and resolved_artifacts.is_dir()
        and any(resolved_artifacts.iterdir())
    )

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = configure_runtime_threads(tidl_ready)
    if tidl_ready:
        sess_options.inter_op_num_threads = 1
    sess_options.log_severity_level = 3

    active_provider = "CPUExecutionProvider"
    session = None

    if tidl_ready:
        tidl_opts = {
            "artifacts_folder": str(resolved_artifacts),
            "debug_level": 0,
            "core_number": int(core_number),
        }
        tidl_tools = os.environ.get("TIDL_TOOLS_PATH")
        if tidl_tools:
            tidl_opts["tidl_tools_path"] = tidl_tools
        try:
            session = ort.InferenceSession(
                str(model_path),
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[tidl_opts, {}],
                sess_options=sess_options,
            )
            active_provider = "TIDLExecutionProvider"
            print(f"TIDL hizlandirici aktif (c7x_{core_number}, artifacts: {resolved_artifacts})")
        except Exception as e:
            print(f"TIDL (c7x_{core_number}) baslatilamadi, geri donus yapiliyor: {e}")

    if session is None:
        if core_number > 1:
            return None, "CPUExecutionProvider"
        sess_options.intra_op_num_threads = configure_runtime_threads(False)
        session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
            sess_options=sess_options,
        )
        print("CPUExecutionProvider aktif")

    return session, active_provider


def _warmup_session(session, count=4):
    input_name, target_hw, layout, dtype = parse_input_spec(session.get_inputs()[0])
    output_names = [o.name for o in session.get_outputs()]
    dummy_shape = (1, 3, target_hw[0], target_hw[1]) if layout == "NCHW" else (1, target_hw[0], target_hw[1], 3)
    dummy = np.zeros(dummy_shape, dtype=dtype)
    for _ in range(count):
        session.run(output_names, {input_name: dummy})


def build_session_pool(model_path, use_tidl=True, artifacts_dir=None, cores="auto"):
    sess1, active_provider = build_session(
        model_path, use_tidl=use_tidl, artifacts_dir=artifacts_dir, core_number=1
    )
    _warmup_session(sess1, count=4)
    sessions = [sess1]

    cores_str = str(cores).lower()
    want_dual = cores_str == "2" or (
        cores_str == "auto"
        and active_provider == "TIDLExecutionProvider"
        and not os.environ.get("TIDL_TOOLS_PATH")
        and platform.machine().lower() in ("aarch64", "arm64")
    )

    if want_dual and active_provider == "TIDLExecutionProvider":
        try:
            sess2, prov2 = build_session(
                model_path, use_tidl=True, artifacts_dir=artifacts_dir, core_number=2
            )
            if sess2 is not None and prov2 == "TIDLExecutionProvider":
                _warmup_session(sess2, count=2)
                sessions.append(sess2)
                print("Cift C7x+MMA (c7x_1 + c7x_2 = 4 TOPS) paralel oturum aktif")
            else:
                print("c7x_2 TIDL saglayicisi acilamadi, tek C7x ile devam edilecek")
        except Exception as e:
            print(f"c7x_2 baslatilamadi, tek C7x ile devam edilecek: {e}")

    return sessions, active_provider


def compute_iou_matrix(dt_boxes, gt_boxes):
    if len(dt_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(dt_boxes), len(gt_boxes)), dtype=np.float64)

    dx1 = dt_boxes[:, 0:1]
    dy1 = dt_boxes[:, 1:2]
    dx2 = dx1 + dt_boxes[:, 2:3]
    dy2 = dy1 + dt_boxes[:, 3:4]

    gx1 = gt_boxes[:, 0:1].T
    gy1 = gt_boxes[:, 1:2].T
    gx2 = gx1 + gt_boxes[:, 2:3].T
    gy2 = gy1 + gt_boxes[:, 3:4].T

    iw = np.maximum(0.0, np.minimum(dx2, gx2) - np.maximum(dx1, gx1))
    ih = np.maximum(0.0, np.minimum(dy2, gy2) - np.maximum(dy1, gy1))
    inter = iw * ih

    d_area = np.maximum(0.0, dt_boxes[:, 2:3] * dt_boxes[:, 3:4])
    g_area = np.maximum(0.0, gt_boxes[:, 2:3].T * gt_boxes[:, 3:4].T)
    union = d_area + g_area - inter
    return np.where(union > 0.0, inter / union, 0.0)


def evaluate_coco_map_numpy(coco_gt, coco_dt):
    if not coco_gt["annotations"] or not coco_dt:
        return 0.0, 0.0, 0.0

    iou_thrs = np.linspace(0.5, 0.95, 10)
    rec_thrs = np.linspace(0.0, 1.0, 101)
    max_dets = 100

    gt_by_cat_img = {}
    gt_count_by_cat = {}
    for ann in coco_gt["annotations"]:
        cid = ann["category_id"]
        iid = ann["image_id"]
        gt_by_cat_img.setdefault((cid, iid), []).append(ann["bbox"])
        gt_count_by_cat[cid] = gt_count_by_cat.get(cid, 0) + 1

    dt_by_cat_img = {}
    for det in coco_dt:
        key = (det["category_id"], det["image_id"])
        dt_by_cat_img.setdefault(key, []).append((det["score"], det["bbox"]))

    img_ids = [img["id"] for img in coco_gt["images"]]
    cat_ids = [cat["id"] for cat in coco_gt["categories"]]

    aps = np.full((len(iou_thrs), len(cat_ids)), -1.0, dtype=np.float64)
    ars = np.full((len(iou_thrs), len(cat_ids)), -1.0, dtype=np.float64)

    for c_idx, cid in enumerate(cat_ids):
        n_gt = gt_count_by_cat.get(cid, 0)
        if n_gt == 0:
            continue

        all_scores = []
        all_matches = [[] for _ in range(len(iou_thrs))]

        for iid in img_ids:
            dts = dt_by_cat_img.get((cid, iid), [])
            gts = gt_by_cat_img.get((cid, iid), [])
            if not dts:
                continue

            dts_sorted = sorted(dts, key=lambda x: -x[0])[:max_dets]
            dt_scores = np.array([x[0] for x in dts_sorted], dtype=np.float64)
            dt_boxes = np.array([x[1] for x in dts_sorted], dtype=np.float64)
            all_scores.append(dt_scores)

            if not gts:
                for t_idx in range(len(iou_thrs)):
                    all_matches[t_idx].append(np.zeros(len(dts_sorted), dtype=bool))
                continue

            gt_boxes = np.array(gts, dtype=np.float64)
            ious = compute_iou_matrix(dt_boxes, gt_boxes)

            for t_idx, thr in enumerate(iou_thrs):
                gt_matched = np.zeros(len(gts), dtype=bool)
                dt_matched = np.zeros(len(dts_sorted), dtype=bool)
                for d_idx in range(len(dts_sorted)):
                    best_iou = thr - 1e-10
                    best_g = -1
                    for g_idx in range(len(gts)):
                        if gt_matched[g_idx]:
                            continue
                        if ious[d_idx, g_idx] >= best_iou:
                            best_iou = ious[d_idx, g_idx]
                            best_g = g_idx
                    if best_g >= 0:
                        gt_matched[best_g] = True
                        dt_matched[d_idx] = True
                all_matches[t_idx].append(dt_matched)

        if not all_scores:
            aps[:, c_idx] = 0.0
            ars[:, c_idx] = 0.0
            continue

        scores_cat = np.concatenate(all_scores)
        order = np.argsort(-scores_cat, kind="mergesort")

        for t_idx in range(len(iou_thrs)):
            matches_cat = np.concatenate(all_matches[t_idx])[order]
            tp = np.cumsum(matches_cat).astype(np.float64)
            fp = np.cumsum(~matches_cat).astype(np.float64)
            rc = tp / float(n_gt)
            pr = tp / np.maximum(tp + fp, np.spacing(1))

            for i in range(len(pr) - 1, 0, -1):
                if pr[i] > pr[i - 1]:
                    pr[i - 1] = pr[i]

            inds = np.searchsorted(rc, rec_thrs, side="left")
            q = np.zeros(len(rec_thrs), dtype=np.float64)
            for r_i, pos in enumerate(inds):
                if pos < len(pr):
                    q[r_i] = pr[pos]

            aps[t_idx, c_idx] = float(np.mean(q))
            ars[t_idx, c_idx] = float(rc[-1]) if len(rc) > 0 else 0.0

    valid_50 = aps[0][aps[0] > -1.0]
    valid_all = aps[aps > -1.0]
    valid_ar = ars[ars > -1.0]

    map50 = float(np.mean(valid_50)) if len(valid_50) > 0 else 0.0
    map5095 = float(np.mean(valid_all)) if len(valid_all) > 0 else 0.0
    ar100 = float(np.mean(valid_ar)) if len(valid_ar) > 0 else 0.0
    return map50, map5095, ar100


def evaluate_coco_map(coco_gt, coco_dt):
    if not coco_gt["annotations"] or not coco_dt:
        return 0.0, 0.0, 0.0

    if not HAS_PYCOCO:
        return evaluate_coco_map_numpy(coco_gt, coco_dt)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f_gt:
        json.dump(coco_gt, f_gt)
        gt_path = f_gt.name
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f_dt:
        json.dump(coco_dt, f_dt)
        dt_path = f_dt.name

    try:
        coco_gt_obj = COCO(gt_path)
        coco_dt_obj = coco_gt_obj.loadRes(dt_path)
        coco_eval = COCOeval(coco_gt_obj, coco_dt_obj, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        return float(coco_eval.stats[1]), float(coco_eval.stats[0]), float(coco_eval.stats[8])
    finally:
        os.unlink(gt_path)
        os.unlink(dt_path)


def prepare_frame(img_file, target_hw, layout, dtype, enhance_lowlight):
    image = cv2.imread(str(img_file))
    if image is None:
        return None
    tensor, scale, orig_wh = preprocess_corner(image, target_hw, layout, dtype, enhance_lowlight=enhance_lowlight)
    return img_file, orig_wh, tensor, scale


def run_benchmark(
    model_path, test_seti, classes_file, use_tidl=True, artifacts_dir=None, conf_th=0.01, enhance_lowlight=False, cores="auto"
):
    classes = load_classes(classes_file)
    num_classes = len(classes)

    sessions, active_provider = build_session_pool(
        model_path, use_tidl=use_tidl, artifacts_dir=artifacts_dir, cores=cores
    )
    latencies = []
    c7x_latencies = []
    wall_sec = 0.0
    image_files = sorted(
        list((Path(test_seti) / "goruntuler").glob("*.jpg"))
        + list((Path(test_seti) / "goruntuler").glob("*.jpeg"))
        + list((Path(test_seti) / "goruntuler").glob("*.png"))
    )
    label_dir = Path(test_seti) / "etiketler"

    coco_gt = {"images": [], "annotations": [], "categories": []}
    coco_dt = []
    for cat_id, name in enumerate(classes):
        coco_gt["categories"].append({"id": cat_id, "name": name})

    slot_results = [None] * len(image_files)

    try:
        input_name, target_hw, layout, dtype = parse_input_spec(sessions[0].get_inputs()[0])
        output_names = [o.name for o in sessions[0].get_outputs()]

        if len(sessions) >= 2 and len(image_files) > 0:
            raw_q = queue.Queue()
            for idx, img_file in enumerate(image_files):
                raw_q.put((idx, img_file))

            ready_q = queue.Queue(maxsize=8)
            abort_err = []
            abort_flag = threading.Event()
            num_producers = 2
            producers_left = [num_producers]
            prod_lock = threading.Lock()

            def producer_loop():
                try:
                    while not abort_flag.is_set():
                        try:
                            idx, img_file = raw_q.get_nowait()
                        except queue.Empty:
                            break
                        item = prepare_frame(img_file, target_hw, layout, dtype, enhance_lowlight)
                        while not abort_flag.is_set():
                            try:
                                ready_q.put((idx, item), timeout=0.1)
                                break
                            except queue.Full:
                                continue
                except Exception as exc:
                    abort_err.append(exc)
                    abort_flag.set()
                finally:
                    with prod_lock:
                        producers_left[0] -= 1
                        is_last = producers_left[0] == 0
                    if is_last:
                        for _ in sessions:
                            while True:
                                try:
                                    ready_q.put(None, timeout=0.1)
                                    break
                                except queue.Full:
                                    if abort_flag.is_set():
                                        try:
                                            ready_q.get_nowait()
                                        except queue.Empty:
                                            pass

            def consumer_loop(sess):
                try:
                    in_name = sess.get_inputs()[0].name
                    out_names = [o.name for o in sess.get_outputs()]
                    while not abort_flag.is_set():
                        try:
                            work = ready_q.get(timeout=0.1)
                        except queue.Empty:
                            continue
                        if work is None:
                            break
                        idx, item = work
                        if item is None:
                            continue
                        img_file, orig_wh, input_data, scale = item
                        t0 = time.perf_counter()
                        outputs = sess.run(out_names, {in_name: input_data})
                        infer_ms = (time.perf_counter() - t0) * 1000.0
                        c7x_ms = extract_ti_c7x_ms(sess)
                        boxes, scores, class_ids = decode_outputs(
                            outputs, scale, orig_wh, num_classes, conf_threshold=conf_th, target_hw=target_hw
                        )
                        slot_results[idx] = (img_file, orig_wh, boxes, scores, class_ids, infer_ms, c7x_ms)
                except Exception as exc:
                    abort_err.append(exc)
                    abort_flag.set()

            prod_threads = [threading.Thread(target=producer_loop, daemon=True) for _ in range(num_producers)]
            cons_threads = [threading.Thread(target=consumer_loop, args=(s,)) for s in sessions]
            t_wall0 = time.perf_counter()
            for th in prod_threads:
                th.start()
            for th in cons_threads:
                th.start()
            for th in prod_threads:
                th.join()
            for th in cons_threads:
                th.join()
            wall_sec = time.perf_counter() - t_wall0
            if abort_err:
                raise abort_err[0]
        else:
            sess = sessions[0]
            try:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    prepared_stream = executor.map(
                        lambda f: prepare_frame(f, target_hw, layout, dtype, enhance_lowlight),
                        image_files,
                        chunksize=1,
                    )
                    for idx, item in enumerate(prepared_stream):
                        if item is None:
                            continue
                        img_file, orig_wh, input_data, scale = item
                        t0 = time.perf_counter()
                        outputs = sess.run(output_names, {input_name: input_data})
                        infer_ms = (time.perf_counter() - t0) * 1000.0
                        c7x_ms = extract_ti_c7x_ms(sess)
                        boxes, scores, class_ids = decode_outputs(
                            outputs, scale, orig_wh, num_classes, conf_threshold=conf_th, target_hw=target_hw
                        )
                        slot_results[idx] = (img_file, orig_wh, boxes, scores, class_ids, infer_ms, c7x_ms)
            finally:
                sess = None
    finally:
        active_cores = len(sessions) if active_provider == "TIDLExecutionProvider" else 0
        sessions.clear()
        gc.collect()

    ann_id = 0
    for item in slot_results:
        if item is None:
            continue
        img_file, orig_wh, boxes, scores, class_ids, infer_ms, c7x_ms = item
        w, h = orig_wh
        img_id = len(coco_gt["images"])
        coco_gt["images"].append({"id": img_id, "width": w, "height": h, "file_name": img_file.name})
        latencies.append(infer_ms)
        if c7x_ms is not None:
            c7x_latencies.append(c7x_ms)

        label_file = label_dir / f"{img_file.stem}.txt"
        if label_file.exists():
            with open(label_file, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        if cls < 0 or cls >= num_classes:
                            continue
                        x_c, y_c, bw, bh = map(float, parts[1:5])
                        x1 = (x_c - bw / 2.0) * w
                        y1 = (y_c - bh / 2.0) * h
                        box_w = bw * w
                        box_h = bh * h
                        coco_gt["annotations"].append(
                            {
                                "id": ann_id,
                                "image_id": img_id,
                                "category_id": cls,
                                "bbox": [x1, y1, box_w, box_h],
                                "area": box_w * box_h,
                                "iscrowd": 0,
                            }
                        )
                        ann_id += 1

        for box, score, cls in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = box
            coco_dt.append(
                {
                    "image_id": img_id,
                    "category_id": int(cls),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score),
                }
            )

    map50, map5095, ar100 = evaluate_coco_map(coco_gt, coco_dt)

    if latencies:
        avg_latency = float(np.mean(latencies))
        p95_latency = float(np.percentile(latencies, 95))
        fps = (len(latencies) / max(wall_sec, 1e-6)) if active_cores >= 2 and wall_sec > 0.0 else (1000.0 / avg_latency)
    else:
        avg_latency = p95_latency = fps = 0.0

    ek_metrikler = {
        "mAP@0.5:0.95": round(map5095, 4),
        "AR@100": round(ar100, 4),
        "aktif_c7x_cekirdek": active_cores,
    }
    if c7x_latencies:
        ek_metrikler["c7x_ort_ms"] = round(float(np.mean(c7x_latencies)), 2)

    return {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(map50, 4),
        "fps": round(fps, 1),
        "gecikme_ort_ms": round(avg_latency, 1),
        "gecikme_p95_ms": round(p95_latency, 1),
        "ornek_sayisi": len(coco_gt["images"]),
        "ek_metrikler": ek_metrikler,
    }


class _SpiIocTransfer(ctypes.Structure):
    _fields_ = [
        ("tx_buf", ctypes.c_uint64),
        ("rx_buf", ctypes.c_uint64),
        ("len", ctypes.c_uint32),
        ("speed_hz", ctypes.c_uint32),
        ("delay_usecs", ctypes.c_uint16),
        ("bits_per_word", ctypes.c_uint8),
        ("cs_change", ctypes.c_uint8),
        ("tx_nbits", ctypes.c_uint8),
        ("rx_nbits", ctypes.c_uint8),
        ("pad", ctypes.c_uint16),
    ]


class ICM20948Monitor:
    _IOC_WR_MODE = 0x40016B01
    _IOC_WR_BITS = 0x40016B03
    _IOC_WR_SPEED = 0x40046B04
    _IOC_MSG_1 = 0x40206B00

    def __init__(self, dev_path="/dev/spidev0.3"):
        self.dev_path = str(dev_path)
        self.available = False
        self._fd = -1
        self._lock = threading.Lock()
        self._stopped = False
        self._gyro_dps = 0.0
        self._accel_delta_g = 0.0
        self._shake_until = 0.0
        self._bias = (0.0, 0.0, 0.0)
        self._thread = None

        if platform.system() != "Linux" or not Path(self.dev_path).exists():
            return

        try:
            self._fd = os.open(self.dev_path, os.O_RDWR)
            fcntl.ioctl(self._fd, self._IOC_WR_MODE, struct.pack("B", 3))
            fcntl.ioctl(self._fd, self._IOC_WR_BITS, struct.pack("B", 8))
            fcntl.ioctl(self._fd, self._IOC_WR_SPEED, struct.pack("I", 5000000))
            self._write_reg(0x7F, 0x00)
            who = self._read_regs(0x00, 1)[0]
            if who != 0xEA:
                raise OSError(f"WHO_AM_I=0x{who:02x}")
            self._write_reg(0x06, 0x01)
            self._write_reg(0x03, 0x10)
            time.sleep(0.02)

            bx = by = bz = 0.0
            for _ in range(12):
                _, _, _, gx, gy, gz = self._read_sample()
                bx += gx
                by += gy
                bz += gz
                time.sleep(0.005)
            self._bias = (bx / 12.0, by / 12.0, bz / 12.0)
            self.available = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            print(f"ICM-20948 SPI IMU aktif: {self.dev_path}")
        except OSError:
            if self._fd >= 0:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = -1
            self.available = False

    def _xfer(self, tx_bytes):
        n = len(tx_bytes)
        tx_buf = (ctypes.c_uint8 * n)(*tx_bytes)
        rx_buf = (ctypes.c_uint8 * n)()
        tr = _SpiIocTransfer(
            tx_buf=ctypes.addressof(tx_buf),
            rx_buf=ctypes.addressof(rx_buf),
            len=n,
            speed_hz=5000000,
            delay_usecs=0,
            bits_per_word=8,
            cs_change=0,
            tx_nbits=0,
            rx_nbits=0,
            pad=0,
        )
        fcntl.ioctl(self._fd, self._IOC_MSG_1, tr)
        return bytes(rx_buf)

    def _write_reg(self, reg, val):
        self._xfer([reg & 0x7F, val & 0xFF])

    def _read_regs(self, reg, count):
        rx = self._xfer([reg | 0x80] + [0] * count)
        return rx[1:]

    def _read_sample(self):
        raw = self._read_regs(0x2D, 12)
        ax, ay, az, gx, gy, gz = struct.unpack(">hhhhhh", raw)
        return (
            ax / 16384.0,
            ay / 16384.0,
            az / 16384.0,
            gx / 131.0,
            gy / 131.0,
            gz / 131.0,
        )

    def _loop(self):
        while not self._stopped:
            try:
                ax, ay, az, gx, gy, gz = self._read_sample()
                bx, by, bz = self._bias
                gyro_mag = math.sqrt((gx - bx) ** 2 + (gy - by) ** 2 + (gz - bz) ** 2)
                accel_norm = math.sqrt(ax * ax + ay * ay + az * az)
                accel_delta = abs(accel_norm - 1.0)
                now = time.monotonic()
                with self._lock:
                    self._gyro_dps = 0.65 * self._gyro_dps + 0.35 * gyro_mag
                    self._accel_delta_g = 0.65 * self._accel_delta_g + 0.35 * accel_delta
                    if gyro_mag > 12.0 or accel_delta > 0.12:
                        self._shake_until = now + 0.6
            except OSError:
                with self._lock:
                    self.available = False
                break
            time.sleep(0.04)

    def snapshot(self):
        now = time.monotonic()
        with self._lock:
            return {
                "available": self.available,
                "shaking": self.available and (now < self._shake_until),
                "gyro_dps": round(self._gyro_dps, 1),
                "accel_delta_g": round(self._accel_delta_g, 3),
            }

    def stop(self):
        self._stopped = True
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1


def _tune_v4l2_uvc(dev_path):
    if platform.system() != "Linux" or not dev_path or not Path(dev_path).exists():
        return
    VIDIOC_S_CTRL = 0xC008561C

    def set_ctrl(fd, cid, val):
        buf = bytearray(8)
        struct.pack_into("Ii", buf, 0, cid, int(val))
        fcntl.ioctl(fd, VIDIOC_S_CTRL, buf)

    try:
        fd = os.open(str(dev_path), os.O_RDWR)
    except OSError:
        return
    try:
        for cid, val in ((0x009A0903, 0), (0x0098091C, 1), (0x0098090C, 1), (0x00980918, 1)):
            try:
                set_ctrl(fd, cid, val)
            except OSError:
                pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _v4l2_device_index(cand):
    if isinstance(cand, int):
        return cand, f"/dev/video{cand}"
    s = str(cand)
    if s.startswith("/dev/"):
        real_dev = os.path.realpath(s)
        base = os.path.basename(real_dev)
        if base.startswith("video") and base[len("video"):].isdigit():
            return int(base[len("video"):]), real_dev
        return None, real_dev
    return None, None


def open_video_source(source, cam_width=640, cam_height=480, cam_fourcc="auto"):
    src_str = str(source).strip()
    video_exts = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}
    if src_str.lower() != "auto":
        src_path = Path(src_str)
        if src_path.is_file():
            cap = cv2.VideoCapture(src_str)
            if cap.isOpened():
                return cap, src_str
            return None, src_str
        if src_path.suffix.lower() in video_exts:
            return None, src_str

    raw_candidates = []
    if src_str.lower() != "auto":
        raw_candidates.append(int(src_str) if src_str.isdigit() else src_str)

    raw_candidates.extend(["/dev/video-usb-cam0", "/dev/video-usb-cam1"])
    raw_candidates.extend(sorted(glob.glob("/dev/v4l/by-id/*video-index0")))
    raw_candidates.extend(sorted(glob.glob("/dev/v4l/by-id/*")))
    dev_videos = sorted(
        glob.glob("/dev/video[0-9]*"),
        key=lambda p: int(p[len("/dev/video"):]) if p[len("/dev/video"):].isdigit() else 999,
    )
    raw_candidates.extend(dev_videos)
    raw_candidates.extend([0, 1, 2])

    candidates = []
    seen = set()
    for item in raw_candidates:
        key = str(item)
        if key not in seen:
            seen.add(key)
            candidates.append(item)

    for cand in candidates:
        if isinstance(cand, str) and cand.startswith("/dev/") and not Path(cand).exists():
            continue
        cap = None
        try:
            v4l2_idx, real_dev = _v4l2_device_index(cand)
            if hasattr(cv2, "CAP_V4L2") and v4l2_idx is not None:
                cap = cv2.VideoCapture(v4l2_idx, cv2.CAP_V4L2)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(cand)
            if not cap.isOpened():
                cap.release()
                continue
            req_w = max(160, int(cam_width))
            req_h = max(120, int(cam_height))
            fourcc_str = str(cam_fourcc or "auto").strip().upper()
            if fourcc_str in ("", "AUTO"):
                fourcc_str = "YUYV" if (req_w <= 640 and req_h <= 480) else "MJPG"
            if len(fourcc_str) == 4:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_str))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
            cap.set(cv2.CAP_PROP_FPS, 30)
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            _tune_v4l2_uvc(real_dev)
            for _ in range(4):
                ok, test_frame = cap.read()
                if ok and test_frame is not None and test_frame.size > 0:
                    return cap, str(cand)
                time.sleep(0.02)
            cap.release()
        except Exception:
            if cap is not None:
                cap.release()
    return None, src_str


class LatestCameraReader:
    def __init__(self, cap, reopen_source=None, cam_width=640, cam_height=480, cam_fourcc="auto"):
        self._cap = cap
        self._reopen_source = reopen_source
        self._cam_width = int(cam_width)
        self._cam_height = int(cam_height)
        self._cam_fourcc = cam_fourcc
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._stopped = False
        self._eof = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        fail_count = 0
        max_fails = 250 if self._reopen_source is not None else 5
        while not self._stopped:
            if self._cap is None:
                ret, frm = False, None
            else:
                ret, frm = self._cap.read()
            if not ret or frm is None:
                fail_count += 1
                if self._reopen_source is not None and fail_count % 25 == 0:
                    if self._cap is not None:
                        try:
                            self._cap.release()
                        except Exception:
                            pass
                        self._cap = None
                    new_cap, _ = open_video_source(
                        self._reopen_source,
                        cam_width=self._cam_width,
                        cam_height=self._cam_height,
                        cam_fourcc=self._cam_fourcc,
                    )
                    if new_cap is not None:
                        self._cap = new_cap
                        fail_count = 0
                        continue
                if fail_count >= max_fails:
                    with self._cond:
                        self._eof = True
                        self._cond.notify_all()
                    break
                time.sleep(0.02)
                continue
            fail_count = 0
            with self._cond:
                self._frame = frm
                self._seq += 1
                self._cond.notify_all()

    def read_fresh(self, last_seq, stop_event, timeout=0.2):
        with self._cond:
            if self._seq == last_seq and not self._eof and not self._stopped and not stop_event.is_set():
                self._cond.wait(timeout=timeout)
            if stop_event.is_set() or self._stopped:
                return False, None, last_seq
            if self._seq != last_seq and self._frame is not None:
                return True, self._frame, self._seq
            if self._eof:
                return False, None, last_seq
            return True, None, last_seq

    def stop(self):
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._thread.join(timeout=1.0)
        try:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
        except Exception:
            pass


class IncidentManager:
    def __init__(self, snapshot_dir="/tmp/ergene-fod-snapshots", max_events=50, max_snapshots=20):
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self.max_events = int(max_events)
        self.max_snapshots = int(max_snapshots)
        self.events = collections.deque(maxlen=self.max_events)
        self.by_track = {}
        self.next_event_id = 1
        if self.snapshot_dir is not None:
            try:
                self.snapshot_dir.mkdir(parents=True, exist_ok=True)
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
                self.events.appendleft(rec)
            else:
                rec["class_name"] = cname
                rec["risk_tier"] = tier
                rec["sector"] = f"{sec_code} ({sec_label})"
                rec["sector_code"] = sec_code
                rec["score"] = round(float(trk["score"]), 3)
                rec["dwell_sec"] = float(trk["dwell_sec"])
                rec["state"] = trk["state"]

            if (
                self.snapshot_dir is not None
                and tier in ("CRITICAL", "HIGH")
                and trk["state"] == "STATIONARY"
                and not imu_shaking
                and not trk.get("snapshot_saved")
            ):
                fname = f"fod_id{tid}_{int(time.time())}.jpg"
                fpath = self.snapshot_dir / fname
                try:
                    ok_save = cv2.imwrite(str(fpath), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if ok_save:
                        trk["snapshot_saved"] = True
                        rec["snapshot_url"] = f"/snapshots/{fname}"
                        snaps = sorted(self.snapshot_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
                        while len(snaps) > self.max_snapshots:
                            oldest = snaps.pop(0)
                            oldest.unlink(missing_ok=True)
                except OSError:
                    pass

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
        return list(self.events)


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


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_web_server(port, state):
    class RadarHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            req_path = self.path.split("?", 1)[0]
            if req_path == "/" or req_path == "/index.html":
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if req_path == "/api/status":
                with state["lock"]:
                    payload = json.dumps(state["status"], ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if req_path == "/api/events":
                with state["lock"]:
                    payload = json.dumps(state["events"], ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if req_path.startswith("/snapshots/"):
                fname = req_path[len("/snapshots/"):]
                snap_dir = state.get("snapshot_dir")
                if snap_dir and fname == Path(fname).name and fname.endswith(".jpg"):
                    fpath = Path(snap_dir) / fname
                    if fpath.is_file():
                        data = fpath.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                self.send_response(404)
                self.end_headers()
                return

            if req_path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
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
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                finally:
                    with state["cond"]:
                        state["stream_clients"] = max(0, state["stream_clients"] - 1)
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadedHTTPServer(("0.0.0.0", int(port)), RadarHandler)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"Canli FOD Web Radar aktif: http://0.0.0.0:{actual_port}")
    return server, actual_port


def _run_single_infer(sess, in_name, out_names, frame, target_hw, layout, dtype, num_classes, low_thresh, enhance_lowlight, scratch_canvas):
    input_data, scale, crop_wh = preprocess_corner(
        frame, target_hw, layout, dtype, enhance_lowlight=enhance_lowlight, scratch_canvas=scratch_canvas
    )
    outputs = sess.run(out_names, {in_name: input_data})
    c7x_ms = extract_ti_c7x_ms(sess)
    boxes, scores, class_ids = decode_outputs(
        outputs, scale, crop_wh, num_classes, conf_threshold=low_thresh, target_hw=target_hw
    )
    return (boxes, scores, class_ids), c7x_ms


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
    display_infer_exec = ThreadPoolExecutor(max_workers=1) if (display and not use_zoom) else None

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
    scratch_full = np.empty((target_hw[0], target_hw[1], 3), dtype=np.uint8)
    scratch_zoom = np.empty((target_hw[0], target_hw[1], 3), dtype=np.uint8)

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

    frame_idx = 0
    prev_frame_ts = None
    stream_fps_ema = 0.0
    infer_ms_ema = 0.0
    pending_display_frame = None
    user_quit = False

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
            crop_rect = compute_zoom_crop(orig_w, orig_h, target_hw) if use_zoom else None

            t0 = time.perf_counter()
            zoom_future = None
            full_dets = None
            c7x_ms0 = None
            if crop_rect is None and zoom_executor is None and display_infer_exec is not None:
                infer_future = display_infer_exec.submit(
                    _run_single_infer,
                    sess0,
                    input_name,
                    output_names0,
                    frame,
                    target_hw,
                    layout,
                    dtype,
                    num_classes,
                    low_thresh,
                    enhance_lowlight,
                    scratch_full,
                )
                if pending_display_frame is not None and display:
                    try:
                        cv2.imshow("ErgeneCore FOD Edge AI", pending_display_frame)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            user_quit = True
                    except cv2.error:
                        display = False
                full_dets, c7x_ms0 = infer_future.result()
                if user_quit:
                    break
            else:
                if crop_rect is not None and zoom_executor is not None and sess1 is not None:
                    cx1, cy1, cx2, cy2 = crop_rect
                    zoom_roi = frame[cy1:cy2, cx1:cx2]
                    zoom_future = zoom_executor.submit(
                        _run_single_infer,
                        sess1,
                        in1_name,
                        output_names1,
                        zoom_roi,
                        target_hw,
                        layout,
                        dtype,
                        num_classes,
                        low_thresh,
                        enhance_lowlight,
                        scratch_zoom,
                    )

                full_dets, c7x_ms0 = _run_single_infer(
                    sess0,
                    input_name,
                    output_names0,
                    frame,
                    target_hw,
                    layout,
                    dtype,
                    num_classes,
                    low_thresh,
                    enhance_lowlight,
                    scratch_full,
                )

            c7x_ms1 = None
            zoom_dets = None
            if zoom_future is not None:
                zoom_dets, c7x_ms1 = zoom_future.result()
            elif crop_rect is not None:
                cx1, cy1, cx2, cy2 = crop_rect
                zoom_dets, c7x_ms1 = _run_single_infer(
                    sess0,
                    input_name,
                    output_names0,
                    frame[cy1:cy2, cx1:cx2],
                    target_hw,
                    layout,
                    dtype,
                    num_classes,
                    low_thresh,
                    enhance_lowlight,
                    scratch_zoom,
                )

            if zoom_dets is not None and crop_rect is not None:
                boxes, scores, class_ids = merge_foveated_detections(
                    full_dets, zoom_dets, crop_rect, orig_wh, conf_threshold=low_thresh, iou_threshold=0.55
                )
            else:
                boxes, scores, class_ids = full_dets

            c7x_vals = [v for v in (c7x_ms0, c7x_ms1) if v is not None]
            c7x_ms = max(c7x_vals) if c7x_vals else None

            confirmed = tracker.update(boxes, scores, class_ids, now=now_mono, frame_wh=orig_wh, imu_shaking=imu_shaking)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            infer_ms_ema = infer_ms if infer_ms_ema <= 0.0 else (0.85 * infer_ms_ema + 0.15 * infer_ms)
            npu_cap_fps = 1000.0 / max(infer_ms_ema, 0.1)
            display_fps = stream_fps_ema if stream_fps_ema > 0.0 else npu_cap_fps
            runway_status = compute_runway_status(confirmed, classes)

            if crop_rect is not None:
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
            zoom_tag = " | ZOOM" if crop_rect is not None else ""
            hud = f"{provider_tag}{zoom_tag} | Akis:{display_fps:.1f} FPS | Cikarim:{infer_ms:.1f}ms{c7x_tag}{imu_tag} | {runway_status} | FOD:{len(confirmed)}"
            cv2.putText(frame, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, hud_color, 2)

            telemetry_list, active_sectors = incidents.update(confirmed, classes, orig_wh, frame, imu_shaking=imu_shaking)
            recent_events = incidents.snapshot_events()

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
                        "dual_zoom": crop_rect is not None,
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
                if display_infer_exec is not None and crop_rect is None:
                    pending_display_frame = frame
                else:
                    try:
                        cv2.imshow("ErgeneCore FOD Edge AI", frame)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            break
                    except cv2.error:
                        display = False

            if frame_idx % 30 == 0 or len(confirmed) > 0:
                summary = [f"{x['class_name']}@{x['sector_code']}:{x['risk_tier']}({x['score']:.2f})" for x in telemetry_list]
                print(f"Frame {frame_idx} | Akis {display_fps:.1f} FPS ({infer_ms:.1f}ms) | {runway_status} | {summary}")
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
