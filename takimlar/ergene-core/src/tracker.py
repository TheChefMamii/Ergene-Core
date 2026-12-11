import ctypes
import math
import os
import platform
import struct
import threading
import time
from pathlib import Path

import numpy as np

try:
    import fcntl
except ImportError:
    fcntl = None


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
        req_high = max(1, (self.min_hits + 1) // 2)
        for det_idx in indices:
            box = boxes[det_idx].astype(np.float32)
            score = float(scores[det_idx])
            cid = int(class_ids[det_idx])
            bw = max(0.0, float(box[2] - box[0]))
            bh = max(0.0, float(box[3] - box[1]))
            det_small = max(bw, bh) <= 44.0
            dcx, dcy = box_center(box)

            best_metric = -1.0
            best_trk_idx = -1
            for trk_idx, trk in enumerate(self.tracks):
                if trk_idx in matched_tracks:
                    continue
                if same_class and trk["class_id"] != cid:
                    continue
                if is_low_stage and (not trk["confirmed"]) and trk.get("low_hits", 0) >= 1:
                    continue

                tbox = trk["box"]
                iou = compute_iou_xyxy(box, tbox)
                matched_ok = iou >= iou_thr
                match_metric = iou

                if (not matched_ok) and (not same_class) and det_small:
                    tw = max(0.0, float(tbox[2] - tbox[0]))
                    th = max(0.0, float(tbox[3] - tbox[1]))
                    if max(tw, th) <= 44.0:
                        tcx, tcy = box_center(tbox)
                        dist = math.hypot(dcx - tcx, dcy - tcy)
                        ref_diag = max(12.0, math.hypot(max(bw, tw), max(bh, th)))
                        max_dist = max(18.0, 0.75 * ref_diag)
                        if iou >= 0.35 and dist <= max_dist:
                            matched_ok = True
                            match_metric = iou + 0.25 * (1.0 - dist / max_dist)

                if matched_ok and match_metric > best_metric:
                    best_metric = match_metric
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
                trk["score"] = (0.25 * score + 0.75 * trk["score"]) if is_low_stage else (0.55 * score + 0.45 * trk["score"])
                votes = trk["class_votes"]
                for k in list(votes.keys()):
                    votes[k] *= 0.85
                votes[cid] = votes.get(cid, 0.0) + score
                trk["class_id"] = max(votes, key=votes.get)
                trk["hits"] += 1
                if not is_low_stage:
                    trk["high_hits"] = trk.get("high_hits", 0) + 1
                trk["misses"] = 0
                trk["low_hits"] = (trk.get("low_hits", 0) + 1) if is_low_stage else 0
                trk["last_seen_ts"] = now
                if (
                    not trk["confirmed"]
                    and trk["hits"] >= self.min_hits
                    and trk.get("high_hits", 0) >= req_high
                    and trk["score"] >= self.high_thresh * 0.85
                ):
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

        tentative_max_age = min(2, self.max_age)
        effective_max_age = self.max_age + (2 if imu_shaking else 0)
        surviving = []
        for trk_idx, trk in enumerate(self.tracks):
            if trk_idx not in matched_tracks:
                trk["misses"] += 1
            if trk["confirmed"]:
                expired = (
                    trk["misses"] > effective_max_age
                    or trk.get("low_hits", 0) > 8
                    or trk["score"] < self.low_thresh * 1.05
                )
            else:
                expired = trk["misses"] > tentative_max_age or trk.get("low_hits", 0) > 1
            if not expired:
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
                        "high_hits": 1,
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


class RunwayBackgroundCalibrator:
    """Learns static false-positive zones on an empty runway for N seconds and suppresses them."""

    def __init__(self, duration_sec=0.0, min_hits=3, iou_thresh=0.55, score_margin=0.15, max_zones=32):
        self.min_hits = max(1, int(min_hits))
        self.iou_thresh = float(iou_thresh)
        self.score_margin = float(score_margin)
        self.max_zones = max(1, int(max_zones))
        self._lock = threading.Lock()
        self._active = False
        self._end_ts = 0.0
        self._duration_sec = 0.0
        self._candidates = []
        self._zones = []
        self._suppressed_count = 0
        if float(duration_sec) > 0.0:
            self.start(float(duration_sec))

    def start(self, duration_sec=10.0, now=None):
        dur = max(0.5, float(duration_sec))
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            self._active = True
            self._duration_sec = dur
            self._end_ts = now + dur
            self._candidates = []
            self._zones = []
            self._suppressed_count = 0
        print(f"Bos pist kalibrasyonu basladi ({dur:.1f} sn) — pisti bos tutun...")

    def clear(self):
        with self._lock:
            self._active = False
            self._end_ts = 0.0
            self._candidates = []
            self._zones = []
            self._suppressed_count = 0

    def filter_detections(self, boxes, scores, class_ids, now=None):
        now = time.monotonic() if now is None else float(now)
        boxes_arr = np.asarray(boxes, dtype=np.float32)
        scores_arr = np.asarray(scores, dtype=np.float32)
        cids_arr = np.asarray(class_ids, dtype=np.int32)

        with self._lock:
            if self._active:
                if now < self._end_ts:
                    for i in range(len(scores_arr)):
                        b = boxes_arr[i]
                        sc = float(scores_arr[i])
                        matched = None
                        for cand in self._candidates:
                            if compute_iou_xyxy(b, cand["box"]) >= self.iou_thresh:
                                matched = cand
                                break
                        if matched is not None:
                            matched["box"] = 0.35 * b + 0.65 * matched["box"]
                            matched["hits"] += 1
                            if sc > matched["max_score"]:
                                matched["max_score"] = sc
                        elif len(self._candidates) < self.max_zones * 3:
                            self._candidates.append({"box": b.copy(), "hits": 1, "max_score": sc})
                    empty_b = np.zeros((0, 4), dtype=np.float32)
                    empty_s = np.zeros((0,), dtype=np.float32)
                    empty_c = np.zeros((0,), dtype=np.int32)
                    return empty_b, empty_s, empty_c
                # Calibration window ended: lock recurring static background false-positive zones
                self._active = False
                locked = [c for c in self._candidates if c["hits"] >= self.min_hits]
                locked.sort(key=lambda c: (-c["hits"], -c["max_score"]))
                self._zones = locked[: self.max_zones]
                self._candidates = []
                print(f"Bos pist kalibrasyonu tamam: {len(self._zones)} statik arka plan bolgesi bastirildi.")

            if not self._zones or len(scores_arr) == 0:
                return boxes_arr, scores_arr, cids_arr

            keep = []
            for i in range(len(scores_arr)):
                b = boxes_arr[i]
                sc = float(scores_arr[i])
                suppressed = False
                for zone in self._zones:
                    if compute_iou_xyxy(b, zone["box"]) >= self.iou_thresh and sc <= (zone["max_score"] + self.score_margin):
                        suppressed = True
                        self._suppressed_count += 1
                        break
                if not suppressed:
                    keep.append(i)

            if len(keep) == len(scores_arr):
                return boxes_arr, scores_arr, cids_arr
            if not keep:
                return (
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.int32),
                )
            idx = np.asarray(keep, dtype=np.int64)
            return boxes_arr[idx], scores_arr[idx], cids_arr[idx]

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            rem = max(0.0, self._end_ts - now) if self._active else 0.0
            return {
                "calibrating": self._active,
                "remaining_sec": round(rem, 1),
                "masked_zones": len(self._zones),
                "suppressed_total": self._suppressed_count,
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

        if platform.system() != "Linux" or fcntl is None or not Path(self.dev_path).exists():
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
