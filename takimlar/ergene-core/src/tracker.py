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
    import cv2
except ImportError:
    cv2 = None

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
    "UnknownFOD",
}


def resolve_class_name(classes, class_id):
    cid = int(class_id)
    if 0 <= cid < len(classes):
        return classes[cid]
    return "UnknownFOD"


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
    def __init__(self, high_thresh=0.30, low_thresh=None, alpha=0.45, min_hits=3, max_age=12):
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
                tw = max(0.0, float(tbox[2] - tbox[0]))
                th = max(0.0, float(tbox[3] - tbox[1]))
                if not same_class:
                    det_area = max(1.0, bw * bh)
                    trk_area = max(1.0, tw * th)
                    if (max(det_area, trk_area) / min(det_area, trk_area)) > 2.4:
                        # Prevent a huge transient box (e.g. hand/arm) from hijacking an established smaller FOD track
                        continue
                iou = compute_iou_xyxy(box, tbox)
                matched_ok = iou >= iou_thr
                match_metric = iou

                if (not matched_ok) and det_small:
                    if max(tw, th) <= 44.0:
                        tcx, tcy = box_center(tbox)
                        dist = math.hypot(dcx - tcx, dcy - tcy)
                        ref_diag = max(12.0, math.hypot(max(bw, tw), max(bh, th)))
                        max_dist = max(18.0, 0.75 * ref_diag)
                        min_iou = 0.05 if same_class else 0.12
                        if dist <= max_dist and (iou >= min_iou or (same_class and dist <= 0.5 * max_dist)):
                            matched_ok = True
                            match_metric = iou + 0.25 * (1.0 - dist / max_dist)

                if matched_ok and match_metric > best_metric:
                    best_metric = match_metric
                    best_trk_idx = trk_idx

            if best_trk_idx >= 0:
                trk = self.tracks[best_trk_idx]
                if imu_shaking:
                    trk["box"] = box.copy()
                    new_cx, new_cy = box_center(trk["box"])
                    trk["prev_center"] = (new_cx, new_cy)
                else:
                    trk["box"] = self.alpha * box + (1.0 - self.alpha) * trk["box"]
                    new_cx, new_cy = box_center(trk["box"])
                    old_cx, old_cy = trk["prev_center"]
                    disp = float(((new_cx - old_cx) ** 2 + (new_cy - old_cy) ** 2) ** 0.5)
                    dt = min(1.0, max(1.0 / 120.0, now - trk["last_seen_ts"]))
                    norm_vel = (disp / diag) / dt
                    trk["norm_speed"] = 0.5 * norm_vel + 0.5 * trk["norm_speed"]
                    trk["prev_center"] = (new_cx, new_cy)
                trk["score"] = (0.15 * score + 0.85 * trk["score"]) if is_low_stage else (0.55 * score + 0.45 * trk["score"])
                votes = trk["class_votes"]
                for k in list(votes.keys()):
                    votes[k] *= 0.92
                votes[cid] = votes.get(cid, 0.0) + score
                real_cids = [k for k in votes if k >= 0]
                best_cid = max(real_cids, key=votes.get) if real_cids else max(votes, key=votes.get)
                cur_cid = trk["class_id"]
                if best_cid != cur_cid:
                    # Hysteresis: require +25% vote lead between real classes; always promote UnknownFOD (-1) to a real class
                    if cur_cid < 0 and best_cid >= 0:
                        trk["class_id"] = best_cid
                    elif cur_cid >= 0 and best_cid >= 0 and votes[best_cid] >= votes.get(cur_cid, 0.0) * 1.25:
                        trk["class_id"] = best_cid
                trk["hits"] += 1
                if not is_low_stage:
                    trk["high_hits"] = trk.get("high_hits", 0) + 1
                trk["misses"] = 0
                trk["occluded_frames"] = 0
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

    @staticmethod
    def _is_occluded_by(box, occluded_boxes):
        if not occluded_boxes:
            return False
        bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        b_area = max(1.0, (bx2 - bx1) * (by2 - by1))
        for ob in occluded_boxes:
            ix1 = max(bx1, float(ob[0]))
            iy1 = max(by1, float(ob[1]))
            ix2 = min(bx2, float(ob[2]))
            iy2 = min(by2, float(ob[3]))
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            if (inter / b_area) >= 0.30 or compute_iou_xyxy(box, ob) >= 0.25:
                return True
        return False

    def update(self, boxes, scores, class_ids, now=None, frame_wh=(1280, 720), imu_shaking=False, empty_checker=None, occluded_boxes=None):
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
                rem_high, boxes, scores_arr, class_ids, 0.45, matched_tracks, now, diag, imu_shaking, same_class=False, is_low_stage=False
            )

        matched_low = self._match_stage(
            low_indices, boxes, scores_arr, class_ids, 0.35, matched_tracks, now, diag, imu_shaking, same_class=True, is_low_stage=True
        )
        rem_low = [i for i in low_indices if i not in matched_low]
        if rem_low:
            self._match_stage(
                rem_low, boxes, scores_arr, class_ids, 0.50, matched_tracks, now, diag, imu_shaking, same_class=False, is_low_stage=True
            )

        tentative_max_age = min(4, self.max_age)
        effective_max_age = self.max_age + (2 if imu_shaking else 0)
        surviving = []
        for trk_idx, trk in enumerate(self.tracks):
            if trk_idx not in matched_tracks:
                if trk["confirmed"] and self._is_occluded_by(trk["box"], occluded_boxes) and trk.get("occluded_frames", 0) < 45:
                    # Freeze confirmed track while a hand/arm temporarily passes over it during placement
                    trk["occluded_frames"] = trk.get("occluded_frames", 0) + 1
                else:
                    trk["misses"] += 1
                    if (
                        trk["confirmed"]
                        and (not imu_shaking)
                        and callable(empty_checker)
                        and empty_checker(trk["box"])
                    ):
                        # Physically removed object verified against empty runway BG-REF -> clear rapidly (~0.2s)
                        trk["misses"] += 3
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
                # Prevent spawning a duplicate track on top of an already-tracked object (e.g. per-class NMS overlap)
                dup_trk = None
                dup_iou = 0.0
                for trk in surviving:
                    ov = compute_iou_xyxy(box, trk["box"])
                    if ov >= 0.50 and ov > dup_iou:
                        dup_iou = ov
                        dup_trk = trk
                if dup_trk is not None:
                    if dup_trk["class_id"] < 0 and cid >= 0:
                        dup_trk["class_id"] = cid
                        dup_trk["class_votes"][cid] = dup_trk["class_votes"].get(cid, 0.0) + sc * 1.5
                        dup_trk["score"] = max(dup_trk["score"], sc)
                    continue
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

        # Deduplicate surviving tracks that drifted into heavy overlap.
        # Protect established stationary FOD tracks (hits >= 5) from being overwritten by transient newcomers (e.g. hand).
        if len(surviving) > 1:
            surviving.sort(
                key=lambda t: (
                    1 if t["class_id"] >= 0 else 0,
                    1 if t["confirmed"] else 0,
                    1 if (t["hits"] >= 5 and t.get("state") == "STATIONARY") else 0,
                    t["score"],
                    t["hits"],
                ),
                reverse=True,
            )
            deduped = []
            for trk in surviving:
                tb = trk["box"]
                ta = max(1.0, float((tb[2] - tb[0]) * (tb[3] - tb[1])))
                is_dup = False
                for kept in deduped:
                    kb = kept["box"]
                    ka = max(1.0, float((kb[2] - kb[0]) * (kb[3] - kb[1])))
                    ov = compute_iou_xyxy(tb, kb)
                    same_c = trk["class_id"] == kept["class_id"]
                    area_ratio = max(ta, ka) / min(ta, ka)
                    thr = 0.50 if (same_c or area_ratio < 2.2) else 0.65
                    if ov >= thr:
                        is_dup = True
                        break
                if not is_dup:
                    deduped.append(trk)
            surviving = deduped

        self.tracks = surviving
        return [t for t in self.tracks if t["confirmed"]]


def compute_runway_status(confirmed_tracks, classes):
    if not confirmed_tracks:
        return "CLEAR"
    has_high = False
    for trk in confirmed_tracks:
        tier = get_risk_tier(resolve_class_name(classes, trk["class_id"]))
        if tier == "CRITICAL":
            return "CLOSED_CRITICAL"
        if tier == "HIGH":
            has_high = True
    return "CAUTION_HIGH" if has_high else "CAUTION_MODERATE"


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
            self._write_reg(0x06, 0x81)
            time.sleep(0.02)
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
        except OSError as exc:
            print(f"ICM-20948 SPI IMU pasif ({self.dev_path}): {exc}")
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


class StaticBackgroundCalibrator:
    """Learns recurring static false-positive zones and clean-runway pixel reference."""

    _REF_W = 320
    _REF_H = 180

    def __init__(self, duration_sec=0.0, iou_thresh=0.45, min_hits=3, score_margin=0.12, save_path=None, edge_margin_ratio=0.10):
        self.duration_sec = max(0.0, float(duration_sec))
        self.iou_thresh = float(iou_thresh)
        self.min_hits = max(1, int(min_hits))
        self.score_margin = float(score_margin)
        self.edge_margin_ratio = max(0.0, min(0.45, float(edge_margin_ratio)))
        self.save_path = Path(save_path) if save_path else None
        self._lock = threading.Lock()
        self._start_ts = None
        self._finalized = self.duration_sec <= 0.0
        self._clusters = []
        self.masks = []
        self._ref_gray = None
        self._ref_min = None
        self._ref_max = None
        self._ref_edge_min = None
        self._ref_edge_max = None
        self._static_edge_mask = None
        self._ref_dark25 = None
        self._ref_noise = None
        self._lut_idx = np.arange(256, dtype=np.float32)
        self._ae_lut = np.empty((1, 256, 3), dtype=np.uint8)
        self._ae_lut_gains = None
        self._ref_frames = 0
        self._suppressed_total = 0
        self._last_diff_map = None
        if self.duration_sec <= 0.0 and self.save_path is not None:
            self._load_persisted()

    def _rebuild_reference_envelopes(self):
        if cv2 is None or self._ref_gray is None:
            return
        ref_u8 = np.clip(np.rint(self._ref_gray), 0, 255).astype(np.uint8)
        self._ref_u8 = ref_u8
        # 3x3 envelope for flat asphalt keeps small screws/nuts crisp; 9x9 on static white markings resists mat/camera bumps
        k_env = np.ones((3, 3), np.uint8)
        self._ref_min = cv2.erode(self._ref_gray, k_env)
        self._ref_max = cv2.dilate(self._ref_gray, k_env)
        self._ref_min_u8 = cv2.erode(ref_u8, k_env)
        self._ref_max_u8 = cv2.dilate(ref_u8, k_env)

        k_edge = np.ones((9, 9), np.uint8)
        self._ref_edge_min = cv2.erode(self._ref_gray, k_edge)
        self._ref_edge_max = cv2.dilate(self._ref_gray, k_edge)
        self._ref_edge_min_u8 = cv2.erode(ref_u8, k_edge)
        self._ref_edge_max_u8 = cv2.dilate(ref_u8, k_edge)

        spread = (self._ref_edge_max_u8 - self._ref_edge_min_u8).max(axis=2) if ref_u8.ndim == 3 else (self._ref_edge_max_u8 - self._ref_edge_min_u8)
        self._static_edge_mask = spread >= 26
        noise_src = self._ref_noise if self._ref_noise is not None else np.full_like(self._ref_gray, 6.0)
        self._ref_noise_u8 = np.clip(np.rint(noise_src), 0, 40).astype(np.uint8)
        self._ref_dark25 = np.percentile(ref_u8[::4, ::4], 25, axis=(0, 1)).astype(np.float32) if ref_u8.ndim == 3 else None

    def _save_persisted(self):
        if self.save_path is None or self._ref_gray is None:
            return
        try:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            mask_boxes = np.array([m["box"] for m in self.masks], dtype=np.float32) if self.masks else np.empty((0, 4), dtype=np.float32)
            mask_cids = np.array([m["class_id"] for m in self.masks], dtype=np.int64) if self.masks else np.empty((0,), dtype=np.int64)
            mask_scores = np.array([m["max_score"] for m in self.masks], dtype=np.float32) if self.masks else np.empty((0,), dtype=np.float32)
            tmp_path = self.save_path.with_suffix(".tmp.npz")
            np.savez_compressed(
                str(tmp_path),
                ref_gray=self._ref_gray,
                ref_min=self._ref_min if self._ref_min is not None else self._ref_gray,
                ref_max=self._ref_max if self._ref_max is not None else self._ref_gray,
                ref_noise=self._ref_noise if self._ref_noise is not None else np.full_like(self._ref_gray, 6.0),
                mask_boxes=mask_boxes,
                mask_cids=mask_cids,
                mask_scores=mask_scores,
            )
            os.replace(str(tmp_path), str(self.save_path))
        except Exception:
            pass

    def _load_persisted(self):
        if self.save_path is None or not self.save_path.is_file():
            return False
        try:
            with np.load(str(self.save_path), allow_pickle=False) as data:
                rg = data["ref_gray"].astype(np.float32)
                if rg.ndim != 3 or rg.shape != (self._REF_H, self._REF_W, 3):
                    return False
                rmin = data["ref_min"].astype(np.float32)
                rmax = data["ref_max"].astype(np.float32)
                rnoise = data["ref_noise"].astype(np.float32)
                if rmin.shape != rg.shape or rmax.shape != rg.shape or rnoise.shape != rg.shape:
                    return False
                self._ref_gray = rg
                self._ref_min = rmin
                self._ref_max = rmax
                self._ref_noise = rnoise
                self._rebuild_reference_envelopes()
                mb = data["mask_boxes"] if "mask_boxes" in data else np.empty((0, 4), dtype=np.float32)
                mc = data["mask_cids"] if "mask_cids" in data else np.empty((0,), dtype=np.int64)
                ms = data["mask_scores"] if "mask_scores" in data else np.empty((0,), dtype=np.float32)
                self.masks = [
                    {"box": mb[i].astype(np.float32), "class_id": int(mc[i]), "max_score": float(ms[i]), "hits": self.min_hits}
                    for i in range(len(mb))
                ]
            self.duration_sec = 2.0
            self._finalized = True
            return True
        except Exception:
            return False

    @property
    def enabled(self):
        return self.duration_sec > 0.0

    @property
    def mask_count(self):
        return len(self.masks)

    @property
    def has_pixel_reference(self):
        return self._ref_gray is not None and self._finalized

    def trigger_calibration(self, duration_sec=2.0, now=None):
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self.duration_sec = max(0.5, float(duration_sec))
            self._start_ts = ts
            self._finalized = False
            self._clusters = []
            self.masks = []
            self._ref_gray = None
            self._ref_min = None
            self._ref_max = None
            self._ref_edge_min = None
            self._ref_edge_max = None
            self._static_edge_mask = None
            self._ref_dark25 = None
            self._ref_noise = None
            self._ref_frames = 0
            self._suppressed_total = 0
            self._last_diff_map = None
            if self.save_path is not None:
                try:
                    self.save_path.unlink()
                except OSError:
                    pass

    def clear_calibration(self):
        with self._lock:
            self.duration_sec = 0.0
            self._start_ts = None
            self._finalized = True
            self._clusters = []
            self.masks = []
            self._ref_gray = None
            self._ref_min = None
            self._ref_max = None
            self._ref_edge_min = None
            self._ref_edge_max = None
            self._static_edge_mask = None
            self._ref_dark25 = None
            self._ref_noise = None
            self._ref_frames = 0
            self._suppressed_total = 0
            self._last_diff_map = None
            if self.save_path is not None:
                try:
                    self.save_path.unlink()
                except OSError:
                    pass

    def get_last_diff_map(self):
        with self._lock:
            return self._last_diff_map

    def _ensure_started(self, now):
        if self._start_ts is None:
            self._start_ts = float(now)

    def remaining_sec(self, now):
        if not self.enabled or self._finalized:
            return 0.0
        self._ensure_started(now)
        start_ts = self._start_ts
        if start_ts is None:
            return 0.0
        return max(0.0, self.duration_sec - (float(now) - float(start_ts)))

    def is_calibrating(self, now):
        if not self.enabled or self._finalized:
            return False
        if self.remaining_sec(now) <= 0.0:
            self._finalize()
            return False
        return True

    def _finalize(self):
        if self._finalized:
            return
        self._finalized = True
        self._rebuild_reference_envelopes()
        self.masks = [
            {
                "box": cl["box"].copy(),
                "class_id": cl["class_id"],
                "max_score": cl["max_score"],
                "hits": cl["hits"],
            }
            for cl in self._clusters
            if cl["hits"] >= self.min_hits
        ]
        self._save_persisted()

    @classmethod
    def _prep_gray_u8(cls, frame_bgr):
        if cv2 is None or frame_bgr is None or frame_bgr.size == 0:
            return None
        fh, fw = frame_bgr.shape[:2]
        src = frame_bgr[::4, ::4] if (fw >= cls._REF_W * 4 and fh >= cls._REF_H * 4) else frame_bgr
        small = cv2.resize(src, (cls._REF_W, cls._REF_H), interpolation=cv2.INTER_LINEAR)
        if small.ndim == 2:
            small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        return cv2.GaussianBlur(small, (3, 3), 0)

    @classmethod
    def _prep_gray(cls, frame_bgr):
        u8 = cls._prep_gray_u8(frame_bgr)
        return u8.astype(np.float32) if u8 is not None else None

    def observe_frame(self, frame_bgr):
        g = self._prep_gray(frame_bgr)
        if g is None:
            return
        if self._ref_gray is None:
            self._ref_gray = g
            self._ref_noise = np.full_like(g, 6.0, dtype=np.float32)
            self._ref_frames = 1
        else:
            diff = np.abs(g - self._ref_gray)
            alpha = 1.0 / min(self._ref_frames + 1, 12)
            self._ref_gray = (1.0 - alpha) * self._ref_gray + alpha * g
            self._ref_noise = 0.8 * self._ref_noise + 0.2 * diff
            self._ref_frames += 1

    def observe(self, boxes, scores, class_ids, now):
        if not self.is_calibrating(now):
            return
        for box, sc, cid in zip(boxes, scores, class_ids):
            b = np.asarray(box, dtype=np.float32)
            s = float(sc)
            c = int(cid)
            matched = None
            for cl in self._clusters:
                if compute_iou_xyxy(b, cl["box"]) >= self.iou_thresh:
                    matched = cl
                    break
            if matched is None:
                self._clusters.append({"box": b.copy(), "class_id": c, "max_score": s, "hits": 1})
            else:
                matched["hits"] += 1
                matched["box"] = 0.7 * matched["box"] + 0.3 * b
                if s > matched["max_score"]:
                    matched["max_score"] = s

    def _compute_diff_map(self, frame_bgr):
        if self._ref_gray is None:
            return None
        g_u8 = self._prep_gray_u8(frame_bgr)
        if g_u8 is None:
            return None

        ref_min_u8 = getattr(self, "_ref_min_u8", None)
        ref_max_u8 = getattr(self, "_ref_max_u8", None)
        noise_u8 = getattr(self, "_ref_noise_u8", None)
        if ref_min_u8 is None or ref_max_u8 is None or noise_u8 is None:
            self._rebuild_reference_envelopes()
            ref_min_u8 = self._ref_min_u8
            ref_max_u8 = self._ref_max_u8
            noise_u8 = self._ref_noise_u8

        # Compensate per-channel global AE / daylight exposure shift via fast cached C++ LUT on dark-asphalt 25th pct
        if self._ref_dark25 is not None and g_u8.ndim == 3:
            g_dark = np.percentile(g_u8[::8, ::8], 25, axis=(0, 1))
            gains = np.clip(self._ref_dark25 / np.maximum(g_dark, 12.0), 0.78, 1.28)
            if float(np.max(np.abs(gains - 1.0))) > 0.03:
                gains_q = (round(float(gains[0]), 2), round(float(gains[1]), 2), round(float(gains[2]), 2))
                if self._ae_lut_gains != gains_q:
                    for ch in range(3):
                        self._ae_lut[0, :, ch] = np.clip(self._lut_idx * gains_q[ch], 0, 255).astype(np.uint8)
                    self._ae_lut_gains = gains_q
                g_u8 = cv2.LUT(g_u8, self._ae_lut)

        raw = cv2.max(cv2.subtract(g_u8, ref_max_u8), cv2.subtract(ref_min_u8, g_u8))
        clean3 = cv2.subtract(raw, noise_u8)
        if clean3.ndim == 3:
            b_ch, g_ch, r_ch = cv2.split(clean3)
            clean = cv2.max(b_ch, cv2.max(g_ch, r_ch))
        else:
            clean = clean3

        if self._static_edge_mask is not None and getattr(self, "_ref_edge_min_u8", None) is not None:
            eraw = cv2.max(cv2.subtract(g_u8, self._ref_edge_max_u8), cv2.subtract(self._ref_edge_min_u8, g_u8))
            eclean3 = cv2.subtract(eraw, noise_u8)
            if eclean3.ndim == 3:
                eb, eg, er = cv2.split(eclean3)
                eclean = cv2.max(eb, cv2.max(eg, er))
            else:
                eclean = eclean3
            # Require stronger difference (0.5x weight on 9x9 envelope) strictly along static white runway markings
            half_edge = eclean >> 1
            np.copyto(clean, cv2.min(clean, half_edge), where=self._static_edge_mask)

        med = int(np.median(clean[::4, ::4]))
        if 2 < med < 25:
            clean = cv2.subtract(clean, med)
        return clean

    @classmethod
    def _roi_looks_empty(cls, diff_map, box, orig_wh):
        """Fast exact check whether pixels inside box match the calibrated empty runway."""
        if diff_map is None:
            return False
        orig_w, orig_h = int(orig_wh[0]), int(orig_wh[1])
        if orig_w <= 0 or orig_h <= 0:
            return False
        sx = cls._REF_W / float(orig_w)
        sy = cls._REF_H / float(orig_h)
        rx1 = max(0, min(cls._REF_W - 1, int(box[0] * sx)))
        ry1 = max(0, min(cls._REF_H - 1, int(box[1] * sy)))
        rx2 = max(rx1 + 1, min(cls._REF_W, int(math.ceil(box[2] * sx))))
        ry2 = max(ry1 + 1, min(cls._REF_H, int(math.ceil(box[3] * sy))))
        roi = diff_map[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            return False
        max_v = float(roi.max())
        if max_v < 14.0:
            return True
        p97 = float(np.percentile(roi, 97))
        if p97 >= 14.0:
            return False
        if max_v < 30.0:
            return True
        frac12 = float(np.mean(roi >= 12))
        return frac12 < 0.035

    def region_looks_empty(self, box, orig_wh, diff_thresh=8.5):
        """Returns True if pixels inside box match the calibrated empty runway (e.g. object was picked up)."""
        with self._lock:
            diff_map = self._last_diff_map
            has_ref = self._ref_gray is not None and self._finalized
        if not has_ref or diff_map is None:
            return False
        return self._roi_looks_empty(diff_map, box, orig_wh)

    def _extract_change_boxes(self, diff_map, orig_wh, diff_thresh=8.5, min_area_ratio=0.00010, max_area_ratio=0.22):
        if cv2 is None or diff_map is None:
            return []
        _, fg = cv2.threshold(diff_map, int(diff_thresh), 255, cv2.THRESH_BINARY)
        # Mask outer left/right floor-tile edges (configurable via edge_margin_ratio) so outside shadows never hijack auto-label/zoom
        if self.edge_margin_ratio > 0.0:
            margin_x = max(1, int(self._REF_W * self.edge_margin_ratio))
            fg[:, :margin_x] = 0
            fg[:, self._REF_W - margin_x :] = 0
        # Use 2x2 open (preserves 1.5px thin screws/nails at 320x180!) + 3x3 close (avoids merging close FODs)
        k_open = np.ones((2, 2), np.uint8)
        k_close = np.ones((3, 3), np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        orig_w, orig_h = int(orig_wh[0]), int(orig_wh[1])
        sx = orig_w / float(self._REF_W)
        sy = orig_h / float(self._REF_H)
        ref_area = float(self._REF_W * self._REF_H)
        out = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            ratio = area / ref_area
            if ratio < min_area_ratio or ratio > max_area_ratio:
                continue
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            roi = diff_map[ry : ry + rh, rx : rx + rw]
            peak = float(cv2.minMaxLoc(roi)[1]) if roi.size > 0 else 0.0
            if peak < diff_thresh + 2.0:
                continue
            pad_x = max(6.0, rw * sx * 0.12)
            pad_y = max(6.0, rh * sy * 0.12)
            x1 = max(0.0, rx * sx - pad_x)
            y1 = max(0.0, ry * sy - pad_y)
            x2 = min(float(orig_w), (rx + rw) * sx + pad_x)
            y2 = min(float(orig_h), (ry + rh) * sy + pad_y)
            score = min(0.88, max(0.42, 0.35 + (peak / 95.0) * 0.55))
            out.append((np.array([x1, y1, x2, y2], dtype=np.float32), float(score)))
        out.sort(key=lambda item: item[1], reverse=True)
        return out[:14]

    def filter_detections(self, boxes, scores, class_ids, now):
        with self._lock:
            if not self.enabled:
                return boxes, scores, class_ids, 0
            if self.is_calibrating(now):
                self.observe(boxes, scores, class_ids, now)
                empty_b = np.empty((0, 4), dtype=np.float32)
                empty_s = np.empty((0,), dtype=np.float32)
                empty_c = np.empty((0,), dtype=np.int64)
                return empty_b, empty_s, empty_c, len(boxes)
            if not self.masks or len(boxes) == 0:
                return boxes, scores, class_ids, 0
            keep = []
            suppressed = 0
            for idx, (box, sc) in enumerate(zip(boxes, scores)):
                b = np.asarray(box, dtype=np.float32)
                s = float(sc)
                is_ghost = any(
                    compute_iou_xyxy(b, m["box"]) >= self.iou_thresh
                    and s <= (m["max_score"] + self.score_margin)
                    for m in self.masks
                )
                if is_ghost:
                    suppressed += 1
                else:
                    keep.append(idx)
            self._suppressed_total += suppressed
            if suppressed == 0:
                return boxes, scores, class_ids, 0
            return boxes[keep], scores[keep], class_ids[keep], suppressed

    def filter_with_frame(self, frame_bgr, boxes, scores, class_ids, now, diff_thresh=8.5):
        with self._lock:
            if not self.enabled:
                return boxes, scores, class_ids, 0, []
            if self.is_calibrating(now):
                self.observe_frame(frame_bgr)
                self.observe(boxes, scores, class_ids, now)
                empty_b = np.empty((0, 4), dtype=np.float32)
                empty_s = np.empty((0,), dtype=np.float32)
                empty_c = np.empty((0,), dtype=np.int64)
                return empty_b, empty_s, empty_c, len(boxes), []

            orig_h, orig_w = frame_bgr.shape[:2]
            diff_map = self._compute_diff_map(frame_bgr)
            self._last_diff_map = diff_map
            change_boxes = self._extract_change_boxes(diff_map, (orig_w, orig_h), diff_thresh=diff_thresh)

            if len(boxes) == 0:
                return boxes, scores, class_ids, 0, change_boxes

            keep = []
            suppressed = 0
            for idx, (box, sc) in enumerate(zip(boxes, scores)):
                b = np.asarray(box, dtype=np.float32)
                s = float(sc)
                is_mask_ghost = any(
                    compute_iou_xyxy(b, m["box"]) >= self.iou_thresh
                    and s <= (m["max_score"] + self.score_margin)
                    for m in self.masks
                )
                # If pixels inside the box still match the calibrated empty runway, suppress stripe/bg hallucinations
                is_pixel_static = (not is_mask_ghost) and self._roi_looks_empty(diff_map, b, (orig_w, orig_h))
                if is_mask_ghost or is_pixel_static:
                    suppressed += 1
                else:
                    keep.append(idx)

            self._suppressed_total += suppressed
            if suppressed == 0:
                return boxes, scores, class_ids, 0, change_boxes
            return boxes[keep], scores[keep], class_ids[keep], suppressed, change_boxes

    def status_snapshot(self, now=None):
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            cal = self.is_calibrating(ts)
            rem = self.remaining_sec(ts) if cal else 0.0
            return {
                "enabled": self.enabled,
                "calibrating": cal,
                "remaining_sec": round(rem, 1),
                "has_reference": self._ref_gray is not None and self._finalized,
                "mask_count": len(self.masks),
                "suppressed_total": int(self._suppressed_total),
            }
