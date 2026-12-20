import glob
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import fcntl
except ImportError:
    fcntl = None


CAMERA_ISP_DEFAULTS = {
    "flip_h": False,
    "flip_v": False,
    "rotate_deg": 0,
    "digital_zoom": 1.0,
    "roi_x1": 0.0,
    "roi_y1": 0.0,
    "roi_x2": 1.0,
    "roi_y2": 1.0,
    "brightness": 0.0,
    "contrast": 1.0,
    "gamma": 0.52,
    "vibrance": 1.55,
    "awb_r": 1.0,
    "awb_g": 1.0,
    "awb_b": 1.0,
    "temp": 0.0,
    "auto_exposure": True,
    "exposure": 900,
    "analogue_gain": 64,
    "clahe": 0.0,
    "sharpen": 0.0,
    "denoise": 0,
}

CAMERA_ISP_UVC_DEFAULTS = dict(CAMERA_ISP_DEFAULTS, gamma=1.0, vibrance=1.0)

CAMERA_ISP_PRESETS = {
    "siyah_pist": {
        "label": "Siyah Pist Varsayılan",
        "brightness": 0.0,
        "contrast": 1.0,
        "gamma": 0.52,
        "vibrance": 1.55,
        "awb_r": 1.0,
        "awb_g": 1.0,
        "awb_b": 1.0,
        "temp": 0.0,
        "auto_exposure": True,
        "clahe": 0.0,
        "sharpen": 0.0,
        "denoise": 0,
    },
    "dusuk_isik": {
        "label": "Düşük Işık",
        "brightness": 14.0,
        "contrast": 1.15,
        "gamma": 0.44,
        "vibrance": 1.45,
        "awb_r": 1.0,
        "awb_g": 1.0,
        "awb_b": 1.0,
        "temp": 0.0,
        "auto_exposure": True,
        "clahe": 2.2,
        "sharpen": 0.3,
        "denoise": 0,
    },
    "yuksek_kontrast": {
        "label": "Yüksek Kontrast Metal",
        "brightness": 4.0,
        "contrast": 1.28,
        "gamma": 0.50,
        "vibrance": 1.65,
        "awb_r": 1.0,
        "awb_g": 1.0,
        "awb_b": 1.0,
        "temp": 0.0,
        "auto_exposure": True,
        "clahe": 1.8,
        "sharpen": 0.8,
        "denoise": 0,
    },
    "dogal": {
        "label": "Doğal",
        "brightness": 0.0,
        "contrast": 1.0,
        "gamma": 0.62,
        "vibrance": 1.15,
        "awb_r": 1.0,
        "awb_g": 1.0,
        "awb_b": 1.0,
        "temp": 0.0,
        "auto_exposure": True,
        "clahe": 0.0,
        "sharpen": 0.0,
        "denoise": 0,
    },
}


class CameraISPController:
    """Thread-safe real-time camera ISP & geometry controller with JSON persistence and SIMD hot path."""

    def __init__(self, config_path=None, is_raw_csi=True):
        self._lock = threading.Lock()
        self._config_path = Path(config_path) if config_path else None
        self._is_raw_csi = bool(is_raw_csi)
        self._cfg = dict(CAMERA_ISP_DEFAULTS if self._is_raw_csi else CAMERA_ISP_UVC_DEFAULTS)
        self._loaded_from_disk = False
        self._metrics = {
            "luma_mean": 0.0,
            "contrast_std": 0.0,
            "sharpness": 0.0,
            "exp_cur": 900,
            "gain_cur": 64,
        }
        self._gamma_lut = None
        self._gamma_val = None
        self._ccm = None
        self._ccm_sig = None
        self._clahe_obj = None
        self._clahe_val = None
        self._metric_tick = 0
        self._load()
        self._rebuild_caches_locked()

    def set_source_type(self, is_raw_csi):
        """Update CSI vs UVC/video source mode so non-CSI streams avoid double-gamma."""
        is_csi = bool(is_raw_csi)
        with self._lock:
            self._is_raw_csi = is_csi
            if not is_csi and not self._loaded_from_disk:
                if abs(float(self._cfg["gamma"]) - CAMERA_ISP_DEFAULTS["gamma"]) < 1e-3:
                    self._cfg["gamma"] = CAMERA_ISP_UVC_DEFAULTS["gamma"]
                if abs(float(self._cfg["vibrance"]) - CAMERA_ISP_DEFAULTS["vibrance"]) < 1e-3:
                    self._cfg["vibrance"] = CAMERA_ISP_UVC_DEFAULTS["vibrance"]
                self._rebuild_caches_locked()

    def _clamp(self, key, val):
        if key in ("flip_h", "flip_v", "auto_exposure"):
            return bool(val)
        if key == "rotate_deg":
            v = int(val) % 360
            return v if v in (0, 90, 180, 270) else 0
        if key == "digital_zoom":
            return round(max(1.0, min(2.0, float(val))), 2)
        if key in ("roi_x1", "roi_y1"):
            return round(max(0.0, min(0.45, float(val))), 3)
        if key in ("roi_x2", "roi_y2"):
            return round(max(0.55, min(1.0, float(val))), 3)
        if key == "brightness":
            return round(max(-60.0, min(60.0, float(val))), 1)
        if key == "contrast":
            return round(max(0.5, min(2.0, float(val))), 2)
        if key == "gamma":
            return round(max(0.35, min(1.20, float(val))), 2)
        if key == "vibrance":
            return round(max(0.5, min(2.2, float(val))), 2)
        if key in ("awb_r", "awb_g", "awb_b"):
            return round(max(0.6, min(1.6, float(val))), 2)
        if key == "temp":
            return round(max(-40.0, min(40.0, float(val))), 1)
        if key == "exposure":
            return int(max(40, min(1090, round(float(val)))))
        if key == "analogue_gain":
            return int(max(16, min(128, round(float(val)))))
        if key == "clahe":
            return round(max(0.0, min(4.0, float(val))), 1)
        if key == "sharpen":
            return round(max(0.0, min(2.0, float(val))), 2)
        if key == "denoise":
            return int(max(0, min(3, round(float(val)))))
        return val

    def _rebuild_caches_locked(self):
        g = float(self._cfg["gamma"])
        if self._gamma_val != g or self._gamma_lut is None:
            self._gamma_lut = np.array(
                [min(255, int(round(((i / 255.0) ** g) * 255.0))) for i in range(256)],
                dtype=np.uint8,
            )
            self._gamma_val = g

        sig = (
            self._cfg["vibrance"],
            self._cfg["awb_r"],
            self._cfg["awb_g"],
            self._cfg["awb_b"],
            self._cfg["temp"],
            self._cfg["contrast"],
        )
        if self._ccm_sig != sig or self._ccm is None:
            s = float(self._cfg["vibrance"])
            c = float(self._cfg["contrast"])
            t = float(self._cfg["temp"]) / 100.0
            rb = float(self._cfg["awb_b"]) * max(0.5, 1.0 - t * 0.55)
            rg = float(self._cfg["awb_g"])
            rr = float(self._cfg["awb_r"]) * max(0.5, 1.0 + t * 0.55)
            sat = np.array(
                [
                    [0.0722 * (1.0 - s) + s, 0.7152 * (1.0 - s), 0.2126 * (1.0 - s)],
                    [0.0722 * (1.0 - s), 0.7152 * (1.0 - s) + s, 0.2126 * (1.0 - s)],
                    [0.0722 * (1.0 - s), 0.7152 * (1.0 - s), 0.2126 * (1.0 - s) + s],
                ],
                dtype=np.float32,
            )
            gain = np.diag([rb * c, rg * c, rr * c]).astype(np.float32)
            self._ccm = (gain @ sat).astype(np.float32)
            self._ccm_sig = sig

        cl = float(self._cfg["clahe"])
        if cl > 0.05:
            if self._clahe_val != cl or self._clahe_obj is None:
                self._clahe_obj = cv2.createCLAHE(clipLimit=cl, tileGridSize=(8, 8))
                self._clahe_val = cl
        else:
            self._clahe_obj = None
            self._clahe_val = 0.0

    def _load(self):
        if self._config_path is None or not self._config_path.is_file():
            return
        try:
            data = json.loads(self._config_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                loaded_any = False
                for k, v in data.items():
                    if k in CAMERA_ISP_DEFAULTS:
                        self._cfg[k] = self._clamp(k, v)
                        loaded_any = True
                self._loaded_from_disk = loaded_any
        except Exception:
            pass

    def save(self):
        if self._config_path is None:
            return False
        try:
            with self._lock:
                payload = dict(self._cfg)
            self._config_path.parent.mkdir(parents=True, exist_ok=True)
            self._config_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            return True
        except OSError:
            return False

    def snapshot(self):
        with self._lock:
            return {
                "settings": dict(self._cfg),
                "metrics": dict(self._metrics),
                "presets": {k: v["label"] for k, v in CAMERA_ISP_PRESETS.items()},
            }

    def update(self, patch, persist=False):
        with self._lock:
            for k, v in (patch or {}).items():
                if k in CAMERA_ISP_DEFAULTS:
                    self._cfg[k] = self._clamp(k, v)
            if self._cfg["roi_x2"] - self._cfg["roi_x1"] < 0.2:
                self._cfg["roi_x1"], self._cfg["roi_x2"] = 0.0, 1.0
            if self._cfg["roi_y2"] - self._cfg["roi_y1"] < 0.2:
                self._cfg["roi_y1"], self._cfg["roi_y2"] = 0.0, 1.0
            self._rebuild_caches_locked()
        if persist:
            self.save()
        return self.snapshot()

    def apply_preset(self, preset_name, persist=False):
        preset = CAMERA_ISP_PRESETS.get(str(preset_name))
        if preset is None:
            return None
        patch = {k: v for k, v in preset.items() if k in CAMERA_ISP_DEFAULTS}
        if not self._is_raw_csi:
            base_g = float(CAMERA_ISP_DEFAULTS["gamma"])
            base_v = float(CAMERA_ISP_DEFAULTS["vibrance"])
            if "gamma" in patch:
                patch["gamma"] = float(patch["gamma"]) / base_g
            if "vibrance" in patch:
                patch["vibrance"] = float(patch["vibrance"]) / base_v
        return self.update(patch, persist=persist)

    def reset(self, persist=True):
        defaults = CAMERA_ISP_DEFAULTS if self._is_raw_csi else CAMERA_ISP_UVC_DEFAULTS
        return self.update(defaults, persist=persist)

    def auto_awb_from_frame(self, frame_bgr, persist=False):
        if frame_bgr is None or frame_bgr.size == 0:
            return self.snapshot()
        thumb = frame_bgr[::8, ::8] if (frame_bgr.shape[0] >= 16 and frame_bgr.shape[1] >= 16) else frame_bgr
        mb, mg, mr = [max(8.0, float(thumb[:, :, i].mean())) for i in range(3)]
        avg = (mb + mg + mr) / 3.0
        with self._lock:
            cur_b = float(self._cfg["awb_b"])
            cur_g = float(self._cfg["awb_g"])
            cur_r = float(self._cfg["awb_r"])
        nb = cur_b * (avg / mb)
        ng = cur_g * (avg / mg)
        nr = cur_r * (avg / mr)
        mean_gain = max(1e-6, (nb + ng + nr) / 3.0)
        patch = {
            "awb_b": nb / mean_gain,
            "awb_g": ng / mean_gain,
            "awb_r": nr / mean_gain,
            "temp": 0.0,
        }
        return self.update(patch, persist=persist)

    def set_hw_exposure_metrics(self, exp_cur, gain_cur):
        with self._lock:
            self._metrics["exp_cur"] = int(exp_cur)
            self._metrics["gain_cur"] = int(gain_cur)

    def get_gamma_lut(self):
        with self._lock:
            return self._gamma_lut

    def get_exposure_cfg(self):
        with self._lock:
            return bool(self._cfg["auto_exposure"]), int(self._cfg["exposure"]), int(self._cfg["analogue_gain"])

    def apply_to_frame(self, bgr, is_raw_csi=False):
        if bgr is None or bgr.size == 0:
            return bgr
        with self._lock:
            cfg = dict(self._cfg)
            ccm = self._ccm
            gamma_lut = self._gamma_lut
            clahe_obj = self._clahe_obj

        out = bgr
        # 1) Geometry: ROI crop + digital zoom + rotate + flip
        h, w = out.shape[:2]
        x1 = int(round(cfg["roi_x1"] * w))
        y1 = int(round(cfg["roi_y1"] * h))
        x2 = int(round(cfg["roi_x2"] * w))
        y2 = int(round(cfg["roi_y2"] * h))
        if x1 > 0 or y1 > 0 or x2 < w or y2 < h:
            if (x2 - x1) >= 64 and (y2 - y1) >= 64:
                out = out[y1:y2, x1:x2]

        dz = float(cfg["digital_zoom"])
        if dz > 1.01:
            zh, zw = out.shape[:2]
            nw = max(64, int(round(zw / dz)))
            nh = max(64, int(round(zh / dz)))
            zx1 = (zw - nw) // 2
            zy1 = (zh - nh) // 2
            out = cv2.resize(out[zy1 : zy1 + nh, zx1 : zx1 + nw], (zw, zh), interpolation=cv2.INTER_LINEAR)

        rot = int(cfg["rotate_deg"])
        if rot == 90:
            out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 180:
            out = cv2.rotate(out, cv2.ROTATE_180)
        elif rot == 270:
            out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)

        fh = bool(cfg["flip_h"])
        fv = bool(cfg["flip_v"])
        if fh and fv:
            out = cv2.flip(out, -1)
        elif fh:
            out = cv2.flip(out, 1)
        elif fv:
            out = cv2.flip(out, 0)

        # 2) Tone & Color (if not raw CSI, apply gamma LUT when non-neutral; CSI already applied 1-ch Bayer LUT)
        if not is_raw_csi and abs(float(cfg["gamma"]) - 1.0) > 0.02 and gamma_lut is not None:
            out = cv2.LUT(out, gamma_lut)

        need_ccm = (
            abs(float(cfg["vibrance"]) - 1.0) > 0.01
            or abs(float(cfg["contrast"]) - 1.0) > 0.01
            or abs(float(cfg["awb_r"]) - 1.0) > 0.01
            or abs(float(cfg["awb_g"]) - 1.0) > 0.01
            or abs(float(cfg["awb_b"]) - 1.0) > 0.01
            or abs(float(cfg["temp"])) > 0.5
        )
        if need_ccm and ccm is not None:
            out = cv2.transform(out, ccm)

        br = float(cfg["brightness"])
        c = float(cfg["contrast"])
        offset = br + 128.0 * (1.0 - c)
        if abs(offset) > 0.5:
            out = cv2.convertScaleAbs(out, alpha=1.0, beta=offset)

        # 3) Optional local contrast (CLAHE), sharpen, denoise (off by default -> 0ms overhead)
        if clahe_obj is not None:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe_obj.apply(lab[:, :, 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        sh = float(cfg["sharpen"])
        if sh > 0.05:
            blur = cv2.GaussianBlur(out, (0, 0), 1.5)
            out = cv2.addWeighted(out, 1.0 + sh, blur, -sh, 0)

        dn = int(cfg["denoise"])
        if dn > 0:
            ksize = 3 if dn == 1 else 5
            out = cv2.medianBlur(out, ksize)

        # 4) Lightweight live image quality metrics every 8 frames (<0.2ms)
        self._metric_tick += 1
        if self._metric_tick % 8 == 1:
            th = out[::12, ::12] if (out.shape[0] >= 48 and out.shape[1] >= 48) else out
            gray = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY)
            luma = float(gray.mean())
            std = float(gray.std())
            sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            with self._lock:
                self._metrics["luma_mean"] = round(luma, 1)
                self._metrics["contrast_std"] = round(std, 1)
                self._metrics["sharpness"] = round(sharp, 1)

        return out


def _tune_v4l2_uvc(dev_path):
    if platform.system() != "Linux" or fcntl is None or not dev_path or not Path(dev_path).exists():
        return
    VIDIOC_S_CTRL = 0xC008561C
    VIDIOC_QUERYCTRL = 0xC0445624

    def set_ctrl(fd, cid, val):
        buf = bytearray(8)
        struct.pack_into("Ii", buf, 0, cid, int(val))
        fcntl.ioctl(fd, VIDIOC_S_CTRL, buf)

    def reset_to_default(fd, cid):
        # struct v4l2_queryctrl (68 bytes): id(I), type(I), name(32s), min(i), max(i), step(i), default_value(i), flags(I), reserved(2I)
        qbuf = bytearray(68)
        struct.pack_into("I", qbuf, 0, cid)
        fcntl.ioctl(fd, VIDIOC_QUERYCTRL, qbuf)
        default_val = struct.unpack_from("i", qbuf, 52)[0]
        set_ctrl(fd, cid, default_val)

    try:
        fd = os.open(str(dev_path), os.O_RDWR)
    except OSError:
        return
    try:
        # 1) Once onceki oturumlardan kalmis bozuk UVC renk/kontrast/parlaklik kayitlarini fabrika varsayilanina sifirla
        for cid in (
            0x00980900,  # V4L2_CID_BRIGHTNESS
            0x00980901,  # V4L2_CID_CONTRAST
            0x00980902,  # V4L2_CID_SATURATION
            0x00980903,  # V4L2_CID_HUE
            0x00980910,  # V4L2_CID_GAMMA
            0x00980913,  # V4L2_CID_GAIN
            0x0098091B,  # V4L2_CID_SHARPNESS
        ):
            try:
                reset_to_default(fd, cid)
            except OSError:
                pass
        # 2) Otomatik pozlama (Aperture Priority=3), 30 FPS kilidi, otomatik beyaz dengesi, 50Hz (TR) ve backlight=0 (siyah zemini yikamamak icin)
        for cid, val in (
            (0x009A0901, 3),  # V4L2_CID_EXPOSURE_AUTO = Aperture Priority
            (0x009A0903, 0),  # V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0 (30 FPS koru)
            (0x0098090C, 1),  # V4L2_CID_AUTO_WHITE_BALANCE = 1
            (0x00980918, 1),  # V4L2_CID_POWER_LINE_FREQUENCY = 1 (50 Hz)
            (0x0098091C, 0),  # V4L2_CID_BACKLIGHT_COMPENSATION = 0
        ):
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


def _decode_fourcc(fourcc_val):
    try:
        iv = int(round(float(fourcc_val)))
        if iv <= 0:
            return "AUTO"
        chars = [chr((iv >> (8 * i)) & 0xFF) for i in range(4)]
        txt = "".join(c if 32 <= ord(c) < 127 else "?" for c in chars).strip()
        return txt or "AUTO"
    except Exception:
        return "AUTO"


def _detect_ov5647_csi():
    if platform.system() != "Linux" or not shutil.which("media-ctl") or not shutil.which("v4l2-ctl"):
        return None
    for media_dev in sorted(glob.glob("/dev/media[0-9]*")):
        try:
            out = subprocess.check_output(["media-ctl", "-d", media_dev, "-p"], text=True, stderr=subprocess.DEVNULL, timeout=2)
        except Exception:
            continue
        m_ent = re.search(r"entity \d+:\s+(ov5647\s+[\w-]+)", out)
        if not m_ent:
            continue
        sensor_ent = m_ent.group(1).strip()
        m_sub = re.search(rf"{re.escape(sensor_ent)}.*?device node name\s+(/dev/v4l-subdev\d+)", out, re.S)
        subdev = m_sub.group(1) if m_sub else "/dev/v4l-subdev2"
        m_vid = re.search(r"ticsi2rx context 0.*?device node name\s+(/dev/video\d+)", out, re.S)
        video_dev = m_vid.group(1) if m_vid else "/dev/video2"
        return {"media": media_dev, "sensor": sensor_ent, "subdev": subdev, "video": video_dev}
    return None


class Ov5647CsiCapture:
    """Native T3 Gemstone O1 CSI0 OV5647 (RPi Cam v1.3) RAW10 capture + 1-channel Bayer LUT ISP (1080p fast)."""

    _GAMMA_1CH = np.array(
        [min(255, int(round(((i / 255.0) ** (1.0 / 1.95)) * 255.0))) for i in range(256)],
        dtype=np.uint8,
    )

    def __init__(self, info, width=1920, height=1080, isp=None):
        self._info = info
        self._w = int(width)
        self._h = int(height)
        self._cap = None
        self._subdev_fd = -1
        self._opened = False
        self._exp = 900
        self._gain = 64
        self._frame_cnt = 0
        self._isp = isp
        self._configure_pipeline()

    def _configure_pipeline(self):
        media = self._info["media"]
        sensor = self._info["sensor"]
        video = self._info["video"]
        fmt = f"SBGGR10_1X10/{self._w}x{self._h} field:none"
        cmds = [
            ["media-ctl", "-d", media, "-V", f'"{sensor}":0 [fmt:{fmt}]'],
            ["media-ctl", "-d", media, "-V", f'"cdns_csi2rx.30101000.csi-bridge":0 [fmt:{fmt}]'],
            ["media-ctl", "-d", media, "-V", f'"cdns_csi2rx.30101000.csi-bridge":1 [fmt:{fmt}]'],
            ["media-ctl", "-d", media, "-V", f'"30102000.ticsi2rx":0 [fmt:{fmt}]'],
            ["media-ctl", "-d", media, "-V", f'"30102000.ticsi2rx":1 [fmt:{fmt}]'],
            ["v4l2-ctl", "-d", video, f"--set-fmt-video=width={self._w},height={self._h},pixelformat=BG10"],
        ]
        for cmd in cmds:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2)
        subdev = self._info.get("subdev")
        if subdev and fcntl is not None and Path(subdev).exists():
            try:
                self._subdev_fd = os.open(subdev, os.O_RDWR)
            except OSError:
                self._subdev_fd = -1
        self._apply_exposure(self._exp, self._gain)
        idx, _ = _v4l2_device_index(video)
        cap = cv2.VideoCapture(idx if idx is not None else video, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"BG10"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._h)
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            self._cap = cap
            self._opened = True

    def _apply_exposure(self, exp, gain):
        if self._subdev_fd >= 0 and fcntl is not None:
            VIDIOC_S_CTRL = 0xC008561C
            for cid, val in ((0x00980911, int(exp)), (0x009E0903, int(gain))):
                try:
                    buf = bytearray(8)
                    struct.pack_into("Ii", buf, 0, cid, val)
                    fcntl.ioctl(self._subdev_fd, VIDIOC_S_CTRL, buf)
                except OSError:
                    pass
            return
        subdev = self._info.get("subdev")
        if not subdev:
            return
        try:
            subprocess.run(
                ["v4l2-ctl", "-d", subdev, f"--set-ctrl=exposure={int(exp)},analogue_gain={int(gain)}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1,
            )
        except Exception:
            pass

    def isOpened(self):
        return bool(self._opened and self._cap is not None and self._cap.isOpened())

    def get(self, prop_id):
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._w)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._h)
        if prop_id == cv2.CAP_PROP_FPS:
            return 25.0
        if prop_id == cv2.CAP_PROP_FOURCC:
            return float(cv2.VideoWriter_fourcc(*"BG10"))
        return self._cap.get(prop_id) if self._cap is not None else 0.0

    # Fast SIMD NEON 3x3 Rec.709 saturation/vibrance matrix (s=1.55) for vivid OV5647 colors
    _VIB_S = 1.55
    _VIBRANCE_CCM = np.array(
        [
            [0.0722 * (1.0 - _VIB_S) + _VIB_S, 0.7152 * (1.0 - _VIB_S), 0.2126 * (1.0 - _VIB_S)],
            [0.0722 * (1.0 - _VIB_S), 0.7152 * (1.0 - _VIB_S) + _VIB_S, 0.2126 * (1.0 - _VIB_S)],
            [0.0722 * (1.0 - _VIB_S), 0.7152 * (1.0 - _VIB_S), 0.2126 * (1.0 - _VIB_S) + _VIB_S],
        ],
        dtype=np.float32,
    )

    def read(self):
        if not self.isOpened():
            return False, None
        ok, raw_buf = self._cap.read()
        if not ok or raw_buf is None:
            return False, None
        expected = self._w * self._h * 2
        if raw_buf.nbytes < expected:
            return False, None
        f16 = raw_buf.view(np.uint16).reshape(-1)[: self._w * self._h].reshape(self._h, self._w)
        # Fast C++ NEON uint16 -> uint8 BLC (16) + 10-bit scale, then 1-channel Gamma LUT BEFORE demosaic (3x faster on 1080p)
        f8 = cv2.convertScaleAbs(f16, alpha=0.253, beta=-4.0)
        gamma_lut = self._isp.get_gamma_lut() if self._isp is not None else self._GAMMA_1CH
        cv2.LUT(f8, gamma_lut, dst=f8)
        # OpenCV naming is inverted vs V4L2 SBGGR -> COLOR_BayerRG2BGR gives true BGR (no R/B swap)
        bgr = cv2.cvtColor(f8, cv2.COLOR_BayerRG2BGR)
        self._frame_cnt += 1

        # Hardware exposure / gain control (auto-AE or manual from Web ISP panel)
        auto_ae, man_exp, man_gain = self._isp.get_exposure_cfg() if self._isp is not None else (True, self._exp, self._gain)
        if not auto_ae:
            if abs(man_exp - self._exp) >= 2 or abs(man_gain - self._gain) >= 1:
                self._exp, self._gain = man_exp, man_gain
                self._apply_exposure(self._exp, self._gain)
        elif self._frame_cnt % 8 == 1:
            thumb = bgr[::24, ::24]
            luma = float(thumb.mean())
            if luma < 92.0 or luma > 152.0:
                ratio = max(0.70, min(1.45, 122.0 / max(luma, 12.0)))
                new_exp = int(max(40, min(1090, round(self._exp * ratio))))
                new_gain = self._gain
                if new_exp >= 1060 and luma < 92.0:
                    new_gain = int(min(112, max(16, round(self._gain * min(1.25, ratio)))))
                elif new_exp <= 250 and self._gain > 24:
                    new_gain = int(max(24, round(self._gain * 0.8)))
                if abs(new_exp - self._exp) >= 12 or abs(new_gain - self._gain) >= 8:
                    self._exp, self._gain = new_exp, new_gain
                    self._apply_exposure(self._exp, self._gain)

        if self._isp is not None:
            self._isp.set_hw_exposure_metrics(self._exp, self._gain)
            bgr = self._isp.apply_to_frame(bgr, is_raw_csi=True)
        else:
            cv2.transform(bgr, self._VIBRANCE_CCM, dst=bgr)

        return True, bgr

    def release(self):
        self._opened = False
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        if self._subdev_fd >= 0:
            try:
                os.close(self._subdev_fd)
            except OSError:
                pass
            self._subdev_fd = -1


def open_video_source(source, cam_width=1280, cam_height=720, cam_fourcc="auto", isp=None):
    src_str = str(source).strip()
    video_exts = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}
    if src_str.lower().startswith(("http://", "https://", "rtsp://")):
        cap = cv2.VideoCapture(src_str)
        if cap.isOpened():
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(5):
                ok, test_frame = cap.read()
                if ok and test_frame is not None and test_frame.size > 0:
                    h, w = test_frame.shape[:2]
                    print(f"Ag kamerasi hazir: {src_str} ({w}x{h})")
                    return cap, src_str
                time.sleep(0.05)
            cap.release()
        return None, src_str
    if src_str.lower() in ("ov5647", "csi", "csi0"):
        info = _detect_ov5647_csi()
        if info is not None:
            csi_w, csi_h = (1920, 1080) if int(cam_width) >= 1600 else (1296, 972)
            csi_cap = Ov5647CsiCapture(info, width=csi_w, height=csi_h, isp=isp)
            if csi_cap.isOpened():
                print(f"CSI OV5647 kamera hazir: {info['video']} ({csi_w}x{csi_h} BG10 + 1ch-LUT AE)")
                return csi_cap, f"ov5647:{info['video']}"
        return None, src_str
    if src_str.lower() != "auto":
        src_path = Path(src_str)
        if src_path.is_file():
            cap = cv2.VideoCapture(src_str)
            if cap.isOpened():
                return cap, src_str
            return None, src_str
        if src_path.suffix.lower() in video_exts:
            return None, src_str

    if src_str.lower() == "auto" and not glob.glob("/dev/v4l/by-id/*") and not Path("/dev/video-usb-cam0").exists():
        info = _detect_ov5647_csi()
        if info is not None:
            csi_w, csi_h = (1920, 1080) if int(cam_width) >= 1600 else (1296, 972)
            csi_cap = Ov5647CsiCapture(info, width=csi_w, height=csi_h, isp=isp)
            if csi_cap.isOpened():
                print(f"CSI OV5647 kamera hazir: {info['video']} ({csi_w}x{csi_h} BG10 + AE/AWB/Gamma)")
                return csi_cap, f"ov5647:{info['video']}"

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
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            if len(fourcc_str) == 4 and _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC)) != fourcc_str:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_str))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
                cap.set(cv2.CAP_PROP_FPS, 30)
            _tune_v4l2_uvc(real_dev)
            for _ in range(4):
                ok, test_frame = cap.read()
                if ok and test_frame is not None and test_frame.size > 0:
                    act_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or test_frame.shape[1])
                    act_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or test_frame.shape[0])
                    act_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                    act_fourcc = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
                    print(f"V4L2 kamera hazir: {cand} ({act_w}x{act_h} @ {act_fps:.0f}fps, {act_fourcc})")
                    return cap, str(cand)
                time.sleep(0.02)
            cap.release()
        except Exception:
            if cap is not None:
                cap.release()

    if src_str.lower() == "auto":
        info = _detect_ov5647_csi()
        if info is not None:
            csi_w, csi_h = (1920, 1080) if int(cam_width) >= 1600 else (1296, 972)
            csi_cap = Ov5647CsiCapture(info, width=csi_w, height=csi_h, isp=isp)
            if csi_cap.isOpened():
                print(f"CSI OV5647 kamera hazir: {info['video']} ({csi_w}x{csi_h} BG10 + AE/AWB/Gamma)")
                return csi_cap, f"ov5647:{info['video']}"
    return None, src_str


class LatestCameraReader:
    def __init__(self, cap, reopen_source=None, cam_width=1280, cam_height=720, cam_fourcc="auto", isp=None):
        self._cap = cap
        self._reopen_source = reopen_source
        self._cam_width = int(cam_width)
        self._cam_height = int(cam_height)
        self._cam_fourcc = cam_fourcc
        self._isp = isp
        self._cap_lock = threading.Lock()
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._stopped = False
        self._eof = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _release_cap(self):
        with self._cap_lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

    def _loop(self):
        fail_count = 0
        max_fails = 250 if self._reopen_source is not None else 5
        try:
            while not self._stopped:
                cap_ref = self._cap
                if cap_ref is None:
                    ret, frm = False, None
                else:
                    ret, frm = cap_ref.read()
                if not ret or frm is None:
                    fail_count += 1
                    if self._reopen_source is not None and fail_count % 25 == 0 and not self._stopped:
                        self._release_cap()
                        new_cap, _ = open_video_source(
                            self._reopen_source,
                            cam_width=self._cam_width,
                            cam_height=self._cam_height,
                            cam_fourcc=self._cam_fourcc,
                            isp=self._isp,
                        )
                        if new_cap is not None:
                            with self._cap_lock:
                                if self._stopped:
                                    try:
                                        new_cap.release()
                                    except Exception:
                                        pass
                                else:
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
        finally:
            self._release_cap()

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
        self._thread.join(timeout=2.0)
        if not self._thread.is_alive():
            self._release_cap()
