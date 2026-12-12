import glob
import os
import platform
import struct
import threading
import time
from pathlib import Path

import cv2

try:
    import fcntl
except ImportError:
    fcntl = None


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
    return None, src_str


class LatestCameraReader:
    def __init__(self, cap, reopen_source=None, cam_width=640, cam_height=480, cam_fourcc="auto"):
        self._cap = cap
        self._reopen_source = reopen_source
        self._cam_width = int(cam_width)
        self._cam_height = int(cam_height)
        self._cam_fourcc = cam_fourcc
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
