"""ErgeneCore cekirdek takip, IMU sarsinti korumasi ve olay yonetimi birim testleri."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import tracker as trk_mod
import web_radar


class TestFODTracker(unittest.TestCase):
    def test_confirmed_track_survives_low_confidence_hysteresis(self):
        """BUG-2 regresyon testi: onayli iz dusuk guvenli karelerde aninda olmemeli."""
        ft = trk_mod.FODTracker(high_thresh=0.30, min_hits=3, max_age=5)
        box = np.array([100.0, 100.0, 150.0, 150.0], dtype=np.float32)

        for i in range(3):
            confirmed = ft.update([box], [0.85], [3], now=1.0 + i * 0.033)
        self.assertEqual(len(confirmed), 1)
        tid = confirmed[0]["track_id"]

        for i in range(6):
            confirmed = ft.update([box], [0.14], [3], now=1.1 + i * 0.033)
            self.assertEqual(len(confirmed), 1, f"Iz {i + 1}. dusuk karede erken oldu!")
            self.assertEqual(confirmed[0]["track_id"], tid)

        for i in range(3):
            confirmed = ft.update([box], [0.14], [3], now=1.4 + i * 0.033)
        self.assertEqual(len(confirmed), 0)

    def test_imu_shaking_preserves_stationary_speed_ema(self):
        """BUG-3 regresyon testi: IMU sarsintisi sirasinda norm_speed kirlenmemeli."""
        ft = trk_mod.FODTracker(high_thresh=0.30, min_hits=1, max_age=5)
        b1 = np.array([100.0, 100.0, 180.0, 180.0], dtype=np.float32)
        b_shake = np.array([125.0, 115.0, 205.0, 195.0], dtype=np.float32)

        res = ft.update([b1], [0.80], [3], now=1.0, frame_wh=(1280, 720), imu_shaking=False)
        self.assertEqual(res[0]["state"], "STATIONARY")
        speed_before = res[0]["norm_speed"]

        res_shake = ft.update([b_shake], [0.80], [3], now=1.033, frame_wh=(1280, 720), imu_shaking=True)
        self.assertEqual(res_shake[0]["state"], "STATIONARY")
        self.assertAlmostEqual(res_shake[0]["norm_speed"], speed_before, places=6)

        res_after = ft.update([b_shake], [0.80], [3], now=1.066, frame_wh=(1280, 720), imu_shaking=False)
        self.assertEqual(res_after[0]["state"], "STATIONARY")

    def test_cross_class_overlap_does_not_spawn_duplicate_track(self):
        """Ayni fiziksel cisim uzerinde farkli siniflarin cift iz acmasini onler."""
        ft = trk_mod.FODTracker(high_thresh=0.25, min_hits=1, max_age=5)
        b_cutter = np.array([200.0, 200.0, 420.0, 320.0], dtype=np.float32)
        b_wire = np.array([205.0, 202.0, 418.0, 318.0], dtype=np.float32)

        res1 = ft.update([b_cutter], [0.85], [7], now=1.0)
        self.assertEqual(len(res1), 1)
        self.assertEqual(res1[0]["class_id"], 7)

        # Overlapping lower-score Wire must not spawn a second duplicate track
        res2 = ft.update([b_cutter, b_wire], [0.82, 0.45], [7, 28], now=1.05)
        self.assertEqual(len(res2), 1)
        self.assertEqual(res2[0]["class_id"], 7)

        # UnknownFOD (-1) track should upgrade cleanly to real class when matched by overlap
        ft2 = trk_mod.FODTracker(high_thresh=0.25, min_hits=1, max_age=5)
        r_unk = ft2.update([b_cutter], [0.35], [-1], now=2.0)
        self.assertEqual(len(r_unk), 1)
        self.assertEqual(r_unk[0]["class_id"], -1)
        r_upg = ft2.update([b_wire], [0.78], [7], now=2.05)
        self.assertEqual(len(r_upg), 1)
        self.assertEqual(r_upg[0]["class_id"], 7)


class TestStaticBackgroundPersistence(unittest.TestCase):
    def test_bg_ref_disk_persistence_save_reload_clear(self):
        """BG-REF referansinin bg_ref.npz dosyasina yazilip yeniden yuklenmesini dogrular."""
        with tempfile.TemporaryDirectory() as tmp:
            bg_path = Path(tmp) / "bg_ref.npz"
            cal = trk_mod.StaticBackgroundCalibrator(duration_sec=0.05, save_path=bg_path)
            empty = np.full((360, 640, 3), (45, 45, 45), dtype=np.uint8)
            cal.trigger_calibration(duration_sec=0.05, now=10.0)
            for _ in range(5):
                cal.observe_frame(empty)
            cal._finalize()
            self.assertTrue(cal.has_pixel_reference)
            self.assertTrue(bg_path.is_file())

            # Fresh instance reloads automatically from disk
            cal2 = trk_mod.StaticBackgroundCalibrator(duration_sec=0.0, save_path=bg_path)
            self.assertTrue(cal2.has_pixel_reference)
            cal2.clear_calibration()
            self.assertFalse(cal2.has_pixel_reference)
            self.assertFalse(bg_path.is_file())

    def test_bg_ref_suppresses_static_stripes_and_clears_removed_objects(self):
        """Bos pistte serit kalintilarinin elendigini ve alinan cismin hizla silindigini dogrular."""
        empty = np.full((360, 640, 3), (30, 30, 30), dtype=np.uint8)
        empty[260:340, 290:350] = (210, 210, 210)  # white runway marking
        cal = trk_mod.StaticBackgroundCalibrator(duration_sec=0.05)
        cal.trigger_calibration(duration_sec=0.05, now=1.0)
        for _ in range(5):
            cal.observe_frame(empty)
        cal._finalize()

        # Slightly brighter drifted empty frame + false LuggageTag box over the white stripe -> must suppress!
        drifted_empty = np.clip(empty.astype(np.float32) * 1.08 + 2.0, 0, 255).astype(np.uint8)
        stripe_box = np.array([[285.0, 255.0, 355.0, 345.0]], dtype=np.float32)
        fb, fs, fc, sup, ch = cal.filter_with_frame(
            drifted_empty, stripe_box, np.array([0.60], np.float32), np.array([13], np.int64), now=2.0
        )
        self.assertEqual(len(fb), 0)
        self.assertEqual(sup, 1)

        # Put real Bolt on empty runway, track it, then remove it -> clears in <= 3 frames with empty_checker!
        with_bolt = drifted_empty.copy()
        with_bolt[100:140, 120:170] = (40, 120, 230)
        bolt_box = np.array([115.0, 95.0, 175.0, 145.0], dtype=np.float32)
        ft = trk_mod.FODTracker(high_thresh=0.25, min_hits=1, max_age=10)
        cal.filter_with_frame(with_bolt, np.array([bolt_box]), np.array([0.85], np.float32), np.array([3], np.int64), now=3.0)
        res_on = ft.update([bolt_box], [0.85], [3], now=3.0, frame_wh=(640, 360), empty_checker=lambda b: cal.region_looks_empty(b, (640, 360)))
        self.assertEqual(len(res_on), 1)

        cal.filter_with_frame(drifted_empty, np.empty((0, 4), np.float32), np.empty((0,), np.float32), np.empty((0,), np.int64), now=3.1)
        for k in range(3):
            res_off = ft.update([], [], [], now=3.2 + k * 0.1, frame_wh=(640, 360), empty_checker=lambda b: cal.region_looks_empty(b, (640, 360)))
        self.assertEqual(len(res_off), 0)

    def test_roi_looks_empty_fast_path_and_edges(self):
        """_roi_looks_empty hizli yolu (max<14), tek piksel gürültüsü ve gercek cisim ayrimini dogrular."""
        quiet = np.full((180, 320), 6, dtype=np.uint8)
        self.assertTrue(trk_mod.StaticBackgroundCalibrator._roi_looks_empty(quiet, [10, 10, 100, 100], (320, 180)))

        noisy = np.full((180, 320), 4, dtype=np.uint8)
        noisy[20, 20] = 24
        self.assertTrue(trk_mod.StaticBackgroundCalibrator._roi_looks_empty(noisy, [10, 10, 100, 100], (320, 180)))

        obj = np.full((180, 320), 4, dtype=np.uint8)
        obj[30:55, 30:55] = 48
        self.assertFalse(trk_mod.StaticBackgroundCalibrator._roi_looks_empty(obj, [10, 10, 100, 100], (320, 180)))


class TestChamsOverlay(unittest.TestCase):
    def test_chams_overlay_renders_clean_silhouette(self):
        """CS2 Chams siluet boyama fonksiyonunun hatasiz pikselleri boyadigini dogrular."""
        import infer as inf_mod

        frame = np.full((360, 640, 3), (40, 40, 40), dtype=np.uint8)
        frame[120:220, 240:380] = (30, 80, 210)
        before = frame.copy()
        trk = {"box": np.array([230.0, 110.0, 390.0, 230.0], dtype=np.float32), "track_id": 1, "score": 0.91}
        inf_mod.render_chams_overlay(frame, trk, "Cutter", "CRITICAL", "B2", (640, 360))
        self.assertGreater(int(np.count_nonzero(np.any(frame != before, axis=2))), 500)


class TestIncidentManager(unittest.TestCase):
    def test_snapshot_rotation_clears_stale_urls(self):
        """BUG-4 regresyon testi: silinen snapshot URL'leri None olmali."""
        with tempfile.TemporaryDirectory() as tmp:
            mgr = web_radar.IncidentManager(snapshot_dir=tmp, max_events=5, max_snapshots=2)
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            classes = ["Bolt"]
            try:
                for tid in range(1, 6):
                    trk = {
                        "track_id": tid,
                        "class_id": 0,
                        "box": np.array([20.0, 20.0, 60.0, 60.0], dtype=np.float32),
                        "score": 0.85,
                        "dwell_sec": 1.0,
                        "state": "STATIONARY",
                        "snapshot_saved": False,
                    }
                    mgr.update([trk], classes, (160, 120), frame=frame, imu_shaking=False)
                    time.sleep(0.05)
                time.sleep(0.25)
                events = mgr.snapshot_events()
                self.assertEqual(len(events), 5)
                disk_files = {f"/snapshots/{p.name}" for p in Path(tmp).glob("*.jpg")}
                self.assertLessEqual(len(disk_files), 2)
                for ev in events:
                    if ev["snapshot_url"] is not None:
                        self.assertIn(ev["snapshot_url"], disk_files)
            finally:
                if mgr._snap_writer is not None:
                    mgr._snap_writer.stop()

    def test_manual_snapshot_millisecond_uniqueness(self):
        """Ayni saniyede iki manuel snapshot ust uste yazilmamali."""
        with tempfile.TemporaryDirectory() as tmp:
            mgr = web_radar.IncidentManager(snapshot_dir=tmp, max_events=5, max_snapshots=5)
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            try:
                u1 = mgr.capture_manual_snapshot(frame)
                time.sleep(0.015)
                u2 = mgr.capture_manual_snapshot(frame)
                self.assertIsNotNone(u1)
                self.assertIsNotNone(u2)
                self.assertNotEqual(u1, u2)
            finally:
                if mgr._snap_writer is not None:
                    mgr._snap_writer.stop()


class TestHelpers(unittest.TestCase):
    def test_sector_mapping(self):
        code, label, idx = trk_mod.compute_sector([10.0, 10.0, 50.0, 50.0], (1280, 720))
        self.assertEqual((code, label, idx), ("A1", "SOL-UZAK", 0))


class TestCameraISPController(unittest.TestCase):
    def test_geometry_color_presets_and_json_persistence(self):
        import camera as cam_mod

        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "camera_isp.json"
            isp = cam_mod.CameraISPController(config_path=cfg_p)
            snap = isp.update({"flip_h": True, "rotate_deg": 90, "vibrance": 1.8, "brightness": 10}, persist=True)
            self.assertTrue(snap["settings"]["flip_h"])
            self.assertEqual(snap["settings"]["rotate_deg"], 90)
            self.assertTrue(cfg_p.is_file())

            # Reload from JSON and verify persistence
            isp2 = cam_mod.CameraISPController(config_path=cfg_p)
            self.assertTrue(isp2.snapshot()["settings"]["flip_h"])
            self.assertEqual(isp2.snapshot()["settings"]["rotate_deg"], 90)

            # Frame transform + live metrics check
            frame = np.full((120, 160, 3), (80, 110, 140), dtype=np.uint8)
            out = isp2.apply_to_frame(frame, is_raw_csi=False)
            self.assertEqual(out.shape, (160, 120, 3))
            self.assertGreater(isp2.snapshot()["metrics"]["luma_mean"], 0.0)

            # Preset + reset
            p_snap = isp2.apply_preset("yuksek_kontrast", persist=True)
            self.assertAlmostEqual(p_snap["settings"]["vibrance"], 1.65, places=2)
            r_snap = isp2.reset(persist=True)
            self.assertFalse(r_snap["settings"]["flip_h"])
            self.assertEqual(r_snap["settings"]["rotate_deg"], 0)

    def test_non_csi_default_avoids_double_gamma(self):
        """HATA-01 regresyon testi: non-CSI (USB/video) kaynaklarda cift-gamma uygulanmamali."""
        import camera as cam_mod

        isp = cam_mod.CameraISPController(config_path=None, is_raw_csi=False)
        self.assertAlmostEqual(isp.snapshot()["settings"]["gamma"], 1.0, places=2)
        self.assertAlmostEqual(isp.snapshot()["settings"]["vibrance"], 1.0, places=2)
        frame = np.full((120, 160, 3), (60, 100, 140), dtype=np.uint8)
        out = isp.apply_to_frame(frame, is_raw_csi=False)
        self.assertTrue(np.array_equal(out, frame))

        # set_source_type(False) on default CSI instance should also neutralize gamma/vibrance
        isp_csi = cam_mod.CameraISPController(config_path=None, is_raw_csi=True)
        isp_csi.set_source_type(False)
        out2 = isp_csi.apply_to_frame(frame, is_raw_csi=False)
        self.assertTrue(np.array_equal(out2, frame))

    def test_non_csi_presets_scaled_without_raw_washout(self):
        """Non-CSI (USB/video) kaynaklarda tum profiller RAW OV5647 gamma/vibrance degerlerini dogrudan uygulamamali."""
        import camera as cam_mod

        isp = cam_mod.CameraISPController(config_path=None, is_raw_csi=False)
        siyah = isp.apply_preset("siyah_pist")
        self.assertAlmostEqual(siyah["settings"]["gamma"], 1.0, places=2)
        self.assertAlmostEqual(siyah["settings"]["vibrance"], 1.0, places=2)

        dusuk = isp.apply_preset("dusuk_isik")
        self.assertGreater(dusuk["settings"]["gamma"], 0.75)
        self.assertLess(dusuk["settings"]["vibrance"], 1.15)

        yuksek = isp.apply_preset("yuksek_kontrast")
        self.assertGreater(yuksek["settings"]["gamma"], 0.85)
        self.assertLess(yuksek["settings"]["vibrance"], 1.25)

        dogal = isp.apply_preset("dogal")
        self.assertGreater(dogal["settings"]["gamma"], 1.0)
        self.assertLess(dogal["settings"]["vibrance"], 1.0)


class TestHatalarRegressions(unittest.TestCase):
    def test_concurrent_clear_and_status_snapshot_no_typeerror(self):
        """HATA-02 regresyon testi: eszamanli clear_calibration() + status_snapshot() cokmemeli."""
        import threading

        cal = trk_mod.StaticBackgroundCalibrator(duration_sec=2.0)
        errors = []

        def worker_clear():
            try:
                for i in range(60):
                    cal.trigger_calibration(duration_sec=2.0, now=10.0 + i * 0.01)
                    cal.clear_calibration()
            except Exception as exc:
                errors.append(exc)

        def worker_read():
            try:
                for i in range(120):
                    snap = cal.status_snapshot(10.0 + i * 0.01)
                    self.assertIn("remaining_sec", snap)
                    _ = cal.remaining_sec(10.0 + i * 0.01)
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=worker_clear)
        t2 = threading.Thread(target=worker_read)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        self.assertEqual(errors, [])

    def test_corrupt_2d_bg_ref_npz_rejected_cleanly(self):
        """HATA-03 regresyon testi: eski 2D gri bg_ref.npz cokmeden reddedilmeli."""
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "bg_ref.npz"
            arr2d = np.full((180, 320), 50.0, dtype=np.float32)
            np.savez_compressed(
                str(npz_path),
                ref_gray=arr2d,
                ref_min=arr2d,
                ref_max=arr2d,
                ref_noise=np.full((180, 320), 6.0, dtype=np.float32),
            )
            cal = trk_mod.StaticBackgroundCalibrator(duration_sec=0.0, save_path=npz_path)
            self.assertFalse(cal.has_pixel_reference)

    def test_coco_map_ann_id_ge_1_and_numpy_parity(self):
        """HATA-04 regresyon testi: ann_id >= 1 ile evaluate_coco_map ve numpy surumu esit cikmali."""
        import engine as eng_mod

        coco_gt = {
            "images": [{"id": 1, "width": 640, "height": 480, "file_name": "test_000000.jpg"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 0, "bbox": [100.0, 100.0, 80.0, 60.0], "area": 4800.0, "iscrowd": 0}
            ],
            "categories": [{"id": 0, "name": "Tape"}],
        }
        coco_dt = [{"image_id": 1, "category_id": 0, "bbox": [100.0, 100.0, 80.0, 60.0], "score": 0.92}]
        m50_np, m5095_np, ar_np = eng_mod.evaluate_coco_map_numpy(coco_gt, coco_dt)
        m50_ev, m5095_ev, ar_ev = eng_mod.evaluate_coco_map(coco_gt, coco_dt)
        self.assertAlmostEqual(m50_np, 1.0, places=3)
        self.assertAlmostEqual(m50_ev, m50_np, places=3)
        self.assertAlmostEqual(m5095_ev, m5095_np, places=3)
        self.assertAlmostEqual(ar_ev, ar_np, places=3)

    def test_hata22_close_objects_preserved_and_chams_cache_ttl(self):
        """HATA-22 ve Chams kararlilik testi: Cekic+Kalem korunmali, track-kilitli chams_cache 24 karede yerinde yenilenmeli."""
        import engine as eng_mod
        import infer as inf_mod

        hammer = [100.0, 100.0, 340.0, 340.0]
        pen = [260.0, 115.0, 330.0, 215.0]
        boxes = np.array([hammer, pen], dtype=np.float32)
        scores = np.array([0.88, 0.62], dtype=np.float32)
        cids = np.array([9, 19], dtype=np.int64)

        sb, _, sc = eng_mod.suppress_live_overlaps(boxes, scores, cids)
        self.assertEqual(len(sb), 2)
        self.assertEqual(set(map(int, sc)), {9, 19})

        mb, _, mc = eng_mod.merge_foveated_detections(
            (np.array([hammer], dtype=np.float32), np.array([0.88], dtype=np.float32), np.array([9], dtype=np.int64)),
            (np.array([[180.0, 35.0, 250.0, 135.0]], dtype=np.float32), np.array([0.62], dtype=np.float32), np.array([19], dtype=np.int64)),
            (80, 80, 420, 420),
            (1280, 720),
            conf_threshold=0.20,
            iou_threshold=0.55,
        )
        self.assertEqual(len(mb), 2)
        self.assertEqual(set(map(int, mc)), {9, 19})

        frame = np.full((360, 640, 3), 25, dtype=np.uint8)
        frame[120:180, 120:200] = (220, 220, 220)
        trk = {"track_id": 7, "box": np.array([119.0, 100.0, 220.0, 200.0], dtype=np.float32), "score": 0.9, "dwell_sec": 1.0}
        cache = {}
        inf_mod.render_chams_overlay(frame.copy(), trk, "Bolt", "CRITICAL", "B2", (640, 360), chams_cache=cache, frame_idx=0)
        self.assertIn(7, cache)
        # 1 px jitter across 6 px boundary must NOT thrash or recreate cache entry
        trk_jit = dict(trk, box=np.array([120.0, 100.0, 220.0, 200.0], dtype=np.float32))
        inf_mod.render_chams_overlay(frame.copy(), trk_jit, "Bolt", "CRITICAL", "B2", (640, 360), chams_cache=cache, frame_idx=1)
        self.assertEqual(cache[7]["frame_idx"], 0)
        # Occluded by hand holds the exact cached silhouette without recomputing
        inf_mod.render_chams_overlay(frame.copy(), trk, "Bolt", "CRITICAL", "B2", (640, 360), chams_cache=cache, frame_idx=30, is_occluded=True)
        self.assertEqual(cache[7]["frame_idx"], 0)
        # Refresh in-place after 24 unoccluded frames (single key per track_id)
        inf_mod.render_chams_overlay(frame.copy(), trk, "Bolt", "CRITICAL", "B2", (640, 360), chams_cache=cache, frame_idx=24)
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache[7]["frame_idx"], 24)

        # Bounded FIFO eviction avoids full-cache wipe spikes on ARM CPU
        full_cache = {100 + i: {"box": (0, 0, 1, 1), "frame_idx": 0} for i in range(36)}
        inf_mod.render_chams_overlay(frame.copy(), trk, "Bolt", "CRITICAL", "B2", (640, 360), chams_cache=full_cache, frame_idx=30)
        self.assertLessEqual(len(full_cache), 36)
        self.assertNotIn(100, full_cache)
        self.assertIn(7, full_cache)

    def test_chams_single_centered_contour_on_small_roi(self):
        """Kucuk/orta ROI'de (<120x120) ayrık kose parcasi ikinci bir Chams olusturmamali."""
        import infer as inf_mod

        roi = np.full((90, 90, 3), 25, dtype=np.uint8)
        roi[30:60, 30:60] = (230, 230, 230)  # centered primary FOD
        roi[4:22, 4:22] = (230, 230, 230)    # stray corner blob
        cnts, mask, _ = inf_mod._extract_chams_contours(roi, (100.0, 100.0, 190.0, 190.0), (640, 360))
        self.assertEqual(len(cnts), 1)
        self.assertIsNotNone(mask)
        self.assertGreater(int(mask[45, 45]), 0)
        self.assertEqual(int(mask[12, 12]), 0)

    def test_hand_occlusion_preserves_stationary_pen_track(self):
        """El kalem ustunden gecerken kalem bastirilmamali, hijacked olmamali ve silinmemeli."""
        import engine as eng_mod

        # Frame with a large border-touching skin-colored hand entering from right edge + small pen inside
        frame = np.full((360, 640, 3), 28, dtype=np.uint8)
        frame[80:355, 360:640] = (120, 150, 200)  # BGR approximation of human skin tone
        pen_box = np.array([420.0, 160.0, 470.0, 260.0], dtype=np.float32)
        hand_box = np.array([360.0, 80.0, 640.0, 355.0], dtype=np.float32)

        # Even before hand filtering, large cross-class box (>=2.2x area) must NOT suppress smaller pen
        sb, _, sc = eng_mod.suppress_live_overlaps(
            np.array([hand_box, pen_box], dtype=np.float32),
            np.array([0.92, 0.58], dtype=np.float32),
            np.array([29, 19], dtype=np.int64),
        )
        self.assertEqual(len(sb), 2)
        self.assertEqual(set(map(int, sc)), {29, 19})

        # Hand filter separates border-touching skin ROI and preserves the pen
        fb, fs, fc, hands = eng_mod.filter_hand_transient_boxes(
            frame,
            np.array([hand_box, pen_box], dtype=np.float32),
            np.array([0.92, 0.58], dtype=np.float32),
            np.array([29, 19], dtype=np.int64),
        )
        self.assertEqual(len(hands), 1)
        self.assertEqual(len(fb), 1)
        self.assertEqual(int(fc[0]), 19)

        # Tracker keeps confirmed stationary pen pinned across full occlusion and rejects huge cross-class hijack
        ft = trk_mod.FODTracker(high_thresh=0.25, min_hits=3, max_age=5)
        for i in range(6):
            conf = ft.update([pen_box], [0.58], [19], now=1.0 + i * 0.05, frame_wh=(640, 360))
        self.assertEqual(len(conf), 1)
        pen_tid = conf[0]["track_id"]

        # While occluded by hand for 12 frames (exceeding max_age=5), pen MUST stay alive with same ID & class
        for i in range(12):
            conf_occ = ft.update([], [], [], now=1.4 + i * 0.05, frame_wh=(640, 360), occluded_boxes=hands)
            self.assertEqual(len(conf_occ), 1)
            self.assertEqual(conf_occ[0]["track_id"], pen_tid)
            self.assertEqual(conf_occ[0]["class_id"], 19)

        # Huge cross-class detection (e.g. non-skin sleeve/hand) must NOT hijack pen's track_id or class
        conf_big = ft.update([hand_box], [0.92], [29], now=2.1, frame_wh=(640, 360), occluded_boxes=hands)
        pen_trks = [t for t in conf_big if t["track_id"] == pen_tid]
        self.assertEqual(len(pen_trks), 1)
        self.assertEqual(pen_trks[0]["class_id"], 19)


if __name__ == "__main__":
    unittest.main()
