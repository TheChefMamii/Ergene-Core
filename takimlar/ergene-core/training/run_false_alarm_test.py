#!/usr/bin/env python3
"""
Ergene-Core — Kontrollü Yanlış Alarm, Dayanıklılık ve Takip Kararlılığı Test Aracı

T3 Gemstone O1 üzerinde çalışan canlı Web FOD Radar (`/api/status`) akışını
belirlenen süre ve senaryo boyunca (varsayılan: 60 dakikalık 5 aşamalı kontrollü
protokol veya tekil senaryo) kesintisiz izler; saat başına yanlış alarm (FP/saat),
kaçırılan nesne, ilk tespit süresi, takip kararlılığı, tekrarlı alarm sayısı,
IMU sarsıntı oranı ve FPS/C7x/gecikme istatistiklerini JSON + Markdown olarak kaydeder.

Kullanım örnekleri:
  # 15 dakikalık boş zemin yanlış alarm testi (yerel veya SSH tüneli üzerinden)
  python3 takimlar/ergene-core/training/run_false_alarm_test.py \\
      --url http://127.0.0.1:8080 --scenario bos_zemin --minutes 15

  # Tam 60 dakikalık 5 aşamalı kontrollü deney protokolü
  python3 takimlar/ergene-core/training/run_false_alarm_test.py \\
      --url http://127.0.0.1:8080 --protocol full60

  # Hızlı doğrulama (30 saniye)
  python3 takimlar/ergene-core/training/run_false_alarm_test.py \\
      --url http://127.0.0.1:8080 --scenario hizli_kontrol --minutes 0.5
"""

import argparse
import datetime
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


FULL60_PROTOCOL: List[Tuple[str, float, int, str]] = [
    ("bos_zemin", 15.0, 0, "Boş pist maketi (sabit ışık, nesne yok)"),
    ("degisken_aydinlatma", 10.0, 0, "Değişken aydınlatma (ışık aç/kapa, parlaklık değişimi)"),
    ("golgeler", 10.0, 0, "Pist üzerine düşen hareketli/sabit gölgeler"),
    ("kamera_titresimi", 10.0, 0, "Kamera / düzenek titreşimi (IMU sarsıntı testi)"),
    ("farkli_zeminler", 15.0, 0, "Farklı zemin / arka plan koşulları"),
]


def _percentile(values: List[float], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(ordered[int(k)])
    return float(ordered[f] + (ordered[c] - ordered[f]) * (k - f))


def _fetch_status(opener: urllib.request.OpenerDirector, url: str, timeout: float = 3.0) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _run_stage(
    opener: urllib.request.OpenerDirector,
    status_url: str,
    stage_name: str,
    duration_min: float,
    expected_objects: int,
    description: str,
    interval_sec: float,
    dry_run: bool = False,
) -> Dict[str, Any]:
    duration_sec = max(1.0, float(duration_min) * 60.0)
    t_start = time.monotonic()
    iso_start = datetime.datetime.now().isoformat(timespec="seconds")

    baseline_event_ids: Set[int] = set()
    baseline_suppressed: Optional[int] = None
    camera_res = "unknown"
    provider = "unknown"
    active_cores = 0

    if not dry_run:
        try:
            init_data = _fetch_status(opener, status_url)
            for ev in init_data.get("recent_events") or []:
                if "event_id" in ev:
                    baseline_event_ids.add(int(ev["event_id"]))
            bg = init_data.get("bg") or {}
            if "suppressed_total" in bg:
                baseline_suppressed = int(bg["suppressed_total"])
            camera_res = str(init_data.get("camera_res", camera_res))
            provider = str(init_data.get("provider", provider))
            active_cores = int(init_data.get("active_cores", 0))
        except Exception as exc:
            print(f"[UYARI] Başlangıç durumu alınamadı ({stage_name}): {exc}", file=sys.stderr)

    print(
        f"\n[AŞAMA] {stage_name} | Süre: {duration_min:.2f} dk ({int(duration_sec)} sn) | "
        f"Beklenen nesne: {expected_objects} | {description}"
    )

    samples = 0
    errors = 0
    alarm_samples = 0
    imu_shaking_samples = 0
    fps_vals: List[float] = []
    c7x_vals: List[float] = []
    lat_vals: List[float] = []

    seen_track_ids: Set[int] = set()
    seen_event_ids: Set[int] = set()
    class_counter: Counter = Counter()
    max_simultaneous = 0
    first_det_latency: Optional[float] = None
    track_transitions = 0
    prev_track_set: Set[int] = set()
    active_track_samples = 0
    last_suppressed = baseline_suppressed

    next_tick = t_start
    last_log = t_start

    while True:
        now = time.monotonic()
        elapsed = now - t_start
        if elapsed >= duration_sec:
            break

        if dry_run:
            data = {
                "provider": "TIDL C7x (dry-run)",
                "camera_res": "1920x1080",
                "fps": 12.5,
                "c7x_ms": 16.0,
                "latency_ms": 75.0,
                "active_cores": 1,
                "imu": {"available": True, "shaking": False},
                "bg": {"suppressed_total": (baseline_suppressed or 0) + samples * 2},
                "confirmed_fod": [],
                "recent_events": [],
            }
            camera_res = data["camera_res"]
            provider = data["provider"]
            active_cores = data["active_cores"]
            samples += 1
        else:
            try:
                data = _fetch_status(opener, status_url)
                samples += 1
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                errors += 1
                if errors <= 5 or errors % 20 == 0:
                    print(f"  [HATA] /api/status okunamadı ({errors}): {exc}", file=sys.stderr)
                time.sleep(min(interval_sec, 1.0))
                continue

        fps = data.get("fps")
        c7x = data.get("c7x_ms")
        lat = data.get("latency_ms")
        if isinstance(fps, (int, float)) and fps > 0:
            fps_vals.append(float(fps))
        if isinstance(c7x, (int, float)) and c7x > 0:
            c7x_vals.append(float(c7x))
        if isinstance(lat, (int, float)) and lat > 0:
            lat_vals.append(float(lat))

        imu = data.get("imu") or {}
        if imu.get("shaking"):
            imu_shaking_samples += 1

        bg = data.get("bg") or {}
        if "suppressed_total" in bg:
            last_suppressed = int(bg["suppressed_total"])
            if baseline_suppressed is None:
                baseline_suppressed = last_suppressed

        confirmed = data.get("confirmed_fod") or []
        curr_tracks: Set[int] = set()
        for item in confirmed:
            tid = item.get("track_id")
            if tid is not None:
                tid_int = int(tid)
                curr_tracks.add(tid_int)
                if tid_int not in seen_track_ids:
                    seen_track_ids.add(tid_int)
                    cls_name = str(item.get("class_name", "Unknown"))
                    class_counter[cls_name] += 1

        for ev in data.get("recent_events") or []:
            eid = ev.get("event_id")
            if eid is not None:
                eid_int = int(eid)
                if eid_int not in baseline_event_ids and eid_int not in seen_event_ids:
                    seen_event_ids.add(eid_int)
                    tid = ev.get("track_id")
                    if tid is not None and int(tid) not in seen_track_ids:
                        seen_track_ids.add(int(tid))
                        class_counter[str(ev.get("class_name", "Unknown"))] += 1

        if confirmed:
            alarm_samples += 1
            max_simultaneous = max(max_simultaneous, len(confirmed))
            if first_det_latency is None:
                first_det_latency = round(elapsed, 3)

        if curr_tracks or prev_track_set:
            if curr_tracks:
                active_track_samples += 1
                if prev_track_set and curr_tracks != prev_track_set:
                    track_transitions += 1
            prev_track_set = curr_tracks

        if (now - last_log) >= 15.0:
            pct = min(100.0, (elapsed / duration_sec) * 100.0)
            avg_fps = statistics.mean(fps_vals) if fps_vals else 0.0
            print(
                f"  [{pct:5.1f}%] {elapsed:6.1f}s | Örnek: {samples} | "
                f"Benzersiz Alarm: {len(seen_track_ids)} | Ort FPS: {avg_fps:.1f}"
            )
            last_log = now

        next_tick += interval_sec
        sleep_s = next_tick - time.monotonic()
        if sleep_s > 0:
            time.sleep(min(sleep_s, max(0.0, duration_sec - (time.monotonic() - t_start))))

    actual_sec = max(1e-6, time.monotonic() - t_start)
    iso_end = datetime.datetime.now().isoformat(timespec="seconds")
    hours = actual_sec / 3600.0

    unique_alarms = len(seen_track_ids)
    if expected_objects == 0:
        fp_count = unique_alarms
        missed_objects = 0
        duplicate_alarms = 0
    else:
        fp_count = max(0, unique_alarms - expected_objects)
        missed_objects = max(0, expected_objects - max_simultaneous)
        duplicate_alarms = max(0, unique_alarms - expected_objects)

    fp_per_hour = round(fp_count / hours, 2) if hours > 0 else 0.0
    alarm_frames_pct = round((alarm_samples / samples) * 100.0, 2) if samples > 0 else 0.0
    imu_shaking_pct = round((imu_shaking_samples / samples) * 100.0, 2) if samples > 0 else 0.0

    if active_track_samples > 1:
        track_stability_pct = round(
            max(0.0, 1.0 - (track_transitions / active_track_samples)) * 100.0, 2
        )
    else:
        track_stability_pct = 100.0

    bg_delta = (
        int(last_suppressed - baseline_suppressed)
        if (last_suppressed is not None and baseline_suppressed is not None)
        else None
    )

    return {
        "stage": stage_name,
        "description": description,
        "started_at": iso_start,
        "ended_at": iso_end,
        "duration_sec": round(actual_sec, 2),
        "expected_objects": expected_objects,
        "samples": samples,
        "connection_errors": errors,
        "provider": provider,
        "camera_res": camera_res,
        "active_cores": active_cores,
        "unique_alarm_tracks": unique_alarms,
        "false_alarms": fp_count,
        "fp_per_hour": fp_per_hour,
        "alarm_frames_pct": alarm_frames_pct,
        "missed_objects": missed_objects,
        "duplicate_alarms": duplicate_alarms,
        "first_detection_latency_sec": first_det_latency,
        "track_stability_pct": track_stability_pct,
        "imu_shaking_pct": imu_shaking_pct,
        "bg_suppressed_delta": bg_delta,
        "fps_mean": round(statistics.mean(fps_vals), 2) if fps_vals else None,
        "fps_p05": round(_percentile(fps_vals, 5.0), 2) if fps_vals else None,
        "c7x_ms_mean": round(statistics.mean(c7x_vals), 2) if c7x_vals else None,
        "latency_ms_mean": round(statistics.mean(lat_vals), 2) if lat_vals else None,
        "latency_ms_p95": round(_percentile(lat_vals, 95.0), 2) if lat_vals else None,
        "class_distribution": dict(class_counter),
    }


def _render_markdown(report: Dict[str, Any]) -> str:
    ov = report["overall"]
    lines = [
        "# Ergene-Core — Kontrollü Yanlış Alarm ve Dayanıklılık Test Raporu",
        "",
        f"- **Tarih:** {report['created_at']}",
        f"- **Hedef Servis:** `{report['status_url']}`",
        f"- **Protokol:** `{report['protocol']}`",
        f"- **Toplam Süre:** `{ov['total_duration_min']:.2f} dk` (`{ov['total_duration_sec']:.1f} sn`)",
        f"- **Toplam Örnek:** `{ov['total_samples']}` (Bağlantı hatası: `{ov['total_errors']}`)",
        "",
        "## Özet Metrikler",
        "",
        "| Metrik | Ölçülen Değer |",
        "|---|---|",
        f"| **Saat Başına Yanlış Alarm (FP/saat)** | **`{ov['fp_per_hour']:.2f}`** |",
        f"| **Toplam Yanlış Alarm (Boş/Fazla)** | `{ov['total_false_alarms']}` |",
        f"| **Kaçırılan Nesne Sayısı** | `{ov['total_missed_objects']}` |",
        f"| **Tekrarlanan Alarm Sayısı** | `{ov['total_duplicate_alarms']}` |",
        f"| **Ortalama FPS** | `{ov['fps_mean']}` |",
        f"| **Ortalama C7x Süresi (ms)** | `{ov['c7x_ms_mean']}` |",
        f"| **Ortalama Kare Gecikmesi (ms)** | `{ov['latency_ms_mean']}` |",
        f"| **Arka Plan Maskesiyle Bastırılan Tespit** | `{ov['total_bg_suppressed_delta']}` |",
        "",
        "## Aşama Bazlı Sonuçlar",
        "",
        "| Aşama | Süre (dk) | Beklenen | Yanlış Alarm | FP/saat | Alarm Kare (%) | Takip Kararlılığı | IMU Sarsıntı (%) | Ort. FPS | Ort. C7x (ms) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for st in report["stages"]:
        lines.append(
            f"| `{st['stage']}` | {st['duration_sec']/60.0:.2f} | {st['expected_objects']} | "
            f"{st['false_alarms']} | **{st['fp_per_hour']:.2f}** | {st['alarm_frames_pct']:.1f}% | "
            f"{st['track_stability_pct']:.1f}% | {st['imu_shaking_pct']:.1f}% | "
            f"{st['fps_mean']} | {st['c7x_ms_mean']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ergene-Core kontrollü yanlış alarm ve uzun süreli dayanıklılık test aracı"
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8080",
        help="Web FOD Radar temel adresi (varsayılan: http://127.0.0.1:8080)",
    )
    parser.add_argument(
        "--protocol",
        choices=["single", "full60"],
        default="single",
        help="'single' tekil senaryo, 'full60' 5 aşamalı 60 dk protokolü çalıştırır",
    )
    parser.add_argument(
        "--scenario",
        default="bos_zemin",
        help="single modunda senaryo adı (varsayılan: bos_zemin)",
    )
    parser.add_argument(
        "--minutes",
        type=float,
        default=15.0,
        help="single modunda test süresi (dakika, varsayılan: 15.0)",
    )
    parser.add_argument(
        "--expected-objects",
        type=int,
        default=0,
        help="single modunda sahnede beklenen gerçek FOD sayısı (0 = boş pist yanlış alarm testi)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Örnekleme aralığı (saniye, varsayılan: 1.0)",
    )
    parser.add_argument(
        "--out-dir",
        default="false_alarm_reports",
        help="JSON ve Markdown raporlarının yazılacağı klasör",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Canlı sunucuya bağlanmadan sentetik veriyle hızlı doğrulama yap",
    )
    args = parser.parse_args()

    status_url = args.url.rstrip("/") + "/api/status"
    # Ortamdaki olası HTTP_PROXY/http_proxy değişkenlerini devre dışı bırak
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    if args.protocol == "full60":
        plan = FULL60_PROTOCOL
    else:
        plan = [
            (
                args.scenario,
                args.minutes,
                args.expected_objects,
                f"Tekil senaryo ({args.scenario})",
            )
        ]

    stage_results: List[Dict[str, Any]] = []
    for stage_name, dur_min, exp_obj, desc in plan:
        res = _run_stage(
            opener=opener,
            status_url=status_url,
            stage_name=stage_name,
            duration_min=dur_min,
            expected_objects=exp_obj,
            description=desc,
            interval_sec=max(0.2, args.interval),
            dry_run=args.dry_run,
        )
        stage_results.append(res)

    total_sec = sum(s["duration_sec"] for s in stage_results)
    total_fp = sum(s["false_alarms"] for s in stage_results)
    total_missed = sum(s["missed_objects"] for s in stage_results)
    total_dup = sum(s["duplicate_alarms"] for s in stage_results)
    total_samples = sum(s["samples"] for s in stage_results)
    total_errors = sum(s["connection_errors"] for s in stage_results)
    bg_deltas = [s["bg_suppressed_delta"] for s in stage_results if s["bg_suppressed_delta"] is not None]
    fps_means = [s["fps_mean"] for s in stage_results if s["fps_mean"] is not None]
    c7x_means = [s["c7x_ms_mean"] for s in stage_results if s["c7x_ms_mean"] is not None]
    lat_means = [s["latency_ms_mean"] for s in stage_results if s["latency_ms_mean"] is not None]

    report = {
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "status_url": status_url,
        "protocol": args.protocol,
        "dry_run": args.dry_run,
        "overall": {
            "total_duration_sec": round(total_sec, 2),
            "total_duration_min": round(total_sec / 60.0, 2),
            "total_samples": total_samples,
            "total_errors": total_errors,
            "total_false_alarms": total_fp,
            "fp_per_hour": round(total_fp / (total_sec / 3600.0), 2) if total_sec > 0 else 0.0,
            "total_missed_objects": total_missed,
            "total_duplicate_alarms": total_dup,
            "total_bg_suppressed_delta": sum(bg_deltas) if bg_deltas else None,
            "fps_mean": round(statistics.mean(fps_means), 2) if fps_means else None,
            "c7x_ms_mean": round(statistics.mean(c7x_means), 2) if c7x_means else None,
            "latency_ms_mean": round(statistics.mean(lat_means), 2) if lat_means else None,
        },
        "stages": stage_results,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"false_alarm_{ts}.json"
    md_path = out_dir / f"false_alarm_{ts}.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")

    print("\n=== TEST TAMAMLANDI ===")
    print(f"FP/saat : {report['overall']['fp_per_hour']:.2f} (Toplam FP: {total_fp})")
    print(f"JSON    : {json_path}")
    print(f"Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
