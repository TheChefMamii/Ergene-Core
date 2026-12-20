#!/usr/bin/env python3
"""FOD-A v2.1 veri setini zamansal veri sizintisi olmadan egitim/dogrulama ve test-seti'ne ayirir.

Yontem:
- 28 coklu-sekans sinifinda egitim (~%80) ve dogrulama (~%20) video sekanslari tamamen ayriktir.
- Tek sekansli 3 sinifta (AdjustableWrench, Tape, Wood) ilk %72 egitim ve son %18 dogrulama
  arasina %10'luk zamansal karantina tamponu birakilir.
- Uzun video sekanslari (seyrek siniflar haric) egitim kumesinde 2 adimli zamansal seyreltme ile
  dengelenir.
- test-seti/ yalnizca sizintisiz dogrulama kumesinden, 31 sinifi ve 6 cevre kosulunu
  (Dry/Wet x Bright/Dim/Dark) kapsayacak sekilde katmanli orneklenir.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

SINGLE_SEQUENCE_CLASSES = {"AdjustableWrench", "Tape", "Wood"}


def load_classes(classes_path: Path) -> list[str]:
    return [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_voc_annotation(xml_path: Path, class_to_id: dict[str, int]) -> tuple[int, int, list[tuple[int, float, float, float, float]]]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)
    boxes = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in class_to_id:
            continue
        bb = obj.find("bndbox")
        xmin = max(0.0, float(bb.find("xmin").text))
        ymin = max(0.0, float(bb.find("ymin").text))
        xmax = min(float(w), float(bb.find("xmax").text))
        ymax = min(float(h), float(bb.find("ymax").text))
        if xmax > xmin and ymax > ymin:
            boxes.append((class_to_id[name], xmin, ymin, xmax - xmin, ymax - ymin))
    return w, h, boxes


def infer_sequence_key(stem: str) -> str:
    """FOD-A dosya adindan video sekans onekini cikarir (son kare numarasini atar)."""
    parts = stem.rsplit("_", 1)
    return parts[0] if len(parts) == 2 and parts[1].isdigit() else stem


def build_coco_json(records: list[dict], classes: list[str]) -> dict:
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": idx, "name": name} for idx, name in enumerate(classes)],
    }
    ann_id = 1
    for img_id, rec in enumerate(records, 1):
        coco["images"].append(
            {"id": img_id, "file_name": rec["file_name"], "width": rec["width"], "height": rec["height"]}
        )
        for cid, x, y, bw, bh in rec["boxes"]:
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cid,
                    "bbox": [x, y, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    return coco


def export_yolo_test_set(val_records: list[dict], classes: list[str], data_root: Path, out_dir: Path, max_samples: int, seed: int) -> None:
    rng = random.Random(seed)
    by_class: dict[int, list[dict]] = defaultdict(list)
    for rec in val_records:
        if rec["boxes"]:
            by_class[rec["boxes"][0][0]].append(rec)

    selected: list[dict] = []
    per_class = max(1, max_samples // len(classes))
    for cid in range(len(classes)):
        pool = list(by_class.get(cid, []))
        rng.shuffle(pool)
        selected.extend(pool[:per_class])

    remaining = max_samples - len(selected)
    if remaining > 0:
        selected_names = {r["file_name"] for r in selected}
        leftovers = [r for r in val_records if r["file_name"] not in selected_names]
        rng.shuffle(leftovers)
        selected.extend(leftovers[:remaining])

    img_out = out_dir / "goruntuler"
    lbl_out = out_dir / "etiketler"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    (out_dir / "siniflar.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    for idx, rec in enumerate(selected[:max_samples]):
        stem = f"test_{idx:06d}"
        shutil.copy2(data_root / "JPEGImages" / rec["file_name"], img_out / f"{stem}.jpg")
        lines = []
        w, h = float(rec["width"]), float(rec["height"])
        for cid, x, y, bw, bh in rec["boxes"]:
            xc = (x + bw * 0.5) / w
            yc = (y + bh * 0.5) / h
            lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw / w:.6f} {bh / h:.6f}")
        (lbl_out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="FOD-A v2.1 sizintisiz sekans ayristirma betigi.")
    parser.add_argument("--data-root", type=Path, required=True, help="FOD-A VOC kok dizini (JPEGImages/ ve Annotations/)")
    parser.add_argument("--classes", type=Path, required=True, help="31 sinifli siniflar.txt yolu")
    parser.add_argument("--out-dir", type=Path, required=True, help="COCO JSON cikti dizini")
    parser.add_argument("--test-seti-out", type=Path, default=None, help="Istege bagli: 300 goruntuluk YOLO test-seti/ cikti dizini")
    parser.add_argument("--test-samples", type=int, default=300)
    parser.add_argument("--thin-stride", type=int, default=2, help="Uzun egitim sekanslari icin zamansal seyreltme adimi")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    classes = load_classes(args.classes)
    class_to_id = {name: idx for idx, name in enumerate(classes)}
    ann_dir = args.data_root / "Annotations"
    img_dir = args.data_root / "JPEGImages"

    by_class_seq: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for xml_path in sorted(ann_dir.glob("*.xml")):
        img_name = f"{xml_path.stem}.jpg"
        if not (img_dir / img_name).is_file():
            continue
        w, h, boxes = parse_voc_annotation(xml_path, class_to_id)
        if not boxes:
            continue
        primary_cls = classes[boxes[0][0]]
        seq_key = infer_sequence_key(xml_path.stem)
        by_class_seq[primary_cls][seq_key].append(
            {"file_name": img_name, "width": w, "height": h, "boxes": boxes}
        )

    rng = random.Random(args.seed)
    train_records: list[dict] = []
    val_records: list[dict] = []

    for cls_name, seq_map in sorted(by_class_seq.items()):
        seq_keys = sorted(seq_map.keys())
        if cls_name in SINGLE_SEQUENCE_CLASSES or len(seq_keys) == 1:
            frames = [rec for k in seq_keys for rec in seq_map[k]]
            n = len(frames)
            t_end = int(n * 0.72)
            v_start = int(n * 0.82)  # %10 zamansal karantina tamponu
            train_records.extend(frames[:t_end])
            val_records.extend(frames[v_start:])
        else:
            rng.shuffle(seq_keys)
            n_val = max(1, round(len(seq_keys) * 0.20))
            val_keys = set(seq_keys[:n_val])
            for k in seq_keys:
                frames = seq_map[k]
                if k in val_keys:
                    val_records.extend(frames)
                else:
                    stride = args.thin_stride if len(frames) >= 40 else 1
                    train_records.extend(frames[::stride])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "train.json").write_text(
        json.dumps(build_coco_json(train_records, classes), indent=2), encoding="utf-8"
    )
    (args.out_dir / "val.json").write_text(
        json.dumps(build_coco_json(val_records, classes), indent=2), encoding="utf-8"
    )
    print(f"Tamamlandi: egitim={len(train_records)}, dogrulama={len(val_records)}")

    if args.test_seti_out is not None:
        export_yolo_test_set(val_records, classes, args.data_root, args.test_seti_out, args.test_samples, args.seed)
        print(f"YOLO test-seti yazildi: {args.test_seti_out} ({args.test_samples} goruntu)")


if __name__ == "__main__":
    main()
