#!/usr/bin/env python3
"""
T3 Gemstone O1 - 31 Sınıflı YOLOX-nano-lite FOD Çıkarım ve Ölçüm Hattı
"""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from tflite_runtime.interpreter import Interpreter, load_delegate
from concurrent.futures import ThreadPoolExecutor

try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    HAS_PYCOCO = True
except ImportError:
    HAS_PYCOCO = False
    print("Uyari: pycocotools bulunamadi mAP hesabi geçilecek.")


# BLOK 1: SINIF TABLOSU VE MODEL GİRİŞ PORTUNU OKUMA

def load_classes(classes_file):
    with open(classes_file, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def parse_input_spec(input_detail):
    """Modelin bekledigi cozunurluk, kanal sirasi (NHWC/NCHW) ve veri tipini okur."""
    shape = input_detail["shape"]
    dtype = input_detail["dtype"]
    quant = input_detail.get("quantization_parameters", {})
    scale = quant["scales"][0] if len(quant.get("scales", [])) > 0 else 1.0
    zero_point = quant["zero_points"][0] if len(quant.get("zero_points", [])) > 0 else 0

    if len(shape) == 4 and shape[1] == 3:
        layout = "NCHW"
        target_hw = (int(shape[2]), int(shape[3]))
    else:
        layout = "NHWC"
        target_hw = (int(shape[1]), int(shape[2]))

    return target_hw, layout, dtype, float(scale), int(zero_point)


# BLOK 2: GÖRÜNTÜ SİNYAL KOŞULLANDIRMA (BOYUTLANDIRMA VE NORMALİZASYON)

def letterbox(im, new_shape=(416, 416), color=(114, 114, 114)):
    """En-boy oranini bozmadan görüntüyü modelin penceresine oturtur."""
    shape = im.shape[:2]  
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2.0
    dh = (new_shape[0] - new_unpad[1]) / 2.0

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)


def preprocess(image, target_hw, layout, dtype, scale, zero_point):
    """Ham kamera/dosya karesini modelin anlayacagi tensore cevirir."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    padded, ratio, dwdh = letterbox(rgb, target_hw)

    if dtype == np.float32:
        tensor = padded.astype(np.float32) / 255.0
    elif dtype == np.uint8:
        tensor = padded.astype(np.uint8)
    elif dtype == np.int8:
        tensor = np.clip(np.round((padded.astype(np.float32) / 255.0) / scale + zero_point), -128, 127).astype(np.int8)
    else:
        tensor = padded.astype(dtype)

    if layout == "NCHW":
        tensor = np.transpose(tensor, (2, 0, 1))

    tensor = np.expand_dims(tensor, axis=0)
    return tensor, ratio, dwdh


# BLOK 3: ÜST ÜSTE BİNEN KUTULARI ELEME VE ÇIKTI ÇÖZÜCÜ 

def fast_nms(boxes_xyxy, scores, class_ids, conf_threshold=0.25, iou_threshold=0.5):
    """Siniflari birbirine karistirmadan tek seferde C++ (OpenCV) uzerinden NMS yapar."""
    if len(boxes_xyxy) == 0:
        return [], [], []

    # Farkli siniflarin kutulari birbirini silmesin diye sinif basina koordinat kaydirma
    max_offset = 7680.0
    offsets = class_ids.astype(np.float32) * max_offset

    # cv2.dnn.NMSBoxes [x, y, genislik, yukseklik] formati bekler
    bboxes_xywh = np.column_stack([
        boxes_xyxy[:, 0] + offsets,
        boxes_xyxy[:, 1] + offsets,
        boxes_xyxy[:, 2] - boxes_xyxy[:, 0],
        boxes_xyxy[:, 3] - boxes_xyxy[:, 1],
    ]).tolist()

    indices = cv2.dnn.NMSBoxes(
        bboxes=bboxes_xywh,
        scores=scores.tolist(),
        score_threshold=conf_threshold,
        nms_threshold=iou_threshold,
    )

    if len(indices) == 0:
        return [], [], []

    keep = np.array(indices).flatten()
    return boxes_xyxy[keep], scores[keep], class_ids[keep]


def postprocess(raw_output, ratio, dwdh, num_classes, conf_threshold=0.25, iou_threshold=0.5):
    """Ham YOLOX cikisini (Durum B: [1, N, 36]) orijinal goruntu kutularina cevirir."""
    preds = np.squeeze(raw_output, axis=0)

    expected_cols = 5 + num_classes
    if preds.ndim != 2 or preds.shape[1] != expected_cols:
        raise ValueError(f"Model cikis sekli {preds.shape} beklenenden farkli! [N, {expected_cols}] olmali.")

    # Erken eleme sistemi
    obj_mask = preds[:, 4] > conf_threshold
    if not obj_mask.any():
        return [], [], []

    cand = preds[obj_mask]
    cls_conf = cand[:, 5:]
    class_ids = cls_conf.argmax(axis=1)
    scores = cand[:, 4] * cls_conf.max(axis=1)

    # skor kontrolü
    score_mask = scores > conf_threshold
    if not score_mask.any():
        return [], [], []

    cand = cand[score_mask]
    scores = scores[score_mask]
    class_ids = class_ids[score_mask]

    cx, cy, w, h = cand[:, 0], cand[:, 1], cand[:, 2], cand[:, 3]
    x1 = (cx - w / 2.0 - dwdh[0]) / ratio
    y1 = (cy - h / 2.0 - dwdh[1]) / ratio
    x2 = (cx + w / 2.0 - dwdh[0]) / ratio
    y2 = (cy + h / 2.0 - dwdh[1]) / ratio
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    # 4. C++ NMS ile ust uste binen kopya kutulari temizleyen kısım
    return fast_nms(boxes, scores, class_ids, conf_threshold=conf_threshold, iou_threshold=iou_threshold)



# BLOK 4: HIZLANDIRICI TIDL YÜKLEME VE ÇIKARIM DÖNGÜSÜ

def build_interpreter(model_path, use_delegate=True, artifacts_dir=None):
    delegates = []
    if use_delegate:
        delegate_path = "/usr/lib/libtidl_tfl_delegate.so"
        if os.path.exists(delegate_path):
            options = {"debug_level": 0}
            if artifacts_dir and os.path.isdir(artifacts_dir):
                options["artifacts_folder"] = artifacts_dir
            try:
                delegates = [load_delegate(delegate_path, options=options)]
                print(f"TIDL hizlandirici aktif (artifacts: {artifacts_dir or 'varsayilan'})")
            except (ValueError, OSError) as e:
                print(f"TIDL yuklenemedi Cpu da devam edilcek: {e}")
        else:
            print("TIDL kutuphanesi bulunamadi Cpu da devam edilcek")

    # O1 uzerindeki 4 ARM cekirdegini tam kapasite kullan
    cpu_threads = os.cpu_count() or 4
    interpreter = Interpreter(
        model_path=model_path,
        experimental_delegates=delegates,
        num_threads=cpu_threads,
    )
    interpreter.allocate_tensors()
    return interpreter


def _prepare_frame(img_file, target_hw, layout, dtype, scale, zero_point):
    """Arka plan is parcacigi icin disk okuma ve on isleme gorevi."""
    image = cv2.imread(str(img_file))
    if image is None:
        return None
    h, w = image.shape[:2]
    input_data, ratio, dwdh = preprocess(image, target_hw, layout, dtype, scale, zero_point)
    return img_file, h, w, input_data, ratio, dwdh


def run_inference(model_path, test_seti, classes_file, use_delegate=True, artifacts_dir=None, conf_th=0.25):
    classes = load_classes(classes_file)
    num_classes = len(classes)

    interpreter = build_interpreter(model_path, use_delegate, artifacts_dir)
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    target_hw, layout, dtype, scale, zero_point = parse_input_spec(input_detail)

    # Kopyasiz cikti bellek gorunumu
    output_tensor = interpreter.tensor(output_detail["index"])

    # Olcum oncesi 4 bos kare ile donanimi isitir ve islemciyi tam performansa cikarir
    dummy = np.zeros(input_detail["shape"], dtype=dtype)
    for _ in range(4):
        interpreter.set_tensor(input_detail["index"], dummy)
        interpreter.invoke()

    test_images_dir = Path(test_seti) / "goruntuler"
    label_dir = Path(test_seti) / "etiketler"
    image_files = sorted(
        list(test_images_dir.glob("*.jpg"))
        + list(test_images_dir.glob("*.jpeg"))
        + list(test_images_dir.glob("*.png"))
    )

    coco_gt = {"images": [], "annotations": [], "categories": []}
    coco_dt = []
    ann_id = 0

    for cat_id, name in enumerate(classes):
        coco_gt["categories"].append({"id": cat_id, "name": name})

    latencies = []

    # TIDL mevcut kareyi islerken arka planda sonraki kareleri hazirlar
    with ThreadPoolExecutor(max_workers=2) as executor:
        prepared_stream = executor.map(
            lambda f: _prepare_frame(f, target_hw, layout, dtype, scale, zero_point),
            image_files,
            chunksize=1,
        )

        for img_id, item in enumerate(prepared_stream):
            if item is None:
                continue
            img_file, h, w, input_data, ratio, dwdh = item

            coco_gt["images"].append({"id": img_id, "width": w, "height": h, "file_name": img_file.name})

            label_file = label_dir / f"{img_file.stem}.txt"
            if label_file.exists():
                with open(label_file, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls = int(parts[0])
                            x_c, y_c, bw, bh = map(float, parts[1:5])
                            x1 = (x_c - bw / 2.0) * w
                            y1 = (y_c - bh / 2.0) * h
                            box_w = bw * w
                            box_h = bh * h
                            coco_gt["annotations"].append({
                                "id": ann_id,
                                "image_id": img_id,
                                "category_id": cls,
                                "bbox": [x1, y1, box_w, box_h],
                                "area": box_w * box_h,
                                "iscrowd": 0,
                            })
                            ann_id += 1

            t0 = time.perf_counter()
            interpreter.set_tensor(input_detail["index"], input_data)
            interpreter.invoke()
            output_data = output_tensor()
            latencies.append((time.perf_counter() - t0) * 1000.0)

            boxes, scores, class_ids = postprocess(output_data, ratio, dwdh, num_classes, conf_threshold=conf_th)

            for box, score, cls in zip(boxes, scores, class_ids):
                x1, y1, x2, y2 = box
                coco_dt.append({
                    "image_id": img_id,
                    "category_id": int(cls),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score),
                })

    # BLOK 5: DOĞRULUK (mAP) VE HIZ (FPS/GECİKME) RAPORLAMA

    map50, map5095, ar100 = 0.0, 0.0, 0.0
    if HAS_PYCOCO and len(coco_gt["annotations"]) > 0 and len(coco_dt) > 0:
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
            map5095 = float(coco_eval.stats[0])
            map50 = float(coco_eval.stats[1])
            ar100 = float(coco_eval.stats[8])
        finally:
            os.unlink(gt_path)
            os.unlink(dt_path)

    if latencies:
        avg_latency = float(np.mean(latencies))
        p95_latency = float(np.percentile(latencies, 95))
        fps = 1000.0 / avg_latency
    else:
        avg_latency = p95_latency = fps = 0.0

    return {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(map50, 4),
        "fps": round(fps, 1),
        "gecikme_ort_ms": round(avg_latency, 1),
        "gecikme_p95_ms": round(p95_latency, 1),
        "ornek_sayisi": len(image_files),
        "ek_metrikler": {
            "mAP@0.5:0.95": round(map5095, 4),
            "AR@100": round(ar100, 4),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="TFLite model dosya yolu")
    parser.add_argument("--test-seti", required=True, help="Test seti klasor yolu")
    parser.add_argument("--sonuc", required=True, help="Cikti sonuc.json dosya yolu")
    parser.add_argument("--classes", required=True, help="31 sinifli classes.txt yolu")
    parser.add_argument("--artifacts", default=None, help="TIDL derleme artifacts klasoru")
    parser.add_argument("--conf", type=float, default=0.25, help="Guven esigi")
    parser.add_argument("--no-delegate", action="store_true", help="TIDL hizlandiriciyi kapat")
    args = parser.parse_args()

    result = run_inference(
        model_path=args.model,
        test_seti=args.test_seti,
        classes_file=args.classes,
        use_delegate=not args.no_delegate,
        artifacts_dir=args.artifacts,
        conf_th=args.conf,
    )

    Path(args.sonuc).parent.mkdir(parents=True, exist_ok=True)
    with open(args.sonuc, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
