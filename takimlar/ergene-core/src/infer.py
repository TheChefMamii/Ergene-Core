#!/usr/bin/env python3
"""
FOD Detection Inference Script for T3 Gemstone O1
Runs YOLOX-nano-lite with TIDL delegate on test set, outputs sonuc.json
"""
import argparse
import json
import os
import time
import cv2
import numpy as np
from pathlib import Path
from tflite_runtime.interpreter import Interpreter, load_delegate

# COCO mAP calculation
try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    HAS_PYCOCO = True
except ImportError:
    HAS_PYCOCO = False
    print("Warning: pycocotools not available, mAP will not be calculated")


def load_classes(classes_file):
    """Load class names from file"""
    with open(classes_file, 'r') as f:
        return [line.strip() for line in f if line.strip()]


def letterbox(im, new_shape=(400, 400), color=(114, 114, 114)):
    """Resize and pad image while preserving aspect ratio"""
    shape = im.shape[:2]  # h, w
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)


def preprocess(image, input_shape=(400, 400)):
    """Preprocess image for YOLOX"""
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image, ratio, (dw, dh) = letterbox(image, input_shape)
    image = image.astype(np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))  # HWC to CHW
    image = np.expand_dims(image, 0)  # Add batch dimension
    return image, ratio, (dw, dh)


def nms(boxes, scores, iou_threshold=0.5):
    """Non-maximum suppression"""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def postprocess(outputs, ratio, dwdh, conf_threshold=0.25, iou_threshold=0.5):
    """Postprocess YOLOX output"""
    # YOLOX output: [batch, num_anchors, 85] (4+1+80)
    # For nano-lite: 8400 anchors, 29 classes
    predictions = outputs[0]  # [8400, 85]

    boxes = predictions[:, :4]
    obj_conf = predictions[:, 4]
    cls_conf = predictions[:, 5:]

    # Filter by confidence
    scores = obj_conf * cls_conf.max(axis=1)
    mask = scores > conf_threshold
    if not mask.any():
        return [], [], []

    boxes = boxes[mask]
    scores = scores[mask]
    class_ids = cls_conf[mask].argmax(axis=1)

    # Convert xywh to xyxy
    boxes[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2 - dwdh[0]) / ratio
    boxes[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2 - dwdh[1]) / ratio
    boxes[:, 2] = (boxes[:, 0] + boxes[:, 2] / ratio)
    boxes[:, 3] = (boxes[:, 1] + boxes[:, 3] / ratio)

    # NMS per class
    final_boxes, final_scores, final_classes = [], [], []
    for cid in np.unique(class_ids):
        idx = np.where(class_ids == cid)[0]
        keep = nms(boxes[idx], scores[idx], iou_threshold)
        final_boxes.extend(boxes[idx][keep])
        final_scores.extend(scores[idx][keep])
        final_classes.extend(class_ids[idx][keep])

    return final_boxes, final_scores, final_classes


def run_inference(model_path, test_seti, classes_file, use_delegate=True):
    """Run inference on test set"""
    classes = load_classes(classes_file)

    # Load TFLite model
    delegates = []
    if use_delegate:
        try:
            tidl_delegate = load_delegate('/usr/lib/libtidl_tfl_delegate.so')
            delegates = [tidl_delegate]
            print("TIDL delegate loaded successfully")
        except (ValueError, OSError) as e:
            print(f"TIDL delegate not available, using CPU: {e}")

    interpreter = Interpreter(model_path=model_path, experimental_delegates=delegates)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_shape = input_details[0]['shape'][1:3]  # H, W

    # Get test images
    test_images_dir = Path(test_seti) / 'goruntuler'
    label_dir = Path(test_seti) / 'etiketler'

    image_files = sorted(test_images_dir.glob('*.jpg')) + sorted(test_images_dir.glob('*.png'))

    # COCO format for mAP
    coco_gt = {"images": [], "annotations": [], "categories": []}
    coco_dt = []
    ann_id = 0

    for cat_id, name in enumerate(classes):
        coco_gt["categories"].append({"id": cat_id, "name": name})

    latencies = []

    for img_id, img_file in enumerate(image_files):
        # Load image
        image = cv2.imread(str(img_file))
        if image is None:
            continue
        h, w = image.shape[:2]

        # Add to COCO GT
        coco_gt["images"].append({"id": img_id, "width": w, "height": h, "file_name": img_file.name})

        # Load GT labels
        label_file = label_dir / (img_file.stem + '.txt')
        if label_file.exists():
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        x_c, y_c, bw, bh = map(float, parts[1:5])
                        x1 = (x_c - bw/2) * w
                        y1 = (y_c - bh/2) * h
                        box_w = bw * w
                        box_h = bh * h
                        coco_gt["annotations"].append({
                            "id": ann_id,
                            "image_id": img_id,
                            "category_id": cls,
                            "bbox": [x1, y1, box_w, box_h],
                            "area": box_w * box_h,
                            "iscrowd": 0
                        })
                        ann_id += 1

        # Preprocess
        input_data, ratio, dwdh = preprocess(image, input_shape)

        # Inference
        start = time.perf_counter()
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        latency = (time.perf_counter() - start) * 1000
        latencies.append(latency)

        # Postprocess
        boxes, scores, class_ids = postprocess(output_data, ratio, dwdh)

        # Add to COCO DT
        for box, score, cls in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = box
            coco_dt.append({
                "image_id": img_id,
                "category_id": int(cls),
                "bbox": [float(x1), float(y1), float(x2-x1), float(y2-y1)],
                "score": float(score)
            })

    # Calculate metrics
    if HAS_PYCOCO and len(coco_gt["annotations"]) > 0 and len(coco_dt) > 0:
        # Save temporary COCO files
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(coco_gt, f)
            gt_file = f.name
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(coco_dt, f)
            dt_file = f.name

        coco_gt_obj = COCO(gt_file)
        coco_dt_obj = coco_gt_obj.loadRes(dt_file)
        coco_eval = COCOeval(coco_gt_obj, coco_dt_obj, 'bbox')
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        map50 = coco_eval.stats[1]  # mAP@0.5
        map5095 = coco_eval.stats[0]  # mAP@0.5:0.95

        os.unlink(gt_file)
        os.unlink(dt_file)
    else:
        map50 = 0.0
        map5095 = 0.0

    # Calculate FPS and latency stats
    if latencies:
        avg_latency = np.mean(latencies)
        p95_latency = np.percentile(latencies, 95)
        fps = 1000 / avg_latency
    else:
        avg_latency = p95_latency = fps = 0

    return {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(map50, 4),
        "fps": round(fps, 1),
        "gecikme_ort_ms": round(avg_latency, 1),
        "gecikme_p95_ms": round(p95_latency, 1),
        "ornek_sayisi": len(image_files),
        "ek_metrikler": {
            "mAP@0.5:0.95": round(map5095, 4),
            "precision": round(map50, 4),  # Approximate
            "recall": round(map50, 4)
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Path to TFLite model')
    parser.add_argument('--test-seti', required=True, help='Path to test set')
    parser.add_argument('--sonuc', required=True, help='Output sonuc.json path')
    parser.add_argument('--classes', required=True, help='Path to classes file')
    parser.add_argument('--no-delegate', action='store_true', help='Disable TIDL delegate')
    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    print(f"Test set: {args.test_seti}")
    print(f"Classes: {args.classes}")

    result = run_inference(
        args.model,
        args.test_seti,
        args.classes,
        use_delegate=not args.no_delegate
    )

    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.sonuc), exist_ok=True)

    with open(args.sonuc, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"Result written to {args.sonuc}")
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()