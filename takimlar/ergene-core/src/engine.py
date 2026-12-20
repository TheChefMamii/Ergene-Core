import gc
import json
import os
import platform
import queue
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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
_YOLOX_GRID_CACHE = {}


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


def apply_lowlight_lut(image, dst=None):
    h, w = image.shape[:2]
    sample = image[::8, ::8] if (h >= 16 and w >= 16) else image
    if float(sample.mean()) < 75.0:
        if dst is not None:
            cv2.LUT(image, LOWLIGHT_LUT, dst=dst)
            return dst
        return cv2.LUT(image, LOWLIGHT_LUT)
    return image


class PreprocessBuffer:
    def __init__(self, target_hw=(416, 416)):
        h, w = int(target_hw[0]), int(target_hw[1])
        self.target_hw = (h, w)
        self.bgr_canvas = np.full((h, w, 3), 114, dtype=np.uint8)
        self.nchw_u8 = np.empty((1, 3, h, w), dtype=np.uint8)
        self._nchw_planes = [self.nchw_u8[0, 0], self.nchw_u8[0, 1], self.nchw_u8[0, 2]]
        self._last_roi_wh = None


def preprocess_corner(image, target_hw, layout, dtype, enhance_lowlight=False, scratch_canvas=None, copy_output=False):
    orig_h, orig_w = image.shape[:2]
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    scale = min(target_h / float(orig_h), target_w / float(orig_w))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    is_buf = isinstance(scratch_canvas, PreprocessBuffer) and scratch_canvas.target_hw == (target_h, target_w)
    bgr_target = scratch_canvas.bgr_canvas if is_buf else (
        scratch_canvas if (scratch_canvas is not None and scratch_canvas.shape[:2] == (target_h, target_w)) else None
    )

    if new_w == target_w and new_h == target_h:
        if (orig_w, orig_h) == (target_w, target_h):
            if enhance_lowlight:
                sample = image[::4, ::4] if (target_h >= 8 and target_w >= 8) else image
                if float(sample.mean()) < 75.0:
                    if bgr_target is not None:
                        cv2.LUT(image, LOWLIGHT_LUT, dst=bgr_target)
                        canvas = bgr_target
                    else:
                        canvas = cv2.LUT(image, LOWLIGHT_LUT)
                else:
                    canvas = image
            else:
                canvas = image
        elif bgr_target is not None:
            cv2.resize(image, (target_w, target_h), dst=bgr_target, interpolation=cv2.INTER_LINEAR)
            canvas = bgr_target
            if enhance_lowlight:
                sample = canvas[::4, ::4] if (target_h >= 8 and target_w >= 8) else canvas
                if float(sample.mean()) < 75.0:
                    cv2.LUT(canvas, LOWLIGHT_LUT, dst=canvas)
        else:
            canvas = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            if enhance_lowlight:
                sample = canvas[::4, ::4] if (target_h >= 8 and target_w >= 8) else canvas
                if float(sample.mean()) < 75.0:
                    cv2.LUT(canvas, LOWLIGHT_LUT, dst=canvas)
        if is_buf:
            scratch_canvas._last_roi_wh = (new_w, new_h)
    else:
        canvas = bgr_target if bgr_target is not None else np.empty((target_h, target_w, 3), dtype=np.uint8)
        if (orig_w, orig_h) != (new_w, new_h):
            if new_w == target_w:
                cv2.resize(image, (new_w, new_h), dst=canvas[0:new_h, :], interpolation=cv2.INTER_LINEAR)
            else:
                canvas[0:new_h, 0:new_w] = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            canvas[0:new_h, 0:new_w] = image

        if enhance_lowlight:
            roi = canvas[0:new_h, 0:new_w]
            sample = roi[::4, ::4] if (new_h >= 8 and new_w >= 8) else roi
            if float(sample.mean()) < 75.0:
                cv2.LUT(roi, LOWLIGHT_LUT, dst=roi)

        if not is_buf or scratch_canvas._last_roi_wh != (new_w, new_h):
            if new_h < target_h:
                canvas[new_h:target_h, :] = 114
            if new_w < target_w:
                canvas[0:new_h, new_w:target_w] = 114
            if is_buf:
                scratch_canvas._last_roi_wh = (new_w, new_h)

    if dtype == np.float32 and layout == "NCHW":
        tensor = cv2.dnn.blobFromImage(canvas, scalefactor=1.0, size=(target_w, target_h), swapRB=False, crop=False)
        return tensor, scale, (orig_w, orig_h)

    if dtype == np.uint8:
        if layout == "NCHW":
            if is_buf:
                cv2.split(canvas, mv=scratch_canvas._nchw_planes)
                tensor = scratch_canvas.nchw_u8.copy() if copy_output else scratch_canvas.nchw_u8
            else:
                tensor = np.ascontiguousarray(np.transpose(canvas, (2, 0, 1))[None])
        else:
            base = canvas.copy() if (copy_output or bgr_target is canvas) else canvas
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
            dets_2d = dets_raw.reshape(-1, 5)
            cand_mask = dets_2d[:, 4] >= conf_threshold
            if not cand_mask.any():
                return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)

            dets = np.asarray(dets_2d[cand_mask], dtype=np.float32)
            labels_sel = labels_raw.reshape(-1)[cand_mask]
            labels = np.rint(labels_sel).astype(np.int64) if np.issubdtype(labels_sel.dtype, np.floating) else labels_sel.astype(np.int64, copy=False)

            valid = (
                np.isfinite(dets).all(axis=1)
                & (labels >= 0)
                & (labels < num_classes)
            )
            if not valid.any():
                return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)

            dets = dets[valid]
            labels = labels[valid]
            boxes = dets[:, :4] / float(scale)
            np.clip(boxes[:, 0::2], 0.0, float(orig_w), out=boxes[:, 0::2])
            np.clip(boxes[:, 1::2], 0.0, float(orig_h), out=boxes[:, 1::2])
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


def compute_zoom_crop(orig_w, orig_h, target_hw):
    target_h, target_w = target_hw
    if orig_w <= int(target_w * 1.25) and orig_h <= int(target_h * 1.25):
        return None
    min_dim = min(orig_w, orig_h)
    side = min(min_dim, max(min(target_w, target_h), int(round(min_dim * 0.72))))
    cx1 = (orig_w - side) // 2
    cy1 = (orig_h - side) // 2
    return (cx1, cy1, cx1 + side, cy1 + side)


def merge_foveated_detections(full_dets, zoom_dets, crop_rect, orig_wh, conf_threshold, iou_threshold=0.55, zoom_score_boost=1.0):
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
    if zoom_score_boost != 1.0:
        z_scores_s = np.minimum(0.99, z_scores_s * float(zoom_score_boost)).astype(np.float32)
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
            if suppressed[j]:
                continue
            ix1 = max(boxes[i, 0], boxes[j, 0])
            iy1 = max(boxes[i, 1], boxes[j, 1])
            ix2 = min(boxes[i, 2], boxes[j, 2])
            iy2 = min(boxes[i, 3], boxes[j, 3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            min_ratio = inter / min(areas[i], areas[j])
            if cids[i] == cids[j]:
                if min_ratio >= 0.82:
                    suppressed[j] = True
            else:
                union = areas[i] + areas[j] - inter
                iou_ij = (inter / union) if union > 0.0 else 0.0
                area_ratio = max(areas[i], areas[j]) / max(1.0, min(areas[i], areas[j]))
                if iou_ij >= 0.62 or (min_ratio >= 0.92 and iou_ij >= 0.45 and area_ratio < 2.2):
                    suppressed[j] = True
    keep = ~suppressed
    return boxes[keep], scores[keep], cids[keep]


def suppress_live_overlaps(boxes_xyxy, scores, class_ids, same_iou=0.50, cross_iou=0.62, nest_ratio=0.78):
    """Collapse duplicate or split sub-part boxes on single/long FOD objects during live inference."""
    if len(boxes_xyxy) <= 1:
        return boxes_xyxy, scores, class_ids

    boxes = np.asarray(boxes_xyxy, dtype=np.float32)
    sc = np.asarray(scores, dtype=np.float32)
    cids = np.asarray(class_ids, dtype=np.int64)
    order = np.argsort(-sc)
    boxes = boxes[order]
    sc = sc[order]
    cids = cids[order]
    areas = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    suppressed = np.zeros(len(boxes), dtype=bool)

    for i in range(len(boxes)):
        if suppressed[i]:
            continue
        for j in range(i + 1, len(boxes)):
            if suppressed[j]:
                continue
            ix1 = max(boxes[i, 0], boxes[j, 0])
            iy1 = max(boxes[i, 1], boxes[j, 1])
            ix2 = min(boxes[i, 2], boxes[j, 2])
            iy2 = min(boxes[i, 3], boxes[j, 3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            min_ratio = inter / min(areas[i], areas[j])
            union = areas[i] + areas[j] - inter
            iou = (inter / union) if union > 0.0 else 0.0
            if cids[i] == cids[j]:
                if iou >= same_iou or (min_ratio >= nest_ratio and iou >= 0.22):
                    suppressed[j] = True
            else:
                area_ratio = max(areas[i], areas[j]) / max(1.0, min(areas[i], areas[j]))
                if iou >= cross_iou or (min_ratio >= 0.92 and iou >= 0.45 and area_ratio < 2.2):
                    suppressed[j] = True

    keep = ~suppressed
    return boxes[keep], sc[keep], cids[keep]


def is_probable_hand_roi(frame_bgr, box_xyxy, min_area_ratio=0.045, min_skin_ratio=0.38, border_margin=8):
    """Conservative live-only guard detecting a large border-touching human hand/arm ROI (YCrCb skin fraction)."""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return False
    fh, fw = frame_bgr.shape[:2]
    frame_area = float(max(1, fh * fw))
    x1 = max(0, min(fw - 1, int(box_xyxy[0])))
    y1 = max(0, min(fh - 1, int(box_xyxy[1])))
    x2 = max(x1 + 1, min(fw, int(box_xyxy[2])))
    y2 = max(y1 + 1, min(fh, int(box_xyxy[3])))
    bw = x2 - x1
    bh = y2 - y1
    if (float(bw * bh) / frame_area) < float(min_area_ratio):
        return False
    touches_border = (x1 <= border_margin) or (y1 <= border_margin) or (x2 >= fw - border_margin) or (y2 >= fh - border_margin)
    if not touches_border:
        return False
    roi = frame_bgr[y1:y2, x1:x2]
    scale = min(1.0, 64.0 / float(max(bw, bh)))
    if scale < 1.0:
        roi = cv2.resize(roi, (max(8, int(round(bw * scale))), max(8, int(round(bh * scale)))), interpolation=cv2.INTER_AREA)
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    y_ch, cr_ch, cb_ch = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    # Human skin occupies a tight YCrCb cluster; exclude very dark shadows and over-exposed glares
    skin = (y_ch >= 35) & (y_ch <= 245) & (cr_ch >= 133) & (cr_ch <= 173) & (cb_ch >= 77) & (cb_ch <= 127)
    return float(np.mean(skin)) >= float(min_skin_ratio)


def filter_hand_transient_boxes(frame_bgr, boxes_xyxy, scores, class_ids, min_area_ratio=0.045, min_skin_ratio=0.38):
    """Separates probable border-touching hand/arm detections so they never suppress or overwrite real FODs."""
    if len(boxes_xyxy) == 0 or frame_bgr is None or frame_bgr.size == 0:
        return boxes_xyxy, scores, class_ids, []
    keep_idx = []
    hand_boxes = []
    for idx, box in enumerate(boxes_xyxy):
        if is_probable_hand_roi(frame_bgr, box, min_area_ratio=min_area_ratio, min_skin_ratio=min_skin_ratio):
            hand_boxes.append(np.asarray(box, dtype=np.float32))
        else:
            keep_idx.append(idx)
    if not hand_boxes:
        return boxes_xyxy, scores, class_ids, []
    if not keep_idx:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            hand_boxes,
        )
    return boxes_xyxy[keep_idx], scores[keep_idx], class_ids[keep_idx], hand_boxes


def configure_runtime_threads(tidl_active):
    if tidl_active:
        # Leave OpenCV up to 2 threads for NEON Bayer/LUT/MJPEG while keeping ORT intra-op single-threaded
        cv2.setNumThreads(min(2, os.cpu_count() or 2))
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


def prepare_frame(img_file, target_hw, layout, dtype, enhance_lowlight, scratch_canvas=None, copy_output=False):
    image = cv2.imread(str(img_file))
    if image is None:
        return None
    tensor, scale, orig_wh = preprocess_corner(
        image, target_hw, layout, dtype, enhance_lowlight=enhance_lowlight, scratch_canvas=scratch_canvas, copy_output=copy_output
    )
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

            ready_q_max = 16
            ready_q = queue.Queue(maxsize=ready_q_max)
            abort_err = []
            abort_flag = threading.Event()
            num_producers = 2
            producers_left = [num_producers]
            prod_lock = threading.Lock()
            buf_pool = queue.Queue()
            for _ in range(ready_q_max + num_producers + len(sessions)):
                buf_pool.put(PreprocessBuffer(target_hw))

            def producer_loop():
                try:
                    while not abort_flag.is_set():
                        try:
                            idx, img_file = raw_q.get_nowait()
                        except queue.Empty:
                            break
                        prod_buf = None
                        while not abort_flag.is_set():
                            try:
                                prod_buf = buf_pool.get(timeout=0.1)
                                break
                            except queue.Empty:
                                continue
                        if prod_buf is None:
                            break
                        tp0 = time.perf_counter()
                        item = prepare_frame(
                            img_file, target_hw, layout, dtype, enhance_lowlight, scratch_canvas=prod_buf, copy_output=False
                        )
                        prep_ms = (time.perf_counter() - tp0) * 1000.0
                        if item is None:
                            buf_pool.put(prod_buf)
                            continue
                        queued = False
                        while not abort_flag.is_set():
                            try:
                                ready_q.put((idx, item, prep_ms, prod_buf), timeout=0.1)
                                queued = True
                                break
                            except queue.Full:
                                continue
                        if not queued:
                            buf_pool.put(prod_buf)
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
                                            drained = ready_q.get_nowait()
                                            if drained is not None and drained[3] is not None:
                                                buf_pool.put(drained[3])
                                        except queue.Empty:
                                            pass

            def consumer_loop(sess):
                try:
                    in_name = sess.get_inputs()[0].name
                    out_names = [o.name for o in sess.get_outputs()]
                    local_cnt = 0
                    is_tidl = active_provider == "TIDLExecutionProvider"
                    while not abort_flag.is_set():
                        try:
                            work = ready_q.get(timeout=0.1)
                        except queue.Empty:
                            continue
                        if work is None:
                            break
                        idx, item, prep_ms, prod_buf = work
                        if item is None:
                            if prod_buf is not None:
                                buf_pool.put(prod_buf)
                            continue
                        try:
                            img_file, orig_wh, input_data, scale = item
                            t0 = time.perf_counter()
                            outputs = sess.run(out_names, {in_name: input_data})
                            infer_ms = (time.perf_counter() - t0) * 1000.0
                        finally:
                            if prod_buf is not None:
                                buf_pool.put(prod_buf)
                        c7x_ms = extract_ti_c7x_ms(sess) if (is_tidl and (local_cnt % 5) == 0) else None
                        local_cnt += 1
                        td0 = time.perf_counter()
                        boxes, scores, class_ids = decode_outputs(
                            outputs, scale, orig_wh, num_classes, conf_threshold=conf_th, target_hw=target_hw
                        )
                        post_ms = (time.perf_counter() - td0) * 1000.0
                        slot_results[idx] = (img_file, orig_wh, boxes, scores, class_ids, infer_ms, c7x_ms, prep_ms, post_ms)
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
            tls = threading.local()
            is_tidl = active_provider == "TIDLExecutionProvider"

            def _prep_tls(f):
                buf = getattr(tls, "buf", None)
                if buf is None:
                    buf = PreprocessBuffer(target_hw)
                    tls.buf = buf
                tp0 = time.perf_counter()
                out = prepare_frame(f, target_hw, layout, dtype, enhance_lowlight, scratch_canvas=buf, copy_output=True)
                return out, (time.perf_counter() - tp0) * 1000.0

            try:
                t_wall0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=2) as executor:
                    prepared_stream = executor.map(_prep_tls, image_files, chunksize=1)
                    for idx, (item, prep_ms) in enumerate(prepared_stream):
                        if item is None:
                            continue
                        img_file, orig_wh, input_data, scale = item
                        t0 = time.perf_counter()
                        outputs = sess.run(output_names, {input_name: input_data})
                        infer_ms = (time.perf_counter() - t0) * 1000.0
                        c7x_ms = extract_ti_c7x_ms(sess) if (is_tidl and (idx % 5) == 0) else None
                        td0 = time.perf_counter()
                        boxes, scores, class_ids = decode_outputs(
                            outputs, scale, orig_wh, num_classes, conf_threshold=conf_th, target_hw=target_hw
                        )
                        post_ms = (time.perf_counter() - td0) * 1000.0
                        slot_results[idx] = (img_file, orig_wh, boxes, scores, class_ids, infer_ms, c7x_ms, prep_ms, post_ms)
                wall_sec = time.perf_counter() - t_wall0
            finally:
                sess = None
    finally:
        active_cores = len(sessions) if active_provider == "TIDLExecutionProvider" else 0
        sessions.clear()
        gc.collect()

    ann_id = 1
    prep_latencies = []
    post_latencies = []
    for item in slot_results:
        if item is None:
            continue
        img_file, orig_wh, boxes, scores, class_ids, infer_ms, c7x_ms, prep_ms, post_ms = item
        w, h = orig_wh
        img_id = len(coco_gt["images"]) + 1
        coco_gt["images"].append({"id": img_id, "width": w, "height": h, "file_name": img_file.name})
        latencies.append(infer_ms)
        prep_latencies.append(prep_ms)
        post_latencies.append(post_ms)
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

    # Dual-level class-agnostic FOD localization evaluation (all 31 classes merged into 1 FOD class)
    coco_gt_fod = {
        "images": coco_gt["images"],
        "annotations": [{**ann, "category_id": 0} for ann in coco_gt["annotations"]],
        "categories": [{"id": 0, "name": "FOD"}],
    }
    coco_dt_fod = [{**dt, "category_id": 0} for dt in coco_dt]
    fod_ap50, fod_ap5095, fod_ar100 = evaluate_coco_map(coco_gt_fod, coco_dt_fod)

    if latencies:
        avg_latency = float(np.mean(latencies))
        p95_latency = float(np.percentile(latencies, 95))
        fps = (len(latencies) / wall_sec) if wall_sec > 0.0 else (1000.0 / avg_latency)
        infer_fps = 1000.0 / max(avg_latency, 1e-6)
    else:
        avg_latency = p95_latency = fps = infer_fps = 0.0

    ek_metrikler = {
        "mAP@0.5:0.95": round(map5095, 4),
        "AR@100": round(ar100, 4),
        "map_50_95": round(map5095, 4),
        "ar_100": round(ar100, 4),
        "fod_ap_50": round(fod_ap50, 4),
        "fod_ap_50_95": round(fod_ap5095, 4),
        "fod_ar_100": round(fod_ar100, 4),
        "aktif_c7x_cekirdek": active_cores,
        "cikarim_fps": round(infer_fps, 1),
    }
    if c7x_latencies:
        ek_metrikler["c7x_ort_ms"] = round(float(np.mean(c7x_latencies)), 2)
    if prep_latencies:
        ek_metrikler["preprocess_ort_ms"] = round(float(np.mean(prep_latencies)), 2)
    if post_latencies:
        ek_metrikler["postprocess_ort_ms"] = round(float(np.mean(post_latencies)), 3)

    if artifacts_dir and active_cores > 0:
        art_p = Path(artifacts_dir)
        meta_p = art_p / "onnxrtMetaData.txt"
        allowed_p = art_p / "allowedNode.txt"
        if meta_p.is_file() and allowed_p.is_file():
            try:
                total_nodes = 0
                for line in meta_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("numGraphNodes="):
                        total_nodes = int(line.split("=", 1)[1].strip())
                        break
                nums = [int(x.strip()) for x in allowed_p.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip().isdigit()]
                if len(nums) >= 2:
                    n_sg = nums[0]
                    offloaded = 0
                    pos = 1
                    for _ in range(n_sg):
                        if pos >= len(nums):
                            break
                        cnt = nums[pos]
                        offloaded += cnt
                        pos += 1 + cnt
                    ek_metrikler["c7x_dugum_sayisi"] = offloaded
                    if total_nodes > 0:
                        ek_metrikler["cpu_fallback_dugum"] = max(0, total_nodes - offloaded)
            except Exception:
                pass

    return {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(map50, 4),
        "fps": round(fps, 1),
        "gecikme_ort_ms": round(avg_latency, 1),
        "gecikme_p95_ms": round(p95_latency, 1),
        "ornek_sayisi": len(coco_gt["images"]),
        "ek_metrikler": ek_metrikler,
    }


def _run_single_infer(sess, in_name, out_names, frame, target_hw, layout, dtype, num_classes, low_thresh, enhance_lowlight, scratch_canvas=None):
    input_data, scale, crop_wh = preprocess_corner(
        frame, target_hw, layout, dtype, enhance_lowlight=enhance_lowlight, scratch_canvas=scratch_canvas
    )
    outputs = sess.run(out_names, {in_name: input_data})
    c7x_ms = extract_ti_c7x_ms(sess)
    boxes, scores, class_ids = decode_outputs(
        outputs, scale, crop_wh, num_classes, conf_threshold=low_thresh, target_hw=target_hw
    )
    return (boxes, scores, class_ids), c7x_ms
