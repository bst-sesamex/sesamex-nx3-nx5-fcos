"""FCOS-ResNet50 (torchvision COCO_V1) PyBSNN demo for Kalos A1000 and Aura C1200.

Same algorithm as runtime/cpp/src/fcos_processor.h:
  - keep-ratio resize to fit 640x640 (bilinear), image at top-left, RGB
  - normalise (x/255 - mean) / std, quantise to int8 with the input scale from the .meta
    (padding = 0, i.e. the mean colour), compact planar (WHD) layout
  - the model returns 15 dequantised float32 maps (cls/reg/ctr for P3..P7)
  - CPU decode: score = sqrt(sigmoid(cls) * sigmoid(ctr)), top 1000 per level,
    box = grid*stride -/+ ltrb*stride, per-class NMS 0.6, keep 100
Usage: python3 pybsnn_demo.py [image] [model_dir]
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
from pybsnn import BSNNLite

SIZE = 640
NUM_CLASSES = 91  # torchvision COCO indexing: index == COCO category_id (0 = background, unused ids are never trained)
STRIDES = (8, 16, 32, 64, 128)
MEAN = np.array([0.485, 0.456, 0.406], np.float64)
STD = np.array([0.229, 0.224, 0.225], np.float64)
COCO_NAMES = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane", 6: "bus", 7: "train", 8: "truck",
              9: "boat", 10: "traffic light", 11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
              16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep", 21: "cow", 22: "elephant", 23: "bear",
              24: "zebra", 25: "giraffe", 27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase",
              34: "frisbee", 35: "skis", 36: "snowboard", 37: "sports ball", 38: "kite", 39: "baseball bat",
              40: "baseball glove", 41: "skateboard", 42: "surfboard", 43: "tennis racket", 44: "bottle",
              46: "wine glass", 47: "cup", 48: "fork", 49: "knife", 50: "spoon", 51: "bowl", 52: "banana",
              53: "apple", 54: "sandwich", 55: "orange", 56: "broccoli", 57: "carrot", 58: "hot dog", 59: "pizza",
              60: "donut", 61: "cake", 62: "chair", 63: "couch", 64: "potted plant", 65: "bed", 67: "dining table",
              70: "toilet", 72: "tv", 73: "laptop", 74: "mouse", 75: "remote", 76: "keyboard", 77: "cell phone",
              78: "microwave", 79: "oven", 80: "toaster", 81: "sink", 82: "refrigerator", 84: "book", 85: "clock",
              86: "vase", 87: "scissors", 88: "teddy bear", 89: "hair drier", 90: "toothbrush"}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -88.0, 88.0)))


def nms(boxes, scores, thr):
    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = w * h
        order = rest[inter / (area[i] + area[rest] - inter) <= thr]
    return keep


class FCOSResNet50:
    def __init__(self, model_dir, score_thr=0.05, topk=1000, nms_thr=0.6, max_det=100):
        meta_files = [f for f in os.listdir(model_dir) if f.endswith(".meta")]
        meta = json.load(open(os.path.join(model_dir, meta_files[0])))
        self.in_scale = float(meta["in_tensors"]["tensor_0"]["dequant_scale"][0])
        self.model = BSNNLite(model_dir)
        self.out_info = self.model.get_output_info() if hasattr(self.model, "get_output_info") else None
        self.score_thr, self.topk, self.nms_thr, self.max_det = score_thr, topk, nms_thr, max_det
        # 256-entry table per channel: uint8 RGB value -> int8 quantised normalised value
        v = np.arange(256, dtype=np.float64)[:, None]
        q = np.floor(((v / 255.0 - MEAN) / STD) / self.in_scale + 0.5)
        self.lut = np.clip(q, -128, 127).astype(np.int8)  # [256, 3] (R, G, B)
        # Precompute minimum cls logit: sqrt(sig(cls)*sig(ctr)) > score_thr => sig(cls) > score_thr^2
        p2 = max(1e-7, float(score_thr) ** 2)
        self.cls_logit_min = math.log(p2 / (1.0 - p2))

    def preprocess(self, img):
        h, w = img.shape[:2]
        r = min(SIZE / h, SIZE / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        planar = np.zeros((3, SIZE, SIZE), np.int8)
        for c, bgr in enumerate((2, 1, 0)):
            planar[c, :nh, :nw] = self.lut[resized[:, :, bgr], c]
        return planar.reshape(-1).view(np.uint8), r

    def postprocess(self, outs, r, shape):
        boxes, scores, labels = [], [], []
        for i, s in enumerate(STRIDES):
            g = SIZE // s
            cls = np.asarray(outs[3 * i], np.float32).reshape(g * g, NUM_CLASSES)
            reg = np.asarray(outs[3 * i + 1], np.float32).reshape(g * g, 4)
            ctr = np.asarray(outs[3 * i + 2], np.float32).reshape(g * g, 1)
            sc = np.sqrt(sigmoid(cls) * sigmoid(ctr)).ravel()
            idx = np.nonzero(sc > self.score_thr)[0]
            idx = idx[np.argsort(-sc[idx], kind="stable")[: self.topk]]
            a, lab = idx // NUM_CLASSES, idx % NUM_CLASSES
            cx, cy = (a % g) * s, (a // g) * s  # torchvision anchor centre = grid index * stride
            d = reg[a] * s
            boxes.append(np.stack([cx - d[:, 0], cy - d[:, 1], cx + d[:, 2], cy + d[:, 3]], 1))
            scores.append(sc[idx])
            labels.append(lab)
        b, sc, lab = np.concatenate(boxes), np.concatenate(scores), np.concatenate(labels)
        if len(b) == 0:
            return b, sc, lab
        b = np.clip(b, 0, SIZE)
        keep = nms(b + lab[:, None] * (SIZE + 1.0), sc, self.nms_thr)[: self.max_det]
        b = b[keep] / r
        b[:, 0::2] = np.clip(b[:, 0::2], 0, shape[1])
        b[:, 1::2] = np.clip(b[:, 1::2], 0, shape[0])
        return b, sc[keep], lab[keep]

    @staticmethod
    def _scale_slice(raw_arr, info, idx):
        sub = raw_arr[idx].astype(np.float32)
        if info.get("per_channel", False):
            sc = np.asarray(info["scales"], dtype=np.float32)
            return sub * sc
        return sub * np.float32(info.get("scale", 1.0))

    def postprocess_raw(self, raw_outs, r, shape):
        boxes, scores, labels = [], [], []
        for i, s in enumerate(STRIDES):
            g = SIZE // s
            icls, ireg, ictr = self.out_info[3 * i], self.out_info[3 * i + 1], self.out_info[3 * i + 2]
            raw_cls = raw_outs[3 * i].reshape(g * g, NUM_CLASSES)
            raw_reg = raw_outs[3 * i + 1].reshape(g * g, 4)
            raw_ctr = raw_outs[3 * i + 2].reshape(g * g, 1)

            max_sc = max(icls.get("scales", [icls.get("scale", 1.0)]))
            if max_sc > 0.0 and raw_cls.dtype in (np.int8, np.int16):
                raw_min = math.floor(self.cls_logit_min / max_sc)
                cand_flat = np.flatnonzero(raw_cls.ravel() >= raw_min)
                if cand_flat.size == 0:
                    continue
                a = cand_flat // NUM_CLASSES
                lab = cand_flat % NUM_CLASSES
                if icls.get("per_channel", False):
                    sc_cls_vec = np.asarray(icls["scales"], dtype=np.float32)
                    cls_vals = raw_cls.ravel()[cand_flat].astype(np.float32) * sc_cls_vec[lab]
                else:
                    cls_vals = raw_cls.ravel()[cand_flat].astype(np.float32) * np.float32(icls.get("scale", 1.0))
                ctr_vals = raw_ctr[a, 0].astype(np.float32) * np.float32(ictr.get("scale", 1.0))
                sc = np.sqrt(sigmoid(cls_vals) * sigmoid(ctr_vals))
                keep_m = sc > self.score_thr
                if not keep_m.any():
                    continue
                sc, a, lab = sc[keep_m], a[keep_m], lab[keep_m]
            else:
                cls = self._scale_slice(raw_cls, icls, slice(None))
                ctr = self._scale_slice(raw_ctr, ictr, slice(None))
                sc_all = np.sqrt(sigmoid(cls) * sigmoid(ctr)).ravel()
                idx = np.nonzero(sc_all > self.score_thr)[0]
                if idx.size == 0:
                    continue
                sc = sc_all[idx]
                a, lab = idx // NUM_CLASSES, idx % NUM_CLASSES

            if sc.size > self.topk:
                top_idx = np.argpartition(-sc, self.topk - 1)[: self.topk]
                top_idx = top_idx[np.argsort(-sc[top_idx], kind="stable")]
                sc, a, lab = sc[top_idx], a[top_idx], lab[top_idx]

            reg = self._scale_slice(raw_reg, ireg, a)
            cx, cy = (a % g) * s, (a // g) * s
            d = reg * s
            boxes.append(np.stack([cx - d[:, 0], cy - d[:, 1], cx + d[:, 2], cy + d[:, 3]], 1))
            scores.append(sc)
            labels.append(lab)

        if not boxes:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
        b, sc, lab = np.concatenate(boxes), np.concatenate(scores), np.concatenate(labels)
        if len(b) == 0:
            return b, sc, lab
        b = np.clip(b, 0, SIZE)
        off = lab * (SIZE + 1.0)
        xywh = np.stack([b[:, 0] + off, b[:, 1] + off, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], axis=1).tolist()
        keep = cv2.dnn.NMSBoxes(xywh, sc.tolist(), self.score_thr, self.nms_thr)
        if len(keep) == 0:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
        keep = np.asarray(keep).reshape(-1)
        if keep.size > self.max_det:
            ord_k = np.argsort(-sc[keep], kind="stable")[: self.max_det]
            keep = keep[ord_k]
        b = b[keep] / r
        b[:, 0::2] = np.clip(b[:, 0::2], 0, shape[1])
        b[:, 1::2] = np.clip(b[:, 1::2], 0, shape[0])
        return b, sc[keep], lab[keep]

    def __call__(self, img):
        tensor, r = self.preprocess(img)
        if self.out_info is not None:
            outs = self.model.inference([tensor], dequant=False)
            return self.postprocess_raw(outs, r, img.shape[:2])
        outs = self.model.inference([tensor])
        return self.postprocess(outs, r, img.shape[:2])


def detect_chip():
    """自动检测板端芯片型号（a1000 或 c1200）。"""
    for path in ("/proc/device-tree/model", "/proc/device-tree/compatible", "/etc/os-release"):
        try:
            with open(path, "rb") as f:
                text = f.read().decode("utf-8", errors="ignore").lower()
            if "a1000" in text:
                return "a1000"
            if "c1200" in text:
                return "c1200"
        except OSError:
            pass
    return "c1200"


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    chip = detect_chip()
    image = sys.argv[1] if len(sys.argv) > 1 else os.path.join(base, "../../test_data/000000000139.jpg")
    model_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        base, f"../../model/{chip}/fcos-resnet50-det-{chip}")
    img = cv2.imread(image)
    if img is None:
        print("cannot read", image)
        return 1
    det = FCOSResNet50(os.path.abspath(model_dir))
    tensor, r = det.preprocess(img)
    if det.out_info is not None:
        det.model.inference([tensor], dequant=False)  # warm-up
        t0 = time.perf_counter()
        outs = det.model.inference([tensor], dequant=False)
        print("-> bsnn model inference time : %.3f ms" % ((time.perf_counter() - t0) * 1000))
        boxes, scores, labels = det.postprocess_raw(outs, r, img.shape[:2])
    else:
        det.model.inference([tensor])  # warm-up
        t0 = time.perf_counter()
        outs = det.model.inference([tensor])
        print("-> bsnn model inference time : %.3f ms" % ((time.perf_counter() - t0) * 1000))
        boxes, scores, labels = det.postprocess(outs, r, img.shape[:2])
    shown = 0
    for b, s, l in zip(boxes, scores, labels):
        if s < 0.5:
            continue
        shown += 1
        x1, y1, x2, y2 = (int(v) for v in b)
        name = COCO_NAMES.get(int(l), str(int(l)))
        cv2.rectangle(img, (x1, y1), (x2, y2), (37, 97, 151), 2)
        cv2.putText(img, "%s %.2f" % (name, s), (x1, max(15, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (37, 97, 151), 1)
        print(" - %s %.2f at [%d, %d, %d, %d]" % (name, s, x1, y1, x2, y2))
    print("Detected %d objects (score >= 0.5), %d before threshold." % (shown, len(scores)))
    cv2.imwrite("pybsnn_result_fcos_resnet50.jpg", img)
    print("Saved result to pybsnn_result_fcos_resnet50.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
