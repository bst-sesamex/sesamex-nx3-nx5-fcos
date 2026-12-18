"""Board-side COCO prediction dump for FCOS-ResNet50 (same decoder as the demo).
Usage: python3 fcos_resnet50_eval.py <model_dir> <image_dir> <image_list.txt> <out_preds.json>
The json is scored on a PC with ../../evaluator/fcos_resnet50_coco_map.py (pycocotools).
"""
import json
import sys

import cv2

from pybsnn_demo import FCOSResNet50

model_dir, image_dir, image_list, out = sys.argv[1:5]
det = FCOSResNet50(model_dir)
preds = []
names = open(image_list).read().split()
for n, name in enumerate(names):
    img = cv2.imread(image_dir + "/" + name)
    boxes, scores, labels = det(img)
    image_id = int(name.split(".")[0])
    for b, s, l in zip(boxes, scores, labels):
        preds.append({"image_id": image_id, "category_id": int(l), "score": float(s),
                      "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
    if n % 100 == 0:
        print(n, len(preds), flush=True)
json.dump(preds, open(out, "w"))
print("images", len(names), "detections", len(preds))
