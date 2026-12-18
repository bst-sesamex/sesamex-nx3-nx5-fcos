"""Score a COCO-format prediction json on a list of val2017 images with pycocotools.
Usage: python3 fcos_resnet50_coco_map.py instances_val2017.json preds.json image_list.txt
"""
import sys, json
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
gt = COCO(sys.argv[1])
preds = json.load(open(sys.argv[2]))
ids = [int(l.split(".")[0]) for l in open(sys.argv[3]).read().split()]
dt = gt.loadRes(preds)
e = COCOeval(gt, dt, "bbox"); e.params.imgIds = ids
e.evaluate(); e.accumulate(); e.summarize()
n = sum(len(gt.getAnnIds(imgIds=[i], iscrowd=False)) for i in ids)
print("RESULT mAP %.4f AP50 %.4f AP75 %.4f APs %.4f APm %.4f APl %.4f images %d instances %d" % (*e.stats[:6], len(ids), n))
