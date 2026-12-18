"""Float ONNX baseline on the same images and decoder. Usage: python3 fcos_resnet50_eval_float.py <onnx> <img dir> <list> <out.json>"""
import os, sys, json, numpy as np, onnxruntime as ort
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../conversion"))
from fcos_resnet50_common import preprocess, decode
onnx_path, imgdir, lst, out = sys.argv[1:5]
s = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
res = []
for f in open(lst).read().split():
    x, r, hw = preprocess(imgdir + "/" + f)
    outs = s.run(None, {"input": x})
    B, S, L = decode(outs, r, hw)
    iid = int(f.split(".")[0])
    for b, sc, l in zip(B, S, L):
        res.append({"image_id": iid, "category_id": int(l), "bbox": [float(b[0]), float(b[1]), float(b[2]-b[0]), float(b[3]-b[1])], "score": float(sc)})
json.dump(res, open(out, "w"))
print(len(res))
