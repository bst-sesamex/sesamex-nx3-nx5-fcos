"""Write calibration .npy files for fcos-resnet50-det (npy_folder_data_reader).

Preprocessing is the float/board one (fcos_resnet50_common.preprocess): keep-ratio resize to fit 640x640,
top-left placement, RGB, (x/255 - mean)/std, zero padding, NCHW float32.
The released package used 200 COCO val2017 images (random.Random(20261201) shuffle of the sorted file
list, items 500..699); items 0..499 are the evaluation set, so calibration and evaluation do not overlap.

Usage: python3 fcos_resnet50_export_calib.py <coco val2017 dir> calibration_npy/fcos-resnet50-det
"""
import os
import random
import sys

import numpy as np

from fcos_resnet50_common import preprocess

src, dst = sys.argv[1:3]
os.makedirs(dst, exist_ok=True)
files = sorted(os.listdir(src))
random.Random(20261201).shuffle(files)
for i, name in enumerate(files[500:700]):
    x, _, _ = preprocess(os.path.join(src, name))
    np.save(os.path.join(dst, "%04d.npy" % i), x.astype(np.float32))
print("wrote", len(files[500:700]), "files to", dst)
