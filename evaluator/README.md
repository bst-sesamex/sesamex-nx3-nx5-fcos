English | [简体中文](./README_cn.md)

# FCOS ResNet-50 FPN Evaluation

This document describes how the benchmark and accuracy figures in this repository are measured.

## Requirements

- Board: NX-3000-D008-M or NX-5000-D016-M with libbsnnrt `0.13.0` and PyBSNN.
- Model packages under `model/<chip>/` verified by `sh tools/verify.sh --chip <chip>`.

## NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `fcos-resnet50-det` | 1 | 76.872 / 13.01 ([1](../benchmarks/a1000/fcos-resnet50-det-a1000/detect.md)) | 50.467 / 19.82 ([1](../benchmarks/c1200/fcos-resnet50-det-c1200/detect.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" fcos-resnet50-det
sh tools/benchmark.sh fcos-resnet50-det --chip "$CHIP"
```

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `fcos-resnet50-det` | COCO val2017 (500 images, 640x640) | box mAP50-95 / mAP50 | 0.3535 / 0.5335 | - | 0.3401 / 0.5229 |

Start Bash at the repository root on the host. Prepare COCO val2017, a list with one image filename per line, ONNX Runtime and pycocotools.

```bash
read -r -p "COCO root: " COCO
read -r -p "Image list: " LIST
python3 evaluator/fcos_resnet50_eval_float.py conversion/assets/fcos-resnet50-det/fcos-resnet50-det.onnx "$COCO/val2017" "$LIST" predictions.json
python3 evaluator/fcos_resnet50_coco_map.py "$COCO/annotations/instances_val2017.json" predictions.json "$LIST"
```
