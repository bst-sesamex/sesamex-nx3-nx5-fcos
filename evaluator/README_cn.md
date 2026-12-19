[English](./README.md) | 简体中文

# FCOS ResNet-50 FPN 评测说明

本文说明本仓库性能与精度数据的测试方法。

## 准备

- 板卡：NX-3000-D008-M 或 NX-5000-D016-M，已安装 libbsnnrt `0.13.0` 与 PyBSNN。
- `model/<芯片>/` 下的模型包已通过 `sh tools/verify.sh --chip <芯片>` 校验。

## NPU 推理基准

2026-12-18 · libbsnnrt 0.13.0 · 固件 master-v8.0.0 · 自动选核。

| 板卡 | 系统 | 内核 | bstnpu 驱动 |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。

先独立探测两次调用的平均时延。低于 15 ms、15 至不足 80 ms、80 至不足 300 ms、300 ms 及以上分别使用 50、20、8、3 次。单包折算速率由工具使用未舍入时延计算。多包使用各段报告中的毫秒值相加。稳定性测试另行连续运行至少 5 秒，按执行状态统计调用次数。数字链接指向逐包报告。本次测试不验证精度。

| 模型 | 包数 | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `fcos-resnet50-det` | 1 | 76.872 / 13.01 ([1](../benchmarks/a1000/fcos-resnet50-det-a1000/detect.md)) | 50.467 / 19.82 ([1](../benchmarks/c1200/fcos-resnet50-det-c1200/detect.md)) |

### 复测步骤

在目标板安装 g++（C++17）、libbsnnrt 和 libbsrpc 开发文件。从仓库根目录在 Bash 中执行，按板卡选择一个平台。

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" fcos-resnet50-det
sh tools/benchmark.sh fcos-resnet50-det --chip "$CHIP"
```

## 精度

| 模型 | 评测集 | 指标 | FP32（ONNX Runtime） | NX-3000-D008-M (INT8) | NX-5000-D016-M (INT8) |
|-|-|-|-:|-:|-:|
| `fcos-resnet50-det` | COCO val2017 (500 images, 640x640) | box mAP50-95 / mAP50 | 0.3535 / 0.5335 | - | 0.3401 / 0.5229 |

在主机仓库根目录启动 Bash。准备 COCO val2017、每行一个图像文件名的清单、ONNX Runtime 和 pycocotools。

```bash
read -r -p "COCO root: " COCO
read -r -p "Image list: " LIST
python3 evaluator/fcos_resnet50_eval_float.py conversion/assets/fcos-resnet50-det/fcos-resnet50-det.onnx "$COCO/val2017" "$LIST" predictions.json
python3 evaluator/fcos_resnet50_coco_map.py "$COCO/annotations/instances_val2017.json" predictions.json "$LIST"
```
