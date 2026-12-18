English | [简体中文](./README_cn.md)

# FCOS ResNet-50 FPN

Target platforms are NX-3 (Kalos board, A1000 chip) and NX-5 (Aura board, C1200 chip).

Anchor-free object detector FCOS with ResNet-50 FPN backbone (torchvision COCO weights, 640x640 static input, without hardware InstanceNormalization). Models are compiled with BSTNNX 8.3.1 for Black Sesame NX-3 (A1000) and NX-5 (C1200); this repository provides the compiled packages, Python and C++ samples, conversion configs and test reports.

## Overview

- **Task**: Object detection
- **Paper / Reference**: https://arxiv.org/abs/1904.01355
- **Upstream**: [pytorch/vision](https://github.com/pytorch/vision)
- **Toolchain**: BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **Board runtime**: libbsnnrt 0.13.0

Training code is not part of this repository.

### Deployment notes

- Input: 640x640 RGB letterbox image quantized to INT8 (WHD layout) per package `.meta`.
- Output: 15 tensors across FPN levels P3–P7 (5 classification, 5 box regression, 5 centerness); box decoding and NMS run on CPU.

## Supported models

| Model | Task | Input | Parts | NX-3 (A1000) equivalent FPS | NX-5 (C1200) equivalent FPS |
|-|-|-|-:|-:|-:|
| `fcos-resnet50-det` | Object detection | 1x3x640x640 | 1 | [13.01](benchmarks/a1000/fcos-resnet50-det-a1000/detect.md) | [19.82](benchmarks/c1200/fcos-resnet50-det-c1200/detect.md) |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. Single-package rates use the unrounded latency. Split-model sums use the displayed millisecond values. Stability is measured separately. [Method](./evaluator/README.md)

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3 (A1000) INT8 | NX-5 (C1200) INT8 |
|-|-|-|-:|-:|-:|
| `fcos-resnet50-det` | COCO val2017 (500 images, 640x640) | box mAP50-95 / mAP50 | 0.3535 / 0.5335 | - | 0.3401 / 0.5229 |

For the evaluation method, see [evaluator/README.md](./evaluator/README.md).

## Model packages

| Chip | Model | Package directories (execution order) | Size | Config | Report |
|-|-|-|-:|-|-|
| A1000 | `fcos-resnet50-det` | `fcos-resnet50-det-a1000` | 84.6 MiB | [1](conversion/configs/a1000/fcos-resnet50-det-a1000/detect.yaml) | [1](benchmarks/a1000/fcos-resnet50-det-a1000/detect.md) |
| C1200 | `fcos-resnet50-det` | `fcos-resnet50-det-c1200` | 84.6 MiB | [1](conversion/configs/c1200/fcos-resnet50-det-c1200/detect.yaml) | [1](benchmarks/c1200/fcos-resnet50-det-c1200/detect.md) |

The model packages are stored in this repository under `model/<chip>/<package>/` and can be used on the board right after cloning. Run `sh tools/verify.sh --chip <chip> <model>` to check every file against the SHA256 in `manifest.yaml`.

## Layout

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT
├── manifest.yaml                          # model index and per-file SHA256
├── model/<chip>/<package>/                # compiled model packages
├── conversion/                            # export assets and compile configs
├── benchmarks/<chip>/<package>/<task>.md  # per-package test report
├── runtime/{common,cpp*,python}/          # Python and C++ samples, shared headers
├── evaluator/                             # benchmark and accuracy instructions
├── test_data/                             # sample inputs and reference outputs
└── tools/                                 # zoo.py, verify / run / benchmark scripts, bsnn_bench
```

## Quick start

Requirements on the board: libbsnnrt 0.13.0 with PyBSNN, Python 3 with numpy, opencv-python and PyYAML, and g++ / CMake for the C++ sample.

Check the board installation with `python3 -c "import pybsnn"`. To install PyBSNN, obtain a wheel matching the board image, Python ABI and libbsnnrt from the corresponding SDK release. Copy it to the board. The repository does not include a wheel.

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

Start at the repository root on the board. The C++ demo requires CMake, a C++17 compiler and development files for OpenCV, libbsnnrt and libbsrpc. The build directory uses the chip suffix expected by the launcher. Use `CHIP=a1000` on Kalos or `CHIP=c1200` on Aura.

```bash
# On the board, from the repository root (use --chip a1000 on NX-3 where supported)
CHIP=c1200
python3 tools/zoo.py list
sh tools/verify.sh --chip "$CHIP" fcos-resnet50-det
sh tools/run.sh fcos-resnet50-det --chip "$CHIP"
sh tools/benchmark.sh fcos-resnet50-det --chip "$CHIP"

# Python sample (PyBSNN)
(cd runtime/python && python3 pybsnn_demo.py)

# C++ sample (native build on the board)
cmake -S runtime/cpp -B "runtime/cpp/build-$CHIP" -DCMAKE_BUILD_TYPE=Release
cmake --build "runtime/cpp/build-$CHIP" -j2
(cd runtime/cpp && bash run_demo.sh "$CHIP")
```

To compile the models yourself, see [conversion/README.md](./conversion/README.md).

## License

The code and documentation in this repository are licensed under the MIT License, see [LICENSE](./LICENSE).

The models are derived from the third-party projects and datasets below. Use and redistribution of the compiled models must also follow their licenses:

| Component | Source | License |
|-|-|-|
| Model code and weights | [pytorch/vision (torchvision)](https://github.com/pytorch/vision) | BSD-3-Clause |
| Training data | [COCO 2017](https://cocodataset.org/) | CC BY 4.0 |
