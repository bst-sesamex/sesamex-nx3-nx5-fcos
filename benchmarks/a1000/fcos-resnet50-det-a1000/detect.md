# FCOS ResNet-50 FPN · `fcos-resnet50-det-a1000`

Object detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `fcos-resnet50-det`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **76.872 ms** (rounds: 76.985, 76.869, 76.872 ms, 20 inferences per round) |
| Equivalent rate | **13.01 FPS** |
| Probe latency | 76.920 ms |
| NPU memory | 359.7 MiB (weights 84.4 MiB, internal 273.1 MiB, I/O 2.2 MiB) |
| Stability | 65 inferences in 5.02 s, 0 failures |
| Model UID | `0x0ed8366a` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x640x640 | INT8 | DEFAULT | WHD |
| outputs | 15 tensors | | | |

## Package

Directory `model/a1000/fcos-resnet50-det-a1000/`, compiled from [`conversion/configs/a1000/fcos-resnet50-det-a1000/detect.yaml`](../../../conversion/configs/a1000/fcos-resnet50-det-a1000/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `fcos-resnet50-det.ModelGraph.bin` | 1,984 | `f6bc449e433b22a85e7ed050542dd8e126ed6c428c2bf666e28167013617f046` |
| `fcos-resnet50-det.ModelGraph.bin.txt` | 35,721 | `321399630441609ec70c35842e3ceba097c670eaa880c3afe1574b8eb5ba518d` |
| `fcos-resnet50-det.meta` | 16,363 | `9dc8dca1ed3bd29c3e686d0c3539d77aa6a1c97215677c967bd7d687345c8489` |
| `fcos-resnet50-det.sdag.bin` | 188,672 | `fa79ca06f4e5046adbebfd56d2ad30b58f5f3c27c12cee2479e184a9ebacfe2a` |
| `weights.bin` | 88,457,600 | `6b57331c9f0983b6915912e565bb37f5ff23241f48c32a95cc7a5264d314569e` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 fcos-resnet50-det
sh tools/benchmark.sh fcos-resnet50-det --chip a1000
```
