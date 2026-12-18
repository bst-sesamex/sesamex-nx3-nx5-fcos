# FCOS ResNet-50 FPN · `fcos-resnet50-det-c1200`

Object detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `fcos-resnet50-det`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **50.467 ms** (rounds: 50.466, 50.477, 50.467 ms, 20 inferences per round) |
| Equivalent rate | **19.82 FPS** |
| Probe latency | 50.471 ms |
| NPU memory | 359.7 MiB (weights 84.4 MiB, internal 273.1 MiB, I/O 2.2 MiB) |
| Stability | 99 inferences in 5.02 s, 0 failures |
| Model UID | `0xd4ea7075` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `input` | 1x3x640x640 | INT8 | DEFAULT | WHD |
| outputs | 15 tensors | | | |

## Package

Directory `model/c1200/fcos-resnet50-det-c1200/`, compiled from [`conversion/configs/c1200/fcos-resnet50-det-c1200/detect.yaml`](../../../conversion/configs/c1200/fcos-resnet50-det-c1200/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `fcos-resnet50-det.ModelGraph.bin` | 1,984 | `f6bc449e433b22a85e7ed050542dd8e126ed6c428c2bf666e28167013617f046` |
| `fcos-resnet50-det.ModelGraph.bin.txt` | 35,721 | `321399630441609ec70c35842e3ceba097c670eaa880c3afe1574b8eb5ba518d` |
| `fcos-resnet50-det.meta` | 16,362 | `53660a130f192af43c7215f297c842fe146215169f040fd33dedde8ed466fd42` |
| `fcos-resnet50-det.sdag.bin` | 188,672 | `3388d2cbb9ab515a7ef98a7c73e97fd479f24d6ac071c1615b061f53d98318c4` |
| `weights.bin` | 88,465,280 | `c49c28acfc96f0248e6347e345be02859df9976547c864151085f65eb10d07f5` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 fcos-resnet50-det
sh tools/benchmark.sh fcos-resnet50-det --chip c1200
```
