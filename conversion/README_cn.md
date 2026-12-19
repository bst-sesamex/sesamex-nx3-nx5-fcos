[English](./README.md) | 简体中文

# FCOS ResNet-50 FPN 模型转换

`model/` 下的模型包由 `configs/` 中的配置经 BSTNNX 8.3.1 工具链（`bstnnx_run`，编译器版本 `8.3.1-de1720ad`）编译得到。训练代码不包含在本仓库中。

## 步骤

1. **浮点模型**：各发布模型包对应的浮点 ONNX 均归档在 `assets/` 下，配置中的 `model_path` 指向对应路径。
2. **校准数据**：校准数据集不随仓库提供，请按目标配置中 `input_data_set_path` 指定路径准备。
3. **编译**　在已安装 BSTNNX 8.3.1 的主机环境中，从仓库根目录执行以下命令。

```bash
cd conversion
bstnnx_run --config configs/c1200/fcos-resnet50-det-c1200/detect.yaml
```

4. **验证产物**　将新生成的模型包保存在独立目录中验证，保留发布包及原始校验值。维护者发布新版本时再一起更新模型、配置、校验清单和测试报告。

## 编译配置

| 平台 | 包目录 | 配置 | 浮点模型（`model_path`） | 随附 | 校准输入 |
|-|-|-|-|-|-|
| NX-3000-D008-M | `fcos-resnet50-det-a1000` | [configs/a1000/fcos-resnet50-det-a1000/detect.yaml](configs/a1000/fcos-resnet50-det-a1000/detect.yaml) | `./assets/fcos-resnet50-det/fcos-resnet50-det.onnx` | 是 | `./calibration_npy/fcos-resnet50-det` |
| NX-5000-D016-M | `fcos-resnet50-det-c1200` | [configs/c1200/fcos-resnet50-det-c1200/detect.yaml](configs/c1200/fcos-resnet50-det-c1200/detect.yaml) | `./assets/fcos-resnet50-det/fcos-resnet50-det.onnx` | 是 | `./calibration_npy/fcos-resnet50-det` |
