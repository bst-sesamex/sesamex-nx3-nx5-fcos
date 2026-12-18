"""Export torchvision fcos_resnet50_fpn (COCO_V1) to a static, NPU-friendly ONNX (v4).

Exact rewrites (no weight change, outputs equal to the torchvision head):
1. GroupNorm(32, C) -> GlobalAveragePool + block-diagonal 1x1 Conv (group mean), eps folded into the
   variance conv bias, gamma / sqrt(var + eps) as one Div. (C1200 EDP InstanceNormalization fails the
   H*W*C/group <= 22*1024 assert on P3 and its emulated result did not match float on P4..P7.)
2. The cls tower and the reg tower (same input, 4 x conv3x3+GN+ReLU each) run as one 512-channel tower:
   first conv = both 256->256 convs concatenated (256->512), next convs = Conv group=2,
   GN = 64 groups over 512 channels (groups never cross the two halves). cls_logits reads the first
   half, bbox_reg / bbox_ctrness the second half (Slice-free: 512-input convs with zero weights on the
   other half). This halves the number of GroupNorms (40 -> 20) to stay under the 256-DAG limit.
Usage: python3 fcos_resnet50_export.py fcos_resnet50_fpn_coco-99b0c9b7.pth fcos-resnet50-det.onnx
"""
import sys

import torch
import torch.nn as nn
from torchvision.models.detection import fcos_resnet50_fpn

SIZE = 640


def block_mean_conv(channels, group_size, bias=0.0):
    conv = nn.Conv2d(channels, channels, 1, bias=True)
    with torch.no_grad():
        conv.weight.zero_()
        for g in range(channels // group_size):
            s = slice(g * group_size, (g + 1) * group_size)
            conv.weight[s, s, 0, 0] = 1.0 / group_size
        conv.bias.fill_(bias)
    return conv


class MergedGN(nn.Module):
    def __init__(self, gn_a, gn_b):
        super().__init__()
        c = gn_a.num_channels
        k = c // gn_a.num_groups
        assert gn_a.eps == gn_b.eps and gn_a.num_groups == gn_b.num_groups
        self.mean = block_mean_conv(2 * c, k)
        self.var = block_mean_conv(2 * c, k, gn_a.eps)  # mean(d*d) + eps
        self.register_buffer("gamma", torch.cat([gn_a.weight, gn_b.weight]).view(1, -1, 1, 1).detach().clone())
        self.register_buffer("beta", torch.cat([gn_a.bias, gn_b.bias]).view(1, -1, 1, 1).detach().clone())

    def forward(self, x):
        gap = nn.functional.adaptive_avg_pool2d
        d = x - self.mean(gap(x, 1))
        a = self.gamma / torch.sqrt(self.var(gap(d * d, 1)))
        return d * a + self.beta


def merged_tower(cls_tower, reg_tower):
    cl, rg = list(cls_tower), list(reg_tower)
    layers = []
    for i in range(0, len(cl), 3):
        ca, ra = cl[i], rg[i]
        if i == 0:
            conv = nn.Conv2d(256, 512, 3, padding=1)
            with torch.no_grad():
                conv.weight.copy_(torch.cat([ca.weight, ra.weight]))
                conv.bias.copy_(torch.cat([ca.bias, ra.bias]))
        else:
            conv = nn.Conv2d(512, 512, 3, padding=1, groups=2)
            with torch.no_grad():
                conv.weight.copy_(torch.cat([ca.weight, ra.weight]))
                conv.bias.copy_(torch.cat([ca.bias, ra.bias]))
        layers += [conv, MergedGN(cl[i + 1], rg[i + 1]), nn.ReLU()]
    return nn.Sequential(*layers)


def half_conv(src, first_half):
    conv = nn.Conv2d(512, src.out_channels, 3, padding=1)
    with torch.no_grad():
        conv.weight.zero_()
        if first_half:
            conv.weight[:, :256] = src.weight
        else:
            conv.weight[:, 256:] = src.weight
        conv.bias.copy_(src.bias)
    return conv


class FCOSRaw(nn.Module):
    def __init__(self, model):
        super().__init__()
        ch, rh = model.head.classification_head, model.head.regression_head
        self.backbone = model.backbone
        self.tower = merged_tower(ch.conv, rh.conv)
        self.cls = half_conv(ch.cls_logits, True)
        self.reg = half_conv(rh.bbox_reg, False)
        self.ctr = half_conv(rh.bbox_ctrness, False)

    def forward(self, x):
        out = []
        for feat in self.backbone(x).values():  # P3..P7
            t = self.tower(feat)
            out += [self.cls(t), torch.relu(self.reg(t)), self.ctr(t)]
        return tuple(out)


def main():
    weights, out_path = sys.argv[1:3]
    model = fcos_resnet50_fpn(weights=None, weights_backbone=None, num_classes=91)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    names = ["%s%d" % (k, i) for i in range(3, 8) for k in ("cls", "reg", "ctr")]
    with torch.no_grad():
        torch.onnx.export(FCOSRaw(model).eval(), torch.randn(1, 3, SIZE, SIZE), out_path, opset_version=17,
                          input_names=["input"], output_names=names, dynamo=False)
    print("saved", out_path)


if __name__ == "__main__":
    main()
