import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_bn(in_ch, out_ch, kernel_size, stride, padding):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
        nn.BatchNorm2d(out_ch),
    )


def _fuse_bn(conv_bn):
    kernel = conv_bn[0].weight
    bn = conv_bn[1]
    std = (bn.running_var + bn.eps).sqrt()
    scale = (bn.weight / std).reshape(-1, 1, 1, 1)
    bias = bn.bias - bn.running_mean * bn.weight / std
    return kernel * scale, bias


def _pad_to_3x3(kernel, kh, kw):
    if kh == 3 and kw == 3:
        return kernel
    pad_h = (3 - kh) // 2
    pad_w = (3 - kw) // 2
    return F.pad(kernel, [pad_w, pad_w, pad_h, pad_h])


class RepDirectionBlock(nn.Module):
    """Multi-branch directional stem (3x3 + 1x3 + 3x1 + 1x1), fuseable to a single 3x3 conv."""

    def __init__(self, in_channels, out_channels, stride=2, deploy=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.deploy = deploy
        self.nonlinearity = nn.ReLU()

        if deploy:
            self.rbr_reparam = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=True)
        else:
            self.rbr_dense = _conv_bn(in_channels, out_channels, 3, stride, 1)
            self.rbr_horiz = _conv_bn(in_channels, out_channels, (1, 3), stride, (0, 1))
            self.rbr_vert = _conv_bn(in_channels, out_channels, (3, 1), stride, (1, 0))
            self.rbr_1x1 = _conv_bn(in_channels, out_channels, 1, stride, 0)

    def forward(self, x):
        if self.deploy:
            return self.nonlinearity(self.rbr_reparam(x))
        out = self.rbr_dense(x) + self.rbr_horiz(x) + self.rbr_vert(x) + self.rbr_1x1(x)
        return self.nonlinearity(out)

    def get_equivalent_kernel_bias(self):
        k3, b3 = _fuse_bn(self.rbr_dense)
        kh, bh = _fuse_bn(self.rbr_horiz)
        kv, bv = _fuse_bn(self.rbr_vert)
        k1, b1 = _fuse_bn(self.rbr_1x1)
        kernel = k3 + _pad_to_3x3(kh, 1, 3) + _pad_to_3x3(kv, 3, 1) + _pad_to_3x3(k1, 1, 1)
        bias = b3 + bh + bv + b1
        return kernel, bias

    def switch_to_deploy(self):
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rbr_reparam = nn.Conv2d(
            self.in_channels, self.out_channels, 3, stride=self.stride, padding=1, bias=True
        ).to(kernel.device)
        self.rbr_reparam.weight.data = kernel
        self.rbr_reparam.bias.data = bias
        for attr in ('rbr_dense', 'rbr_horiz', 'rbr_vert', 'rbr_1x1'):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deploy = True
