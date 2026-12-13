# coding: utf-8

"""
Conv3d that can run as a single 2D convolution.

PyTorch's MPS backend (Apple Silicon) runs 3D convolutions far slower than 2D ones: in
LivePortrait's dense-motion network they take most of the frame time. A stride-1 3D
convolution is the same as a 2D convolution over (depth window x channels): the kd depth
slices each output slice sees are stacked as extra input channels, and the weight
(O, C, kd, kh, kw) is rearranged to (O, kd*C, kh, kw). The result matches nn.Conv3d up to float
rounding, and the module keeps nn.Conv3d's parameters, so checkpoints load unchanged.

LP_CONV3D=auto (default) uses the 2D form on MPS, =2d always, =native never.
"""

import os

import torch
import torch.nn.functional as F
from torch import nn


def _mode():
    return os.environ.get("LP_CONV3D", "auto").lower()


class Conv3d(nn.Conv3d):
    def _can_use_2d(self, x):
        mode = _mode()
        if mode == "native":
            return False
        if mode != "2d" and x.device.type != "mps":
            return False
        p = self.padding
        return (self.stride == (1, 1, 1) and self.dilation == (1, 1, 1) and self.groups == 1
                and self.padding_mode == "zeros" and isinstance(p, tuple) and len(set(p)) == 1
                and all(k == 2 * p[0] + 1 for k in self.kernel_size))  # output keeps d, h, w

    def forward(self, x):
        if not self._can_use_2d(x):
            return super().forward(x)
        n, c, d, h, w = x.shape
        o, _, kd, kh, kw = self.weight.shape
        pad = self.padding[0]
        if kd == 1:
            cols = x.permute(0, 2, 1, 3, 4).reshape(n * d, c, h, w)
            weight = self.weight.reshape(o, c, kh, kw)
        else:
            # Stack the kd shifted depth windows as channels (kd-major), keeping every tensor at
            # rank <= 5 and using only ops Core ML can convert (no unfold).
            xp = F.pad(x, (0, 0, 0, 0, pad, pad))                                     # pad depth only
            cols = torch.cat([xp[:, :, i:i + d] for i in range(kd)], dim=1)           # (n, kd*c, d, h, w)
            cols = cols.permute(0, 2, 1, 3, 4).reshape(n * d, kd * c, h, w)
            weight = self.weight.permute(0, 2, 1, 3, 4).reshape(o, kd * c, kh, kw)
        out = F.conv2d(cols, weight, self.bias, padding=pad)
        return out.reshape(n, d, o, h, w).permute(0, 2, 1, 3, 4).contiguous()
