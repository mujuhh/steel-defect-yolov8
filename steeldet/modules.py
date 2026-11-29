"""Custom modules used by the improved YOLOv8n.

- CCA     : Cross Coordinate Attention (channel attention + row/column spatial attention)
- C2f_CCA : YOLOv8 C2f block with a CCA module on its output
- CARAFE  : Content-Aware ReAssembly of FEatures, a learnable 2x upsampler

AIFI (the Transformer encoder layer that replaces SPPF) comes from ultralytics
itself (`ultralytics.nn.modules.transformer.AIFI`), so it is not redefined here.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.block import C2f
from ultralytics.nn.modules.conv import Conv

__all__ = ("CCA", "C2f_CCA", "CARAFE")


class CCA(nn.Module):
    """Cross Coordinate Attention.

    1. Channel attention (SE style): global average pooling -> FC(C, C/16) -> ReLU
       -> FC(C/16, C) -> Sigmoid, then re-weight every channel.
    2. Spatial attention (CBAM style): mean and max over channels -> concat
       -> 7x7 conv -> a single-channel spatial map.
    3. Coordinate decomposition: average the spatial map along the width (one weight
       per row) and along the height (one weight per column), Sigmoid both, and
       multiply them onto the features.
    """

    def __init__(self, channel, reduction=16):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))  # (B,1,H,W) -> (B,1,H,1)
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))  # (B,1,H,W) -> (B,1,1,W)
        self.cv1 = Conv(2, 1, 7, s=1, p=3)  # fuse [mean, max] into one spatial map

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # 1) channel attention
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        x = x * y
        # 2) spatial map from channel-wise mean and max
        mean = torch.mean(x, 1, keepdim=True)
        maxv = torch.max(x, 1, keepdim=True)[0]
        k_sp = self.cv1(torch.cat([mean, maxv], 1))
        # 3) row-wise and column-wise weights
        x_h = self.pool_h(k_sp).sigmoid()
        x_w = self.pool_w(k_sp).sigmoid()
        return x * x_h * x_w


class C2f_CCA(C2f):
    """C2f with CCA applied to its output: ca(cv2(concat(...))).

    The forward pass is shared with ultralytics' C2f, which `steeldet.register`
    patches to call `self.ca` when the attribute exists. This keeps the parameter
    names identical to the original experiment (`*.ca.*`), so its checkpoints load.
    """

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.ca = CCA(c2)


class CARAFE(nn.Module):
    """CARAFE: Content-Aware ReAssembly of FEatures (https://arxiv.org/abs/1905.02188).

    Args:
        c1 (int): input channels.
        c2 (int): output channels.
        kernel_size (int): reassembly kernel size k_up (also used for the encoder).
        up_factor (int): upsampling ratio sigma.
        ratio (int): channel compression ratio, C_m = c1 // ratio.
    """

    def __init__(self, c1, c2, kernel_size=5, up_factor=2, ratio=64):
        super().__init__()
        self.kernel_size = kernel_size
        self.up_factor = up_factor
        # kernel prediction module
        self.down = Conv(c1, c1 // ratio, 1, act=nn.ReLU())  # channel compression
        self.encoder = Conv(
            c1 // ratio, up_factor**2 * kernel_size**2, kernel_size, 1, kernel_size // 2, act=False
        )  # content encoder: predicts sigma^2 * k_up^2 weights per input location
        self.out = Conv(c1, c2, 1)

    def forward(self, x):
        N, C, H, W = x.size()
        k, r = self.kernel_size, self.up_factor

        # ---- kernel prediction ----
        kernel = self.encoder(self.down(x))  # (N, r^2*k^2, H, W)
        kernel = F.pixel_shuffle(kernel, r)  # (N, k^2, rH, rW)
        kernel = F.softmax(kernel, dim=1)  # each kernel sums to 1
        kernel = kernel.unfold(2, r, step=r)  # (N, k^2, H, rW, r)
        kernel = kernel.unfold(3, r, step=r)  # (N, k^2, H, W, r, r)
        kernel = kernel.reshape(N, k**2, H, W, r**2)  # (N, k^2, H, W, r^2)
        kernel = kernel.permute(0, 2, 3, 1, 4)  # (N, H, W, k^2, r^2)

        # ---- content-aware reassembly ----
        x = F.pad(x, pad=(k // 2, k // 2, k // 2, k // 2), mode="constant", value=0)
        x = x.unfold(2, k, step=1)  # (N, C, H, W+k-1, k)
        x = x.unfold(3, k, step=1)  # (N, C, H, W, k, k)
        x = x.reshape(N, C, H, W, -1)  # (N, C, H, W, k^2)
        x = x.permute(0, 2, 3, 1, 4)  # (N, H, W, C, k^2)

        out = torch.matmul(x, kernel)  # (N, H, W, C, r^2)
        out = out.reshape(N, H, W, -1).permute(0, 3, 1, 2)  # (N, C*r^2, H, W)
        out = F.pixel_shuffle(out, r)  # (N, C, rH, rW)
        return self.out(out)
