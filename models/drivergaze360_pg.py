"""DriverGaze360-PG with a shared decoder, Gated-OG and panoramic convolutions.

The non-panoramic, ungated configuration accepts baseline state dicts directly.
"""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .drivergaze360_net import VideoSwinBackbone


class PanoConv3d(nn.Module):
    """3D convolution with horizontal (360-deg width) circular padding and vertical zero padding.

    Wrapping Conv3d adds no parameters. Its checkpoint keys contain an extra .conv component.
    """

    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=(0, 1, 1), bias=False):
        super().__init__()
        self.pad_t, self.pad_h, self.pad_w = padding
        # Keep standard Conv3d with width padding=0; apply circular pad on width manually
        self.conv = nn.Conv3d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=(self.pad_t, self.pad_h, 0),
            bias=bias,
        )

    def forward(self, x):
        if self.pad_w > 0:
            # F.pad pads last dims first: (W_left, W_right, H_top, H_bot, T_front, T_back)
            x = F.pad(x, (self.pad_w, self.pad_w, 0, 0, 0, 0), mode="circular")
        return self.conv(x)


def make_conv3d(in_ch, out_ch, kernel_size, stride=1, padding=(0, 1, 1), bias=False, pano=False):
    if pano and padding[2] > 0:
        return PanoConv3d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=bias)
    return nn.Conv3d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)


class GatedObjectGuidance(nn.Module):
    """Zero-initialized spatial gated cross-task refinement from segmentation features to saliency features.

    g = sigmoid(Conv1x1([f_sal, f_seg])) in (0, 1)^{B x C x H x W}
    f_sal_refined = f_sal + g * ZeroConv1x1(f_seg)
    """

    def __init__(self, channels: int = 32):
        super().__init__()
        self.gate_conv = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True)
        self.proj_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        # Zero-init projection so step 0 is strictly identical to base network
        nn.init.zeros_(self.proj_conv.weight)
        nn.init.zeros_(self.proj_conv.bias)

    def forward(self, f_sal: torch.Tensor, f_seg: torch.Tensor):
        gate = torch.sigmoid(self.gate_conv(torch.cat([f_sal, f_seg], dim=1)))
        refined = f_sal + gate * self.proj_conv(f_seg)
        return refined, gate


class DecoderSwinPG(nn.Module):
    def __init__(self, num_layers=4, heads=("sal", "ss"), num_classes=7, pano_conv=False, gated_og=False):
        super().__init__()
        self.heads = list(heads)
        self.num_classes = num_classes
        self.pano_conv = pano_conv
        self.gated_og = gated_og and ("sal" in self.heads and "ss" in self.heads)

        self.upsampling = nn.Upsample(scale_factor=(1, 2, 2), mode="trilinear", align_corners=False)

        self.convtsp1 = nn.Sequential(
            make_conv3d(
                768, 384, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1), bias=False, pano=pano_conv
            ),
            nn.ReLU(),
            self.upsampling,
        )
        k2 = 1 if num_layers == 1 else 3
        self.convtsp2 = nn.Sequential(
            make_conv3d(
                384,
                192,
                kernel_size=(k2, 3, 3),
                stride=(k2, 1, 1),
                padding=(0, 1, 1),
                bias=False,
                pano=pano_conv,
            ),
            nn.ReLU(),
            self.upsampling,
        )
        k3 = 1 if num_layers < 4 else 5
        self.convtsp3 = nn.Sequential(
            make_conv3d(
                192,
                96,
                kernel_size=(k3, 3, 3),
                stride=(k3, 1, 1),
                padding=(0, 1, 1),
                bias=False,
                pano=pano_conv,
            ),
            nn.ReLU(),
            self.upsampling,
        )

        if "sal" in self.heads:
            self.sal_head = self._setup_head(num_layers, 1, nn.Sigmoid, pano=pano_conv)
        if "ss" in self.heads:
            self.ss_head = self._setup_head(num_layers, num_classes, nn.Identity, pano=pano_conv)
        if self.gated_og:
            self.gated_og_mod = GatedObjectGuidance(channels=32)

    def _setup_head(self, num_layers, out_channels, activation, pano=False):
        k = 1 if num_layers < 3 else 5
        layers = [
            (
                "conv3_1",
                make_conv3d(
                    96, 64, kernel_size=(k, 3, 3), stride=(k, 1, 1), padding=(0, 1, 1), bias=False, pano=pano
                ),
            ),
            ("relu_1", nn.ReLU()),
            ("up_1", self.upsampling),
            (
                "conv3_2",
                make_conv3d(
                    64, 32, kernel_size=(1, 3, 3), stride=(2, 1, 1), padding=(0, 1, 1), bias=False, pano=pano
                ),
            ),
            ("relu_2", nn.ReLU()),
            ("up_2", self.upsampling),
            (
                "conv3_3",
                nn.Conv3d(
                    32,
                    out_channels,
                    kernel_size=(1, 1, 1),
                    stride=(2 if num_layers == 1 else 1, 1, 1),
                    bias=True,
                ),
            ),
            ("acc", activation()),
        ]
        return nn.Sequential(OrderedDict(layers))

    def _run_head_features(self, head_seq: nn.Sequential, z: torch.Tensor) -> torch.Tensor:
        # Runs conv3_1 -> relu_1 -> up_1 -> conv3_2 -> relu_2 -> up_2, returning (B, 32, 1, H, W)
        x = head_seq.conv3_1(z)
        x = head_seq.relu_1(x)
        x = head_seq.up_1(x)
        x = head_seq.conv3_2(x)
        x = head_seq.relu_2(x)
        x = head_seq.up_2(x)
        return x

    def forward_shared(self, y, return_gate: bool = False):
        # Single shared decoder trunk pass (eliminates original duplicate computation)
        z = self.convtsp1(y[0])
        z = torch.cat((z, y[1]), dim=2)
        z = self.convtsp2(z)
        z = torch.cat((z, y[2]), dim=2)
        z = self.convtsp3(z)
        z = torch.cat((z, y[3]), dim=2)

        out = {}
        if self.gated_og:
            f_sal = self._run_head_features(self.sal_head, z)  # (B, 32, 1, H, W)
            f_seg = self._run_head_features(self.ss_head, z)  # (B, 32, 1, H, W)
            f_sal_2d, gate = self.gated_og_mod(f_sal.squeeze(2), f_seg.squeeze(2))
            sal_out = self.sal_head.acc(self.sal_head.conv3_3(f_sal_2d.unsqueeze(2)))
            ss_out = self.ss_head.acc(self.ss_head.conv3_3(f_seg))
            out["sal"] = sal_out.squeeze(2)
            out["ss"] = ss_out.squeeze(2)
            if return_gate:
                out["gate"] = gate.mean(dim=1, keepdim=True)
        else:
            if "sal" in self.heads:
                out["sal"] = self.sal_head(z).squeeze(2)
            if "ss" in self.heads:
                out["ss"] = self.ss_head(z).squeeze(2)
        return out


class DriverGaze360PG(nn.Module):
    def __init__(self, heads=("sal", "ss"), pretrained=True, pano_conv=False, gated_og=False):
        super().__init__()
        self.backbone = VideoSwinBackbone(pretrained=pretrained)
        self.decoder = DecoderSwinPG(heads=heads, num_classes=7, pano_conv=pano_conv, gated_og=gated_og)

    def forward(self, x, return_gate: bool = False):
        x = x.permute(0, 2, 1, 3, 4)  # B C T H W
        b_out = self.backbone(x)
        return self.decoder.forward_shared(b_out, return_gate=return_gate)
