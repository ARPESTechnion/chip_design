"""
Single-branch CNN for colour-cluster channel selection: the RGB photo and the
8 cluster masks are stacked into ONE 11-channel input, so colour and mask
meet pixel by pixel in the very first layer, and a RegNetY-400MF trunk
(torchvision, trained from scratch -- no pretrained weights) maps it to 8
multi-label logits, one per cluster ("keep this cluster").

  input  : rgb (N,3,H,W) [0,255] + channels (N,8,H,W) {0,1}, any H, W
           (Preprocess resizes to config.resize_height x resize_width,
           240 x 320 by default)
  trunk  : RegNetY-400MF, stem conv widened 3 -> 11 input channels
  head   : global average pool -> dropout -> Linear(440, 8)
  ~3.9M parameters (~16 MB as float32).

Replaces the earlier dual-branch model (separate RGB and mask branches fused
at 1/4 resolution, ~0.3M parameters), whose cross-validated exact-set
accuracy (12-25%) was no better than always switching on the usual
clusters by brightness rank (~20%).
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import regnet_y_400mf

from .preprocess import IN_CHANNELS, NUM_CHANNELS, Preprocess


class ChannelsModel(nn.Module):
    """
    forward(rgb, channels, channel_perm=None) -> logits (N, 8).

    channel_perm (training only): a per-sample permutation of the 8 masks
    (see train.py) -- reorders which cluster sits in which mask slot, so the
    network must judge each mask by its content, not its position (the
    masks are otherwise always in brightness order). The caller permutes
    the labels the same way. Never used at inference or export.

    Returns raw logits (BCEWithLogitsLoss); ChannelsModelExport adds the
    sigmoid for the deployed ONNX graph.
    """

    def __init__(self, config) -> None:
        super().__init__()
        self.preprocess = Preprocess(
            resize_height=config.resize_height,
            resize_width=config.resize_width,
            normalize_mean=config.normalize_mean,
            normalize_std=config.normalize_std,
        )
        net = regnet_y_400mf(weights=None)
        stem_conv = net.stem[0]
        net.stem[0] = nn.Conv2d(IN_CHANNELS, stem_conv.out_channels, kernel_size=stem_conv.kernel_size,
                                stride=stem_conv.stride, padding=stem_conv.padding, bias=False)
        nn.init.kaiming_normal_(net.stem[0].weight, mode='fan_out', nonlinearity='relu')
        net.fc = nn.Sequential(nn.Dropout(p=config.dropout), nn.Linear(net.fc.in_features, NUM_CHANNELS))
        self.net = net

    def forward(self, rgb: torch.Tensor, channels: torch.Tensor,
                channel_perm: torch.Tensor | None = None) -> torch.Tensor:
        if channel_perm is not None:
            n, c, h, w = channels.shape
            channels = torch.gather(channels, dim=1, index=channel_perm.view(n, c, 1, 1).expand(n, c, h, w))
        return self.net(self.preprocess(rgb, channels))


class ChannelsModelExport(nn.Module):
    """ChannelsModel + a final sigmoid -- the ONNX-export wrapper, so the
    deployed graph outputs [0,1] probabilities directly."""

    def __init__(self, model: ChannelsModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, rgb: torch.Tensor, channels: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(rgb, channels))
