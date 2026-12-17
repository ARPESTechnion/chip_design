"""
Shared, parameter-free preprocessing baked into the model (and so into the
exported ONNX graph): resize to the working size, normalise the RGB, and
stack RGB + the 8 cluster masks into one 11-channel tensor.

The resize here is a safety net: callers are expected to pass inputs
already shrunk by channels_model.resize (area-averaged RGB, nearest masks),
which training does and grid_preperation.channel_selection does, making
this resize a no-op. A caller passing full-size arrays still gets a valid
answer (plain bilinear: antialiased resize has no ONNX mapping in torch 2.6).

Colour-cluster channel creation is NOT part of this module -- it is a real
MATLAB call (see matlab_clustering.py), done by the caller, and every caller
must compute the 8 clusters the same way (n_clusters=8, median_win=5).

NUM_CHANNELS = 8 matches config.n_clusters and the label files' 1-indexed
convention (label k -> channel k-1 here, 0-indexed).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

NUM_CHANNELS = 8
IN_CHANNELS = 3 + NUM_CHANNELS


class Preprocess(nn.Module):
    """
    rgb      : (N, 3, H, W) float32 RGB in [0, 255].
    channels : (N, 8, H, W) float32 {0, 1} cluster masks.
    H, W may be any size. Returns (N, 11, resize_height, resize_width):
    normalised RGB in channels 0-2, the masks in 3-10.
    """

    def __init__(self, resize_height: int, resize_width: int,
                 normalize_mean: float, normalize_std: float) -> None:
        super().__init__()
        self.resize_height = resize_height
        self.resize_width = resize_width
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std

    def forward(self, rgb: torch.Tensor, channels: torch.Tensor) -> torch.Tensor:
        size = (self.resize_height, self.resize_width)
        rgb = F.interpolate(rgb, size=size, mode='bilinear', align_corners=False)
        channels = F.interpolate(channels, size=size, mode='nearest')
        rgb = (rgb / 255.0 - self.normalize_mean) / self.normalize_std
        return torch.cat([rgb, channels], dim=1)
