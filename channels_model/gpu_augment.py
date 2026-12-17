"""
Geometric + noise augmentation on a whole batch, on the training device
(GPU when available). Doing it per sample on the CPU (torchvision v2,
num_workers=0) cost ~7 ms per sample and left the GPU waiting; here it is a
few batched tensor ops.

  flips    : horizontal (aug_hflip_p) / vertical (aug_vflip_p), per sample
  rotation : uniform in +- aug_rotate_degrees, per sample, nearest-
             neighbour (the masks stay 0/1, the posterized image keeps its
             exact colours); uncovered corners get aug_rotate_fill in the
             image and 0 ("no cluster") in the masks
  noise    : Gaussian, aug_gaussian_noise_std x 255, image only

The image and its masks get the same flip and rotation, so they stay aligned.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def augment_batch(rgb: torch.Tensor, channels: torch.Tensor, config) -> tuple[torch.Tensor, torch.Tensor]:
    """rgb (N,3,H,W) float [0,255], channels (N,8,H,W) float {0,1}, same device."""
    n, _, h, w = rgb.shape
    dev = rgb.device
    x = torch.cat([rgb, channels], dim=1)

    for p, dim in ((config.aug_hflip_p, 3), (config.aug_vflip_p, 2)):
        if p > 0:
            flip = torch.rand(n, device=dev) < p
            if flip.any():
                x[flip] = x[flip].flip(dim)

    if config.aug_rotate_degrees > 0:
        a = (torch.rand(n, device=dev) * 2 - 1) * math.radians(config.aug_rotate_degrees)
        cos, sin = torch.cos(a), torch.sin(a)
        # rotation in pixel space, written in affine_grid's normalised coords
        # (x spans W, y spans H, so the off-diagonal terms carry the aspect)
        theta = torch.zeros(n, 2, 3, device=dev, dtype=x.dtype)
        theta[:, 0, 0], theta[:, 0, 1] = cos, -sin * h / w
        theta[:, 1, 0], theta[:, 1, 1] = sin * w / h, cos
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode='nearest', padding_mode='zeros', align_corners=False)
        covered = F.grid_sample(torch.ones(n, 1, h, w, device=dev, dtype=x.dtype), grid,
                                mode='nearest', padding_mode='zeros', align_corners=False)
        x[:, :3] = x[:, :3] * covered + config.aug_rotate_fill * (1 - covered)

    rgb, channels = x[:, :3], x[:, 3:]
    if config.aug_gaussian_noise_std > 0:
        rgb = (rgb + torch.randn_like(rgb) * (config.aug_gaussian_noise_std * 255.0)).clamp(0, 255).round()
    return rgb.contiguous(), channels.contiguous()
