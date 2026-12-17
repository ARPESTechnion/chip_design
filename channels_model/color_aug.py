"""
Train-time colour augmentation for the channel model -- changes applied to
the WHOLE photo the same way, so every colour cluster moves together and the
cluster masks (computed once by MATLAB, cached) stay valid: no re-clustering.
This is the variation between chips and microscopes (substrate shade,
illumination, camera white balance), which the model otherwise never sees.

  1. histogram matching (probability hist_match_p): each RGB channel is
     remapped so its distribution matches a random reference image's -- the
     other training images plus any unlabelled reference folders (e.g. a
     new chip's photos), whose colours, not labels, are used. All are the
     posterized images the model sees (resize.posterize).
  2. global jitter: per-channel gain and offset, then a gamma curve.

Changes that differ from place to place (local jitter, synthetic lighting
gradients) are deliberately NOT used: they would change which pixels belong
to which cluster, making the cached masks wrong.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .matlab_clustering import create_channels_cached
from .resize import model_inputs


def channel_cdfs(rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 -> (3, 256) cumulative distribution per channel."""
    cdfs = np.empty((3, 256), np.float64)
    for c in range(3):
        hist = np.bincount(rgb[..., c].ravel(), minlength=256).astype(np.float64)
        cdfs[c] = np.cumsum(hist) / hist.sum()
    return cdfs


def match_histogram(rgb: np.ndarray, ref_cdfs: np.ndarray) -> np.ndarray:
    """Remap each channel of rgb so its distribution matches ref_cdfs (a
    monotone per-channel lookup table, so cluster membership is kept)."""
    src = channel_cdfs(rgb)
    out = np.empty_like(rgb)
    levels = np.arange(256, dtype=np.float64)
    for c in range(3):
        lut = np.interp(src[c], ref_cdfs[c], levels)
        out[..., c] = np.clip(np.round(lut), 0, 255).astype(np.uint8)[rgb[..., c]]
    return out


def jitter(rgb: np.ndarray, rng: np.random.Generator, gain: float, offset: float,
           gamma: tuple[float, float]) -> np.ndarray:
    """Per-channel gain (1 +- gain) and offset (+- offset levels), then one
    gamma curve for the whole image (gamma drawn log-uniformly)."""
    x = rgb.astype(np.float32)
    x = x * rng.uniform(1 - gain, 1 + gain, size=3).astype(np.float32) \
        + rng.uniform(-offset, offset, size=3).astype(np.float32)
    x = np.clip(x, 0, 255) / 255.0
    g = float(np.exp(rng.uniform(np.log(gamma[0]), np.log(gamma[1]))))
    return np.clip(np.round(255.0 * x ** g), 0, 255).astype(np.uint8)


def load_reference_cdfs(dirs: list[str], config) -> list[np.ndarray]:
    """Per-channel CDFs of every .png/.jpg/.tif in the given folders (not
    recursive), computed from the photo's posterized image (its 8 clusters'
    colours, like the model's input), shrunk like the model's input. The
    clusters come from config.aug_color_reference_cache_dir (grid
    preparation's own cache, so photos already run through the pipeline
    need no MATLAB call). A missing folder is reported and skipped."""
    height, width = config.resize_height, config.resize_width
    cdfs = []
    for d in dirs:
        folder = Path(d)
        if not folder.is_dir():
            print(f"  colour references: folder not found, skipped: {folder}")
            continue
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff'))
        n = 0
        for p in files:
            img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            channels, palette = create_channels_cached(
                p, config.aug_color_reference_cache_dir, n_clusters=config.n_clusters,
                median_win=config.cluster_median_win, expected_shape=img.shape[:2])
            cdfs.append(channel_cdfs(model_inputs(channels, palette, height, width)[0]))
            n += 1
        print(f"  colour references: {n} image(s) from {folder}")
    return cdfs


class ColorAugment:
    """Applies the augmentation to a (H, W, 3) uint8 RGB photo."""

    def __init__(self, config, reference_cdfs: list[np.ndarray], seed: int = 0) -> None:
        self.config = config
        self.refs = reference_cdfs
        self.rng = np.random.default_rng(seed)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        c = self.config
        if self.refs and self.rng.random() < c.aug_hist_match_p:
            rgb = match_histogram(rgb, self.refs[self.rng.integers(len(self.refs))])
        if self.rng.random() < c.aug_color_jitter_p:
            rgb = jitter(rgb, self.rng, c.aug_color_gain, c.aug_color_offset, tuple(c.aug_color_gamma))
        return rgb
