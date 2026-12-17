"""
The one way the channel model's inputs are shrunk to its working size --
shared by training (dataset.py) and inference (grid_preperation.
channel_selection) so both see identical inputs. Torch-free (cv2 only), so
grid_preperation can import it without pulling in torch.

  channels : nearest-neighbour -- the masks must stay exactly 0/1.
  rgb      : the posterized image, made AFTER the masks are shrunk
             (model_inputs below): every pixel in its cluster's colour, so
             image and masks agree pixel for pixel -- and 65x fewer pixels
             to paint than at full size.

The exported ONNX graph also resizes (bilinear), so a caller that passes
full-size arrays still gets an answer; passing arrays already shrunk here
makes that step a no-op and keeps training and inference identical.
"""
from __future__ import annotations

import cv2
import numpy as np

MODEL_HEIGHT = 240
MODEL_WIDTH = 320
"""Default working size (H, W). The trained model's own size is stored in
the ONNX file's metadata (resize_height / resize_width, see export.py) and
read from there at inference; these are only the training defaults."""


def resize_rgb(rgb: np.ndarray, height: int, width: int) -> np.ndarray:
    """(H, W, 3) uint8 -> (height, width, 3) uint8, area-averaged."""
    if rgb.shape[:2] == (height, width):
        return rgb
    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)


def resize_channels(channels: np.ndarray, height: int, width: int) -> np.ndarray:
    """(H, W, n) {0,1} uint8 -> (height, width, n) {0,1} uint8, nearest."""
    if channels.shape[:2] == (height, width):
        return channels
    out = np.stack([cv2.resize(channels[..., k], (width, height), interpolation=cv2.INTER_NEAREST)
                    for k in range(channels.shape[-1])], axis=-1)
    return out


def model_inputs(channels: np.ndarray, palette: np.ndarray, height: int, width: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    """The model's two inputs from one image's full-size cluster masks and
    palette: (posterized RGB (h, w, 3) uint8, masks (h, w, n) uint8), at
    height x width. Used by training and inference alike."""
    small = resize_channels(channels, height, width)
    return posterize(small, palette), small


def posterize(channels: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """The model's RGB input: every pixel painted with its cluster's measured
    colour (all 8 clusters, before any selection -- the reconstructed image
    with nothing removed). channels (H, W, n) {0,1} uint8, palette (n+1, 3)
    RGB with row 0 unused; a pixel in no cluster gets row 0 (black).
    Returns (H, W, 3) uint8 RGB."""
    colours = np.clip(np.round(np.asarray(palette, dtype=np.float64)), 0, 255).astype(np.uint8)
    out = np.empty(channels.shape[:2] + (3,), np.uint8)
    out[:] = colours[0]
    for k in range(channels.shape[-1]):
        out[channels[..., k] > 0] = colours[k + 1]
    return out
