"""
First pipeline step: reconstruct a posterized image from the trained
channels_model's cluster selection, before marker detection ever runs.

Mirrors GDS_Code.m's own Prepare_Polygons() -- S.mp28 = flat gray(64) with
only the operator-selected clusters (S.LiSel) painted back in with their real
measured color -- except the "operator selection" is now the trained ONNX
model's prediction instead of a human clicking channels in the MATLAB GUI.

Reuses channels_model.matlab_clustering.create_channels_cached for the same
clustering every training image used, so an image already seen during
training costs zero MATLAB calls here.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

try:
    from channels_model.matlab_clustering import create_channels_cached
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from channels_model.matlab_clustering import create_channels_cached
from channels_model.resize import MODEL_HEIGHT, MODEL_WIDTH, model_inputs

from flake_detection.config import DetectionConfig


def _background_rgb_for(detection: DetectionConfig) -> tuple[int, int, int]:
    """
    Background fill for unselected-cluster pixels, at THIS dataset's own
    substrate_hsv_range midpoint -- guaranteed to fall inside that range
    regardless of what it is, unlike a single fixed RGB constant shared
    across every dataset (what this function replaced).

    GDS_Code.m's own Prepare_Polygons() uses a literal flat gray(64,64,64)
    here, but that turned out to break this pipeline's marker detection
    empirically: markers.find_top_markers isolates candidates via
    markers._non_substrate_mask, an HSV in-range check tuned for the
    REAL substrate color -- a zero-saturation gray fails that range, so
    the whole reconstructed background reads as "non-substrate" and
    swamps template matching with a uniform foreground (0 crosshair
    candidates found on every test image). A single fixed RGB tuned to
    sit inside ONE dataset's own substrate range (confirmed working for
    flakes/all, TS34001, orange_flakes_tuned's shared H 210-290deg/S
    15.7-100%/V 7.8-62.7% range) was the first fix -- but that's still
    just a fixed constant, and it broke again the same way the moment a
    new dataset (Ta2009) used a genuinely different substrate range
    (H 260-300deg/S 45-75%/V 45-75% -- the old constant's own H=248deg/
    S=31%/V=35% falls outside it on all three axes). Deriving the fill
    from THIS call's own detection.substrate_hsv_range instead makes it
    correct for any dataset by construction, not by coincidence.
    """
    if getattr(detection, 'substrate_color_mode', 'hsv') == 'rgb':
        r = detection.substrate_rgb_range
        return (round((r.r_min + r.r_max) / 2), round((r.g_min + r.g_max) / 2), round((r.b_min + r.b_max) / 2))
    s = detection.substrate_hsv_range
    h_mid = s.h_mid()  # circular: a range wrapping through red has its middle near 0deg
    s_mid = (s.s_min + s.s_max) / 2
    v_mid = (s.v_min + s.v_max) / 2
    hue_cv = max(0, min(179, round(h_mid / 2)))
    sat_cv = max(0, min(255, round(s_mid / 100 * 255)))
    val_cv = max(0, min(255, round(v_mid / 100 * 255)))
    bgr = cv2.cvtColor(np.uint8([[[hue_cv, sat_cv, val_cv]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return (int(bgr[2]), int(bgr[1]), int(bgr[0]))  # RGB, matching canvas_rgb's own channel order

_session = None
_session_path = None


def _get_session(onnx_path: str | Path):
    """Lazily start (once per process, per path) and return the shared
    onnxruntime InferenceSession -- loading the model is not free, and every
    image in a run uses the same one."""
    global _session, _session_path
    onnx_path = str(onnx_path)
    if _session is None or _session_path != onnx_path:
        import onnxruntime
        import torch
        providers = (
            ['CUDAExecutionProvider', 'CPUExecutionProvider']
            if torch.cuda.is_available() else ['CPUExecutionProvider']
        )
        _session = onnxruntime.InferenceSession(onnx_path, providers=providers)
        _session_path = onnx_path
    return _session


@dataclass
class ChannelSelection:
    reconstructed_bgr: np.ndarray     # (H, W, 3) uint8 BGR
    selected_channels: list[int]      # 1-indexed clusters outlined in the CIF: prob > threshold,
                                       # minus patch_dropped_channels, plus flake_kept_channels
    probs: np.ndarray                 # (n_clusters,) float32 raw sigmoid outputs
    channels: np.ndarray              # (H, W, n_clusters) uint8 {0,1} -- source cluster masks
    palette: np.ndarray               # (n_clusters+1, 3) float64 RGB; row 0 unused, rows 1..n
                                       # are each cluster's own real measured color -- see
                                       # polygons.py, which colors each exported polygon by its
                                       # source cluster's entry here rather than a re-measured
                                       # pixel mean.
    flake_kept_channels: list[int] = field(default_factory=list)
    patch_dropped_channels: list[int] = field(default_factory=list)
                                       # clusters the model chose but dropped for having more
                                       # than channels_max_patches patches (speckle)
                                       # clusters below the threshold kept because they
                                       # make up a detected flake (keep_detected_flakes)


def select_and_reconstruct(
    image_bgr: np.ndarray,
    image_path: str | Path,
    config,
    detection: DetectionConfig,
    debug_dir: Path | None = None,
    flake_contours_px: list | None = None,
) -> ChannelSelection:
    """
    Run the trained channels_model on image_path's color clusters and
    reconstruct a posterized image from only the model-selected clusters.

    detection is THIS run's own DetectionConfig (see run.py: already
    loaded once via config.load_detection_config()) -- its
    substrate_hsv_range determines the background fill color for
    unselected-cluster pixels (_background_rgb_for), so the reconstructed
    background is always correctly recognized as substrate by
    markers._non_substrate_mask, whatever this dataset's own substrate
    color happens to be.
    """
    channels, palette = create_channels_cached(
        image_path, config.channels_cache_dir,
        config.channels_n_clusters, config.channels_cluster_median_win,
        expected_shape=image_bgr.shape[:2],
    )

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    session = _get_session(config.channels_model_onnx_path)
    # Shrink to the size the model was trained at, with the same function
    # training used (channels_model/resize.py), so the model sees exactly
    # what it saw in training. The size is read from the ONNX file.
    meta = session.get_modelmeta().custom_metadata_map
    h = int(meta.get('resize_height', MODEL_HEIGHT))
    w = int(meta.get('resize_width', MODEL_WIDTH))
    model_rgb, model_channels = model_inputs(channels, palette, h, w)   # posterized image + masks
    rgb_input = model_rgb.transpose(2, 0, 1)[None].astype(np.float32)
    channels_input = model_channels.transpose(2, 0, 1)[None].astype(np.float32)

    (probs_batch,) = session.run(None, {'rgb': rgb_input, 'channels': channels_input})
    probs = probs_batch[0]

    n_clusters = config.channels_n_clusters
    threshold = config.channels_model_threshold
    if threshold is None:
        threshold = float(meta.get('threshold', 0.5))
    model_selected = [k + 1 for k in range(n_clusters) if probs[k] > threshold]
    # The two rules below change only the CIF outlines (selected_channels).
    # The reconstructed image -- what marker detection and the alignment
    # review see -- stays the model's choice: a cluster added for a flake can
    # be spread over the image, and a speckled cluster dropped here can also
    # hold the marker outlines (JJ0001 LR ID).
    patch_dropped = []
    if config.channels_max_patches is not None:
        patch_dropped = [k for k in model_selected
                         if _count_patches(channels[..., k - 1], config.channels_patch_min_px)
                         > config.channels_max_patches]
    cif_selected = [k for k in model_selected if k not in patch_dropped]
    # a dropped cluster that makes up a detected flake comes back here (exempt)
    flake_kept = _clusters_of_flakes(channels, flake_contours_px, config.channels_keep_flake_min_fraction,
                                     config.channels_keep_flake_min_enrichment,
                                     exclude=cif_selected) if flake_contours_px else []
    selected = sorted(cif_selected + flake_kept)
    patch_dropped = [k for k in patch_dropped if k not in flake_kept]

    canvas_rgb = np.empty_like(rgb)
    canvas_rgb[:] = _background_rgb_for(detection)
    for k in model_selected:
        mask = channels[..., k - 1] > 0
        canvas_rgb[mask] = np.clip(palette[k], 0, 255).astype(np.uint8)

    reconstructed_bgr = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR)

    if debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / f"{Path(image_path).stem}.png"), reconstructed_bgr)

    return ChannelSelection(
        reconstructed_bgr=reconstructed_bgr, selected_channels=selected, probs=probs,
        channels=channels, palette=palette, flake_kept_channels=flake_kept,
        patch_dropped_channels=patch_dropped,
    )


def _count_patches(mask: np.ndarray, min_px: int) -> int:
    """Number of connected patches (8-connected) of at least min_px pixels."""
    _, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    return int((stats[1:, cv2.CC_STAT_AREA] >= min_px).sum())


def _clusters_of_flakes(channels: np.ndarray, contours_px: list, min_fraction: float,
                        min_enrichment: float, exclude: list[int]) -> list[int]:
    """Clusters (1-indexed, not in exclude) that make up part of a detected
    flake: covering at least min_fraction of its area, and concentrated on it
    -- that share at least min_enrichment times the cluster's share of the
    whole image. The second test keeps out the substrate (most of the image,
    but also the edge of every flake outline). The flakes come from
    flake_detection, which the channel model never sees: a flake's own colours
    are kept even when the model scores them low (e.g. a flake colour close to
    the substrate's)."""
    h, w = channels.shape[:2]
    image_share = (channels > 0).reshape(-1, channels.shape[2]).mean(axis=0)
    kept = set()
    for contour in contours_px:
        pts = np.round(np.asarray(contour, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) < 3:
            continue
        x, y, bw, bh = cv2.boundingRect(pts)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
        if x1 <= x0 or y1 <= y0:
            continue
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.drawContours(mask, [pts - [x0, y0]], -1, 1, thickness=cv2.FILLED)
        inside = mask > 0
        area = int(inside.sum())
        if area == 0:
            continue
        crop = channels[y0:y1, x0:x1]
        for k in range(channels.shape[2]):
            if k + 1 in exclude or k + 1 in kept:
                continue
            share = (crop[..., k][inside] > 0).sum() / area
            if share >= min_fraction and share >= min_enrichment * image_share[k]:
                kept.add(k + 1)
    return sorted(kept)
