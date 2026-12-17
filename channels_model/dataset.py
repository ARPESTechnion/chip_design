"""
Dataset for the color-cluster channel-selection model.

images_dir/<stem>.png <-> labels_dir/<stem>.txt (newline-separated channel
numbers 1-8 that are "on" for that image -- see matlab_clustering.py for
what a "channel" actually is: one of 8 color clusters from MATLAB's real
rgb2ind-based quantization, 1-indexed ascending by cluster RGB value).

Source images on disk are ordinary color PNGs. This Dataset decodes each to
RGB and, via matlab_clustering.create_channels_cached, computes its 8
binary cluster-channel maps (cached to disk -- MATLAB round-trips are not
free) BEFORE augmentation, so augmentation operates on the same RGB image
and channel maps the model actually consumes.

Each image and its masks are shrunk once, when decoded, to
config.resize_height x resize_width by channels_model/resize.py -- the same
function grid_preperation.channel_selection uses at inference, so the model
sees identical inputs in training and in use -- and only the shrunk arrays
are kept in memory (full-size images would need tens of GB for the whole
set). The model's own Preprocess resize is then a no-op.

Flips, rotation and noise are applied per batch on the training device
(gpu_augment.py), keeping image and masks aligned. Colour augmentation (color_aug.py) changes the whole photo
the same way -- histogram matching to another photo's palette, global gain/
offset/gamma -- which moves every cluster together, so the cached masks stay
valid and nothing is re-clustered.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from .color_aug import ColorAugment, channel_cdfs, load_reference_cdfs
from .matlab_clustering import create_channels_cached
from .preprocess import NUM_CHANNELS
from .resize import model_inputs

SUPPORTED_EXTENSIONS = {'.png'}


def parse_label_file(path: str | Path) -> torch.Tensor:
    """
    Parse a label .txt (one channel number 1-8 per line) into an 8-d
    multi-hot float tensor. Raises ValueError naming the offending file on
    any malformed/out-of-range line -- bad label data should fail loudly,
    not silently produce a wrong vector.
    """
    vec = torch.zeros(NUM_CHANNELS, dtype=torch.float32)
    with open(path) as f:
        lines = [line.strip() for line in f if line.strip()]
    for line in lines:
        try:
            channel = int(line)
        except ValueError as e:
            raise ValueError(f"{path}: non-integer label line {line!r}") from e
        if not (1 <= channel <= NUM_CHANNELS):
            raise ValueError(f"{path}: label {channel} out of range [1, {NUM_CHANNELS}]")
        vec[channel - 1] = 1.0
    return vec


def _find_pairs(images_dir: Path, labels_dir: Path) -> list[tuple[Path, Path]]:
    """
    Match every images_dir/*.png with labels_dir/<stem>.txt. Images or label
    files without a counterpart are skipped (warned, not fatal) -- a
    hand-built dataset is prone to a stray unlabeled image or an orphaned
    label file, and that shouldn't crash the whole run.
    """
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    image_stems = {p.stem for p in image_paths}
    pairs = []
    skipped = 0
    for img_path in image_paths:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            print(f"  skipping {img_path.name}: no matching label file {label_path.name}")
            skipped += 1
            continue
        pairs.append((img_path, label_path))

    orphan_labels = {p.stem for p in labels_dir.glob('*.txt')} - image_stems
    for stem in sorted(orphan_labels):
        print(f"  skipping label {stem}.txt: no matching image")
        skipped += 1

    if skipped:
        print(f"Dataset: {len(pairs)} paired sample(s), {skipped} skipped (missing counterpart).")
    return pairs


def _filter_valid_labels(pairs: list[tuple[Path, Path]]) -> list[tuple[Path, Path]]:
    """
    Validate every label file up front (rather than letting a malformed one
    crash training later, deep inside some arbitrary fold/epoch) -- skip and
    warn on any file parse_label_file rejects, printing every offender in
    one pass so a hand-built dataset's bad files are all visible at once.
    """
    valid = []
    skipped = 0
    for img_path, label_path in pairs:
        try:
            parse_label_file(label_path)
        except ValueError as e:
            print(f"  skipping {img_path.name}: invalid label file ({e})")
            skipped += 1
            continue
        valid.append((img_path, label_path))
    if skipped:
        print(f"Dataset: {len(valid)} valid sample(s), {skipped} skipped (invalid label file).")
    return valid


def build_pairs(images_dir: str | Path, labels_dir: str | Path) -> list[tuple[Path, Path]]:
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"images_dir does not exist: {images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"labels_dir does not exist: {labels_dir}")
    pairs = _find_pairs(images_dir, labels_dir)
    pairs = _filter_valid_labels(pairs)
    if not pairs:
        raise RuntimeError(f"No paired image/label samples found in {images_dir} / {labels_dir}")
    return pairs


class ChannelsDataset(Dataset):
    """
    Args:
        pairs: list of (image_path, label_path) -- shared, in the same
            order, across the augmented/non-augmented view of the same
            underlying data (see build_train_eval_datasets) so KFold Subset
            indices line up between the two views.
        augment: whether to apply train-time augmentation, applied BEFORE
            the model's own Preprocess step.
        config: ChannelsModelConfig (cache_images_in_memory, n_clusters,
            cluster_median_win, channels_cache_dir, the aug_* fields).
        cache: a pre-decoded (rgb, channels) cache to reuse (see
            build_train_eval_datasets) instead of decoding pairs again --
            decoding + clustering real, full-resolution images is not
            cheap, and the augmented/non-augmented views over the same
            pairs would otherwise each redo it independently for no reason.
    """

    def __init__(
        self, pairs: list[tuple[Path, Path]], augment: bool, config,
        cache: list[tuple[np.ndarray, np.ndarray]] | None = None,
        color_augment: ColorAugment | None = None,
    ) -> None:
        self.pairs = pairs
        self.augment = augment
        self.config = config
        self.cache = cache
        self.color_augment = color_augment if augment else None
        if self.cache is None and config.cache_images_in_memory:
            self.cache = [
                self._decode(p, config)
                for p, _ in tqdm(pairs, desc='Decoding images + computing channels', unit='image')
            ]

        # Labels are tiny: parse once. Flips, rotation and noise are applied
        # per batch on the training device (gpu_augment.py), not here.
        self.labels = [parse_label_file(lp) for _, lp in pairs]

    @staticmethod
    def _decode(image_path: Path, config) -> tuple[np.ndarray, np.ndarray]:
        """Compute the 8 colour-cluster masks (cached to disk -- see
        matlab_clustering.py, a real MATLAB call on a cache miss) and the
        posterized image (resize.posterize: each pixel in its cluster's
        colour), both shrunk to the model's working size (resize.py).
        Returns (rgb (h,w,3) uint8, channels (h,w,8) uint8 {0,1})."""
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise FileNotFoundError(f"could not read image {image_path}")
        channels, palette = create_channels_cached(
            image_path, config.channels_cache_dir,
            n_clusters=config.n_clusters, median_win=config.cluster_median_win,
            expected_shape=image_bgr.shape[:2],
        )
        # the model sees the clusters' colours (posterized), not the raw photo
        return model_inputs(channels, palette, config.resize_height, config.resize_width)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_path, label_path = self.pairs[idx]
        if self.cache is not None:
            rgb, channels = self.cache[idx]
        else:
            rgb, channels = self._decode(image_path, self.config)
        if self.color_augment is not None:
            rgb = self.color_augment(rgb)

        rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()            # (3,H,W) uint8
        channels_t = torch.from_numpy(channels).permute(2, 0, 1).contiguous()  # (8,H,W) uint8 {0,1}

        return rgb_t.to(torch.float32), channels_t.to(torch.float32), self.labels[idx]


def build_train_eval_datasets(pairs: list[tuple[Path, Path]], config) -> tuple[ChannelsDataset, ChannelsDataset]:
    """
    Two ChannelsDataset instances over the SAME pairs list (so indices line
    up 1:1 for KFold Subset splitting) -- one with augmentation for
    training, one without for eval, so eval never sees augmented data. The
    (expensive) decode+clustering is done exactly ONCE and shared between
    the two -- each independently doing it would double real MATLAB calls
    for no reason (the disk cache in matlab_clustering already prevents
    re-running MATLAB itself across separate process runs, but this avoids
    even the redundant cache-file reads within a single run).
    """
    cache = None
    if config.cache_images_in_memory:
        cache = [
            ChannelsDataset._decode(p, config)
            for p, _ in tqdm(pairs, desc='Decoding images + computing channels', unit='image')
        ]
    color_augment = None
    if config.augment and (config.aug_hist_match_p > 0 or config.aug_color_jitter_p > 0):
        refs = [channel_cdfs(rgb) for rgb, _ in cache] if cache is not None else []
        refs += load_reference_cdfs(list(config.aug_color_reference_dirs), config)
        color_augment = ColorAugment(config, refs, seed=config.seed)
        print(f"Colour augmentation: {len(refs)} histogram reference(s)")
    train_ds = ChannelsDataset(pairs, augment=config.augment, config=config, cache=cache,
                               color_augment=color_augment)
    eval_ds = ChannelsDataset(pairs, augment=False, config=config, cache=cache)
    return train_ds, eval_ds
