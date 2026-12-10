"""
Several flake colours: extra_rgb_ranges / extra_hsv_ranges are OR-ed with the
main target range of the active color_mode, and configs without them behave
exactly as before.

    venv\\Scripts\\python.exe -m unittest tests.test_target_ranges -v
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from config_io import merge_save  # noqa: E402
from flake_detection.config import DetectionConfig, HSVRange, RGBRange  # noqa: E402
from flake_detection.detector import (  # noqa: E402
    _build_target_color_mask, _build_target_color_masks, _compute_color_fraction)

ORANGE, GREEN, GREY = (0, 128, 255), (0, 200, 0), (128, 128, 128)   # BGR


def _image() -> np.ndarray:
    img = np.zeros((10, 30, 3), np.uint8)
    img[:, :10], img[:, 10:20], img[:, 20:] = ORANGE, GREEN, GREY
    return img


class TestTargetRanges(unittest.TestCase):
    def test_hsv_extra_range_is_ored(self):
        cfg = DetectionConfig(color_mode='hsv', hsv_range=HSVRange(20, 40, 50, 100, 50, 100))
        mask = _build_target_color_mask(_image(), cfg) > 0
        self.assertTrue(mask[:, :10].all())
        self.assertFalse(mask[:, 10:].any())
        cfg.extra_hsv_ranges = [HSVRange(100, 140, 50, 100, 50, 100)]
        mask = _build_target_color_mask(_image(), cfg) > 0
        self.assertTrue(mask[:, :20].all())
        self.assertFalse(mask[:, 20:].any())
        # the RGB extras are ignored in hsv mode
        cfg.extra_hsv_ranges = []
        cfg.extra_rgb_ranges = [RGBRange(0, 50, 150, 255, 0, 50)]
        self.assertFalse((_build_target_color_mask(_image(), cfg) > 0)[:, 10:].any())

    def test_rgb_extra_range_is_ored(self):
        cfg = DetectionConfig(color_mode='rgb', rgb_range=RGBRange(200, 255, 100, 150, 0, 50),
                              extra_rgb_ranges=[RGBRange(100, 150, 100, 150, 100, 150)])
        mask = _build_target_color_mask(_image(), cfg) > 0
        self.assertTrue(mask[:, :10].all())
        self.assertFalse(mask[:, 10:20].any())
        self.assertTrue(mask[:, 20:].all())

    def test_old_configs_unchanged_and_round_trip(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        src = REPO / 'flake_detection' / 'config' / 'TS34001.json'
        self.assertNotIn('extra_hsv_ranges', json.loads(src.read_text()))
        cfg = DetectionConfig.load(src)
        self.assertEqual(cfg.target_ranges(), [cfg.target_range()])
        # merge-save adds the list to a copy; it loads back as range objects
        copy = tmp / 'det.json'
        shutil.copyfile(src, copy)
        extra = [{'h_min': 100.0, 'h_max': 140.0, 's_min': 50.0, 's_max': 100.0, 'v_min': 50.0, 'v_max': 100.0}]
        merge_save(copy, {'extra_hsv_ranges': extra}, validate=DetectionConfig.load)
        back = DetectionConfig.load(copy)
        self.assertEqual(back.extra_hsv_ranges, [HSVRange(**extra[0])])
        out = tmp / 'saved.json'
        back.save(out)
        self.assertEqual(DetectionConfig.load(out), back)


class TestColorFractionMode(unittest.TestCase):
    """A flake half orange, half green, with one range for each colour."""

    def _cfg(self, **kw) -> DetectionConfig:
        return DetectionConfig(color_mode='hsv', hsv_range=HSVRange(20, 40, 50, 100, 50, 100),
                               extra_hsv_ranges=[HSVRange(100, 140, 50, 100, 50, 100)], **kw)

    def _fraction(self, cfg: DetectionConfig) -> float:
        flake = np.zeros((10, 30), np.uint8)
        flake[:, :20] = 255                      # the orange and green columns
        return _compute_color_fraction(flake, _build_target_color_masks(_image(), cfg))[0]

    def test_single_is_default_and_counts_one_range(self):
        self.assertEqual(DetectionConfig().color_fraction_mode, 'single')
        self.assertAlmostEqual(self._fraction(self._cfg()), 0.5)

    def test_combined_counts_all_ranges(self):
        self.assertAlmostEqual(self._fraction(self._cfg(color_fraction_mode='combined')), 1.0)

    def test_one_range_same_either_way(self):
        for mode in ('single', 'combined'):
            cfg = self._cfg(color_fraction_mode=mode)
            cfg.extra_hsv_ranges = []
            self.assertAlmostEqual(self._fraction(cfg), 0.5)

    def test_bad_mode_rejected_on_load(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        copy = tmp / 'det.json'
        data = json.loads((REPO / 'flake_detection' / 'config' / 'TS34001.json').read_text())
        data['color_fraction_mode'] = 'combine'
        copy.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            DetectionConfig.load(copy)


if __name__ == '__main__':
    unittest.main()
