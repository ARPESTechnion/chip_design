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
from flake_detection.detector import _build_target_color_mask  # noqa: E402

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


if __name__ == '__main__':
    unittest.main()
