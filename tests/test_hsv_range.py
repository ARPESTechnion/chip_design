"""
HSVRange: common scale (H 0-360, S/V 0-100) -> OpenCV scale, and hue ranges
that wrap through red (h_min > h_max).

    venv\\Scripts\\python.exe -m unittest tests.test_hsv_range -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from flake_detection.config import HSVRange  # noqa: E402


def _bgr_of_hue(deg: float) -> np.ndarray:
    """A 1x1 BGR image, fully saturated and bright, at hue deg."""
    return cv2.cvtColor(np.uint8([[[round(deg / 2) % 180, 255, 255]]]), cv2.COLOR_HSV2BGR)


class TestHSVRange(unittest.TestCase):
    def test_full_range_matches_every_colour(self):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (50, 50, 3)).astype(np.uint8)
        self.assertTrue((HSVRange().in_range(img) > 0).all())

    def test_wrapping_range_is_red_only(self):
        red = HSVRange(340, 20, 50, 100, 50, 100)
        for deg in (340, 350, 0, 10, 20):
            self.assertTrue(red.in_range(_bgr_of_hue(deg))[0, 0], deg)
        for deg in (30, 60, 120, 240, 330):
            self.assertFalse(red.in_range(_bgr_of_hue(deg))[0, 0], deg)

    def test_non_wrapping_range_unchanged(self):
        r = HSVRange(20, 340, 50, 100, 50, 100)   # everything except red
        self.assertFalse(r.in_range(_bgr_of_hue(0))[0, 0])
        self.assertTrue(r.in_range(_bgr_of_hue(180))[0, 0])

    def test_wrapping_range_still_applies_s_and_v(self):
        red = HSVRange(340, 20, 50, 100, 50, 100)
        grey_red = cv2.cvtColor(np.uint8([[[0, 60, 255]]]), cv2.COLOR_HSV2BGR)   # S 24%
        self.assertFalse(red.in_range(grey_red)[0, 0])

    def test_h_mid_is_circular(self):
        self.assertAlmostEqual(HSVRange(200, 300).h_mid(), 250)
        self.assertAlmostEqual(HSVRange(340, 20).h_mid(), 0)
        self.assertAlmostEqual(HSVRange(350, 30).h_mid(), 10)


if __name__ == '__main__':
    unittest.main()
