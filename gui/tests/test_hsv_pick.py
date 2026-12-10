"""The colour picker's HSV range agrees with how the pipeline matches it
(HSVRange.in_range): a picked range contains the picked colours, red wraps
through 0 instead of becoming 0-360, grey pixels don't drag the hue."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('FLAKEFORGE_GUI_SETTINGS', 'GUI_tests')   # never the real GUI's remembered state
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from flake_detection.config import HSVRange  # noqa: E402
from gui.widgets import _region_range  # noqa: E402


def _matches(rr: dict, rgb: np.ndarray) -> np.ndarray:
    """Pipeline mask for RGB pixels (N, 3) under the picked range."""
    return HSVRange(**rr).in_range(np.ascontiguousarray(rgb[:, None, ::-1])).ravel() > 0


class TestHSVPick(unittest.TestCase):
    def test_single_colour_pick_contains_itself(self):
        rng = np.random.default_rng(0)
        for px in rng.integers(0, 256, (5000, 3)).astype(np.uint8):
            rr = _region_range(px[None], 'HSVRange')
            self.assertTrue(_matches(rr, px[None])[0], (px.tolist(), rr))

    def test_region_pick_matches_most_of_region(self):
        rng = np.random.default_rng(1)
        for _ in range(300):
            c = rng.integers(0, 256, 3)
            reg = np.clip(c + rng.integers(-12, 13, (400, 3)), 0, 255).astype(np.uint8)
            frac = _matches(_region_range(reg, 'HSVRange'), reg).mean()
            self.assertGreaterEqual(frac, 0.88, c.tolist())

    def test_red_pick_wraps_through_zero(self):
        red = np.array([[200, 40, 45], [200, 45, 40], [205, 38, 50], [198, 50, 38]] * 100, np.uint8)
        rr = _region_range(red, 'HSVRange')
        self.assertGreater(rr['h_min'], rr['h_max'])            # wraps
        self.assertGreater(rr['h_min'], 340)
        self.assertLess(rr['h_max'], 20)
        self.assertTrue(_matches(rr, red).mean() > 0.9)
        green = np.array([[40, 200, 45]], np.uint8)
        self.assertFalse(_matches(dict(rr, s_min=0, s_max=100, v_min=0, v_max=100), green)[0])

    def test_grey_pixels_do_not_set_hue(self):
        blue = np.array([[60, 90, 200]] * 300 + [[128, 128, 128]] * 100, np.uint8)
        rr = _region_range(blue, 'HSVRange')
        self.assertGreater(rr['h_min'], 200)   # not dragged to 0 by grey's H=0
        self.assertLess(rr['h_max'], 240)

    def test_all_grey_pick_has_full_hue(self):
        grey = np.array([[100, 100, 100], [150, 150, 150]] * 50, np.uint8)
        rr = _region_range(grey, 'HSVRange')
        self.assertEqual((rr['h_min'], rr['h_max']), (0.0, 360.0))
        self.assertTrue(_matches(rr, grey).all())


class TestSampler(unittest.TestCase):
    def test_hover_shows_rgb_and_hsv(self):
        import tempfile
        import cv2
        from PySide6.QtCore import QPointF
        from PySide6.QtWidgets import QApplication
        from gui.widgets import PickFromImageDialog, pixel_hsv
        QApplication.instance() or QApplication([])
        img = np.zeros((20, 40, 3), np.uint8)
        img[:, 20:] = (40, 45, 200)                     # BGR: red on the right half
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'img.png'
            cv2.imwrite(str(p), img)
            d = PickFromImageDialog(None, 'HSVRange', p, HSVRange)
            d.sample(QPointF(30.5, 5.2))
            text = d.sample_label.text()
            self.assertIn('x    30', text)
            self.assertIn('RGB 200,  45,  40', text)
            h, s, v = pixel_hsv(200, 45, 40)
            self.assertIn(f'HSV {h:5.1f}°', text)
            # the sampled HSV, typed in as a one-colour range, matches that pixel
            rr = dict(h_min=h, h_max=h, s_min=s, s_max=s, v_min=v, v_max=v)
            self.assertTrue(_matches(rr, np.array([[200, 45, 40]], np.uint8))[0])
            d.sample(QPointF(-3, 5))
            self.assertIn('outside', d.sample_label.text())


if __name__ == '__main__':
    unittest.main()
