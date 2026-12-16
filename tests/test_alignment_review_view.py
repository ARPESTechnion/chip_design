"""grid_preperation.ui alignment review: the original / reconstructed view toggle."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tkinter as tk  # noqa: E402

from grid_preperation.markers import MarkerPair, MarkerStageResult  # noqa: E402
from grid_preperation.ui import AlignmentReviewUI  # noqa: E402


def _tk_root():
    try:
        root = tk.Tk()
    except tk.TclError:
        return None
    root.withdraw()
    return root


class TestViewToggle(unittest.TestCase):
    def setUp(self):
        self.root = _tk_root()
        if self.root is None:
            self.skipTest('no display for Tk')
        self.tmp = tempfile.TemporaryDirectory()
        folder = Path(self.tmp.name) / 'תמונות'          # non-ASCII, like some share paths
        folder.mkdir()
        self.photo = np.zeros((60, 80, 3), np.uint8)
        self.photo[:] = (10, 200, 30)
        ok, buf = cv2.imencode('.png', self.photo)
        self.assertTrue(ok)
        (folder / 'AB.png').write_bytes(buf.tobytes())
        recon = np.full((60, 80, 3), 128, np.uint8)
        stage = MarkerStageResult(
            img_path=folder / 'AB.png', chan_sel=SimpleNamespace(reconstructed_bgr=recon),
            marker_pair=MarkerPair((20.0, 10.0), (60.0, 10.0)), source='auto')
        self.recon = recon
        self.ui = AlignmentReviewUI(self.root, [stage], Path(self.tmp.name) / 'overrides', 200.0)

    def tearDown(self):
        if getattr(self, 'root', None) is not None:
            self.root.destroy()
        if hasattr(self, 'tmp'):
            self.tmp.cleanup()

    def test_toggle_switches_image_and_back(self):
        self.assertIs(self.ui._view_bgr(), self.recon)
        self.assertIn('Show Original', self.ui.view_btn.cget('text'))
        self.ui._toggle_view()
        shown = self.ui._view_bgr()
        self.assertTrue(np.array_equal(shown, self.photo))
        self.assertIn('original image', self.ui.title_label.cget('text'))
        self.assertIn('Show Reconstructed', self.ui.view_btn.cget('text'))
        self.ui._toggle_view()
        self.assertIs(self.ui._view_bgr(), self.recon)

    def test_unreadable_original_falls_back(self):
        self.ui.stages[0].img_path.unlink()
        self.ui._original_cache = None
        self.ui._toggle_view()
        self.assertIs(self.ui._view_bgr(), self.recon)
        self.assertIn('could not be read', self.ui.title_label.cget('text'))


if __name__ == '__main__':
    unittest.main()
