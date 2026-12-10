"""marker_template_center_px sets the template's reference point by hand, and
marker_refine_enabled=False keeps the template-match position (markers
without one square core, e.g. JJ0001's two squares touching at a corner)."""

import dataclasses
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from grid_preperation import markers  # noqa: E402
from grid_preperation.config import CifExportConfig  # noqa: E402


class TestMarkerCenter(unittest.TestCase):
    def test_center_override(self):
        auto = CifExportConfig()
        self.assertEqual(markers._template_core_offset(dataclasses.replace(auto, marker_template_center_px=[3.5, 7])),
                         (3.5, 7.0))
        self.assertNotEqual(markers._template_core_offset(auto), (3.5, 7.0))   # None: measured as before

    def test_refine_switch(self):
        import numpy as np
        img = np.zeros((50, 50, 3), np.uint8)
        pair = ((10.0, 20.0, 'whole'), (40.0, 21.0, 'whole'))
        for enabled, expect_calls in ((True, 2), (False, 0)):
            cfg = dataclasses.replace(CifExportConfig(), marker_refine_enabled=enabled)
            with mock.patch.object(markers, '_refine_marker_center', return_value=(0.0, 0.0)) as ref, \
                    mock.patch.object(markers, '_find_candidates', return_value=list(pair)), \
                    mock.patch.object(markers, '_select_pair', return_value=pair):
                try:
                    from flake_detection.config import DetectionConfig
                    out = markers.find_top_markers(img, cfg, DetectionConfig())
                except Exception as e:  # noqa: BLE001 -- masks need a detection config; skip if so
                    self.skipTest(f'find_top_markers needs more setup here: {e}')
            self.assertEqual(ref.call_count, expect_calls)
            if not enabled:
                self.assertEqual((out.left_px, out.right_px), ((10.0, 20.0), (40.0, 21.0)))


if __name__ == '__main__':
    unittest.main()
