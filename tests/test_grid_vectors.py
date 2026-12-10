"""The general marker grid: marker = grid_origin_um + col * grid_column_step_um
+ row * grid_row_step_um (CifExportConfig.grid_vectors), and calibration on it."""

import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from grid_preperation.calibration import _placement_um, calibrate  # noqa: E402
from grid_preperation.config import CifExportConfig  # noqa: E402
from grid_preperation.markers import MarkerPair  # noqa: E402

JJ0001_LL = dict(grid_origin_um=[1100, 1100], grid_column_step_um=[200, 0], grid_row_step_um=[0, 200])


class TestGridVectors(unittest.TestCase):
    def test_classic_default_unchanged(self):
        cfg = CifExportConfig(grid_pitch_um=150, placement_x_offset_um=-1000, placement_y_offset_um=900)
        self.assertEqual(cfg.grid_vectors(), ((-1000, 900), (150, 0), (0, -150)))
        for gid, want in (('AA', (-1000, 900)), ('AB', (-850, 900)), ('BA', (-1000, 750)), ('QK', (500, -1500))):
            self.assertEqual(_placement_um(gid, cfg), want)

    def test_rows_going_up(self):
        cfg = CifExportConfig(**JJ0001_LL)
        self.assertEqual(_placement_um('AA', cfg), (1100, 1100))
        self.assertEqual(_placement_um('AO', cfg), (3900, 1100))   # column O: right
        self.assertEqual(_placement_um('OA', cfg), (1100, 3900))   # row O: up
        self.assertEqual(cfg.grid_indices_at(1500, 2300), (6.0, 2.0))

    def test_general_vectors_and_inverse(self):
        cfg = CifExportConfig(grid_origin_um=[10, 20], grid_column_step_um=[150, 30], grid_row_step_um=[-20, 180])
        x, y = cfg.grid_marker_um(3, 7)
        self.assertEqual((x, y), (10 + 7 * 150 - 3 * 20, 20 + 7 * 30 + 3 * 180))
        r, c = cfg.grid_indices_at(x, y)
        self.assertAlmostEqual(r, 3)
        self.assertAlmostEqual(c, 7)

    def test_bad_vectors(self):
        for bad in (dict(grid_row_step_um=[200, 0]), dict(grid_column_step_um=[0, 0]),
                    dict(grid_origin_um=[1, 2, 3])):
            with self.assertRaises(ValueError):
                CifExportConfig(**bad).grid_vectors()
        with tempfile.TemporaryDirectory() as d:   # caught when the file is loaded
            p = Path(d) / 'g.json'
            p.write_text(json.dumps({'grid_row_step_um': [400, 0]}))
            with self.assertRaises(ValueError):
                CifExportConfig.load(p)

    def test_calibration_rows_up(self):
        """Two markers 2085 px apart in a row; a point 388 px below the left
        marker is 37.2 um lower on the chip, whichever way the rows go."""
        cfg = CifExportConfig(**JJ0001_LL)
        pair = MarkerPair(left_px=(246.0, 231.0), right_px=(2331.0, 231.0), direction='col+1')
        cal = calibrate('BC.png', pair, cfg)                       # row B, column C
        self.assertEqual(cal.left_um, (1500, 1300))
        x, y = cal.pixel_to_um(246.0 + 2085 / 2, 231.0 + 388)
        self.assertAlmostEqual(x, 1600, places=6)
        self.assertAlmostEqual(y, 1300 - 388 * 200 / 2085, places=6)
        classic = calibrate('BC.png', pair, dataclasses.replace(cfg, grid_origin_um=None, grid_column_step_um=None,
                                                                grid_row_step_um=None))
        self.assertEqual(classic.left_um, (-2000, 2200))           # BaseGrid's -2400 + 2*200, 2400 - 200


if __name__ == '__main__':
    unittest.main()
