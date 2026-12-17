"""Keep-detected-flakes rule (grid_preperation.channel_selection) and the
skipped polygon score when min_flake_score is 0 (grid_preperation.polygons)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grid_preperation.channel_selection import _clusters_of_flakes, _count_patches  # noqa: E402


def _channels():
    """100x100 image, 3 clusters: 1 = substrate (everything else),
    2 = the flake's colour (a 20x20 square), 3 = specks elsewhere."""
    ch = np.zeros((100, 100, 3), np.uint8)
    ch[..., 0] = 1
    ch[40:60, 40:60, 0] = 0
    ch[40:60, 40:60, 1] = 1
    ch[0:5, 0:5, 0] = 0
    ch[0:5, 0:5, 2] = 1
    return ch


# a detected flake outline a little larger than the square: it includes
# some substrate at its edge, like real flake outlines do
FLAKE = [[37, 37], [62, 37], [62, 62], [37, 62]]


class FlakeRuleTest(unittest.TestCase):
    def test_flake_colour_kept_substrate_not(self):
        self.assertEqual(_clusters_of_flakes(_channels(), [FLAKE], 0.05, 3.0, exclude=[]), [2])

    def test_without_concentration_guard_substrate_is_kept(self):
        # the guard is what keeps the substrate out
        self.assertIn(1, _clusters_of_flakes(_channels(), [FLAKE], 0.05, 0.0, exclude=[]))

    def test_already_selected_not_repeated(self):
        self.assertEqual(_clusters_of_flakes(_channels(), [FLAKE], 0.05, 3.0, exclude=[2]), [])

    def test_specks_away_from_flakes_not_kept(self):
        self.assertNotIn(3, _clusters_of_flakes(_channels(), [FLAKE], 0.05, 3.0, exclude=[]))

    def test_flake_outside_image_ignored(self):
        self.assertEqual(_clusters_of_flakes(_channels(), [[[200, 200], [210, 200], [210, 210]]], 0.05, 3.0,
                                             exclude=[]), [])


class PatchCountTest(unittest.TestCase):
    def test_counts_patches_above_min_size(self):
        m = np.zeros((50, 50), np.uint8)
        m[0:2, 0:2] = 1            # 4 px: below the minimum
        m[10:14, 10:14] = 1        # 16 px
        m[30:40, 30:40] = 1        # 100 px
        self.assertEqual(_count_patches(m, 10), 2)
        self.assertEqual(_count_patches(m, 1), 3)


class SkippedScoreTest(unittest.TestCase):
    def test_no_score_when_min_flake_score_is_zero(self):
        from flake_detection.config import DetectionConfig
        from grid_preperation.config import CifExportConfig
        from grid_preperation.polygons import extract_polygons

        class Cal:
            def pixel_to_um(self, x, y):
                return (x, y)

        ch = _channels()
        palette = np.array([[0, 0, 0], [150, 100, 200], [220, 200, 120], [90, 60, 120]], float)
        image = np.zeros((100, 100, 3), np.uint8)
        config = CifExportConfig(gds_min_area=10, min_flake_score=0.0)
        polys = extract_polygons(image, Cal(), config, DetectionConfig(), ch, palette, [2])
        self.assertEqual(len(polys), 1)
        self.assertIsNone(polys[0].final_score)
        self.assertEqual(polys[0].source_cluster, 2)


if __name__ == '__main__':
    unittest.main()
