"""
Tests for contact_placement: config loading, single-flake placement, and
whole-chip layout validity for both strategies (greedy and search).

Run from the repo root with the venv Python:

    venv\\Scripts\\python.exe -m unittest discover -s contact_placement/tests -v

The layout tests rerun contact placement on saved grid_preperation outputs
(no MATLAB needed). They look for them in $FLAKEFORGE_TEST_RUNS, else in
<repo>/pipeline_runs_v4; datasets that aren't there are skipped. Only the
small datasets run by default; set FLAKEFORGE_SLOW_TESTS=1 to also run the
large ones (the search takes several minutes each).
"""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

from shapely.geometry import Polygon
from shapely.ops import unary_union

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from contact_placement.cif_export import chip_bounds_from_cif, find_working_template  # noqa: E402
from contact_placement.config import ContactPlacementConfig  # noqa: E402
from contact_placement.geometry import collides, within_bounds  # noqa: E402
from contact_placement.hall import place_hall  # noqa: E402
from contact_placement.layout import _committed_geometry, _load_candidates, place_all  # noqa: E402
from contact_placement.ring import place_ring  # noqa: E402

CONFIG_DIR = REPO / 'contact_placement' / 'config'
RUNS_DIR = Path(os.environ.get('FLAKEFORGE_TEST_RUNS', REPO / 'pipeline_runs_v4'))
SLOW = os.environ.get('FLAKEFORGE_SLOW_TESTS') == '1'

# dataset folder -> (contact config, is it fast enough for the default run)
DATASETS = {
    'TaS2005': ('TaS2005.json', True),
    'TS34001': ('TS34001.json', True),
    'TaS2009': ('Ta2009.json', False),
    'TaS2011': ('TaS2011.json', False),
    'TaS2010': ('example_config.json', False),
}

EPS = 1e-6


def _rect(cx: float, cy: float, length: float, width: float) -> list[tuple[float, float]]:
    return [(cx - length / 2, cy - width / 2), (cx + length / 2, cy - width / 2),
            (cx + length / 2, cy + width / 2), (cx - length / 2, cy + width / 2)]


def _empty() -> Polygon:
    return Polygon()


class TestConfigs(unittest.TestCase):
    def test_every_config_loads(self):
        files = sorted(CONFIG_DIR.glob('*.json'))
        self.assertTrue(files)
        for path in files:
            with self.subTest(config=path.name):
                cfg = ContactPlacementConfig.load(path)
                self.assertIn(cfg.search.strategy, ('search', 'greedy'))
                self.assertIn(cfg.search.objective, ('count', 'score', 'weighted', 'heuristic'))
                self.assertGreater(cfg.search.max_steps, 0)
                self.assertGreaterEqual(cfg.search.hall_weight, 1.0)

    def test_unknown_strategy_rejected(self):
        cfg = ContactPlacementConfig.load(CONFIG_DIR / 'example_config.json')
        cfg.search.strategy = 'nonsense'
        cfg.grid_preperation_output_dir = str(REPO)  # no flakes/ here: zero candidates, then the strategy check
        with self.assertRaisesRegex(ValueError, 'search.strategy'):
            with redirect_stdout(io.StringIO()):
                place_all(cfg)


class TestSingleFlake(unittest.TestCase):
    """One synthetic rectangular flake on an otherwise empty chip."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = ContactPlacementConfig.load(CONFIG_DIR / 'example_config.json')
        cls.big = _rect(0.0, 0.0, 14.0, 6.0)  # above the Hall size gate (9 x 4)

    def test_hall_places_on_big_flake(self):
        r = place_hall(self.big, self.cfg.hall, _empty(), None, None)
        self.assertIsNotNone(r)
        self.assertGreater(len(r.external), 0)
        self.assertTrue(all(p.pad.is_valid and p.arm.is_valid for p in r.external))

    def test_ring_places_on_big_flake(self):
        r = place_ring(self.big, self.cfg.ring, _empty(), None, None)
        self.assertIsNotNone(r)
        self.assertTrue(r.cut_mask.is_valid)

    def test_ring_each_exit_side(self):
        for side in (1.0, -1.0):
            with self.subTest(side=side):
                r = place_ring(self.big, self.cfg.ring, _empty(), None, None, exit_sides=(side,))
                self.assertIsNotNone(r)
                self.assertEqual(r.exit_sign, side)

    def test_ring_distance_levels_ordered(self):
        """Level 0 = farthest pads, last level = closest."""
        n = 4
        dists = []
        for k in range(n):
            r = place_ring(self.big, self.cfg.ring, _empty(), None, None, exit_sides=(1.0,), radial_level=(k, n))
            self.assertIsNotNone(r, f"level {k} failed on an empty chip")
            dists.append(r.external[0].radial_dist)
        self.assertEqual(dists, sorted(dists, reverse=True))

    def test_out_of_bounds_rejected(self):
        tiny_bounds = (-20.0, -20.0, 20.0, 20.0)  # pads can never fit
        self.assertIsNone(place_hall(self.big, self.cfg.hall, _empty(), tiny_bounds, None))
        self.assertIsNone(place_ring(self.big, self.cfg.ring, _empty(), tiny_bounds, None))

    def test_obstacle_blocks_placement(self):
        everything = Polygon(_rect(0.0, 0.0, 5000.0, 5000.0)).difference(Polygon(_rect(0.0, 0.0, 30.0, 30.0)))
        self.assertIsNone(place_ring(self.big, self.cfg.ring, everything, None, None))


def _chip_bounds(cfg: ContactPlacementConfig):
    template = find_working_template(Path(cfg.grid_preperation_output_dir))
    b = chip_bounds_from_cif(template) if template is not None else None
    if b is None:
        return None
    m = cfg.chip_border_margin_um
    return (b[0] + m, b[1] + m, b[2] - m, b[3] - m)


def _objective(results, hall_weight: float) -> float:
    return sum(hall_weight if r.mode == 'hall' else 1.0 for r in results if r.mode is not None)


class LayoutChecks:
    """Mixin: run one dataset with both strategies and check each layout."""

    dataset: str = ''

    @classmethod
    def setUpClass(cls):
        config_name, fast = DATASETS[cls.dataset]
        grid_dir = RUNS_DIR / cls.dataset / 'cif_export_results'
        if not (grid_dir / 'flakes').is_dir():
            raise unittest.SkipTest(f"no saved grid_preperation output at {grid_dir}")
        if not fast and not SLOW:
            raise unittest.SkipTest("large dataset: set FLAKEFORGE_SLOW_TESTS=1")
        base = ContactPlacementConfig.load(CONFIG_DIR / config_name)
        base.grid_preperation_output_dir = str(grid_dir)
        cls.cfg = base
        cls.bounds = _chip_bounds(base)
        cls.candidates = _load_candidates(grid_dir, base.min_flake_score)
        cls.layouts = {}
        for strategy in ('greedy', 'search'):
            cfg = replace(base, search=replace(base.search, strategy=strategy))
            with redirect_stdout(io.StringIO()):
                cls.layouts[strategy] = place_all(cfg)

    def _check_layout(self, results):
        placed = [r for r in results if r.mode is not None]
        geoms = [_committed_geometry(r.mode, r.result) for r in placed]
        pads = [unary_union([p.pad for p in r.result.external]) for r in placed]
        bodies = {(c.image, c.flake_index): Polygon(c.vertices_um) for c in self.candidates}
        spacing = min(self.cfg.hall.min_pad_spacing, self.cfg.ring.min_pad_spacing)

        self.assertEqual(len(results), len(self.candidates))
        for r, g in zip(placed, geoms):
            key = (r.candidate.image, r.candidate.flake_index)
            self.assertTrue(g.is_valid, f"{key}: invalid geometry")
            self.assertTrue(within_bounds(g, self.bounds), f"{key}: off the chip / inside the border margin")
            for other, body in bodies.items():
                if other != key:
                    self.assertFalse(collides(g, body), f"{key}: device overlaps flake {other}")
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                ki = (placed[i].candidate.image, placed[i].candidate.flake_index)
                kj = (placed[j].candidate.image, placed[j].candidate.flake_index)
                self.assertFalse(collides(geoms[i], geoms[j]), f"{ki} and {kj} overlap")
                gap = pads[i].distance(pads[j])
                self.assertGreaterEqual(gap, spacing - EPS, f"{ki} and {kj} pads {gap:.2f} um apart < {spacing}")
        n_hall = sum(r.mode == 'hall' for r in placed)
        self.assertLessEqual(n_hall, self.cfg.num_halls_to_try)
        self.assertLessEqual(len(placed) - n_hall, self.cfg.num_rings_to_try)
        for r in placed:
            if r.mode == 'hall':
                self.assertTrue(r.candidate.vertices_um)

    def test_greedy_layout_valid(self):
        self._check_layout(self.layouts['greedy'])

    def test_search_layout_valid(self):
        self._check_layout(self.layouts['search'])

    def test_search_not_worse_than_greedy(self):
        w = self.cfg.search.hall_weight
        if self.cfg.search.objective != 'count':
            self.skipTest("objective is not 'count'")
        g = _objective(self.layouts['greedy'], w)
        s = _objective(self.layouts['search'], w)
        print(f"\n  {self.dataset}: {len(self.candidates)} candidates, greedy {g:g} -> search {s:g} "
              f"(placed {sum(r.mode is not None for r in self.layouts['greedy'])} -> "
              f"{sum(r.mode is not None for r in self.layouts['search'])})")
        self.assertGreaterEqual(s, g - EPS)


def _make(name: str):
    return type(f"TestLayout_{name}", (LayoutChecks, unittest.TestCase), {'dataset': name})


for _name in DATASETS:
    globals()[f"TestLayout_{_name}"] = _make(_name)


class TestDeterminism(unittest.TestCase):
    def test_search_is_repeatable(self):
        grid_dir = RUNS_DIR / 'TaS2005' / 'cif_export_results'
        if not (grid_dir / 'flakes').is_dir():
            self.skipTest(f"no saved output at {grid_dir}")
        cfg = ContactPlacementConfig.load(CONFIG_DIR / 'TaS2005.json')
        cfg.grid_preperation_output_dir = str(grid_dir)
        cfg.search.strategy = 'search'
        runs = []
        for _ in range(2):
            with redirect_stdout(io.StringIO()):
                res = place_all(cfg)
            runs.append([(r.candidate.image, r.candidate.flake_index, r.mode, r.exit_side, r.distance_level)
                         for r in res])
        self.assertEqual(runs[0], runs[1])


if __name__ == '__main__':
    unittest.main()
