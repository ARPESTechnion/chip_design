"""
Tests for the Josephson-junction (JJ) device (contact_placement/jj.py):
the rules' dimensions on the drawn layouts, design choice, rotations and
mirroring, JJ directions, failure reasons, and the pipeline (JJ tried first,
spacing, CIF layer).

    venv\\Scripts\\python.exe -m unittest discover -s contact_placement/tests -p "test_jj.py" -v
"""

from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

from shapely.geometry import GeometryCollection, Polygon, box
from shapely.ops import unary_union

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from contact_placement.cif_export import write_placement_cif  # noqa: E402
from contact_placement.config import ContactPlacementConfig, JJConfig  # noqa: E402
from contact_placement.diagnostics import collect_failures  # noqa: E402
from contact_placement.jj import design_and_angle, place_jj  # noqa: E402
from contact_placement.layout import FlakeCandidate, place_candidates, placement_shapes  # noqa: E402

EMPTY = GeometryCollection()


def rect(length: float, width: float, angle_deg: float = 0.0, cx: float = 0.0, cy: float = 0.0):
    """length along x before turning counter-clockwise by angle_deg."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return [(cx + x * c - y * s, cy + x * s + y * c)
            for x, y in ((-length / 2, -width / 2), (length / 2, -width / 2), (length / 2, width / 2), (-length / 2, width / 2))]


def bounds(g):
    return tuple(round(v, 2) for v in g.bounds)


class TestDesignChoice(unittest.TestCase):
    def test_auto_picks_nearer_zero(self):
        self.assertEqual(design_and_angle(90.0, 'auto'), (1, 0.0))     # long side across the JJ direction
        self.assertEqual(design_and_angle(0.0, 'auto'), (2, 0.0))      # along it
        self.assertEqual(design_and_angle(120.0, 'auto'), (1, 30.0))
        self.assertEqual(design_and_angle(60.0, 'auto'), (1, -30.0))
        self.assertEqual(design_and_angle(-35.0, 'auto'), (2, -35.0))
        self.assertEqual(design_and_angle(45.0, 'auto')[0], 1)          # tie -> Design 1

    def test_forced_design(self):
        self.assertEqual(design_and_angle(0.0, '1'), (1, -90.0))
        self.assertEqual(design_and_angle(90.0, '2'), (2, -90.0))


class TestDesign1(unittest.TestCase):
    """The Design 1 drawing: a 6 x 10 um inner rectangle, long side along y."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = JJConfig()
        cls.res = place_jj(rect(10, 6, 90), cls.cfg, EMPTY)

    def test_placed_as_design_1(self):
        self.assertIsNotNone(self.res)
        self.assertEqual((self.res.design, round(self.res.angle_deg, 6)), (1, 0.0))

    def test_contacts_follow_the_rules(self):
        inner = self.res.inner_rect.bounds
        outer = self.res.outer_rect.bounds                                   # overhangs: from the blocking rectangle
        current = self.res.shapes['current'][0].bounds
        voltage = self.res.shapes['voltage'][0].bounds
        self.assertAlmostEqual(current[3] - current[1], 5.0)                 # current width
        self.assertAlmostEqual(current[3] - inner[1], 2.0)                   # overlap
        self.assertAlmostEqual(outer[0] - current[0], 10.0)                  # out, no-JJ side
        self.assertAlmostEqual(current[2] - outer[2], 2.0)                   # out, JJ side
        self.assertAlmostEqual(voltage[3] - voltage[1], 2.0)                 # voltage width
        self.assertAlmostEqual(voltage[1] - current[3], 2.0)                 # voltage to current
        self.assertAlmostEqual(outer[0] - voltage[0], 2.0)
        self.assertAlmostEqual(voltage[2] - outer[2], 4.0)

    def test_jj(self):
        jj, inner, outer = self.res.jj.bounds, self.res.inner_rect.bounds, self.res.outer_rect.bounds
        self.assertAlmostEqual(jj[2] - jj[0], 5.5, places=2)                 # as long as fits: flake 6 wide - 0.5
        self.assertAlmostEqual(jj[3] - jj[1], 0.5)
        self.assertAlmostEqual(inner[3] - jj[3], 0.5, places=1)              # as high as the rule allows
        self.assertAlmostEqual(outer[2] - jj[2], 0.5)                        # narrow neck's middle on the outer edge
        self.assertGreaterEqual(self.res.jj.distance(self.res.shapes['voltage'][0]), 1.0 - 1e-9)

    def test_voltage_trace_corner(self):
        current = self.res.shapes['current'][0].bounds
        vtrace = self.res.shapes['voltage'][1].bounds
        self.assertAlmostEqual(vtrace[0], current[2] + 4.0)                  # (4, -2) from the current's corner
        self.assertAlmostEqual(vtrace[3], current[3] - 2.0)
        self.assertAlmostEqual(vtrace[2] - vtrace[0], 3.0)
        self.assertAlmostEqual(vtrace[3] - vtrace[1], 15.0)

    def test_pads(self):
        self.assertEqual(len(self.res.pads), 4)
        cx, cy = self.res.inner_rect.centroid.coords[0]
        got = sorted(bounds(p) for p in self.res.pads)
        want = sorted(bounds(box(cx + sx * 100 - (200 if sx < 0 else 0), cy + sy * 100 - (200 if sy < 0 else 0),
                                 cx + sx * 100 + (0 if sx < 0 else 200), cy + sy * 100 + (0 if sy < 0 else 200)))
                      for sx in (-1, 1) for sy in (-1, 1))
        self.assertEqual(got, want)
        area = self.res.device_area.bounds
        self.assertAlmostEqual(area[2] - area[0], 600.0)
        for g in self.res.metal:
            self.assertTrue(self.res.device_area.buffer(1e-6).contains(g))

    def test_current_goes_to_upper_left_pad(self):
        cx, cy = self.res.inner_rect.centroid.coords[0]
        upper_left = [p for p in self.res.pads if p.centroid.x < cx and p.centroid.y > cy][0]
        self.assertTrue(any(upper_left.equals(g) for g in self.res.shapes['current']))


class TestNoOverlaps(unittest.TestCase):
    def test_no_two_shapes_overlap(self):
        """The CAD would write an overlap twice: every pair of shapes may only touch."""
        for verts in (rect(10, 6, 90), rect(10, 6, 120), rect(10, 6, 60), rect(12.5, 5), rect(12.5, 5, 35)):
            res = place_jj(verts, JJConfig(), EMPTY)
            metal = [g for parts in res.shapes.values() for g in parts]  # the pieces, before merging
            for i, a in enumerate(metal):
                for b in metal[i + 1:]:
                    self.assertLess(a.intersection(b).area, 1e-6)

    def test_pieces_still_connected(self):
        res = place_jj(rect(10, 6, 90), JJConfig(), EMPTY)
        for net, shapes in res.shapes.items():
            self.assertEqual(unary_union([g.buffer(1e-6) for g in shapes]).geom_type, 'Polygon', net)


class TestGrowth(unittest.TestCase):
    def test_drawn_size_not_grown(self):
        self.assertEqual(place_jj(rect(10, 6, 90), JJConfig(), EMPTY).growth, 1.0)

    def test_wider_flake_same_contacts_along_it(self):
        """Width doesn't change the growth: contacts just span the wider flake."""
        narrow, wide = (place_jj(rect(14, w, 90), JJConfig(), EMPTY) for w in (6, 12))
        self.assertEqual(narrow.growth, wide.growth)
        for res, w in ((narrow, 6), (wide, 12)):
            inner, outer = res.inner_rect.bounds, res.outer_rect.bounds
            c = res.shapes['current'][0].bounds
            self.assertAlmostEqual(outer[0] - c[0], 10.0)                    # overhangs as in the rules
            self.assertAlmostEqual(c[2] - outer[2], 2.0)
            self.assertAlmostEqual(c[3] - c[1], 5.0 * res.growth)

    def test_contacts_grow_along_the_flake(self):
        res = place_jj(rect(20, 6, 90), JJConfig(), EMPTY)               # long side ~2x the drawn 10 um
        k = res.growth
        self.assertTrue(1.9 < k < 2.0, k)
        inner, outer = res.inner_rect.bounds, res.outer_rect.bounds
        current = res.shapes['current'][0].bounds
        voltage = res.shapes['voltage'][0].bounds
        vtrace = res.shapes['voltage'][1].bounds
        self.assertAlmostEqual(current[3] - current[1], 5.0 * k)
        self.assertAlmostEqual(current[3] - inner[1], 2.0 * k)
        self.assertAlmostEqual(voltage[3] - voltage[1], 2.0 * k)
        self.assertAlmostEqual(voltage[1] - current[3], 2.0 * k)
        self.assertAlmostEqual(outer[0] - current[0], 10.0)                  # across: not grown
        self.assertAlmostEqual(vtrace[2] - vtrace[0], 3.0)                   # voltage trace: not grown
        self.assertAlmostEqual(vtrace[3] - vtrace[1], 15.0)
        self.assertAlmostEqual(res.jj.bounds[3] - res.jj.bounds[1], 0.5)

    def test_jj_longest_in_range(self):
        lengths = [place_jj(rect(14, w, 90), JJConfig(), EMPTY).jj for w in (6, 8, 12)]
        got = [round(j.bounds[2] - j.bounds[0], 2) for j in lengths]
        self.assertEqual(got, [5.5, 7.5, 10.0])                          # capped by jj_length_max
        fixed = place_jj(rect(14, 12, 90), JJConfig(jj_length_max=4.5), EMPTY).jj
        self.assertAlmostEqual(fixed.bounds[2] - fixed.bounds[0], 4.5)
        with self.assertRaises(ValueError):
            place_jj(rect(14, 12, 90), JJConfig(jj_length_max=3), EMPTY)

    def test_limits_from_config(self):
        capped = place_jj(rect(20, 6, 90), JJConfig(contact_growth_max=1.5), EMPTY)
        self.assertEqual(capped.growth, 1.5)
        c = capped.shapes['current'][0].bounds
        self.assertAlmostEqual(c[3] - c[1], 7.5)                         # current_width 5 x 1.5
        floor = place_jj(rect(10, 6, 90), JJConfig(contact_growth_min=1.2), EMPTY)
        self.assertEqual(floor.growth, 1.2)
        self.assertEqual(place_jj(rect(20, 6, 90), JJConfig(contact_growth_max=1.0), EMPTY).growth, 1.0)
        with self.assertRaises(ValueError):
            place_jj(rect(10, 6, 90), JJConfig(contact_growth_min=2, contact_growth_max=1), EMPTY)


class TestDesign2(unittest.TestCase):
    def test_drawing(self):
        res = place_jj(rect(12.5, 5), JJConfig(), EMPTY)
        self.assertIsNotNone(res)
        self.assertEqual(res.design, 2)
        inner = res.inner_rect.bounds
        current = res.shapes['current'][0].bounds
        voltage = res.shapes['voltage'][0].bounds
        self.assertAlmostEqual(current[2] - current[0], 5.0)
        self.assertAlmostEqual(current[2] - inner[0], 2.0)                   # overlap
        self.assertAlmostEqual(current[3] - inner[3], 2.0)                   # 2 out on both sides
        self.assertAlmostEqual(inner[1] - current[1], 2.0)
        self.assertAlmostEqual(voltage[0] - current[2], 2.0)
        self.assertAlmostEqual(voltage[3] - inner[3], 2.0)                   # no-trace side
        self.assertAlmostEqual(inner[1] - voltage[1], 5.0)                   # trace side
        vtrace = res.shapes['voltage'][1].bounds
        self.assertAlmostEqual(vtrace[0], voltage[2] + 2.0)                  # (2, -4) from the voltage's corner
        self.assertAlmostEqual(vtrace[3], voltage[1] - 4.0)

    def test_too_short_says_why(self):
        with collect_failures() as why:
            self.assertIsNone(place_jj(rect(10, 6), JJConfig(), EMPTY))
        self.assertTrue(any('min_jj_voltage_distance' in w for w in why), why)


class TestRotationsAndDirections(unittest.TestCase):
    def test_positive_jj_highest_negative_current_highest(self):
        for verts, design in ((rect(10, 6, 120), 1), (rect(12.5, 5, 35), 2)):
            res = place_jj(verts, JJConfig(), EMPTY)
            self.assertEqual((res.design, res.angle_deg > 0), (design, True))
            self.assertGreater(res.jj.bounds[3], res.shapes['current'][0].bounds[3])
        for verts, design in ((rect(10, 6, 60), 1), (rect(12.5, 5, -35), 2)):
            res = place_jj(verts, JJConfig(), EMPTY)
            self.assertEqual((res.design, res.angle_deg < 0), (design, True))
            self.assertGreater(res.shapes['current'][0].bounds[3], res.jj.bounds[3])

    def test_design_1_contacts_keep_direction(self):
        res = place_jj(rect(10, 6, 120), JJConfig(), EMPTY)
        c = res.shapes['current'][0]
        self.assertAlmostEqual(c.area, (c.bounds[2] - c.bounds[0]) * (c.bounds[3] - c.bounds[1]))   # axis-aligned

    def test_design_2_contacts_turn_jj_does_not(self):
        res = place_jj(rect(12.5, 5, 35), JJConfig(), EMPTY)
        c = res.shapes['current'][0]
        self.assertLess(c.area, (c.bounds[2] - c.bounds[0]) * (c.bounds[3] - c.bounds[1]) - 1)
        self.assertAlmostEqual(res.jj.bounds[3] - res.jj.bounds[1], 0.5)                          # JJ still along x

    def test_directions_turn_the_device(self):
        verts = rect(10, 6, 90)
        lead_side = {}
        for d in ('left_to_right', 'right_to_left', 'down_to_up', 'up_to_down'):
            cfg = JJConfig(direction=d, design='1')
            res = place_jj(verts if d in ('left_to_right', 'right_to_left') else rect(10, 6, 0), cfg, EMPTY)
            self.assertIsNotNone(res, d)
            self.assertEqual(res.design, 1)
            lead = max(res.shapes['jj'], key=lambda g: g.bounds[2] - g.bounds[0] + g.bounds[3] - g.bounds[1])
            dx, dy = lead.centroid.x - res.jj.centroid.x, lead.centroid.y - res.jj.centroid.y
            lead_side[d] = ('right' if dx > 0 else 'left') if abs(dx) > abs(dy) else ('up' if dy > 0 else 'down')
        self.assertEqual(lead_side, {'left_to_right': 'right', 'right_to_left': 'left',
                                     'down_to_up': 'up', 'up_to_down': 'down'})

    def test_bad_direction_rejected_on_load(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'c.json'
            p.write_text(json.dumps({'jj': {'direction': 'sideways'}}))
            with self.assertRaises(ValueError):
                ContactPlacementConfig.load(p)


class TestJJEnd(unittest.TestCase):
    def test_slanted_end(self):
        """The JJ end slants (like BE's flake): the enclosing rectangle's edge
        is past the flake in every row but the top, so only 'flake_edge' finds
        room for the JJ."""
        verts = [(-9, -5), (5, -5), (10, 5), (-9, 5)]
        res = place_jj(verts, JJConfig(), EMPTY)
        self.assertIsNotNone(res)
        flake = Polygon(verts)
        self.assertTrue(flake.buffer(1e-6).contains(res.jj))
        exit_x = flake.intersection(box(-50, res.jj.bounds[1], 50, res.jj.bounds[3])).bounds[2]
        self.assertLess(exit_x - res.jj.bounds[2], 0.5 + 0.3)            # ends ~ half a neck before the flake's edge
        with collect_failures() as why:
            self.assertIsNone(place_jj(verts, JJConfig(jj_end_at='outer_rectangle'), EMPTY))
        self.assertTrue(any('not entirely on the flake' in w for w in why), why)

    def test_bad_value_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'c.json'
            p.write_text(json.dumps({'jj': {'jj_end_at': 'somewhere'}}))
            with self.assertRaises(ValueError):
                ContactPlacementConfig.load(p)


class TestChecks(unittest.TestCase):
    def test_obstacle_and_bounds(self):
        verts = rect(10, 6, 90)
        centred = dict(layout=0)
        self.assertIsNone(place_jj(verts, JJConfig(), box(-150, 150, -50, 250), **centred))   # on the upper-left pad
        self.assertIsNone(place_jj(verts, JJConfig(), EMPTY, chip_bounds=(-250, -250, 250, 250)))
        self.assertIsNotNone(place_jj(verts, JJConfig(), EMPTY, chip_bounds=(-301, -301, 301, 301), **centred))
        moved = place_jj(verts, JJConfig(), box(-150, 150, -50, 250))                    # the pad block moves away
        self.assertIsNotNone(moved)
        self.assertNotEqual(moved.layout, 0)
        self.assertFalse(any(g.intersects(box(-150, 150, -50, 250)) for g in moved.metal))

    def test_device_spacing(self):
        verts = rect(10, 6, 90)
        near = box(300 + 50, -300, 900, 300)             # 50 um from the centred device's area
        far = box(300 + 101, -300, 1000, 300)
        self.assertIsNone(place_jj(verts, JJConfig(), EMPTY, other_devices=near, layout=0))
        self.assertIsNotNone(place_jj(verts, JJConfig(), EMPTY, other_devices=far, layout=0))
        moved = place_jj(verts, JJConfig(), EMPTY, other_devices=near)                   # shifts left by >= 50
        self.assertIsNotNone(moved)
        self.assertGreaterEqual(moved.device_area.distance(near), 100 - 1e-9)
        self.assertIsNone(place_jj(verts, JJConfig(pad_shift_steps=1), EMPTY, other_devices=near))


class TestBlockingRectangleRules(unittest.TestCase):
    def test_design1_overhangs_from_blocking_rectangle(self):
        """A flake whose right side bulges out: the contacts reach past the
        bulge (the enclosing rectangle), not just past the inner rectangle."""
        verts = [(-3, -5), (3, -5), (3, -1), (6, 0), (3, 1), (3, 5), (-3, 5)]
        res = place_jj(verts, JJConfig(design='1'), EMPTY)
        self.assertIsNotNone(res)
        x0, _, x1, _ = res.outer_rect.bounds
        for shape, (no_jj, jj_side) in ((res.shapes['current'][0], (10, 2)), (res.shapes['voltage'][0], (2, 4))):
            b = shape.bounds
            band = Polygon(res.outer_rect).intersection(box(-50, b[1], 50, b[3])).bounds
            self.assertAlmostEqual(band[0] - b[0], no_jj, places=6)
            self.assertAlmostEqual(b[2] - band[2], jj_side, places=6)

    def test_current_area_beats_jj_area(self):
        for verts in (rect(10, 6, 90), rect(12.5, 5), rect(14, 12, 90)):
            res = place_jj(verts, JJConfig(), EMPTY)
            outer = res.outer_rect
            self.assertGreater(res.shapes['current'][0].intersection(outer).area, res.jj.intersection(outer).area)
        # a demanding ratio shortens the JJ, then rejects the flake
        full = place_jj(rect(14, 12, 90), JJConfig(), EMPTY)
        ratio = full.shapes['current'][0].intersection(full.outer_rect).area / full.jj.area
        res = place_jj(rect(14, 12, 90), JJConfig(current_jj_area_ratio_min=ratio * 1.5), EMPTY)
        self.assertLess(res.jj.length, full.jj.length - 1)
        with collect_failures() as why:
            self.assertIsNone(place_jj(rect(14, 12, 90), JJConfig(current_jj_area_ratio_min=100), EMPTY))
        self.assertTrue(any('current_jj_area_ratio_min' in w for w in why), why)

    def test_wide_neck(self):
        self.assertEqual(JJConfig().wide_neck_length, 8.4)


class TestParts(unittest.TestCase):
    """6 parts on their own layers; a net's pieces on one layer are one polygon."""

    FIELDS = ('layer_jj_contact', 'layer_current_contact', 'layer_voltage_contact', 'layer_current_voltage',
              'layer_jj_traces', 'layer_jj_pads')
    CASES = (('1', rect(10, 6, 90)), ('2', rect(12.5, 5)), ('auto', rect(14, 12, 37)), ('auto', rect(14, 6, -60)))

    def _check(self, res, into_pads: float = 0.0):
        for p in res.metal:
            self.assertEqual(p.geom_type, 'Polygon')
            self.assertTrue(p.is_valid)
            self.assertEqual(len(p.interiors), 0)
        self.assertAlmostEqual(sum(p.area for p in res.metal),
                               sum(p.area for v in res.shapes.values() for p in v) + into_pads, places=6)

    def test_default_layers(self):
        for design, verts in self.CASES:
            cfg = JJConfig(design=design)
            res = place_jj(verts, cfg, EMPTY)
            # the 2 JJ traces run trace_pad_overlap into the JJ pads, their full base width
            self._check(res, into_pads=2 * cfg.trace_pad_overlap * cfg.trace_base_width)
            self.assertEqual({k: len(v) for k, v in res.layers.items()},
                             {41: 1, 43: 1, 44: 1, 40: 4, 46: 1}, design)
            # current contact alone; voltage contact + connector + voltage trace
            self.assertAlmostEqual(res.layers[43][0].symmetric_difference(res.shapes['current'][0]).area, 0, places=6)
            voltage = unary_union([res.shapes['voltage'][i] for i in (0, 1, 3)])
            self.assertAlmostEqual(res.layers[44][0].symmetric_difference(voltage).area, 0, places=6)
            # L040: 2 traces, each one polygon with its pad, and the 2 JJ pads on their own
            pads = {p.wkt for p in res.pads}
            self.assertEqual(sum(p.wkt in pads for p in res.layers[40]), 2)
            # L046: funnel + T + both traces, into the 2 JJ pads
            traces = res.layers[46][0]
            self.assertEqual(sorted(round(traces.intersection(p).area, 6) for p in res.pads),
                             [0, 0] + [round(cfg.trace_pad_overlap * cfg.trace_base_width, 6)] * 2)

    def test_jj_contact_ends_at_the_wide_neck(self):
        cfg = JJConfig()
        res = place_jj(rect(10, 6, 90), cfg, EMPTY)
        contact, traces = res.layers[41][0], res.layers[46][0]
        self.assertTrue(contact.buffer(1e-6).contains(res.jj))
        length = res.jj.bounds[2] - res.jj.bounds[0]
        x0, y0, x1, y1 = contact.bounds
        self.assertAlmostEqual(x1 - x0, length + cfg.narrow_neck_length + cfg.wide_neck_taper_length
                               + cfg.wide_neck_length)
        self.assertAlmostEqual(y1 - y0, cfg.wide_neck_width)           # no funnel in it
        self.assertAlmostEqual(traces.bounds[0], x1)                   # the funnel starts where it ends
        self.assertAlmostEqual(contact.intersection(traces).length, cfg.wide_neck_width)
        self.assertLess(contact.intersection(traces).area, 1e-9)

    def test_all_on_one_undeclared_layer(self):
        for design, verts in self.CASES:
            res = place_jj(verts, JJConfig(design=design, **dict.fromkeys(self.FIELDS, 45)), EMPTY)
            self._check(res)                                   # same layer: no overlap into the pads
            self.assertEqual(list(res.layers), [45])
            self.assertEqual(len(res.layers[45]), 3)           # current, voltage, jj: one polygon each

    def test_no_overlap_when_zero(self):
        res = place_jj(rect(10, 6, 90), JJConfig(trace_pad_overlap=0), EMPTY)
        self._check(res)
        self.assertFalse(any(res.layers[46][0].intersection(p).area > 1e-9 for p in res.pads))

    def test_moving_a_part_changes_only_its_colour(self):
        from contact_placement.cif_export import _JJ_PART_COLORS, layer_colors

        def colors(**layers):                                  # part -> colour
            cfg = replace(ContactPlacementConfig(), jj=JJConfig(**layers))
            by_layer = layer_colors(cfg)
            return {f: by_layer[getattr(cfg.jj, f)] for f in self.FIELDS}

        self.assertEqual(set(_JJ_PART_COLORS), set(self.FIELDS))
        start = colors()
        for field in self.FIELDS:
            for number in (*range(39, 50), 70):
                now = colors(**{field: number})
                self.assertEqual({f for f in self.FIELDS if now[f] != start[f]} - {field}, set(), (field, number))
        # current contact onto the voltage contact's layer: it takes that layer's colour
        self.assertEqual(colors(layer_current_contact=44)['layer_current_contact'], start['layer_voltage_contact'])

    def test_any_layers_reach_the_final_cif(self):
        """Through the contacts CIF and into a template that doesn't know the layers."""
        from contact_placement.cif_export import place_in_cif
        from contact_placement.layout import PlacementResult
        from grid_preperation.cif_io import _parse_exported_cif, _parse_header_colors
        template = '(Layer names);\nL L1; (CleWin: 1 L001/0fff8000 0fff8000);\n(Top level);\nDS 1 1 10;\n9 Top;\n' \
                   'L L1;\nP 0 0 10 0 10 10;\nDF;\nC 1;\nE\n'
        for numbers, expected in (((45,) * 6, {45: 3}),
                                  ((50, 51, 52, 53, 54, 55), {50: 1, 51: 1, 52: 1, 53: 2, 54: 1, 55: 2}),
                                  ((7, 60, 60, 99, 7, 99), {7: 1, 60: 2, 99: 4})):
            cfg = replace(ContactPlacementConfig(), jj=JJConfig(**dict(zip(self.FIELDS, numbers))))
            res = place_jj(rect(10, 6, 90), cfg.jj, EMPTY)
            with tempfile.TemporaryDirectory() as d:
                contacts, target = Path(d) / 'contacts.cif', Path(d) / 'target.cif'
                write_placement_cif([PlacementResult(FlakeCandidate('A', 0, rect(10, 6, 90), 0.9), 'jj', res)],
                                    cfg, contacts)
                target.write_text(template)
                place_in_cif(contacts, target)
                for path, extra in ((contacts, {}), (target, {1: 1})):
                    counts = {int(la.layer_cmd.split('L')[-1].split(';')[0]): len(la.polygons)
                              for la in _parse_exported_cif(path)[2] if la.polygons}
                    self.assertEqual(counts, expected | extra)
                    colors = _parse_header_colors(path.read_text())
                    self.assertTrue(set(expected) <= set(colors))              # every layer has a colour
                    self.assertEqual(len({colors[n] for n in expected}), len(expected))   # and its own


class TestMovablePads(unittest.TestCase):
    def test_layouts_keep_the_rules(self):
        from contact_placement.jj import jj_core, jj_layout
        cfg = JJConfig()
        for verts in (rect(10, 6, 90), rect(12.5, 5, 20), rect(14, 6, -60)):
            core = jj_core(verts, cfg)
            self.assertEqual(core.shifts[0], (0.0, 0.0))                   # centred first
            self.assertEqual(len(core.shifts), 65)                         # + 8 x 8
            n_ok = 0
            for k in range(len(core.shifts)):
                res = jj_layout(core, k, cfg, EMPTY)
                if res is None:
                    continue
                n_ok += 1
                gap = box(*res.pads[0].bounds).union(box(*res.pads[3].bounds)).envelope
                inner_gap = gap.buffer(-200, join_style=2)                 # the 200 x 200 gap between the pads
                self.assertTrue(inner_gap.buffer(1e-6).contains(Polygon(verts)), k)
                metal = [g for parts in res.shapes.values() for g in parts]  # the pieces
                for i, a in enumerate(metal):                               # still no overlaps
                    for b in metal[i + 1:]:
                        self.assertLess(a.intersection(b).area, 1e-6)
                for pad in res.pads:                                        # a 22 um base on an inner edge
                    touching = [g for g in metal if g is not pad and g.intersection(pad).length > 1]
                    self.assertTrue(any(abs(g.intersection(pad.exterior).length - 22) < 0.05 for g in touching), k)
            self.assertGreater(n_ok, 40)

    def test_angle_rule(self):
        from contact_placement.jj import _angle_ok
        back = (1.0, 0.0)                                                   # the part lies to the +x side
        self.assertTrue(_angle_ok((0, 0), (0, 1), back, ((-10, 0), (-10, 1)), 100))    # straight on: 180
        self.assertTrue(_angle_ok((0, 0), (0, 1), back, ((-3, 10), (-2, 10)), 100))     # 105 deg
        self.assertFalse(_angle_ok((0, 0), (0, 1), back, ((-1, 10), (0, 10)), 100))     # 93 deg
        self.assertFalse(_angle_ok((0, 0), (0, 1), back, ((5, 10), (6, 10)), 100))      # folds back over the part
        self.assertFalse(place_jj(rect(10, 6, 90), JJConfig(min_trace_angle_deg=179.9), EMPTY))


class TestPipeline(unittest.TestCase):
    def _cands(self):
        return [FlakeCandidate('A', 0, rect(10, 6, 90, 0, 0), 0.9),
                FlakeCandidate('B', 0, rect(10, 6, 90, 650, 0), 0.8),     # device areas 50 um apart
                FlakeCandidate('C', 0, rect(10, 6, 90, 0, 900), 0.7)]

    def test_off_by_default(self):
        cfg = replace(ContactPlacementConfig(), num_halls_to_try=0, num_rings_to_try=0)
        self.assertEqual(ContactPlacementConfig().num_jjs_to_try, 0)
        with redirect_stdout(io.StringIO()):
            self.assertTrue(all(r.mode is None for r in place_candidates(cfg, self._cands(), None)))

    def test_jj_first_spacing_and_cif(self):
        cfg = replace(ContactPlacementConfig(), num_jjs_to_try=10, num_halls_to_try=0, num_rings_to_try=0)
        with redirect_stdout(io.StringIO()):
            res = place_candidates(cfg, self._cands(), None)
        self.assertEqual([r.mode for r in res], ['jj', 'jj', 'jj'])       # B's pads move away from A's
        areas = [r.result.device_area for r in res]
        for i, a in enumerate(areas):
            for b in areas[i + 1:]:
                self.assertGreaterEqual(a.distance(b), 100 - 1e-9)
        fixed = replace(cfg, jj=replace(cfg.jj, pad_shift_steps=1))
        with redirect_stdout(io.StringIO()):
            self.assertEqual([r.mode for r in place_candidates(fixed, self._cands(), None)], ['jj', None, 'jj'])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'contacts.cif'
            write_placement_cif(res, cfg, path)
            text = path.read_text()
        self.assertIn(f'L{cfg.layer_external:03d}', text)
        # layer_jj_contact holds exactly the 3 JJ contacts, nothing else
        l041 = text.rsplit(f'L L{cfg.jj.layer_jj_contact:03d};\n', 1)[1].split('\nL ', 1)[0]
        self.assertEqual(l041.count('P '), 3)

    def test_other_flakes_do_not_block_jj(self):
        cfg = replace(ContactPlacementConfig(), num_jjs_to_try=1, num_halls_to_try=0, num_rings_to_try=0)
        cands = [FlakeCandidate('A', 0, rect(10, 6, 90, 0, 0), 0.9),
                 FlakeCandidate('B', 0, rect(10, 6, 90, -200, 200), 0.5)]     # under A's upper-left pad
        with redirect_stdout(io.StringIO()):
            res = place_candidates(cfg, cands, None)
        self.assertEqual([r.mode for r in res], ['jj', None])

    def test_search_places_jj(self):
        cfg = replace(ContactPlacementConfig(), num_jjs_to_try=10, num_halls_to_try=0, num_rings_to_try=0)
        cfg = replace(cfg, search=replace(cfg.search, strategy='search'))
        with redirect_stdout(io.StringIO()):
            res = place_candidates(cfg, self._cands(), None)
        self.assertEqual([r.mode for r in res], ['jj', 'jj', 'jj'])
        areas = [r.result.device_area for r in res]
        for i, a in enumerate(areas):
            for b in areas[i + 1:]:
                self.assertGreaterEqual(a.distance(b), 100 - 1e-9)
        capped = replace(cfg, num_jjs_to_try=1)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(sum(r.mode == 'jj' for r in place_candidates(capped, self._cands(), None)), 1)

    def test_hall_ring_avoid_jj(self):
        cfg = replace(ContactPlacementConfig(), num_jjs_to_try=1, num_halls_to_try=5, num_rings_to_try=0)
        cands = [FlakeCandidate('A', 0, rect(10, 6, 90, 0, 0), 0.9),
                 FlakeCandidate('B', 0, rect(20, 8, 0, 360, 0), 0.8)]     # a Hall bar would reach into A's area
        for strategy in ('greedy', 'search'):
            c = replace(cfg, search=replace(cfg.search, strategy=strategy))
            with redirect_stdout(io.StringIO()):
                res = place_candidates(c, cands, None)
            self.assertEqual(res[0].mode, 'jj', strategy)
            if res[1].mode == 'hall':
                claimed = res[0].result.device_area.buffer(100, join_style=2)
                from contact_placement.layout import placement_shapes
                for g in (g for s in placement_shapes('hall', res[1].result).values() for g in s):
                    self.assertFalse(g.intersection(claimed).area > 1e-6, strategy)


if __name__ == '__main__':
    unittest.main()
