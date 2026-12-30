"""
Hall / Ring / JJ device preview: runs the pipeline's own place_hall /
place_ring / place_jj on ONE flake (a test rectangle or a real flake from a run), alone on an
empty chip, and returns the geometry by CIF layer -- exactly what the
pipeline would place for that flake with these settings. When nothing can
be placed, the reasons come from contact_placement.diagnostics.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from shapely.geometry import GeometryCollection
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from contact_placement.cif_export import layer_colors
from contact_placement.config import ContactPlacementConfig
from contact_placement.diagnostics import collect_failures
from contact_placement.geometry import largest_inscribed_rectangle
from contact_placement.hall import place_hall
from contact_placement.jj import JJ_PARTS, jj_layer_parts, place_jj
from contact_placement.layout import placement_layers, placement_shapes
from contact_placement.ring import place_ring

Point = tuple[float, float]

ROLE_COLORS = {'cut': '#2f5bff', 'internal': '#e53935', 'external': '#2eaa3c'}   # close to CleWin's


def legend(cfg: ContactPlacementConfig, mode: str) -> dict[str, tuple[str, str]]:
    """What a preview draws: key in Preview.layers -> (label, colour). Hall /
    Ring by role; a JJ device by CIF layer ('L041', ...), each layer named
    after the device parts on it."""
    out = {'flake': ('Flake', '#e91e8c')}
    if mode == 'jj':
        fixed = {cfg.layer_cut: 'cut', cfg.layer_internal: 'internal', cfg.layer_external: 'external'}
        colors = layer_colors(cfg)
        for layer, parts in sorted(jj_layer_parts(cfg.jj).items()):
            color = ROLE_COLORS[fixed[layer]] if layer in fixed else '#{:02x}{:02x}{:02x}'.format(*colors[layer])
            label = 'whole device' if len(parts) == len(JJ_PARTS) else ', '.join(parts)
            out[f'L{layer:03d}'] = (f'L{layer:03d} {label}', color)
        out['guide'] = ('Inner / outer rectangle', '#8e24aa')   # outlines only, not exported
    else:
        for role, layer, what in (('cut', cfg.layer_cut, 'cut mask'), ('internal', cfg.layer_internal, 'internal contacts'),
                                  ('external', cfg.layer_external, 'pads, arms, arrows')):
            out[role] = (f'L{layer:03d} {what}', ROLE_COLORS[role])
    return out


MODES = {'hall': 'Hall bar', 'ring': 'Ring', 'jj': 'JJ device'}


def rectangle_flake(length_um: float, width_um: float, angle_deg: float = 0.0) -> list[Point]:
    """A length x width rectangle centred on the origin, long axis along x
    before rotating by angle_deg (counter-clockwise)."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    hl, hw = length_um / 2, width_um / 2
    return [(x * c - y * s, x * s + y * c) for x, y in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw))]


@dataclass
class RunFlake:
    label: str
    vertices_um: list[Point]


def flakes_from_file(path: Path) -> list[RunFlake]:
    """The flakes of one image from a grid-prep output (cif_export_results/flakes/<stem>.json)."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    out = []
    for i, f in enumerate(data):
        verts = [tuple(v) for v in f.get('vertices_um', [])]
        if len(verts) >= 3:
            out.append(RunFlake(f"{Path(path).stem} #{i} (score {f.get('final_score', 0):.2f})", verts))
    return out


@dataclass
class Preview:
    mode: str                                   # 'hall' | 'ring' | 'jj'
    flake: BaseGeometry
    ok: bool
    layers: dict[str, list[BaseGeometry]] = field(default_factory=dict)
    legend: dict[str, tuple[str, str]] = field(default_factory=dict)   # see legend()
    focus: list[BaseGeometry] = field(default_factory=list)   # what the "Device" zoom fits
    reasons: list[str] = field(default_factory=list)   # why it failed, most frequent first
    notes: list[str] = field(default_factory=list)     # facts / warnings shown under the drawing
    seconds: float = 0.0


def _reasons(raw: list[str]) -> list[str]:
    """Distinct reasons, most frequent first. Ring tries several ring sizes,
    so the same reason comes back with different numbers: those are merged
    (the first one's numbers are shown)."""
    first: dict[str, str] = {}
    counts: Counter = Counter()
    for r in raw:
        key = re.sub(r'\d+(\.\d+)?', '#', r)
        first.setdefault(key, r)
        counts[key] += 1
    return [first[k] if n == 1 else f'{first[k]}  (and {n - 1} more ring sizes)' if k.startswith('Ring')
            else f'{first[k]}  (×{n})' for k, n in counts.most_common()]


def _hall_gate(cfg: ContactPlacementConfig, verts: list[Point]) -> tuple[list[str], tuple[float, float] | None]:
    try:
        r = largest_inscribed_rectangle(verts)
    except ValueError:
        return ['The flake is too small to measure.'], None
    length, width = max(r.width, r.height), min(r.width, r.height)
    notes = []
    if length < cfg.min_flake_length_for_hall or width < cfg.min_flake_width_for_hall:
        notes.append(f'Below the Hall size gate ({length:.1f} × {width:.1f} µm; needs at least '
                     f'min_flake_length_for_hall {cfg.min_flake_length_for_hall:g} × '
                     f'min_flake_width_for_hall {cfg.min_flake_width_for_hall:g}): '
                     'the pipeline would not try a Hall bar on this flake. Drawn anyway.')
    return notes, (length, width)


def preview(cfg: ContactPlacementConfig, mode: str, verts: list[Point]) -> Preview:
    t0 = time.perf_counter()
    flake = ShapelyPolygon(verts)
    if not flake.is_valid:
        flake = flake.buffer(0)
    empty = GeometryCollection()
    notes: list[str] = []
    with collect_failures() as raw:
        if mode == 'hall':
            gate_notes, size = _hall_gate(cfg, verts)
            notes += gate_notes
            res = place_hall(verts, cfg.hall, empty) if size is not None else None
        elif mode == 'jj':
            if cfg.num_jjs_to_try <= 0:
                notes.append('JJ is off in this profile (num_jjs_to_try = 0): the pipeline would not try it. Drawn anyway.')
            res = place_jj(verts, cfg.jj, empty)
        else:
            res = place_ring(verts, cfg.ring, empty)
    out = Preview(mode=mode, flake=flake, ok=res is not None, notes=notes, reasons=_reasons(raw),
                  legend=legend(cfg, mode))
    out.layers['flake'] = [flake]
    out.focus = [flake]
    if res is not None:
        out.layers.update({f'L{layer:03d}': geoms for layer, geoms in placement_layers(mode, res, cfg).items()}
                          if mode == 'jj' else placement_shapes(mode, res, cfg))
    if res is not None and mode == 'jj':
        out.layers['guide'] = [res.inner_rect, res.outer_rect]
        # zoom to the contacts on the flake: current and voltage contacts, voltage trace, the JJ
        out.focus += [res.shapes['current'][0], *res.shapes['voltage'][:2], res.jj]
        out.notes.insert(0, f"Design {res.design}, inner rectangle turned {res.angle_deg:+.1f}° from that design's "
                            f"zero; JJ direction {res.direction.replace('_', ' ')}; "
                            + (f"contacts grown ×{res.growth:.2f} (flake longer than drawn); " if res.growth > 1 else '')
                            + ("4 pads centred, " if res.layout == 0 else
                               f"4 pads shifted ({res.shift_um[0]:+.0f}, {res.shift_um[1]:+.0f}) µm, ")
                            + f"device area {cfg.jj.device_area:g} µm square")
    elif res is not None:
        out.focus += [g for k in ('cut', 'internal') for g in out.layers[k]]
        far = max((p.radial_dist or 0.0) for p in res.external) if res.external else 0.0
        kinds = Counter(p.kind for p in res.external)
        out.notes.insert(0, f"{len(res.internal_contacts)} internal contacts; {kinds['current']} current + "
                            f"{kinds['voltage']} voltage pads"
                            + (f", farthest pad centre {far:.0f} µm from the flake" if far else '')
                            + (f"; pads on side {'+' if res.exit_sign > 0 else '−'}"
                               if mode == 'ring' and res.exit_sign is not None else ''))
    out.seconds = time.perf_counter() - t0
    return out
