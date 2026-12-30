"""
Josephson-junction (JJ) device placement: from a flake's real contour, build
the JJ device of "Auto JJ Desing rules.docx" / "Design photos.pptx"
(JJ0001\\JJ contact design on the group share): a current contact, a
voltage contact with its voltage trace, the JJ with its narrow neck, wide
neck, funnel and T-junction, 4 pads in a 2 x 2 block and the traces joining
them. Every number comes from config.JJConfig, whose field docs quote the
rule each one implements.

Frames. The device is constructed in a DRAWN frame: origin at the centre of
the inner rectangle (largest rectangle inside the flake), the JJ lead going
to +x (the 'left_to_right' direction of the photos), +y up. The chip is
turned into that frame by -direction (JJ_DIRECTIONS), and when the inner
rectangle's rotation from the chosen design's zero is negative the frame is
also mirrored top-to-bottom: the rules' negative-rotation layout (current
contact highest) is the mirror image of the positive one (JJ highest), as
the rotation photos show. So the construction below only ever sees a
rotation of 0..90 degrees counter-clockwise; the result is mirrored and
turned back.

Design 1 (inner rectangle's long side across the JJ direction at zero
angle): current and voltage contacts are horizontal strips across the inner
rectangle -- they keep their direction at any angle and move to fit. The
current contact overlaps the rectangle's lowest current_overlap; the voltage
contact sits min_voltage_current_distance above it; the JJ is as high as
min_jj_side_distance allows, at least min_jj_voltage_distance above the
voltage contact.

Design 2 (long side along the JJ direction): the contacts turn with the
inner rectangle -- the current contact across its no-JJ end, the voltage
contact min_voltage_current_distance further in -- while the JJ stays along
the JJ direction, at the JJ end, as close to the end's middle as the rules
allow.

Growth: along the flake's length the contacts' sizes (SCALED_FIELDS) grow
linearly by growth_factor -- the inner rectangle's long side over the
drawing's (d1/d2_reference_long_side), limited to contact_growth_min ..
contact_growth_max -- keeping the drawing's proportions. Across it the
contacts span the flake plus the rules' overhangs. The JJ is as long as fits
on the flake, jj_length .. jj_length_max.

Both: the JJ ends half a narrow neck before the flake's own edge in its row
(jj_end_at='flake_edge', default) or the outer rectangle (smallest rectangle
enclosing the flake, jj_end_at='outer_rectangle'), so that edge crosses the
middle of the narrow neck; it must lie on the flake. The voltage trace and
connectors join at the corners the rules give.

Pads and traces: the 2 x 2 pad block need not be centred on the flake --
any position keeping the flake inside the gap between the pads, sampled
pad_shift_steps times per axis (jj_core(...).shifts, centred first). The
current and voltage traces go to the two pads on the no-JJ side (current to
the upper one), the T-junction's two exits to the two pads on the JJ side;
each trace ends in a trace_base_width base on one of its pad's two edges
facing the gap (trace_base_positions places), keeps min_trace_angle_deg to
the part it leaves, and needn't mirror the others.

Pure function like place_hall / place_ring: returns the geometry or None,
never changes `occupied`; contact_placement.diagnostics.note() records why
for the GUI's device preview.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .config import JJ_DIRECTIONS, JJConfig
from .diagnostics import collect_failures
from .diagnostics import note
from .geometry import ChipBounds, Point, blocking_rectangle, collides, largest_inscribed_rectangle, within_bounds

SCALED_FIELDS = ('current_width', 'current_overlap', 'min_voltage_current_distance', 'voltage_width')
"""The contacts' sizes along the flake's length: on a flake longer than drawn
they grow linearly, keeping the drawing's proportions along it (user,
2026-12-15). Across the flake the contacts span it plus the rules'
overhangs, whatever its width. The JJ (as long as fits, jj_length ..
jj_length_max), the voltage trace and its offsets, the lead and the pads keep
their set values."""


def growth_factor(cfg: JJConfig, design: int, long_side: float) -> float:
    """How much the contacts grow along the flake: the inner rectangle's long
    side over the design's reference long side, limited to
    contact_growth_min .. contact_growth_max."""
    ref = cfg.d1_reference_long_side if design == 1 else cfg.d2_reference_long_side
    return min(cfg.contact_growth_max, max(cfg.contact_growth_min, long_side / ref))


def scaled(cfg: JJConfig, factor: float) -> JJConfig:
    """cfg with every SCALED_FIELDS value multiplied by factor."""
    if factor == 1.0:
        return cfg
    out = {}
    for name in SCALED_FIELDS:
        v = getattr(cfg, name)
        out[name] = [x * factor for x in v] if isinstance(v, list) else v * factor
    return replace(cfg, **out)


_BIG = 1e7
_EPS = 1e-6
_SCAN_STEP = 0.05   # um between the JJ positions tried


@dataclass
class JJResult:
    design: int                                 # 1 or 2
    angle_deg: float                            # inner rectangle's rotation from the design's zero (+ = counter-clockwise)
    direction: str                              # JJConfig.direction used
    shapes: dict[str, list[Polygon]]            # net -> its shapes, none overlapping: 'current' [contact, pad, trace],
                                                # 'voltage' [contact, voltage trace, pad, connector, trace],
                                                # 'jj' [JJ contact, funnel + T, pad, pad, trace, trace]
    device_area: Polygon                        # the device's square (JJConfig.device_area)
    inner_rect: Polygon                         # largest rectangle inside the flake
    outer_rect: Polygon                         # smallest rectangle enclosing the flake
    jj: Polygon | None = None                   # the JJ itself (part of shapes['jj'][0])
    growth: float = 1.0                         # how much the contacts grew (growth_factor)
    pads: list[Polygon] = field(default_factory=list)   # the 4 pads (also in shapes)
    layout: int = 0                             # index of the pad block position (jj_core(...).shifts)
    shift_um: Point = (0.0, 0.0)                # pad block's offset from the inner rectangle's centre (drawn frame)
    device_spacing: float = 0.0                 # JJConfig.min_device_spacing, kept clear around device_area
    notes: list[str] = field(default_factory=list)
    layers: dict[int, list[Polygon]] = field(default_factory=dict)  # CIF layer -> polygons as written (jj_layers)

    @property
    def metal(self) -> list[Polygon]:
        """The device's metal as written: every polygon on every layer."""
        return [g for polys in self.layers.values() for g in polys]


JJ_PARTS = {
    'layer_jj_contact': 'JJ contact',
    'layer_current_contact': 'current contact',
    'layer_voltage_contact': 'voltage contact',
    'layer_current_voltage': 'current / voltage traces, pads',
    'layer_jj_traces': 'JJ traces',
    'layer_jj_pads': 'JJ pads',
}
"""The parts a device is written in: JJConfig field with the part's CIF layer -> name."""


def jj_layer_parts(cfg: JJConfig) -> dict[int, list[str]]:
    """CIF layer -> names of the device parts on it."""
    out: dict[int, list[str]] = {}
    for name, part in JJ_PARTS.items():
        out.setdefault(getattr(cfg, name), []).append(part)
    return out


def jj_layers(pieces: dict[str, list[Polygon]], traces: dict[str, list[Polygon]],
              pads: dict[str, list[Polygon]], cfg: JJConfig,
              into_pad: dict[str, list[Polygon]] | None = None) -> dict[int, list[Polygon]]:
    """The polygons written on each layer: each part (JJ_PARTS) on the layer
    its JJConfig field gives. A net's pieces on the same layer are merged
    into one polygon (they touch; the fabrication prefers it). On different
    layers they stay separate polygons that meet edge to edge, except that
    the JJ traces run trace_pad_overlap into their pads (`into_pad`: each
    trace's continuation inside its pad)."""
    groups: dict[tuple[str, int], list[Polygon]] = {}

    def put(net: str, layer: int, polys: list[Polygon]) -> None:
        groups.setdefault((net, layer), []).extend(polys)

    put('current', cfg.layer_current_contact, pieces['current'])
    put('voltage', cfg.layer_voltage_contact, pieces['voltage'])     # contact, voltage trace, connector
    for net in ('current', 'voltage'):
        put(net, cfg.layer_current_voltage, traces[net] + pads[net])
    jj_contact, tee = pieces['jj']
    jj_traces = list(traces['jj'])
    if cfg.layer_jj_traces != cfg.layer_jj_pads and into_pad:
        jj_traces += into_pad.get('jj', [])
    put('jj', cfg.layer_jj_contact, [jj_contact])
    put('jj', cfg.layer_jj_traces, [tee] + jj_traces)
    put('jj', cfg.layer_jj_pads, pads['jj'])
    out: dict[int, list[Polygon]] = {}
    for (_net, layer), polys in groups.items():
        out.setdefault(layer, []).extend(merge_net(polys))
    return out


def merge_net(parts: list[Polygon]) -> list[Polygon]:
    """One net's touching pieces as a single polygon. The pieces meet edge to
    edge, so their union is exact; a floating-point hairline between two of
    them is closed with a 1 nm snap. Collinear vertices are dropped. If they
    still don't form one polygon (not expected: every piece is traced to its
    pad), the pieces are returned as they are."""
    merged = unary_union(parts)
    if merged.geom_type != 'Polygon':
        merged = merged.buffer(1e-3, join_style=2).buffer(-1e-3, join_style=2)
    if merged.geom_type != 'Polygon':
        return list(parts)
    return [merged.simplify(0)]


def _polygons_of(g: BaseGeometry) -> BaseGeometry | None:
    """g without slivers left by a difference (None if nothing real is left)."""
    if g.is_empty:
        return None
    if g.geom_type == 'Polygon':
        return g if g.area > 1e-9 else None
    parts = [p for p in getattr(g, 'geoms', []) if p.geom_type == 'Polygon' and p.area > 1e-9]
    return parts[0] if len(parts) == 1 else (MultiPolygon(parts) if parts else None)


def _norm90(a: float) -> float:
    """Angle (deg) folded into [-90, 90): a rectangle's axis has no direction."""
    return (a + 90.0) % 180.0 - 90.0


def design_and_angle(long_axis_deg: float, design: str) -> tuple[int, float]:
    """(design, signed rotation from that design's zero) for an inner
    rectangle whose long axis is at long_axis_deg in the drawn frame (JJ
    along +x). Design 1's zero = long axis along y, Design 2's = along x;
    'auto' takes the design whose zero is nearer (Design 1 on a tie)."""
    a2 = _norm90(long_axis_deg)
    a1 = _norm90(long_axis_deg - 90.0)
    if design == '1' or (design == 'auto' and abs(a1) <= abs(a2)):
        return 1, a1
    return 2, a2


def _band(poly: BaseGeometry, y0: float, y1: float) -> tuple[float, float] | None:
    """x extent of `poly` within the horizontal band y0..y1 (None if it misses)."""
    part = poly.intersection(box(-_BIG, y0, _BIG, y1))
    if part.is_empty or part.area < 1e-9:
        return None
    return part.bounds[0], part.bounds[2]


def _right_exit(poly: BaseGeometry, y: float) -> float | None:
    """Rightmost x where the horizontal line at y leaves `poly`."""
    part = poly.intersection(LineString([(-_BIG, y), (_BIG, y)]))
    return None if part.is_empty else part.bounds[2]


def _inside(a: BaseGeometry, b: BaseGeometry) -> bool:
    return b.buffer(_EPS).contains(a)


def _parallel_sides(inner: Polygon, design: int) -> list[LineString]:
    """The inner rectangle's sides that run along the JJ at zero angle (the
    rule's "Inner rectangle side parallel to JJ"): the short sides for
    Design 1, the long sides for Design 2 -- they stay the same sides as the
    flake turns."""
    pts = list(inner.exterior.coords)[:4]
    sides = [LineString([pts[i], pts[(i + 1) % 4]]) for i in range(4)]
    sides.sort(key=lambda s: s.length)
    return sides[:2] if design == 1 else sides[2:]


def _jj_at(yc: float, cfg: JJConfig, inner: Polygon, outer: Polygon, flake: BaseGeometry,
           sides: list[LineString], voltage: BaseGeometry | None = None,
           current: BaseGeometry | None = None) -> tuple[Polygon | None, str]:
    """The longest JJ (jj_length .. jj_length_max) centred at height yc, or
    (None, why not even jj_length fits)."""
    xe = _right_exit(flake if cfg.jj_end_at == 'flake_edge' else outer, yc)
    if xe is None:
        return None, 'outside the flake' if cfg.jj_end_at == 'flake_edge' else 'outside the outer rectangle'
    x_end = xe - cfg.narrow_neck_length / 2
    current_area = (current.intersection(outer).area
                    if current is not None and cfg.current_jj_area_ratio_min > 0 else None)

    def check(length: float) -> tuple[Polygon | None, str]:
        jj = box(x_end - length, yc - cfg.jj_width / 2, x_end, yc + cfg.jj_width / 2)
        if not _inside(jj, flake):
            return None, 'not entirely on the flake'
        over = jj.intersection(inner)
        if over.is_empty or over.area < 1e-9:
            return None, 'not over the inner rectangle'
        if any(jj.distance(s) < cfg.min_jj_side_distance - 1e-9 for s in sides):
            return None, f'closer than min_jj_side_distance ({cfg.min_jj_side_distance:g}) to an inner rectangle side'
        if voltage is not None and jj.distance(voltage) < cfg.min_jj_voltage_distance - 1e-9:
            return None, f'closer than min_jj_voltage_distance ({cfg.min_jj_voltage_distance:g}) to the voltage contact'
        if current_area is not None and jj.intersection(outer).area * cfg.current_jj_area_ratio_min >= current_area - 1e-9:
            return None, ("its area inside the blocking rectangle is not smaller than the current contact's "
                          f'(current_jj_area_ratio_min {cfg.current_jj_area_ratio_min:g})')
        return jj, ''

    best, why = check(cfg.jj_length)
    if best is None or cfg.jj_length_max <= cfg.jj_length:
        return best, why
    top, _ = check(cfg.jj_length_max)
    if top is not None:
        return top, ''
    lo, hi = cfg.jj_length, cfg.jj_length_max          # lo fits, hi doesn't
    while hi - lo > 0.001:
        mid = (lo + hi) / 2
        got, _ = check(mid)
        if got is None:
            hi = mid
        else:
            lo, best = mid, got
    return best, ''


def _jj_lead(jj: Polygon, cfg: JJConfig) -> tuple[Polygon, Polygon, tuple[float, float, float, float]]:
    """The JJ lead along +x in its 2 parts, meeting edge to edge: the JJ
    contact (JJ, taper, narrow neck, wide neck) and the funnel with the
    T-junction; and the T exits bar's bounds."""
    x0, y0, x1, y1 = jj.bounds
    yc = (y0 + y1) / 2
    x = x1
    profile = [(x0, cfg.jj_width / 2), (x1, cfg.jj_width / 2)]

    def add(length: float, width: float) -> None:
        nonlocal x
        x += length
        profile.append((x, width / 2))

    add(cfg.jj_taper_length, cfg.narrow_neck_width)
    add(cfg.narrow_neck_length - cfg.jj_taper_length, cfg.narrow_neck_width)
    add(cfg.wide_neck_taper_length, cfg.wide_neck_width)
    add(cfg.wide_neck_length, cfg.wide_neck_width)
    split = len(profile)                                # the wide neck's end belongs to both parts
    add(cfg.funnel_length, cfg.funnel_width)
    add(cfg.t_entry_length, cfg.t_entry_width)
    add(cfg.t_taper_length, cfg.t_taper_width)
    half_bar = cfg.t_exit_width / 2
    profile += [(x, half_bar), (x + cfg.t_exit_length, half_bar)]
    bar = (x, yc - half_bar, x + cfg.t_exit_length, yc + half_bar)

    def outline(part: list[Point]) -> Polygon:
        return Polygon([(px, yc + hw) for px, hw in part] + [(px, yc - hw) for px, hw in reversed(part)])

    return outline(profile[:split]), outline(profile[split - 1:]), bar


def _pad(sx: int, sy: int, cfg: JJConfig, shift: Point = (0.0, 0.0)) -> Polygon:
    g, s = cfg.pad_spacing / 2, cfg.pad_size
    xa, xb = sorted((sx * g, sx * (g + s)))
    ya, yb = sorted((sy * g, sy * (g + s)))
    return box(xa + shift[0], ya + shift[1], xb + shift[0], yb + shift[1])


def _bases(sx: int, sy: int, cfg: JJConfig, shift: Point) -> list[tuple[Point, Point]]:
    """Where a trace's base (trace_base_width long) may sit on pad (sx, sy):
    trace_base_positions places spread over the pad's two edges facing the
    gap between the pads (half on each), from the inner corner outward."""
    g, s, w = cfg.pad_spacing / 2, cfg.pad_size, cfg.trace_base_width
    cx, cy = sx * g + shift[0], sy * g + shift[1]
    n = max(1, cfg.trace_base_positions // 2)
    offs = [0.0] if n == 1 else [i * (s - w) / (n - 1) for i in range(n)]
    out = []
    for o in offs:
        out.append(((cx, cy + sy * o), (cx, cy + sy * (o + w))))          # edge facing the gap sideways
        out.append(((cx + sx * o, cy), (cx + sx * (o + w), cy)))          # edge facing the gap up / down
    return out


def _angle_ok(a: Point, b: Point, back: Point, base: tuple[Point, Point], min_deg: float) -> bool:
    """The trace turns away from the part it leaves by at least min_deg: the
    angle between `back` (from the joint into that part) and the trace
    (joint middle -> base middle); 180 = straight on."""
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    dx = (base[0][0] + base[1][0]) / 2 - mx
    dy = (base[0][1] + base[1][1]) / 2 - my
    d = math.hypot(dx, dy)
    if d < 1e-9:
        return False
    cos = (back[0] * dx + back[1] * dy) / (d * math.hypot(*back))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos)))) >= min_deg - 1e-9


def _trace(a: Point, b: Point, back: Point, sx: int, sy: int, cfg: JJConfig, shift: Point,
           own: BaseGeometry, others: BaseGeometry) -> tuple[Polygon | None, str, tuple[Point, Point] | None]:
    """The shortest trace from a part's end (a, b) to a base on pad (sx, sy)
    that keeps min_trace_angle_deg, lies on none of its own net's shapes
    (`own`, touching only) and keeps min_net_gap from the other nets
    (`others`); with the base it ends on. (None, why, None) if there is none."""
    best, best_len, why, best_base = None, math.inf, 'no base position on the pad works', None
    start_zone = LineString([a, b]).buffer(math.dist(a, b) + 0.5)
    for p, q in _bases(sx, sy, cfg, shift):
        if not _angle_ok(a, b, back, (p, q), cfg.min_trace_angle_deg):
            why = f'turns more sharply than min_trace_angle_deg ({cfg.min_trace_angle_deg:g})'
            continue
        for poly in (Polygon([a, b, q, p]), Polygon([a, b, p, q])):
            if not poly.is_valid or poly.area <= 0:
                continue
            if poly.length >= best_len:
                continue
            # The rules start some traces on a slant through the part's end, so
            # a sliver at the start lies on the part: clip it. Anything of
            # the trace on its own net farther out means it runs over them.
            over = _polygons_of(poly.intersection(own))          # areas only, not touching lines
            if over is not None and over.area > 1e-6 and not over.within(start_zone):
                why = 'would run over its own contact or pad'
                continue
            clipped = _polygons_of(poly.difference(own)) if over is not None else poly
            if clipped is None or clipped.geom_type != 'Polygon':
                continue
            if not others.is_empty and clipped.distance(others) < cfg.min_net_gap - 1e-9:
                why = f'comes closer than min_net_gap ({cfg.min_net_gap:g}) to another net'
                continue
            best, best_len, best_base = clipped, poly.length, (p, q)
    return best, ('' if best is not None else why), best_base


def _into_pad(base: tuple[Point, Point], sx: int, sy: int, pad: Polygon, depth: float) -> Polygon | None:
    """The trace's continuation `depth` um into its pad: the base swept
    straight into the pad, perpendicular to the pad edge it lies on
    (JJConfig.trace_pad_overlap). None for depth <= 0."""
    if depth <= 0:
        return None
    (px, py), (qx, qy) = base
    nx, ny = (sx, 0) if abs(px - qx) < 1e-9 else (0, sy)        # vertical edge: into the pad along x
    ext = Polygon([(px, py), (qx, qy), (qx + nx * depth, qy + ny * depth), (px + nx * depth, py + ny * depth)])
    return _polygons_of(ext.intersection(pad))


@dataclass
class JJCore:
    """Everything of one flake's JJ device that doesn't depend on where the
    pad block sits, in the drawn frame (see the module docstring)."""
    design: int
    angle_deg: float
    growth: float
    direction: str
    nets: dict[str, list[Polygon]]            # contacts, voltage trace, JJ lead (pads/traces come per layout)
    links: dict[str, list[Polygon]]           # connectors (clipped to the solids)
    ends: list[tuple[str, int, int, Point, Point, Point]]   # (net, pad sx, pad sy, a, b, back) per trace
    jj: Polygon
    inner_chip: Polygon
    outer_chip: Polygon
    shifts: list[Point]                        # pad block positions, the centred one first
    to_chip: object = None                     # drawn frame -> chip


def jj_core(flake_vertices_um: list[Point], config: JJConfig) -> JJCore | None:
    """The flake part of a JJ device and its pad block positions, or None
    (with a note) if the flake can't take one."""
    cfg = config
    if cfg.direction not in JJ_DIRECTIONS:
        raise ValueError(f"jj.direction must be one of {list(JJ_DIRECTIONS)}, got {cfg.direction!r}")
    if not 0 < cfg.contact_growth_min <= cfg.contact_growth_max:
        raise ValueError('jj.contact_growth_min must be > 0 and <= jj.contact_growth_max')
    if cfg.jj_length_max < cfg.jj_length:
        raise ValueError('jj.jj_length_max must be >= jj.jj_length')
    if 2 * cfg.pad_size + cfg.pad_spacing > cfg.device_area + 1e-9:
        note(f'JJ: device_area ({cfg.device_area:g}) cannot hold the pads (2 x pad_size + pad_spacing = '
             f'{2 * cfg.pad_size + cfg.pad_spacing:g})')
        return None
    if cfg.trace_base_width > cfg.pad_size:
        raise ValueError('jj.trace_base_width must be <= jj.pad_size')
    try:
        rect = largest_inscribed_rectangle(flake_vertices_um).with_long_axis_as('x')
    except ValueError:
        note('JJ: the flake is too small to measure')
        return None
    outer_rr = blocking_rectangle(flake_vertices_um)
    flake = Polygon(flake_vertices_um)
    if not flake.is_valid:
        flake = flake.buffer(0)

    turn = JJ_DIRECTIONS[cfg.direction]
    design, angle = design_and_angle(math.degrees(rect.angle_rad) - turn, str(cfg.design))
    mirror = angle < -1e-9
    cx, cy = rect.center

    def to_frame(g: BaseGeometry) -> BaseGeometry:
        g = affinity.rotate(affinity.translate(g, -cx, -cy), -turn, origin=(0, 0))
        return affinity.scale(g, 1, -1, origin=(0, 0)) if mirror else g

    def to_chip(g: BaseGeometry) -> BaseGeometry:
        if mirror:
            g = affinity.scale(g, 1, -1, origin=(0, 0))
        return affinity.translate(affinity.rotate(g, turn, origin=(0, 0)), cx, cy)

    inner_chip, outer_chip = Polygon(rect.corners()), Polygon(outer_rr.corners())
    inner, outer, fl = to_frame(inner_chip), to_frame(outer_chip), to_frame(flake)
    growth = growth_factor(cfg, design, max(rect.width, rect.height))
    built = (_design1 if design == 1 else _design2)(scaled(cfg, growth), inner, outer, fl, rect.width, rect.height,
                                                    math.radians(abs(angle)))
    if built is None:
        return None
    nets, jj = built
    links = nets.pop('_links')
    ends = []
    for net, sx, sy, key in (('current', -1, 1, '_current_end'), ('voltage', -1, -1, '_voltage_end'),
                             ('jj', 1, 1, '_jj_upper_end'), ('jj', 1, -1, '_jj_lower_end')):
        a, b, back = nets.pop(key)
        ends.append((net, sx, sy, a, b, back))
    for net, extra in links.items():          # connectors meet the contacts edge to edge
        solid = unary_union(nets[net])
        links[net] = [g for g in (_polygons_of(x.difference(solid)) for x in extra) if g is not None]

    # Pad block positions: the flake must stay inside the gap between the 4
    # pads; pad_shift_steps positions per axis over that range, the centred
    # block first, then nearest the centre first.
    g = cfg.pad_spacing / 2
    fx0, fy0, fx1, fy1 = fl.bounds
    rng = [(fx1 - g, fx0 + g), (fy1 - g, fy0 + g)]
    if any(lo > hi + 1e-9 for lo, hi in rng):
        note(f'JJ: the flake does not fit in the gap between the pads (pad_spacing {cfg.pad_spacing:g})')
        return None
    n = max(1, int(cfg.pad_shift_steps))
    axes = [[(lo + hi) / 2] if n == 1 else [lo + i * (hi - lo) / (n - 1) for i in range(n)] for lo, hi in rng]
    grid = sorted({(round(x, 6), round(y, 6)) for x in axes[0] for y in axes[1]},
                  key=lambda s: (math.hypot(*s), s))
    centred = (0.0, 0.0) if rng[0][0] <= 0 <= rng[0][1] and rng[1][0] <= 0 <= rng[1][1] else None
    shifts = ([centred] if centred else []) + [s for s in grid if s != centred]
    return JJCore(design=design, angle_deg=angle, growth=growth, direction=cfg.direction, nets=nets, links=links,
                  ends=ends, jj=jj, inner_chip=inner_chip, outer_chip=outer_chip, shifts=shifts, to_chip=to_chip)


def jj_layout(core: JJCore, k: int, config: JJConfig, occupied: BaseGeometry,
              chip_bounds: ChipBounds | None = None, other_devices: BaseGeometry | None = None) -> JJResult | None:
    """Layout k of a JJ core (pad block at core.shifts[k]) with its pads and
    traces, checked; None (with a note) if it fails."""
    cfg = config
    shift = core.shifts[k]
    nets = {name: list(shapes) for name, shapes in core.nets.items()}
    pads = {}
    for net, sx, sy, *_ in core.ends:
        pads[(sx, sy)] = _pad(sx, sy, cfg, shift)
        nets[net].append(pads[(sx, sy)])
    for net, extra in core.links.items():
        nets[net] += extra
    # no two shapes of a net overlap (the CAD would write it twice)
    for net, shapes in nets.items():
        for i, a in enumerate(shapes):
            for b in shapes[i + 1:]:
                if a.intersection(b).area > 1e-6:
                    note(f'JJ: the {net} pad overlaps the device (pad block too close to the flake side)')
                    return None
    names = list(nets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            gap = min(p.distance(q) for p in nets[a] for q in nets[b])
            if gap < cfg.min_net_gap - 1e-9:
                note(f'JJ: the {a} and {b} metal come {gap:.2f} um apart, closer than min_net_gap ({cfg.min_net_gap:g})')
                return None
    traces: dict[str, list[Polygon]] = {name: [] for name in nets}
    into_pad: dict[str, list[Polygon]] = {name: [] for name in nets}   # used only if trace and pad layers differ
    for net, sx, sy, a, b, back in core.ends:
        own = unary_union(nets[net] + traces[net])
        others = unary_union([g for name in nets if name != net for g in nets[name] + traces[name]])
        tr, why, base = _trace(a, b, back, sx, sy, cfg, shift, own, others)
        if tr is None:
            note(f'JJ: no trace from the {net} part to its pad: {why}')
            return None
        traces[net].append(tr)
        ext = _into_pad(base, sx, sy, pads[(sx, sy)], cfg.trace_pad_overlap)
        if ext is not None:
            into_pad[net].append(ext)
    for net in nets:
        nets[net] += traces[net]
    half = cfg.device_area / 2
    area_frame = box(shift[0] - half, shift[1] - half, shift[0] + half, shift[1] + half)
    if any(not _inside(p, area_frame) for shapes in nets.values() for p in shapes):
        note(f'JJ: the device does not fit in device_area ({cfg.device_area:g} um square): flake too large')
        return None

    to_chip = core.to_chip
    shapes = {name: [to_chip(p) for p in v] for name, v in nets.items()}
    pieces = {net: list(core.nets[net]) + list(core.links.get(net, [])) for net in core.nets}
    net_pads = {net: [pads[(sx, sy)] for n, sx, sy, *_ in core.ends if n == net] for net in core.nets}
    layers = {layer: [to_chip(p) for p in v]
              for layer, v in jj_layers(pieces, traces, net_pads, cfg, into_pad).items()}
    device_area = to_chip(area_frame)
    if not within_bounds(device_area, chip_bounds):
        note('JJ: the device area is too close to the chip edge (chip_border_margin_um)')
        return None
    metal = [p for v in shapes.values() for p in v]
    if any(collides(p, occupied) for p in metal):
        note('JJ: the device overlaps something already placed')
        return None
    if other_devices is not None and not other_devices.is_empty \
            and device_area.distance(other_devices) < cfg.min_device_spacing - 1e-9:
        note(f'JJ: closer than min_device_spacing ({cfg.min_device_spacing:g} um) to another JJ device')
        return None
    pad_chip = [to_chip(pads[(sx, sy)]) for _, sx, sy, *_ in core.ends]
    return JJResult(design=core.design, angle_deg=core.angle_deg, direction=core.direction, shapes=shapes,
                    device_area=device_area, inner_rect=core.inner_chip, outer_rect=core.outer_chip,
                    jj=to_chip(core.jj), pads=pad_chip, device_spacing=cfg.min_device_spacing, growth=core.growth,
                    layout=k, shift_um=shift, layers=layers)


def place_jj(
    flake_vertices_um: list[Point],
    config: JJConfig,
    occupied: BaseGeometry,
    chip_bounds: ChipBounds | None = None,
    other_devices: BaseGeometry | None = None,
    layout: int | None = None,
    core: JJCore | None = None,
) -> JJResult | None:
    """Attempt a JJ device on one flake. Returns None (drop the flake for JJ
    -- never partial geometry) if a rule or collision check fails.
    other_devices: earlier JJ device areas, kept min_device_spacing away.
    layout: one pad block position (index into jj_core(...).shifts); None =
    try them in order (centred first) and take the first that works."""
    core = core or jj_core(flake_vertices_um, config)
    if core is None:
        return None
    if layout is not None:
        return jj_layout(core, layout, config, occupied, chip_bounds, other_devices)
    first: list[str] = []
    with collect_failures() as reasons:
        for k in range(len(core.shifts)):
            res = jj_layout(core, k, config, occupied, chip_bounds, other_devices)
            if res is not None:
                return res
            if k == 0:
                first = list(reasons)
    note(f'JJ: none of the {len(core.shifts)} pad block positions works'
         + (f' (centred: {first[0].removeprefix("JJ: ")})' if first else ''))
    return None


def _design1(cfg: JJConfig, inner: Polygon, outer: Polygon, flake: BaseGeometry, length: float, width: float,
             theta: float):
    """Design 1 in the drawn frame (see module docstring). Returns
    ({net: shapes, '_<net>_end': (a, b)}, jj) or None."""
    ix0, iy0, ix1, iy1 = inner.bounds
    c_top = iy0 + cfg.current_overlap
    c_bot = c_top - cfg.current_width
    if _band(inner, c_bot, c_top) is None:
        note('JJ (design 1): no room for the current contact')
        return None
    # Overhangs are measured from the blocking (outer) rectangle's full extent
    # across, so the contacts keep the drawings' relation (the voltage contact
    # reaches 2 um past the current contact on the JJ side) on a tilted flake.
    ext = (outer.bounds[0], outer.bounds[2])
    current = box(ext[0] - cfg.d1_current_out_no_jj_side, c_bot, ext[1] + cfg.d1_current_out_jj_side, c_top)
    v_bot = c_top + cfg.min_voltage_current_distance
    v_top = v_bot + cfg.voltage_width
    if _band(inner, v_bot, v_top) is None or v_top > iy1:
        note('JJ (design 1): the inner rectangle is too short for the current contact, the voltage contact '
             '(min_voltage_current_distance, voltage_width) and the JJ')
        return None
    ext = (outer.bounds[0], outer.bounds[2])
    voltage = box(ext[0] - cfg.d1_voltage_out_no_jj_side, v_bot, ext[1] + cfg.d1_voltage_out_jj_side, v_top)

    # the JJ: as high as the rules allow, above the voltage contact
    hw = cfg.jj_width / 2
    sides = _parallel_sides(inner, 1)
    yc, lowest = iy1 - cfg.min_jj_side_distance - hw, v_top + cfg.min_jj_voltage_distance + hw
    jj, first_why = None, 'the inner rectangle is too short'
    while yc >= lowest - 1e-9:
        jj, why = _jj_at(yc, cfg, inner, outer, flake, sides, voltage, current)
        if jj is not None:
            break
        if yc == iy1 - cfg.min_jj_side_distance - hw:
            first_why = why
        jj, yc = None, yc - _SCAN_STEP
    if jj is None:
        note(f'JJ (design 1): no place for the JJ above the voltage contact (highest position: {first_why})')
        return None

    cx0, cy0, cx1, cy1 = current.bounds
    vx0, vy0, vx1, vy1 = voltage.bounds
    ox, oy = cfg.d1_voltage_trace_offset
    tx0, ty1 = cx1 + ox, cy1 + oy
    vtrace = box(tx0, ty1 - cfg.voltage_trace_length, tx0 + cfg.voltage_trace_width, ty1)
    a0, a1, b0, b1 = cfg.d1_voltage_connector_offsets
    connector = Polygon([(vx1, vy1), (tx0 + cfg.voltage_trace_width, ty1), (tx0 + b0, ty1 + b1), (vx1 + a0, vy0 + a1)])
    return _finish(cfg, current, voltage, vtrace, connector, jj,
                   current_end=((cx0, cy0), (cx0 + cfg.d1_current_trace_offset[0], cy1 + cfg.d1_current_trace_offset[1]),
                                (1.0, 0.0)))


def _design2(cfg: JJConfig, inner: Polygon, outer: Polygon, flake: BaseGeometry, length: float, width: float,
             theta: float):
    """Design 2 in the drawn frame (see module docstring)."""
    u = (math.cos(theta), math.sin(theta))     # along the inner rectangle, toward the JJ end
    v = (-math.sin(theta), math.cos(theta))    # across it, up

    def at(a: float, b: float) -> Point:
        return a * u[0] + b * v[0], a * u[1] + b * v[1]

    def quad(a0: float, a1: float, b0: float, b1: float) -> Polygon:
        return Polygon([at(a0, b0), at(a1, b0), at(a1, b1), at(a0, b1)])

    L, W = length, width
    ca0, ca1 = -L / 2 - (cfg.current_width - cfg.current_overlap), -L / 2 + cfg.current_overlap
    cb0, cb1 = -W / 2 - cfg.d2_current_out, W / 2 + cfg.d2_current_out
    current = quad(ca0, ca1, cb0, cb1)
    va0 = ca1 + cfg.min_voltage_current_distance
    va1 = va0 + cfg.voltage_width
    vb0, vb1 = -W / 2 - cfg.d2_voltage_out_trace_side, W / 2 + cfg.d2_voltage_out_no_trace_side
    if va1 > L / 2:
        note('JJ (design 2): the inner rectangle is too short for the current and voltage contacts')
        return None
    voltage = quad(va0, va1, vb0, vb1)

    # the JJ: along +x at the JJ end, nearest the end's middle first
    hw = cfg.jj_width / 2
    sides = _parallel_sides(inner, 2)
    _, iy0, _, iy1 = inner.bounds
    mid = at(L / 2, 0.0)[1]
    n = int((iy1 - iy0) / _SCAN_STEP) + 1
    heights = sorted((iy0 + hw + i * _SCAN_STEP for i in range(n) if iy0 + hw + i * _SCAN_STEP <= iy1 - hw),
                     key=lambda y: abs(y - mid))
    jj, first_why = None, 'the inner rectangle is too narrow'
    for k, yc in enumerate(heights):
        jj, why = _jj_at(yc, cfg, inner, outer, flake, sides, voltage, current)
        if k == 0:
            first_why = why
        if jj is not None:
            break
    if jj is None:
        note(f'JJ (design 2): no place for the JJ at the JJ end (at the middle of the end: {first_why})')
        return None

    corner = at(va1, vb0)                       # voltage contact's lower JJ-side corner
    ox, oy = cfg.d2_voltage_trace_offset
    tx0, ty1 = corner[0] + ox, corner[1] + oy
    vtrace = box(tx0, ty1 - cfg.voltage_trace_length, tx0 + cfg.voltage_trace_width, ty1)
    b0, b1 = cfg.d2_voltage_connector_offset
    connector = Polygon([at(va0, vb0), corner, (tx0 + cfg.voltage_trace_width, ty1), (tx0 + b0, ty1 + b1)])
    return _finish(cfg, current, voltage, vtrace, connector, jj,
                   current_end=(at(ca0, cb1), at(ca1, cb1), (-v[0], -v[1])))


def _finish(cfg: JJConfig, current: Polygon, voltage: Polygon, vtrace: Polygon, connector: Polygon, jj: Polygon,
            current_end: tuple[Point, Point]):
    if not connector.is_valid or connector.area <= 0:
        note('JJ: the voltage connector crosses itself (voltage trace offsets)')
        return None
    tx0, ty0, tx1, _ = vtrace.bounds
    e0, e1 = cfg.voltage_trace_end_offset
    contact, tee, (bx0, by0, bx1, by1) = _jj_lead(jj, cfg)
    nets = {
        'current': [current],
        'voltage': [voltage, vtrace],
        'jj': [contact, tee],
        '_links': {'current': [], 'voltage': [connector], 'jj': []},
        '_current_end': current_end,
        '_voltage_end': ((tx1, ty0), (tx0 + e0, ty0 + e1), (0.0, 1.0)),
        '_jj_upper_end': ((bx0, by1), (bx1, by1), (0.0, -1.0)),
        '_jj_lower_end': ((bx0, by0), (bx1, by0), (0.0, 1.0)),
    }
    return nets, jj
