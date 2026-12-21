"""
Per-run orchestration: load every chosen flake across ALL images processed
by a grid_preperation run (`<grid_preperation_output_dir>/flakes/*.json` --
already real flake_detection contours+scores, transformed to absolute chip
um by grid_preperation's own calibration), try JJ (when num_jjs_to_try > 0),
then Hall, then Ring placement for each in descending score order, sharing ONE globally-growing `occupied`
state.

Global, not per-image, per the user's explicit direction: every image's
flake vertices already live in the SAME absolute chip coordinate system
(grid_preperation places each image at its own grid-derived position), so
`num_jjs_to_try`/`num_halls_to_try`/`num_rings_to_try` are whole-run budgets and a flake's
contacts must avoid every earlier flake's placed geometry AND every chosen
flake's own body -- not just flakes from the same source image.

Pure orchestration: hall.py/ring.py/contacts.py stay side-effect-free; this
module is the ONLY place `occupied` is grown, and only for flakes that
actually got a successful placement -- a flake dropped for both Hall and
Ring contributes nothing beyond its own seeded body extent (see `occupied`
seeding below) and is simply absent from the successful-placement output.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from shapely.geometry import GeometryCollection, Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .cif_export import chip_bounds_from_cif, find_working_template
from .config import ContactPlacementConfig
from .geometry import ChipBounds, Point, largest_inscribed_rectangle
from .hall import HallResult, place_hall
from .jj import JJResult, place_jj
from .ring import RingResult, place_ring


@dataclass
class FlakeCandidate:
    image: str
    flake_index: int
    vertices_um: list[Point]
    final_score: float


@dataclass
class PlacementResult:
    candidate: FlakeCandidate
    mode: Literal['hall', 'ring', 'jj'] | None
    result: HallResult | RingResult | JJResult | None
    exit_side: float | None = None       # search strategy only: Ring exit side
    distance_level: int | None = None    # search strategy only: Ring pad distance level (0 = farthest)
    value: float | None = None           # search strategy only: objective value this placement added
    weighted_value: float | None = None  # search strategy only: its 'weighted' value (count/score/distance), for comparison


def _load_candidates(grid_preperation_output_dir: Path, min_flake_score: float) -> list[FlakeCandidate]:
    """All flakes from every `<output>/flakes/<image_stem>.json` (see
    grid_preperation.run's own writer) at or above min_flake_score, sorted
    by final_score descending -- the order Hall/Ring attempts are made in."""
    flakes_dir = grid_preperation_output_dir / 'flakes'
    candidates: list[FlakeCandidate] = []
    for flakes_path in sorted(flakes_dir.glob('*.json')):
        records = json.loads(flakes_path.read_text())
        for i, rec in enumerate(records):
            if rec['final_score'] < min_flake_score:
                continue
            candidates.append(FlakeCandidate(
                image=flakes_path.stem, flake_index=i,
                vertices_um=[tuple(p) for p in rec['vertices_um']],
                final_score=rec['final_score'],
            ))
    candidates.sort(key=lambda c: c.final_score, reverse=True)
    return candidates


def placement_shapes(mode: str, result, config: ContactPlacementConfig | None = None) -> dict[str, list[BaseGeometry]]:
    """A placement's shapes by layer role -- 'cut' (L041), 'internal' (L042),
    'external' (L040) -- for every device type: the review window and the
    GUI preview draw from this (the CIF writer uses placement_layers). A JJ
    layer's polygons go to the role with that layer number (in `config`,
    default ContactPlacementConfig()), or 'external' if none has it."""
    if mode == 'jj':
        config = config or ContactPlacementConfig()
        role_of = {config.layer_external: 'external', config.layer_internal: 'internal', config.layer_cut: 'cut'}
        out: dict[str, list[BaseGeometry]] = {'cut': [], 'internal': [], 'external': []}
        for layer, geoms in result.layers.items():
            out[role_of.get(layer, 'external')] += list(geoms)
        return out
    external = [g for p in result.external for g in (p.pad, p.arm)]
    if mode == 'ring':
        external += list(result.arrows)
    return {'cut': [result.cut_mask], 'internal': list(result.internal_contacts), 'external': external}


def placement_layers(mode: str, result, config: ContactPlacementConfig) -> dict[int, list[BaseGeometry]]:
    """A placement's shapes by CIF layer number, as written: Hall / Ring by
    role (config.layer_cut / layer_internal / layer_external), a JJ device by
    its parts' own layers (JJConfig.layer_current_voltage / layer_jj_contact /
    layer_jj_pads, see jj.jj_layers)."""
    if mode == 'jj':
        return {layer: list(geoms) for layer, geoms in result.layers.items()}
    out: dict[int, list[BaseGeometry]] = {}
    for role, geoms in placement_shapes(mode, result).items():
        layer = {'cut': config.layer_cut, 'internal': config.layer_internal, 'external': config.layer_external}[role]
        out.setdefault(layer, []).extend(geoms)
    return out


def placement_pads(mode: str, result) -> list[BaseGeometry]:
    """The bond pads of a placement (Hall / Ring keep min_pad_spacing from these)."""
    if mode == 'jj':
        return list(result.pads)
    return [p.pad for p in result.external]


def _committed_geometry(mode: Literal['hall', 'ring', 'jj'], result) -> BaseGeometry:
    """Every shape a successful placement adds to `occupied` -- cut mask,
    internal contacts, and external pads/arms, plus Ring's arrow
    decorations (also real L040 geometry, must avoid later flakes too).
    A JJ device claims its whole device area grown by min_device_spacing
    ("Minimal device spacing 100 um between devices"): nothing placed later
    may come that close."""
    if mode == 'jj':
        return result.device_area.buffer(result.device_spacing, join_style=2)
    return unary_union([g for shapes in placement_shapes(mode, result).values() for g in shapes])


def place_all(config: ContactPlacementConfig) -> list[PlacementResult]:
    """
    With config.search.strategy == 'search', delegates to
    search.place_all_search, which chooses each flake's Hall/Ring option
    (or none) to maximise config.search.objective. With 'greedy' (the
    default):

    Run Hall (up to config.num_halls_to_try attempts, in descending-score
    order, skipping flakes below config.min_flake_length_for_hall /
    min_flake_width_for_hall) then Ring
    (up to config.num_rings_to_try attempts, over whatever's left) across
    every qualifying flake from config.grid_preperation_output_dir. Returns
    one PlacementResult per candidate flake -- mode=None/result=None means
    dropped (never attempted, or attempted and failed both modes).
    """
    if config.grid_preperation_output_dir is None:
        raise ValueError("place_all: config.grid_preperation_output_dir is required")
    grid_dir = Path(config.grid_preperation_output_dir)

    # The chip's real extent, so a flake near the edge can't get an
    # external-pad layout that overshoots the physical die (confirmed as a
    # real, previously unconstrained gap). Derived from the working
    # template's CURRENT content -- at this point in a run that's just
    # grid_preperation's own markers + placed flakes, since contact_placement
    # itself hasn't written anything yet (see cif_export.chip_bounds_from_cif).
    # None (no constraint) if no single working template can be found --
    # never silently invent a boundary.
    chip_bounds: ChipBounds | None = None
    template = find_working_template(grid_dir)
    if template is not None:
        chip_bounds = chip_bounds_from_cif(template)
        if chip_bounds is not None:
            # Shrink inward by chip_border_margin_um on all four sides --
            # within_bounds (used by both place_hall and place_ring) already
            # rejects anything not entirely inside whatever bounds it's
            # given, so this is the only change needed to keep contacts off
            # a border strip near the real chip edge.
            minx, miny, maxx, maxy = chip_bounds
            m = config.chip_border_margin_um
            chip_bounds = (minx + m, miny + m, maxx - m, maxy - m)

    candidates = _load_candidates(grid_dir, config.min_flake_score)
    return place_candidates(config, candidates, chip_bounds)


def place_candidates(config: ContactPlacementConfig, candidates: list[FlakeCandidate],
                     chip_bounds: ChipBounds | None) -> list[PlacementResult]:
    """place_all's work once the candidates and chip bounds are known.
    'greedy': JJ first (up to num_jjs_to_try attempts, each trying the pad
    block positions centred first), then Hall / Ring on the flakes left,
    kept clear of the JJ devices. 'search': JJ, Hall and Ring options in one
    branch-and-bound (search.py), starting from that greedy layout."""
    if config.search.strategy not in ('search', 'greedy'):
        raise ValueError(f"search.strategy must be 'search' or 'greedy', got {config.search.strategy!r}")
    if config.search.strategy == 'search':
        from .search import place_all_search
        return place_all_search(config, candidates, chip_bounds)
    jj_done, jj_geom = _place_jj_greedy(config, candidates, chip_bounds)
    rest = [c for c in candidates if id(c) not in jj_done]
    others = _place_greedy(config, rest, chip_bounds, obstacles=jj_geom)
    by_id = {id(r.candidate): r for r in others}
    return [jj_done.get(id(c)) or by_id[id(c)] for c in candidates]


def _place_jj_greedy(config: ContactPlacementConfig, candidates: list[FlakeCandidate],
                     chip_bounds: ChipBounds | None) -> tuple[dict[int, PlacementResult], BaseGeometry]:
    """JJ attempts in score order, up to config.num_jjs_to_try (failed attempts
    count). Returns the placed ones by id(candidate), and what they claim
    (each device area grown by min_device_spacing) for everything placed
    after them.

    Only devices already placed block a JJ device (plus min_device_spacing
    between device areas). Other candidate flakes do NOT: a JJ device's metal
    may cover a flake that gets no device (user, 2026-12-15) -- unlike Hall /
    Ring, which avoid every candidate flake."""
    done: dict[int, PlacementResult] = {}
    claimed: BaseGeometry = GeometryCollection()
    if config.num_jjs_to_try <= 0:
        return done, claimed
    areas: BaseGeometry = GeometryCollection()
    attempts = 0
    for candidate in candidates:
        if attempts >= config.num_jjs_to_try:
            break
        attempts += 1
        res = place_jj(candidate.vertices_um, config.jj, claimed, chip_bounds, areas)
        if res is not None:
            done[id(candidate)] = PlacementResult(candidate=candidate, mode='jj', result=res)
            areas = unary_union([areas, res.device_area])
            claimed = unary_union([claimed, _committed_geometry('jj', res)])
    return done, claimed


def _place_greedy(config: ContactPlacementConfig, candidates: list[FlakeCandidate],
                  chip_bounds: ChipBounds | None, obstacles: BaseGeometry | None = None) -> list[PlacementResult]:
    """The original one-pass placement: Hall attempts in score order (up to
    num_halls_to_try, size-gated), then Ring attempts over the rest (up to
    num_rings_to_try). Also the search's starting layout (search.py)."""
    results = {id(c): PlacementResult(candidate=c, mode=None, result=None) for c in candidates}

    # Every chosen flake's own body, kept separate from `occupied_contacts`
    # (which only ever holds successfully PLACED geometry). A candidate's
    # own body must never be checked against ITSELF -- its cut mask/internal
    # contacts legitimately sit inside/at the edge of its own contour, which
    # is correct, not a collision (confirmed empirically: seeding a flake's
    # own body into its own `occupied` made every placement fail). Each
    # attempt instead gets occupied_contacts + every OTHER chosen flake's
    # body, so an early flake's contacts still can't intrude into a later,
    # not-yet-processed flake's body, without self-colliding.
    bodies: dict[int, BaseGeometry] = {id(c): ShapelyPolygon(c.vertices_um) for c in candidates}
    # obstacles: what was placed before this pass (the JJ devices' claimed areas)
    occupied_contacts: BaseGeometry = obstacles if obstacles is not None else GeometryCollection()
    # Pads placed so far, kept separately too: a new pad must keep
    # min_pad_spacing from these, not merely avoid overlapping them.
    placed_pads: BaseGeometry = GeometryCollection()

    def occupied_for(candidate: FlakeCandidate) -> BaseGeometry:
        other_bodies = [b for cid, b in bodies.items() if cid != id(candidate)]
        return unary_union([occupied_contacts, *other_bodies]) if other_bodies else occupied_contacts

    hall_attempts = 0
    for candidate in candidates:
        if hall_attempts >= config.num_halls_to_try:
            break
        try:
            new_flake = largest_inscribed_rectangle(candidate.vertices_um)
        except ValueError:
            continue  # too small/degenerate to even measure -- not a real Hall attempt
        flake_length, flake_width = max(new_flake.width, new_flake.height), min(new_flake.width, new_flake.height)
        if flake_length < config.min_flake_length_for_hall or flake_width < config.min_flake_width_for_hall:
            continue  # below size gate -- not a real Hall attempt, doesn't consume the budget

        hall_attempts += 1
        hall_result = place_hall(candidate.vertices_um, config.hall, occupied_for(candidate), chip_bounds, placed_pads)
        if hall_result is not None:
            results[id(candidate)] = PlacementResult(candidate=candidate, mode='hall', result=hall_result)
            occupied_contacts = unary_union([occupied_contacts, _committed_geometry('hall', hall_result)])
            placed_pads = unary_union([placed_pads, *[p.pad for p in hall_result.external]])

    ring_attempts = 0
    for candidate in candidates:
        if results[id(candidate)].mode is not None:
            continue  # already placed via Hall
        if ring_attempts >= config.num_rings_to_try:
            break
        ring_attempts += 1
        ring_result = place_ring(candidate.vertices_um, config.ring, occupied_for(candidate), chip_bounds, placed_pads)
        if ring_result is not None:
            results[id(candidate)] = PlacementResult(candidate=candidate, mode='ring', result=ring_result)
            occupied_contacts = unary_union([occupied_contacts, _committed_geometry('ring', ring_result)])
            placed_pads = unary_union([placed_pads, *[p.pad for p in ring_result.external]])

    return [results[id(c)] for c in candidates]
