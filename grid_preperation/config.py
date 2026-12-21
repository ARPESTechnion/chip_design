"""
Configuration for the automated flake -> CIF export & placement pipeline.

Reuses flake_detection's DetectionConfig for color/marker ranges (single source
of truth with the detection pipeline) and adds fields specific to calibration,
polygon export, and master-template placement.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

try:
    from flake_detection.config import DetectionConfig
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from flake_detection.config import DetectionConfig


RETIRED_KEYS = frozenset({
    # polygon outlines used to come from grayscale edge detection; they are
    # now the model-selected clusters' own masks (polygons.py, 2026-12-16).
    # Older config files still carry these: ignored on load.
    'edge_blur_kernel', 'edge_canny_low', 'edge_canny_high', 'edge_close_kernel', 'edge_close_iterations',
})


@dataclass
class CifExportConfig:
    """
    Full configuration for the flake -> CIF export & placement pipeline.

    Pipeline overview:
      1. Marker detection — find the top-2 crosshair markers (geometric only,
         no OCR: the filename gives the left marker's grid ID, the right
         marker's grid ID is inferred as the next column letter).
      2. Calibration     — 2-marker pixel<->um affine transform.
      3. Polygon export  — whole-image target-color contour extraction,
         vertex-limit splitting, transform to um.
      4. CIF write       — write a per-image CIF, optionally splice into a
         master template CIF at the filename-derived grid placement.
    """

    # ------------------------------------------------------------------ #
    # Detection config (color ranges, marker pink/bright ranges)          #
    # ------------------------------------------------------------------ #

    detection_config_path: str = "flake_detection/config/orange_flakes_tuned.json"
    """Path to a DetectionConfig JSON — reused as-is for flake color range and
    marker pink/bright-threshold ranges, so detection and export never disagree
    on what counts as "flake color" or "marker"."""

    flake_detection_output_dir: Optional[str] = None
    """A flake_detection run's own --output folder (contains contours/,
    written by flake_detection.detector.write_contours_json). If set, each
    image's own flake_detection contours + real scores are read from
    <this>/contours/<image_stem>.json and transformed through THIS image's
    own calibration into <output>/flakes/<image_stem>.json -- the input
    contact_placement uses to know which regions are real, flake_detection-
    selected flakes (with their real score) rather than re-deriving/matching
    a second, independent segmentation. If None, or no matching contours
    file exists for an image, that image's flakes/<stem>.json is just an
    empty list -- never a guess."""

    # ------------------------------------------------------------------ #
    # Channel selection (channels_model) -- reconstructs a posterized       #
    # image from the trained model's cluster selection, BEFORE marker      #
    # detection / calibration / polygon extraction all run against it      #
    # instead of the raw original.                                         #
    # ------------------------------------------------------------------ #

    channels_model_onnx_path: str = "channels_model/model/channels_model.onnx"
    """Trained channels_model export (see channels_model/export.py). Must
    exist before running the pipeline -- checked once up front in run(),
    rather than failing confusingly per-image."""

    channels_model_threshold: Optional[float] = None
    """Decision threshold for "keep this cluster" (model probability above
    it). None = use the threshold chosen by cross-validation and stored in
    the ONNX file (0.5 for models that store none); a number overrides it."""

    channels_max_patches: Optional[int] = 2000
    """A cluster the model chose is dropped when it splits into more than
    this many patches (of at least channels_patch_min_px pixels): speckle or
    background, not flakes. In the 782 training images only 1 of 2850 clusters
    labelled "keep" has more than 2000; a safety net against rare bad
    selections. Clusters kept for a detected flake (channels_keep_detected_
    flakes) are exempt. Affects the CIF outlines only, not the image marker
    detection reads (a speckled cluster can also hold the marker outlines).
    None = off."""

    channels_patch_min_px: int = 10
    """Smallest patch counted by channels_max_patches, in pixels."""

    channels_keep_detected_flakes: bool = True
    """Keep every cluster that makes up a flake flake_detection chose (read
    from flake_detection_output_dir/contours/), whatever the model scores it,
    so a flake whose colour is close to the substrate never vanishes from the
    CIF. Needs flake_detection_output_dir; off = the model alone decides."""

    channels_keep_flake_min_fraction: float = 0.05
    """A cluster counts as part of a detected flake when it covers at least
    this fraction of that flake's area (channels_keep_detected_flakes)."""

    channels_keep_flake_min_enrichment: float = 3.0
    """...and only when that share is at least this many times the cluster's
    share of the whole image: the cluster is concentrated on the flake. Keeps
    out the substrate, which is most of the image but also the edge of every
    flake outline."""

    channels_n_clusters: int = 8
    channels_cluster_median_win: int = 5
    """Must match whatever channels_model_onnx_path was actually trained
    with (see channels_model/model/effective_config.json) -- these values
    determine which color clusters get computed and fed to the model, so a
    mismatch here silently feeds the model channels it was never trained on.
    Defaults match the current trained model (n_clusters=8, median_win=5)."""

    channels_cache_dir: str = "grid_preperation/data/channels_cache"
    """Disk cache for computed color-cluster channels (see
    channels_model.matlab_clustering.create_channels_cached). Deliberately
    NOT channels_model's own training cache dir: confirmed empirically that
    grid_preperation's image folder(s) (e.g. flakes/all) and
    channels_model/data/images can contain UNRELATED images sharing the
    same stem at different resolutions (e.g. both have an AU.png) -- reusing
    the training cache_dir guarantees cache misses (and wasted probe reads)
    for every such collision. create_channels_cached validates cache hits
    against the real image's shape and recomputes on a mismatch, so this is
    a safety/performance choice, not a correctness requirement -- but a
    dedicated cache_dir avoids the collision entirely."""

    # ------------------------------------------------------------------ #
    # Calibration (marker geometry + pixel<->um transform)                #
    # ------------------------------------------------------------------ #

    grid_pitch_um: float = 200.0
    """
    Real-world spacing between adjacent grid letters (e.g. AA to AB) — one
    single physical grid, used both to derive scale_um_per_px + rotation from
    the two detected marker pixel positions AND to convert a filename-derived
    grid ID into an absolute placement position on the master template (see
    placement_x_offset_um / placement_y_offset_um below). Confirmed by the
    user: markers AA/AB etc. are 200um apart, and the master template
    (grid_preperation/BaseGrid.cif) uses that same grid.

    This — along with the offsets below — is the one thing in this file you
    should expect to change per dataset: the pipeline works for any grid
    pitch and any image scale, as long as this value matches what was
    actually used to lay out the markers on your chip. Do not assume a
    printed scale-bar overlay (if present) reflects this value; it may not.
    """

    placement_x_offset_um: float = -2400.0
    """X (um) of grid column 'A' (idx 0). X_um = placement_x_offset_um +
    col_idx * grid_pitch_um."""

    placement_y_offset_um: float = 2400.0
    """Y (um) of grid row 'A' (idx 0). Y_um = placement_y_offset_um -
    row_idx * grid_pitch_um."""

    # The general grid: where every marker is on the chip, as
    #     marker(row, col) = grid_origin_um + col * grid_column_step_um + row * grid_row_step_um
    # (row = the ID's first letter, col = its second; A = 0). Each is an
    # [x, y] pair in um, or null for the classic grid above. Set them when a
    # chip's grid is not "columns go right, rows go DOWN, same pitch both ways"
    # -- e.g. JJ0001, whose rows go UP (row A at the bottom), or a grid with
    # different pitches along the two axes, or one rotated on the chip.
    # Calibration needs nothing else: it takes scale and rotation from the
    # two markers' positions given by this formula (see
    # calibration._placement_um / calibrate), whichever directions they are.
    # The image itself is still assumed not mirrored relative to the chip
    # (image Y down = chip Y up after rotation): two markers cannot tell a
    # mirrored image apart.

    grid_origin_um: Optional[list[float]] = None
    """[x, y] (um) of marker AA. null = [placement_x_offset_um,
    placement_y_offset_um]."""

    grid_column_step_um: Optional[list[float]] = None
    """[dx, dy] (um) from one column to the next (AA -> AB). null =
    [grid_pitch_um, 0]: columns go right."""

    grid_row_step_um: Optional[list[float]] = None
    """[dx, dy] (um) from one row to the next (AA -> BA). null =
    [0, -grid_pitch_um]: rows go down. [0, +pitch] for rows that go up."""

    def grid_vectors(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """(origin, column_step, row_step) of the grid, in um -- the general
        fields where set, else the classic placement_*_offset_um / grid_pitch_um
        ones. Raises ValueError for a malformed or degenerate grid."""
        def pair(name: str, value, default: tuple[float, float]) -> tuple[float, float]:
            if value is None:
                return default
            if len(value) != 2:
                raise ValueError(f"{name} must be [x, y] (2 numbers), got {value!r}")
            return float(value[0]), float(value[1])
        origin = pair('grid_origin_um', self.grid_origin_um,
                      (self.placement_x_offset_um, self.placement_y_offset_um))
        col = pair('grid_column_step_um', self.grid_column_step_um, (self.grid_pitch_um, 0.0))
        row = pair('grid_row_step_um', self.grid_row_step_um, (0.0, -self.grid_pitch_um))
        if abs(col[0] * row[1] - col[1] * row[0]) < 1e-9:
            raise ValueError(f"grid_column_step_um {list(col)} and grid_row_step_um {list(row)} are parallel "
                             "(or zero): they must span the chip")
        return origin, col, row

    def grid_marker_um(self, row_idx: int, col_idx: int) -> tuple[float, float]:
        """Absolute (X_um, Y_um) of the marker at (row_idx, col_idx)."""
        (ox, oy), (cx, cy), (rx, ry) = self.grid_vectors()
        return ox + col_idx * cx + row_idx * rx, oy + col_idx * cy + row_idx * ry

    def grid_indices_at(self, x_um: float, y_um: float) -> tuple[float, float]:
        """The inverse of grid_marker_um: (row, col) as floats -- round them
        for the nearest marker."""
        (ox, oy), (cx, cy), (rx, ry) = self.grid_vectors()
        dx, dy = x_um - ox, y_um - oy
        det = cx * ry - cy * rx
        return (cx * dy - cy * dx) / det, (dx * ry - dy * rx) / det

    marker_search_top_fraction: float = 0.35
    """Only search this top fraction of the image height for crosshair markers
    — they are always the top 2 boxes."""

    crosshair_use_substrate_mask: bool = True
    """Whether markers.find_top_markers tries the substrate-HSV exclusion
    mask (markers._non_substrate_mask, hue/saturation-range based) as a
    candidate source at all. See crosshair_use_otsu_mask -- at least one of
    the two must be True. Both True (the default) tries substrate-HSV
    alone, then Otsu-V alone, then both pooled as a last resort (see
    find_top_markers); with only one True, that single mask is tried once,
    with no fallback."""

    crosshair_use_otsu_mask: bool = True
    """Whether markers.find_top_markers tries the per-image Otsu V-channel
    mask (markers._otsu_v_mask, brightness-based, no color dependence at
    all) as a candidate source. See crosshair_use_substrate_mask. The
    mask image is always written to <output>/otsu_mask/ regardless of this
    flag (see find_top_markers) -- this flag only controls whether it's
    actually USED for detection, not whether it's computed/saved."""

    crosshair_use_arm_triangulation: bool = True
    """Whether markers._find_candidates includes markers._triangulate_from_arms
    (direct triangulation from 2-3 surviving arm segments, no core blob or
    matchable whole-shape template correlation needed at all) as a
    candidate source, on EVERY mask tried (unlike crosshair_use_substrate_mask/
    crosshair_use_otsu_mask, this isn't itself a separate mask -- it's a
    third STRATEGY layered onto whichever mask(s) are already enabled).
    Added for a real, confirmed Ta2009 case: several markers are missing
    their core square AND one arm in the source photo itself, recoverable
    only by triangulating the true center from the 2-3 arms that survive.
    Verified safe on flakes/all and TS34001 (zero regressions, one TS34001
    image newly fixed) -- default True. Set False to fall back to only the
    original two strategies, e.g. to isolate/compare behavior."""

    non_substrate_mask_open_px: int = 0
    """Optional light morphological opening (kernel size, px) applied to
    markers._non_substrate_mask before whole-template correlation. 0 (the
    default) means no change to every existing dataset's own mask. See
    _non_substrate_mask's own docstring for why this isn't just always-on:
    the original crosshair's arms are documented as the least color-stable,
    thinnest (1-2px) part of a real image, and an opening aggressive enough
    to matter risks eroding those away outright -- never actually needed
    (or tested) on Ta2009/TS34001/flakes/all/TaS2011. Added for TaS2005,
    whose own thicker-stroke marker tolerates it fine and whose own
    substrate has real background speckle noise that otherwise drags
    whole-template correlation below crosshair_whole_match_threshold."""

    marker_template_path: Optional[str] = None
    """Filename (resolved relative to this module's own directory, same as
    the original hardcoded crosshair_template.png) of the reference crop
    used for whole-shape correlation matching
    (markers._find_whole_template_candidates / markers._template_core_offset).
    None (the default) uses "crosshair_template.png" -- the original small
    plain-cross template every dataset so far has shared. Override per-dataset
    when a different marker design or scale is used: matchTemplate's
    normalized correlation is shape- AND scale-sensitive, so a mismatched
    template will not correlate well even on a perfectly real marker, even
    though the separate core+arm-evidence strategy (crosshair_core_min_extent
    etc.) is already scale-adaptive per-image and may still work unchanged
    against a same-topology ("+"-shaped core and arms) marker of a different
    size. Added for TaS2005's larger, tick-flanked reference-corner marker
    (visually distinct from its own dataset's plain grid crosshairs) --
    see grid_preperation/config/TaS2005.json."""

    marker_template_center_px: Optional[list[float]] = None
    """[x, y], in the template image's own pixels, of the point that IS the
    marker's position (what calibration aligns to the grid). None (the
    default) measures it automatically: the centre of the template's most
    square solid part (markers.template_core_offset_of) -- right for a
    crosshair's core, wrong for a marker without one single square core,
    e.g. JJ0001's two squares touching at a corner, whose position is the
    point where they touch. Set it for such a template, and normally turn
    marker_refine_enabled off too (refining snaps to one square)."""

    marker_refine_enabled: bool = True
    """Refine each found marker position onto the nearest solid square core
    in the image (marker_refine_half_px and the marker_refine_* shape
    filters). Turn off for a marker whose position is not the centre of one
    square (see marker_template_center_px): the template match position is
    then used as is."""

    marker_refine_mode: str = 'square_core'
    """How marker_refine_enabled refines a position: 'square_core' (the
    default) snaps to the centre of the most square solid blob nearby -- a
    crosshair's core; 'marker_part' matches only the template's marker shape
    (the part at its reference point, see marker_template_center_px --
    without the letters) within marker_refine_half_px of the whole-template
    match, and takes the reference point there. For a marker made of
    several parts with a letter block in the template (JJ0001: two squares
    touching at a corner), where the whole-template match drifts with the
    letters' width -- by up to ~110 px for narrow letters like I, J, L, so
    marker_refine_half_px must be larger than that."""

    crosshair_core_min_area: int = 200
    crosshair_core_max_area: int = 5000
    crosshair_core_min_extent: float = 0.75
    """
    min_area/max_area are WIDE sanity bounds only, not the real filter --
    the actual per-candidate area window is auto-detected PER IMAGE from
    the image's own real content (see markers._typical_core_area), because
    a fixed absolute pixel-area range does not generalize across
    datasets/batches captured at different pixel scales: plain grid-dot
    squares measured ~800-980px area, ~30x30px bbox on a real TS34001
    image, but ~1300-1800px area, ~40-50px bbox on flakes/all -- both real
    core sizes, not noise, and a filter tight enough for one silently
    rejected almost every real core in the other (confirmed as a real
    regression: flakes/all's own success rate fell from 17/19 to 6/19
    before this was made scale-adaptive). min_area/max_area just need to
    comfortably bracket EVERY dataset's real core size with margin.

    crosshair_core_min_extent is the fill ratio (area / bounding-box area)
    a blob must still clear regardless of the auto-detected size window --
    i.e. a solid, squarish blob. A real CROSSHAIR's own core measured
    extent 0.83 on a real TS34001 image (small notches where its arms
    connect eat into its own fill ratio slightly), clearly lower than an
    isolated grid dot's own 0.92-0.98 -- this must stay comfortably below
    that (0.75, not 0.85) or real crosshair cores get filtered out before
    arm-evidence is even checked (confirmed as a real bug this threshold
    caused). Matches a crosshair's own core AND a plain grid-dot square
    equally (same shape) — see crosshair_arm_min_count/
    crosshair_arm_min_fraction for how the two get told apart. NOT
    template-matched against crosshair_template.png (an earlier version of
    this used a core-only sub-crop of the template for that, and it was a
    real dead end: the template's own core renders much larger/fuzzier
    within its own crop than a real core's crisp, small, flat-colored
    square in the reconstructed image — a genuine shape/scale mismatch,
    not a threshold problem).
    """

    crosshair_whole_match_threshold: float = 0.5
    """
    Minimum normalized cross-correlation score (cv2.TM_CCOEFF_NORMED,
    matched against the FULL crosshair_template.png -- core AND all 4
    arms together) for a candidate from markers._find_whole_template_candidates,
    the ORIGINAL whole-shape detection this module used before
    core+arm-evidence (crosshair_core_*/crosshair_arm_*) was added
    alongside it as a complementary source, not a replacement -- confirmed
    necessary: core+arm-evidence alone, even made scale-adaptive, still
    missed real markers on flakes/all whose full shape was actually
    intact (the common case); this whole-shape match catches those
    directly and cheaply, while core+arm-evidence covers the less common
    case of one broken arm. See markers._find_candidates for how the two
    are merged.
    """

    crosshair_arm_min_fraction: float = 0.3
    """A candidate's own arm-evidence strip (see markers._arm_evidence_count)
    in a given direction (left/right/up/down) counts as "arm present" once
    at least this fraction of it is non-substrate. Loose on purpose — real
    arms are thin (1-2px) within a much wider check strip, so even a
    partially-broken arm should still clear this."""

    crosshair_arm_min_count: int = 2
    """A core candidate is confirmed as a real crosshair once at least this
    many of its 4 arm directions show evidence (see crosshair_arm_min_fraction) —
    deliberately less than 4, so ANY single arm broken by color variance
    doesn't sink an otherwise-real marker (the whole reason this two-stage
    core+arm design replaced the old single whole-shape template match).
    A plain grid-dot square (same core shape, zero arms) should score 0 here
    regardless of this threshold; raise toward 3-4 only if real debris blobs
    are still being confirmed as markers."""

    crosshair_nms_radius_px: float = 100.0
    """Non-max-suppression radius for merging duplicate correlation peaks
    belonging to the same physical marker (observed duplicate peaks within
    ~60px of the true peak) — must stay well below the true marker-to-marker
    separation (observed ~1100-1200px) so the two real markers are never
    merged into one."""

    crosshair_score_gap_min: float = 0.06
    """If a 3rd candidate's score is within this margin of the 2nd, the
    top-2 ranking is ambiguous -> alert rather than silently picking a
    pair. Matters most for whole-template-match hits (score 4+correlation,
    a continuous value) -- confirmed as a real, serious bug on Ta2009 at
    the old default (0.03): cv2.matchTemplate's normalized correlation can
    score an unrelated blob (e.g. a flake) ALMOST as high as a real,
    fainter crosshair match elsewhere in the same image (observed gap
    0.038-0.053 between a false 2nd-place hit and the real 3rd-place
    marker it silently displaced), corrupting that image's whole
    calibration with no alert at all. Raised from 0.03 to 0.06 specifically
    to catch that gap range -- verified this has ZERO effect on flakes/all
    or TS34001 (identical pass counts at every value tested, 0.03 through
    0.15), so the extra margin costs nothing on datasets that were already
    unambiguous; on Ta2009 it converts a few previously-silent-wrong
    results into correctly-flagged alerts (safer, matches this whole
    module's own "alert rather than guess" philosophy) at the cost of a
    few previously-correct-by-luck results also alerting unnecessarily."""

    marker_min_separation_px: float = 200.0
    """Minimum pixel distance between the two top markers. Below this, the pair
    is almost certainly wrong (picked noise or duplicate peaks of the same
    marker) -> alert."""

    marker_max_separation_px: float = 1800.0
    """Maximum plausible pixel distance between the two top markers -> alert if
    exceeded (implies wrong blobs were picked)."""

    max_marker_row_skew_ratio: float = 0.15
    """The two markers must be roughly horizontally aligned (same grid row).
    If |dy_px| / |dx_px| exceeds this ratio, alert — implies the wrong blobs
    were selected or the image has unexpected rotation for the base case."""

    marker_refine_half_px: int = 90
    """
    After template matching + validation (which use the coarser, more
    robust template-matched position), each marker position is refined to
    the crosshair's actual solid core within a window of this half-size —
    per image, not a single fixed template-wide correction. Falls back to
    the unrefined position if no plausible core is found nearby (e.g. too
    much nearby clutter) rather than guessing.

    Raised from 25 to 90 -- confirmed as a real bug at 25: a real coarse
    (pre-refine) position can land far enough from the true core (~70px,
    observed on a real image) that the old, narrower window never reached
    it at all, silently falling back to the imprecise coarse position with
    no error. Verified safe: comparing every marker's own refined position
    at half=25 vs half=90 across two full datasets, only the ONE actually-
    broken marker moved (by the expected amount, landing on the real
    core) -- nothing else shifted by more than a few px, so the wider
    window isn't accidentally catching unrelated content elsewhere. Still
    comfortably below marker_min_separation_px (200) -- can't reach into a
    neighboring marker's own territory.

    Refinement (markers._refine_marker_center) runs on the reconstructed
    image (see channel_selection.py), where the crosshair's solid core
    renders as a flat, exact color -- a channels_model cluster color, not
    the noisy antialiased blend it was in the original photo. Rather than
    matching against a single, manually-measured reference color (H/S +
    tolerances, an earlier version of this field's own design -- had to be
    re-measured by hand from a real reconstructed/*.png every time a new
    batch's lighting shifted the core's real HSV value, confirmed as a
    real recurring maintenance cost), it self-calibrates: within this
    window, find the marker_refine_top_v_colors_n colors with the highest
    V (brightness) actually present, and for each, isolate its own
    exact-color blob nearest the window's center -- whichever candidate is
    more squarish (marker_refine_min_extent) is the core, no reference
    color needed at all. Confirmed directly on a real batch: the OLD
    fixed-reference approach silently fell back to the unrefined (biased)
    position on 2/3 of one dataset's markers (core color had drifted
    outside the tolerance window on many images); this self-calibrating
    version refined ALL of them, every one landing on a clean, high-extent
    (0.8-1.0) square.
    """

    marker_refine_top_v_colors_n: int = 2
    """How many of a refine window's own brightest (highest-V) distinct
    colors marker_refine_half_px's search considers as possible-core
    candidates. 2 covers the core itself plus whichever single other color
    (typically an attached arm segment) happens to be next brightest -- the
    squareness comparison between candidates, not the color choice itself,
    is what actually picks the core, so raising this mostly just adds more
    (losing) candidates to that comparison rather than changing the
    result, unless a batch's real core color is further down the
    brightness ranking than usual."""

    marker_refine_min_area: int = 100
    marker_refine_max_area: int = 5000
    marker_refine_min_extent: float = 0.55
    marker_refine_max_aspect: float = 1.5
    """Shape filter for the refined core blob: plausible area range (px),
    minimum fill ratio (area / bounding-box area), and maximum aspect
    ratio (bounding-box longer side / shorter side). max_area matches
    crosshair_core_max_area's own WIDE sanity-bound convention (not a real
    per-image filter -- squareness/extent does the actual discriminating,
    see below) rather than a tight absolute pixel cap: confirmed as a real
    bug on Ta2009 (raised from 1500 -- too tight for ANY dataset, really:
    flakes/all's own real cores were already documented up to ~1800px) --
    a real core measuring 1992px was silently excluded outright by the old
    1500 cap, before squareness ever got a chance to compare it against
    anything, so refine fell back to a same-colored, in-range fragment of
    an adjacent letter instead (Ta2009's CR.png, confirmed via direct pixel
    inspection). Same 1.5 aspect convention as markers._find_core_blobs's
    own squareness check. extent ALONE is not enough to reject a thin bar
    -- a solid, thin rectangle can have extent even closer to 1.0 than a
    real (rounded-corner) square core, since fill ratio doesn't penalize
    elongation at all. Confirmed as a real bug on a real image: a thin
    ~35x4px strip of the SAME exact core color (likely a stray fragment of
    the adjacent letter, which shares the core's own color -- see
    marker_refine_top_v_colors_n) scored a HIGHER extent (0.98) than the
    real core (0.95, aspect 1.47) and won
    the refinement, landing the final marker position on empty background
    partway toward the letter instead of on the real core."""

    draw_marker_centers: bool = False
    """When True, every image that successfully finds its top-2 markers
    gets a copy of its reconstructed image saved to
    <output>/marker_centers/<stem>.png with a cross drawn at each final
    (refined) marker position -- red for the left/filename marker, green
    for the right one -- so misdetection/misalignment can be diagnosed by
    eye instead of only from pass/fail counts and reasons. Off by default
    (extra per-image file I/O with no effect on detection itself). Only
    written for images that actually succeed -- an alerted image has no
    marker positions to draw."""

    interactive_alignment: bool = False
    """
    If True, grid_preperation.run.run() pauses between marker DETECTION and
    everything that consumes it (calibration, polygon extraction, CIF
    write, template placement) to launch an interactive Tkinter window (see
    grid_preperation.ui): one image at a time, its two calibration
    crosshairs drawn red (left/filename marker) and green (right marker,
    one grid column over) on top of the reconstructed image -- DRAG either
    cross to correct its position, including placing both from scratch on
    an image where automatic detection failed outright.

    Per-image "Save Changes" writes marker_overrides/<stem>.json (a
    permanent override: automatic detection is skipped for that image on
    EVERY future run, interactive or not, until that file is deleted by
    hand); "Reset Changes" reverts to whatever was last saved there (or,
    if never saved, back to the original starting position -- automatic
    detection's own result, or a placeholder pair to drag into place if
    detection failed); "Skip All" ends the review outright (confirms
    first) -- any image whose edits were never explicitly saved proceeds
    with whatever it already had (automatic detection's result, an
    earlier override, or an alert if detection failed and was never
    corrected).

    When running through all_code.py's full pipeline, this flag is also
    gated by PipelineConfig.interactive (the same master switch
    flake_detection.interactive_review is gated by) -- set both to
    actually see the window.
    """

    # ------------------------------------------------------------------ #
    # Polygon export                                                       #
    # ------------------------------------------------------------------ #

    polygon_simplify_px: float = 0.7
    """Each outline is simplified (Douglas-Peucker) to within this many
    pixels before export. The outlines come from the selected clusters'
    masks and follow every pixel step; 0.7 px removes the staircase (a
    177-vertex flake becomes 71) so flakes stay under max_vertex_n instead
    of being cut into pieces. 0 = off."""

    gds_min_area: int = 500
    """Minimum contour area (px) to export as a polygon. Defaults to match
    DetectionConfig.min_flake_area so export and detection agree on "real" vs.
    noise. Cheap pre-filter, applied before the more expensive min_flake_score
    scoring below."""

    min_flake_score: float = 0.0
    """
    Minimum quality score [0-1] a candidate region must reach to be exported
    as a polygon at all — this pipeline's own threshold, independent of
    flake_detection's min_final_score (which only controls which *images* are
    worth reviewing, not which regions within an already-selected image get
    exported). Uses the exact same scoring formula as flake_detection
    (color_fraction / texture / isolation, weighted by the referenced
    DetectionConfig's color_fraction_weight / texture_score_weight /
    isolation_score_weight) so the two thresholds mean the same thing, just
    apply at different stages. Start at 0.0 (export everything past
    gds_min_area), inspect cif_export_results.json's per-polygon scores,
    then raise to filter.
    """

    closing_kernel_size: int = 0
    """Morphological closing kernel (odd; 0 = disabled) applied to the target-
    color mask before contour extraction, to bridge small internal gaps in a
    single flake without merging separate flakes."""

    max_vertex_n: int = 100
    """CIF polygon vertex cap — matches P.Max_Vertex_N in GDS_Code.m. Any
    contour with more vertices is recursively split."""

    flake_layer_palette: list = field(default_factory=list)
    """
    CIF layer number -> representative RGB color, used to SEED
    cif_io.LayerPalette. A polygon's color is quantized (palette_quantize_step)
    and reuses an existing entry only on an EXACT match; otherwise it gets
    its own dynamically-allocated layer with its own color (see
    cif_io.LayerPalette, shared across the whole run so the same real-world
    color always lands on the same layer everywhere, and different classes
    never collide onto the same layer just for being nearby in RGB space --
    an earlier nearest-neighbor-radius version of this did exactly that and
    was removed).

    Empty by default -- deliberately NOT the 6 "Flake" layers (101-106,
    dark-to-light gradient) pre-declared in grid_preperation/BaseGrid.cif's
    own layer-names header. Those were a fixed legacy thickness-gradient
    scheme from before polygons were colored by their real channels_model
    cluster color (see polygons.py's module docstring); confirmed empirically
    that they actively cause wrong colors now -- e.g. a real cluster color of
    RGB(160,111,124) landed within the old max_distance=60 of that palette's
    layer 104 RGB(202,99,101) and got silently forced onto the wrong color.
    Since every polygon's color now comes from an actual measured cluster
    (not an approximate flake-thickness guess), no fixed seed palette is
    needed or wanted -- every distinct real cluster color earns its own
    layer, quantized (palette_quantize_step) only for genuine near-duplicates
    across images, never snapped onto an unrelated color. Only set this if
    you specifically want new colors to defer to some other pre-existing
    palette (e.g. a different --template with its own layer scheme).
    """

    palette_quantize_step: int = 24
    """Dynamically-allocated layer colors are rounded to the nearest
    multiple of this (per RGB channel) so near-duplicate colors reuse the
    same dynamic layer instead of each spawning a new one."""

    # ------------------------------------------------------------------ #
    # CIF output / placement                                              #
    # ------------------------------------------------------------------ #

    place_images_without_flakes: bool = False
    """If True, all_code.py passes EVERY input image to grid_preperation,
    not only those with at least one chosen flake from flake_detection, so
    images with no (usable) flakes are exported and placed on the chip too
    (their channel-selected polygons). False = the old behaviour: images
    without a chosen flake are left out. Running grid_preperation.run on
    its own always processes every image in --input_folder."""

    template_cif_path: Optional[str] = "grid_preperation/BaseGrid.cif"
    """Master CIF to splice exported polygons into. If None, only per-image
    CIF files are written and no placement is attempted."""

    # ------------------------------------------------------------------ #
    # Serialization helpers                                               #
    # ------------------------------------------------------------------ #

    def save(self, path: str | Path) -> None:
        """Persist config to JSON for reproducibility."""
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> CifExportConfig:
        """Load config from a JSON file. Keys prefixed with '_' are comments."""
        with open(path) as f:
            data = json.load(f)
        data = {k: v for k, v in data.items() if not k.startswith('_') and k not in RETIRED_KEYS}
        cfg = cls(**data)
        cfg.grid_vectors()   # a malformed grid fails here, with the file named by the caller
        return cfg

    def load_detection_config(self) -> DetectionConfig:
        """Load the referenced DetectionConfig (color/marker ranges)."""
        return DetectionConfig.load(self.detection_config_path)
