"""
CIF templates for the Chip & Grid view: read one for drawing (layers with
their CleWin colours, boxes and polygons in um), and turn an image of a
grid into a CIF mask.

Reading handles the flat, single-symbol CIF CleWin writes (BaseGrid.cif):
`L` layer selectors, `B w h cx cy` boxes and `P x y ...` polygons inside one
`DS` symbol, scaled by that symbol's DS like
contact_placement.cif_export.chip_bounds_from_cif. Symbol calls with
transforms are not applied (the symbol is drawn where it is defined).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CIF_BASE_UM_PER_UNIT = 0.01           # grid_preperation.cif_io._CIF_BASE_UM_PER_UNIT
EXPORT_DS = (1, 10)                    # what the pipeline writes: DS1 1 10 -> 0.001 um / unit
FALLBACK = ['#5c6bc0', '#26a69a', '#ef6c00', '#8d6e63', '#ab47bc', '#78909c', '#d4e157', '#ec407a']
_HEADER_RE = re.compile(r'L\s+(\w+)\s*;\s*\(CleWin:\s*\S+\s+[^/]*/([0-9a-fA-F]{8})\s+([0-9a-fA-F]{8})')
_COMMENT_RE = re.compile(r'\([^)]*\)')


@dataclass
class CifLayer:
    name: str
    fill: str                     # '#rrggbb'
    outline: str
    boxes: list = field(default_factory=list)      # (x0, y0, w, h) in um
    polygons: list = field(default_factory=list)   # (N, 2) arrays in um

    @property
    def count(self) -> int:
        return len(self.boxes) + len(self.polygons)


@dataclass
class CifDrawing:
    path: Path
    layers: dict[str, CifLayer]
    bounds: tuple[float, float, float, float] | None


def _clewin_hex(h: str) -> str:
    """CleWin colour 'aaBBGGRR' -> '#rrggbb'."""
    h = h.lower()
    return f'#{h[6:8]}{h[4:6]}{h[2:4]}'


def _is_whiteish(c: str) -> bool:
    return all(int(c[i:i + 2], 16) > 0xf0 for i in (1, 3, 5))


def read_cif(path: str | Path) -> CifDrawing:
    path = Path(path)
    text = path.read_text(errors='replace')
    colours = {}
    for m in _HEADER_RE.finditer(text):
        fill, outline = _clewin_hex(m.group(2)), _clewin_hex(m.group(3))
        if _is_whiteish(fill):          # e.g. L100: white fill, dark outline -> draw with the outline colour
            fill = outline
        colours[m.group(1)] = (fill, outline)
    body = _COMMENT_RE.sub('', text)
    um = None
    layers: dict[str, CifLayer] = {}
    cur: CifLayer | None = None
    xs, ys = [], []

    def layer(name: str) -> CifLayer:
        if name not in layers:
            fill, outline = colours.get(name, (FALLBACK[len(layers) % len(FALLBACK)],) * 2)
            layers[name] = CifLayer(name, fill, outline)
        return layers[name]

    for stmt in body.split(';'):
        st = stmt.strip()
        if not st:
            continue
        if st.startswith('DS'):
            m = re.match(r'DS\s*\d+\s+([\d.\-]+)\s+([\d.\-]+)', st)
            if m and um is None:
                um = CIF_BASE_UM_PER_UNIT * float(m.group(1)) / float(m.group(2))
        elif st.startswith('L'):
            parts = st.split()
            if len(parts) >= 2:
                cur = layer(parts[1])
        elif st.startswith('B') and cur is not None:
            nums = st[1:].split()
            if len(nums) >= 4:
                s = um or CIF_BASE_UM_PER_UNIT
                w, h, cx, cy = (float(v) * s for v in nums[:4])
                cur.boxes.append((cx - w / 2, cy - h / 2, w, h))
                xs += [cx - w / 2, cx + w / 2]
                ys += [cy - h / 2, cy + h / 2]
        elif st.startswith('P') and cur is not None:
            try:
                nums = np.array(st[1:].split(), float)
            except ValueError:
                continue
            if len(nums) >= 6 and len(nums) % 2 == 0:
                pts = nums.reshape(-1, 2) * (um or CIF_BASE_UM_PER_UNIT)
                cur.polygons.append(pts)
                xs += [pts[:, 0].min(), pts[:, 0].max()]
                ys += [pts[:, 1].min(), pts[:, 1].max()]
    bounds = (min(xs), min(ys), max(xs), max(ys)) if xs else None
    return CifDrawing(path, {k: v for k, v in layers.items() if v.count}, bounds)


# ------------------------------------------------------------ image -> mask --

@dataclass
class MaskSettings:
    threshold: int | None = None    # None = Otsu
    invert: bool = False            # True: dark features on a bright background
    blur_px: int = 0
    min_area_px: float = 20.0
    simplify_px: float = 1.0
    um_per_px: float = 1.0
    centre_x_um: float = 0.0        # where the image centre goes on the chip
    centre_y_um: float = 0.0
    layer: int = 108
    colour: tuple[int, int, int] = (96, 224, 96)


def image_mask(gray: np.ndarray, s: MaskSettings) -> tuple[np.ndarray, int]:
    """(binary mask 0/255, the threshold used)."""
    import cv2
    g = gray
    if s.blur_px and s.blur_px > 0:
        k = int(s.blur_px) * 2 + 1
        g = cv2.GaussianBlur(g, (k, k), 0)
    mode = cv2.THRESH_BINARY_INV if s.invert else cv2.THRESH_BINARY
    if s.threshold is None:
        t, mask = cv2.threshold(g, 0, 255, mode | cv2.THRESH_OTSU)
    else:
        t, mask = cv2.threshold(g, int(s.threshold), 255, mode)
    return mask, int(t)


def mask_polygons(mask: np.ndarray, s: MaskSettings) -> list[np.ndarray]:
    """Outer outlines of the white regions (pixel coordinates), simplified;
    holes are not kept."""
    import cv2
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        if cv2.contourArea(c) < s.min_area_px:
            continue
        if s.simplify_px > 0:
            c = cv2.approxPolyDP(c, s.simplify_px, True)
        if len(c) >= 3:
            out.append(c.reshape(-1, 2).astype(float))
    return out


def px_to_um(pts: np.ndarray, shape: tuple[int, int], s: MaskSettings) -> np.ndarray:
    """Image px (x right, y down) -> chip um (X right, Y up), image centre at
    (centre_x_um, centre_y_um)."""
    h, w = shape[:2]
    out = np.empty_like(pts, dtype=float)
    out[:, 0] = s.centre_x_um + (pts[:, 0] + 0.5 - w / 2) * s.um_per_px   # contour points are pixel centres
    out[:, 1] = s.centre_y_um - (pts[:, 1] + 0.5 - h / 2) * s.um_per_px
    return out


def mask_cif_text(polys_um: list[np.ndarray], s: MaskSettings, source: str = '') -> str:
    """A CleWin-style flat CIF (same DS as the pipeline's exports) holding the
    polygons on one layer."""
    unit = CIF_BASE_UM_PER_UNIT * EXPORT_DS[0] / EXPORT_DS[1]
    r, g, b = s.colour
    hexc = f'0f{b:02x}{g:02x}{r:02x}'
    lines = [f'(CIF written by the FlakeForge GUI from an image{": " + source if source else ""});',
             '(Layer names);',
             f'L L{s.layer}; (CleWin: {s.layer} L{s.layer:03d}/{hexc} {hexc});',
             '(Top level);',
             f'DS1 {EXPORT_DS[0]} {EXPORT_DS[1]};',
             '9 MainSymbol;',
             f'L L{s.layer};']
    for p in polys_um:
        q = np.round(p / unit).astype(np.int64)
        # CIF polygons are counter-clockwise by convention; flip if needed
        area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
        if area < 0:
            q = q[::-1]
        lines.append('P ' + ' '.join(f'{x} {y}' for x, y in q) + ';')
    lines += ['DF;', 'C 1;', 'E']
    return '\n'.join(lines) + '\n'


def image_to_cif(image_path: str | Path, s: MaskSettings, out_path: str | Path) -> int:
    """Convert an image of a grid to a CIF mask file; returns the polygon count."""
    import cv2
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f'cannot read {image_path}')
    mask, _ = image_mask(gray, s)
    polys = [px_to_um(p, gray.shape, s) for p in mask_polygons(mask, s)]
    Path(out_path).write_text(mask_cif_text(polys, s, Path(image_path).name))
    return len(polys)
