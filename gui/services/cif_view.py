"""
CIF templates for the Chip & Grid view: read one for drawing (layers with
their CleWin colours, boxes and polygons in um).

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
