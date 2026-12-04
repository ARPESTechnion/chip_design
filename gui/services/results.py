"""
Reads one all_code.py output folder into a per-image table for the GUI.

Rows are keyed by image stem (detection results use full paths, grid prep
uses file names, contact placement uses stems) and merge:
  flake_detection_results/results.json        chosen / candidate flakes
  cif_export_results/cif_export_results.json  grid-prep status + reason
  cif_export_results/contact_placement_results/results.json  contacts per flake
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from summarize_pipeline_run import summarize


@dataclass
class ImageRow:
    stem: str
    image_path: Path | None = None
    chosen: int | None = None
    candidates: int | None = None
    best_score: float | None = None
    dark_spots: int = 0
    grid_status: str | None = None      # 'ok' | 'alert' | ... | None (not staged)
    grid_reason: str = ''
    placed_in_template: bool | None = None
    contacts: list[str] = field(default_factory=list)   # mode per flake considered ('hall'/'ring'/'none')

    @property
    def alert(self) -> bool:
        return self.grid_status not in (None, 'ok')


@dataclass
class OutputFolder:
    path: Path
    summary: dict
    timing: dict
    rows: dict[str, ImageRow]
    run_info: dict | None

    # image files for the detail view --------------------------------------
    def views(self, stem: str) -> dict[str, Path | None]:
        row = self.rows.get(stem)
        fd = self.path / 'flake_detection_results'
        cx = self.path / 'cif_export_results'
        name = row.image_path.name if row and row.image_path else f'{stem}.png'

        def first(folder: Path) -> Path | None:
            for p in (folder / name, *sorted(folder.glob(f'{stem}.*'))):
                if p.exists():
                    return p
            return None

        return {
            'Detection (annotated)': first(fd / 'annotated'),
            'Input image': row.image_path if row and row.image_path and row.image_path.exists()
            else first(self.path / 'selected_for_grid_preperation'),
            'Marker centers': first(cx / 'marker_centers'),
            'Otsu mask': first(cx / 'otsu_mask'),
            'Reconstructed': first(cx / 'reconstructed'),
        }

    def scores_text(self, stem: str) -> str:
        p = self.path / 'flake_detection_results' / 'scores' / f'{stem}.txt'
        return p.read_text(encoding='utf-8', errors='replace') if p.exists() else ''


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def load_output(path: Path, input_folder: Path | None = None) -> OutputFolder:
    path = Path(path)
    rows: dict[str, ImageRow] = {}

    def row(stem: str) -> ImageRow:
        return rows.setdefault(stem, ImageRow(stem))

    for r in _read_json(path / 'flake_detection_results' / 'results.json') or []:
        p = Path(r.get('image_path', ''))
        x = row(p.stem)
        x.image_path = p
        x.candidates = len(r.get('flakes', []))
        x.chosen = sum(1 for f in r.get('flakes', []) if f.get('chosen'))
        x.best_score = r.get('best_score')
        x.dark_spots = len(r.get('dark_spots', []))

    for r in _read_json(path / 'cif_export_results' / 'cif_export_results.json') or []:
        x = row(Path(r.get('image', '?')).stem)
        x.grid_status = r.get('status')
        x.grid_reason = r.get('reason', '') or ''
        x.placed_in_template = r.get('placed')

    for r in _read_json(path / 'cif_export_results' / 'contact_placement_results' / 'results.json') or []:
        row(str(r.get('image', '?'))).contacts.append(r.get('mode') or 'none')

    staged = path / 'selected_for_grid_preperation'
    if staged.is_dir():
        for p in staged.iterdir():
            if p.is_file():
                x = row(p.stem)
                if x.image_path is None:
                    x.image_path = p

    info = _read_json(path / 'run_info.json')
    if input_folder is None and info:
        input_folder = Path(info['input_folder']) if info.get('input_folder') else None
    return OutputFolder(
        path=path,
        summary=summarize(path, input_folder),
        timing=_read_json(path / 'timing.json') or {},
        rows=dict(sorted(rows.items())),
        run_info=info,
    )


def is_output_folder(path: Path) -> bool:
    return (Path(path) / 'flake_detection_results').is_dir() or (Path(path) / 'cif_export_results').is_dir()
