"""
Dataset profiles: a top-level config/<name>.json (all_code.PipelineConfig)
plus the three stage configs it points to.

The pipeline resolves every relative path against the current working
directory, and the GUI always starts it with cwd = the repo root, so the
GUI resolves relative paths against the repo root too.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / 'config'


def resolve(path: str | Path | None) -> Path | None:
    """A config path as the pipeline (run from the repo root) sees it."""
    if path is None or str(path) == '':
        return None
    p = Path(path)
    return p if p.is_absolute() else REPO / p


@dataclass
class Profile:
    name: str
    path: Path
    detection_config: Path
    grid_config: Path
    contacts_config: Path
    input_folder: Path | None
    interactive: bool

    @property
    def stage_configs(self) -> dict[str, Path]:
        return {'detection': self.detection_config, 'grid': self.grid_config, 'contacts': self.contacts_config}


def load_profile(path: str | Path) -> Profile:
    from all_code import PipelineConfig  # cheap: no torch / MATLAB at import time

    path = Path(path)
    cfg = PipelineConfig.load(path)
    return Profile(
        name=path.stem, path=path,
        detection_config=resolve(cfg.flake_detection_config_path),
        grid_config=resolve(cfg.grid_preperation_config_path),
        contacts_config=resolve(cfg.contact_placement_config_path),
        input_folder=resolve(cfg.input_folder),
        interactive=cfg.interactive,
    )


def list_profiles() -> list[Path]:
    return sorted(CONFIG_DIR.glob('*.json'), key=lambda p: p.stem.lower())
