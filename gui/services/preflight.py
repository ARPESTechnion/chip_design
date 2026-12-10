"""
Checks run before the Run button is enabled. Each returns a Check with a
level ('ok' | 'warn' | 'fail') and a one-line reason. 'fail' blocks the run;
'warn' does not.

Pure Python (no Qt) so it can run in a worker thread and in tests.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .profiles import REPO, Profile, resolve

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}  # = flake_detection.detector.SUPPORTED_EXTENSIONS


@dataclass
class Check:
    name: str
    level: str   # 'ok' | 'warn' | 'fail'
    detail: str


def check_python(python: str) -> Check:
    """The interpreter the pipeline will run with can import MATLAB's engine
    and onnxruntime (grid prep needs both). Run in that interpreter, since the
    GUI's own may differ."""
    # Importing matlab.engine does not start MATLAB; it fails fast when the
    # engine package for the local MATLAB release isn't installed.
    code = ("missing = []\n"
            "for m in ('matlab.engine', 'onnxruntime'):\n"
            "    try:\n"
            "        __import__(m)\n"
            "    except Exception:\n"
            "        missing.append(m)\n"
            "print(','.join(missing))")
    try:
        out = subprocess.run([python, '-c', code], capture_output=True, text=True, timeout=60, cwd=REPO,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.TimeoutExpired) as e:
        return Check('Python environment', 'fail', f"can't run {python}: {e}")
    if out.returncode != 0:
        return Check('Python environment', 'fail', out.stderr.strip().splitlines()[-1] if out.stderr else 'failed')
    missing = [m for m in out.stdout.strip().split(',') if m]
    if missing:
        return Check('Python environment', 'fail',
                     f"{python} cannot import {', '.join(missing)} (use the project venv; see README Setup)")
    return Check('Python environment', 'ok', f"{python}: matlab.engine and onnxruntime found")


def check_input(folder: Path | None) -> tuple[Check, list[Path]]:
    if folder is None:
        return Check('Input folder', 'fail', 'no input folder chosen'), []
    if not folder.is_dir():
        return Check('Input folder', 'fail', f"not found: {folder}"), []
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        return Check('Input folder', 'fail', f"no images ({', '.join(sorted(IMAGE_EXTENSIONS))}) in {folder}"), []
    return Check('Input folder', 'ok', f"{len(images)} image(s) in {folder}"), images


def check_grid_ids(images: list[Path]) -> Check:
    """File names must be grid IDs (two letters A-Y), or calibration fails for
    that image after the slow grid-prep steps (see calibration.left_id_from_filename)."""
    from grid_preperation.calibration import CalibrationError, left_id_from_filename

    bad = []
    for p in images:
        try:
            left_id_from_filename(p)
        except CalibrationError:
            bad.append(p.name)
    if not images:
        return Check('Image names', 'warn', 'no images to check')
    if bad:
        shown = ', '.join(bad[:6]) + (f" and {len(bad) - 6} more" if len(bad) > 6 else '')
        return Check('Image names', 'warn',
                     f"{len(bad)} name(s) are not grid IDs and will fail calibration: {shown}")
    return Check('Image names', 'ok', f"all {len(images)} names are grid IDs")


def check_configs(profile: Profile) -> tuple[Check, dict]:
    """Every stage config loads; returns the loaded configs for later checks."""
    from contact_placement.config import ContactPlacementConfig
    from flake_detection.config import DetectionConfig
    from grid_preperation.config import CifExportConfig

    loaded, problems = {}, []
    for key, path, cls in (('detection', profile.detection_config, DetectionConfig),
                           ('grid', profile.grid_config, CifExportConfig),
                           ('contacts', profile.contacts_config, ContactPlacementConfig)):
        try:
            loaded[key] = cls.load(path)
        except Exception as e:  # noqa: BLE001 -- any load failure is the message
            problems.append(f"{key}: {path.name}: {type(e).__name__}: {e}")
    if problems:
        return Check('Stage configs', 'fail', '; '.join(problems)), loaded
    return Check('Stage configs', 'ok',
                 f"{profile.detection_config.name}, {profile.grid_config.name}, {profile.contacts_config.name}"), loaded


def check_model(grid_cfg) -> Check:
    onnx = resolve(grid_cfg.channels_model_onnx_path)
    if onnx is None or not onnx.exists():
        return Check('Channels model', 'fail', f"missing: {onnx} (copy channels_model.onnx there; see README)")
    return Check('Channels model', 'ok', str(onnx))


def check_template(grid_cfg, template_override: Path | None = None) -> Check:
    from grid_preperation.cif_io import existing_layer_numbers, read_template_cif

    path = template_override or resolve(grid_cfg.template_cif_path)
    if path is None:
        return Check('Template CIF', 'warn', 'no template: CIFs only, no placement and no contacts')
    if not path.exists():
        return Check('Template CIF', 'fail', f"missing: {path}")
    try:
        layers = sorted(existing_layer_numbers(read_template_cif(path)))
    except ValueError as e:            # a GDS, or not a CIF at all
        return Check('Template CIF', 'fail', str(e))
    except Exception as e:  # noqa: BLE001
        return Check('Template CIF', 'fail', f"{path.name} does not parse: {e}")
    return Check('Template CIF', 'ok', f"{path.name}; reserved layers {', '.join(map(str, layers))}")


def check_output(folder: Path | None, from_stage: str = 'detection') -> Check:
    if folder is None:
        return Check('Output folder', 'fail', 'no output folder chosen')
    probe = folder if folder.exists() else next((p for p in folder.parents if p.exists()), None)
    if probe is None or not os.access(probe, os.W_OK):
        return Check('Output folder', 'fail', f"not writable: {folder}")
    if from_stage == 'grid' and not (folder / 'flake_detection_results' / 'results.json').exists():
        return Check('Output folder', 'fail', 'rerun from grid prep needs flake_detection_results/results.json here')
    if from_stage == 'contacts':
        snap = list((folder / 'cif_export_results' / 'template_snapshot').glob('*.bak'))
        if not snap:
            return Check('Output folder', 'fail',
                         'contacts-only rerun needs a template snapshot here (rerun from grid prep once)')
    if from_stage == 'detection' and (folder / 'timing.json').exists():
        return Check('Output folder', 'warn', f"already holds results; this run replaces them: {folder}")
    return Check('Output folder', 'ok', str(folder))


def run_all(profile: Profile, python: str, input_folder: Path | None, output_folder: Path | None,
            from_stage: str = 'detection') -> list[Check]:
    checks = [check_python(python)]
    if from_stage == 'detection':
        c, images = check_input(input_folder)
        checks += [c, check_grid_ids(images)]
    elif from_stage == 'grid' and input_folder is not None and input_folder.is_dir():
        checks.append(check_grid_ids(check_input(input_folder)[1]))
    c, loaded = check_configs(profile)
    checks.append(c)
    if 'grid' in loaded:
        if from_stage in ('detection', 'grid'):
            checks.append(check_model(loaded['grid']))
        checks.append(check_template(loaded['grid']))
    checks.append(check_output(output_folder, from_stage))
    return checks
