"""
Run history: every run started from the GUI leaves a record

  <output>/run_info.json   the latest run into that folder
  <AppData>/FlakeForge/run_history.jsonl   one line per run, newest last

A record holds the profile, a snapshot of the 4 config files as they were when
the run started (so later edits don't rewrite history), the command, the
outcome, timing.json and the summarize_pipeline_run metrics. Headless runs
(all_code.py without the GUI) leave no record; they are untouched.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from config_io import flatten
from summarize_pipeline_run import summarize

from .profiles import Profile

STAGE_LABELS = {'pipeline': 'Pipeline', 'detection': 'Flake detection', 'grid': 'Grid prep',
                'contacts': 'Contacts'}

# metrics shown when comparing two runs (summary key -> label)
METRICS = [
    ('images_total_in_input_folder', 'Input images'),
    ('images_with_flakes', 'Images with a chosen flake'),
    ('flakes_detected_chosen', 'Flakes chosen (detection)'),
    ('flakes_candidates_total', 'Flake candidates'),
    ('images_ok_grid_prep', 'Images calibrated OK'),
    ('images_staged_for_grid_prep', 'Images staged for grid prep'),
    ('flakes_exported_to_grid_prep', 'Flakes exported to grid prep'),
    ('flakes_considered_for_contacts', 'Flakes considered for contacts'),
    ('flakes_with_contacts', 'Flakes with contacts'),
    ('flakes_with_hall', '  Hall'),
    ('flakes_with_ring', '  Ring'),
    ('runtime_flake_detection_seconds', 'Detection time (s)'),
    ('runtime_grid_preperation_seconds', 'Grid prep time (s)'),
    ('runtime_contact_placement_seconds', 'Contacts time (s)'),
    ('runtime_seconds_total', 'Total time (s)'),
]


def history_path() -> Path:
    env = os.environ.get('FLAKEFORGE_GUI_HISTORY')
    if env:
        return Path(env)
    from PySide6.QtCore import QStandardPaths
    base = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation))
    return base / 'FlakeForge' / 'run_history.jsonl'


def _snapshot(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def start_record(profile: Profile, request, run_profile: Path | None = None) -> dict:
    """Taken when the run starts (before anyone can edit the configs).
    run_profile: the copy actually run when the GUI had unsaved edits
    (snapshotted instead of the profile's own files, which it differs from)."""
    files = {'pipeline': profile.path, **profile.stage_configs}
    if run_profile is not None:
        top = json.loads(Path(run_profile).read_text(encoding='utf-8'))
        files = {'pipeline': Path(run_profile),
                 **{stage: Path(top[key]) for stage, key in (('detection', 'flake_detection_config_path'),
                                                              ('grid', 'grid_preperation_config_path'),
                                                              ('contacts', 'contact_placement_config_path'))}}
    return {
        'started_at': datetime.now().isoformat(timespec='seconds'),
        'profile': profile.name,
        'profile_path': str(profile.path),
        'input_folder': str(request.input_folder) if request.input_folder else None,
        'output_folder': str(request.output_folder),
        'from_stage': request.from_stage,
        'command': request.command_line(),
        'config_files': {k: str(p) for k, p in files.items()},
        'unsaved_edits_run': run_profile is not None,
        'configs': {k: _snapshot(p) for k, p in files.items()},
    }


def finish_record(record: dict, exit_code: int, state: str) -> dict:
    """Adds the outcome, writes <output>/run_info.json and appends to the history."""
    out = Path(record['output_folder'])
    rec = dict(record)
    rec['finished_at'] = datetime.now().isoformat(timespec='seconds')
    rec['state'] = state
    rec['exit_code'] = exit_code
    try:
        rec['timing'] = json.loads((out / 'timing.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        rec['timing'] = None
    try:
        rec['summary'] = summarize(out, Path(rec['input_folder']) if rec.get('input_folder') else None)
    except Exception as e:  # noqa: BLE001 -- a half-written folder must not lose the record
        rec['summary'] = {'error': str(e)}
    if out.is_dir():
        (out / 'run_info.json').write_text(json.dumps(rec, indent=2), encoding='utf-8')
    hp = history_path()
    hp.parent.mkdir(parents=True, exist_ok=True)
    with open(hp, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')
    return rec


def load_history() -> list[dict]:
    """Every recorded run, newest first (unreadable lines are skipped)."""
    hp = history_path()
    if not hp.exists():
        return []
    out = []
    for line in hp.read_text(encoding='utf-8').splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out[::-1]


def label(rec: dict) -> str:
    placed = (rec.get('summary') or {}).get('flakes_with_contacts')
    tail = f", {placed} placed" if placed is not None else ''
    return f"{rec.get('finished_at', rec.get('started_at', '?'))} · {rec.get('profile', '?')} · " \
           f"{Path(rec.get('output_folder', '?')).name} ({rec.get('state', '?')}{tail})"


def compare_metrics(a: dict, b: dict) -> list[tuple[str, object, object]]:
    sa, sb = a.get('summary') or {}, b.get('summary') or {}
    return [(lbl, sa.get(k), sb.get(k)) for k, lbl in METRICS if k in sa or k in sb]


def config_diff(a: dict, b: dict) -> list[tuple[str, str, object, object]]:
    """(file, dotted key, value in a, value in b) for every value that differs."""
    rows = []
    _missing = object()
    for stage in STAGE_LABELS:
        ca = flatten((a.get('configs') or {}).get(stage) or {})
        cb = flatten((b.get('configs') or {}).get(stage) or {})
        for k in sorted(set(ca) | set(cb)):
            if k.split('.')[-1].startswith('_comment'):
                continue
            va, vb = ca.get(k, _missing), cb.get(k, _missing)
            if va != vb:
                rows.append((STAGE_LABELS[stage], k,
                             '(absent)' if va is _missing else va, '(absent)' if vb is _missing else vb))
    return rows
