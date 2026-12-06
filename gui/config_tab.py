"""
Configuration tab: generated forms for the profile's three stage configs.

Values highlighted in yellow differ from the dataclass default (with a
per-field reset); a • marks an unsaved change. Save patches only the changed
values into the JSON file (config_io.merge_save), so comments and layout stay.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox,
    QPushButton, QScrollArea, QSplitter, QTabWidget, QTextBrowser, QToolButton, QVBoxLayout, QWidget,
)

from config_io import merge_save

from .services.config_schema import (
    STAGES, FieldSpec, fields_for, get_value, set_value, stage_class, to_json_value,
)
from .services.profiles import CONFIG_DIR, REPO, Profile, list_profiles, load_profile
from .device_preview import DevicePreview
from .widgets import make_editor

CHANGED_STYLE = 'background: #f9eeda; border-radius: 3px; padding: 1px 3px'


def _same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)), abs(float(b)))
        except (TypeError, ValueError):
            return False
    return a == b


def profiles_using(path: Path) -> list[str]:
    """Names of every profile whose stage configs include `path`."""
    out = []
    for p in list_profiles():
        try:
            prof = load_profile(p)
        except Exception:  # noqa: BLE001
            continue
        if any(q.resolve() == path.resolve() for q in prof.stage_configs.values()):
            out.append(prof.name)
    return out


# detection colour modes: which range field each mode value uses
MODE_RANGES = {
    'color_mode': {'rgb': 'rgb_range', 'hsv': 'hsv_range'},
    'substrate_color_mode': {'rgb': 'substrate_rgb_range', 'hsv': 'substrate_hsv_range'},
    'marker_color_mode': {'rgb': 'marker_rgb_range', 'hsv': 'marker_hsv_range'},
}


class _Row:
    def __init__(self, spec: FieldSpec, label: QLabel, editor, reset: QToolButton, container: QWidget):
        self.spec, self.label, self.editor, self.reset, self.container = spec, label, editor, reset, container


class StageForm(QWidget):
    dirty_changed = Signal(bool)
    edited = Signal()          # any value changed by the user
    saved = Signal(object)     # path of the file just saved

    def __init__(self, stage: str, help_view: QTextBrowser):
        super().__init__()
        self.stage = stage
        self.help_view = help_view
        self.cls = stage_class(stage)
        self.defaults = self.cls()
        self.specs = fields_for(stage)
        self.path: Path | None = None
        self.loaded = None
        self.rows: dict[str, _Row] = {}
        self._dirty = False

        v = QVBoxLayout(self)
        self.file_label = QLabel()
        self.file_label.setWordWrap(True)
        self.file_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.file_label)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        self.body_layout = QVBoxLayout(body)
        self.groups: dict[str, QGroupBox] = {}
        for spec in self.specs:
            box = self.groups.get(spec.section)
            if box is None:
                box = QGroupBox(spec.section)
                box.setLayout(QFormLayout())
                box.layout().setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
                self.groups[spec.section] = box
                self.body_layout.addWidget(box)
            self._add_row(box.layout(), spec)
        self.body_layout.addStretch(1)
        scroll.setWidget(body)
        v.addWidget(scroll, 1)

    def _add_row(self, form: QFormLayout, spec: FieldSpec) -> None:
        label = QLabel(spec.key.split('.', 1)[-1] if '.' in spec.key else spec.name)
        tip = spec.doc or '(no description)'
        label.setToolTip(f"<b>{spec.key}</b><br>{tip}")
        ed = make_editor(spec)
        ed.setToolTip(label.toolTip())
        reset = QToolButton(text='↺')
        reset.setToolTip(f"Reset to default: {to_json_value(spec.default)!r}")
        reset.clicked.connect(lambda _=False, s=spec: self.rows[s.key].editor.set_value(copy.deepcopy(s.default)))
        container = QWidget()
        h = QHBoxLayout(container)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(ed, 1)
        h.addWidget(reset)
        if spec.meta.get('set_by_pipeline'):
            ed.setEnabled(False)
            note = QLabel(f"({spec.meta['set_by_pipeline']})")
            note.setStyleSheet('color: #777')
            h.addWidget(note)
            reset.setEnabled(False)
        form.addRow(label, container)
        self.rows[spec.key] = _Row(spec, label, ed, reset, container)
        ed.changed.connect(lambda s=spec: self._on_edit(s))
        for w in (label, ed):
            w.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:
        from PySide6.QtCore import QEvent
        if event.type() in (QEvent.Type.Enter, QEvent.Type.FocusIn):
            for row in self.rows.values():
                if obj is row.label or obj is row.editor:
                    self._show_help(row.spec)
                    break
        return False

    def _show_help(self, spec: FieldSpec) -> None:
        meta = spec.meta
        extra = []
        if meta.get('unit'):
            extra.append(f"unit: {meta['unit']}")
        extra.append(f"default: {to_json_value(spec.default)!r}")
        if meta.get('choices'):
            extra.append('choices: ' + ', '.join(map(str, meta['choices'])))
        doc = (spec.doc or '(no description)').replace('<', '&lt;').replace('\n\n', '<br><br>')
        self.help_view.setHtml(f"<b>{spec.key}</b> <span style='color:#777'>· {' · '.join(extra)}</span>"
                               f"<p>{doc}</p>")

    # ------------------------------------------------------------------ data --

    def load(self, path: Path) -> None:
        self.path = path
        self.loaded = self.cls.load(path)
        users = profiles_using(path)
        shared = f" — <b>shared by {len(users)} profiles: {', '.join(users)}</b>" if len(users) > 1 else ''
        try:
            rel = path.resolve().relative_to(REPO)
        except ValueError:
            rel = path
        self.file_label.setText(f"File: <code>{rel}</code>{shared}")
        for key, row in self.rows.items():
            row.editor.blockSignals(True)
            row.editor.set_value(copy.deepcopy(get_value(self.loaded, key)))
            row.editor.blockSignals(False)
        self._refresh_all()

    def current(self) -> dict:
        return {k: r.editor.value() for k, r in self.rows.items()}

    def current_config(self):
        """The loaded config with every on-screen value applied (saved or not)."""
        cfg = copy.deepcopy(self.loaded)
        for k, row in self.rows.items():
            if not row.spec.meta.get('set_by_pipeline'):
                set_value(cfg, k, copy.deepcopy(row.editor.value()))
        return cfg

    def changes(self) -> dict:
        out = {}
        for k, row in self.rows.items():
            if row.spec.meta.get('set_by_pipeline'):
                continue
            new, old = row.editor.value(), get_value(self.loaded, k)
            if not _same(new, old):
                out[k] = to_json_value(new)
        return out

    def problems(self) -> list[str]:
        out = []
        for k, row in self.rows.items():
            ed = getattr(row.editor, 'inner', row.editor)
            p = ed.problem() if hasattr(ed, 'problem') else None
            if p:
                out.append(f"{k}: {p}")
        return out

    def _on_edit(self, spec: FieldSpec) -> None:
        self._refresh(spec.key)
        if spec.key == 'search.strategy' or spec.key in MODE_RANGES:
            self._apply_dependencies()
        dirty = bool(self.loaded is not None and self.changes())
        if dirty != self._dirty:
            self._dirty = dirty
            self.dirty_changed.emit(dirty)
        self.edited.emit()

    def _refresh(self, key: str) -> None:
        row = self.rows[key]
        if self.loaded is None:
            return
        value = row.editor.value()
        non_default = not _same(value, row.spec.default)
        unsaved = not _same(value, get_value(self.loaded, key))
        row.label.setStyleSheet(CHANGED_STYLE if non_default else '')
        name = key.split('.', 1)[-1] if '.' in key else key
        row.label.setText(('• ' if unsaved else '') + name)
        row.reset.setVisible(non_default)

    def _refresh_all(self) -> None:
        for k in self.rows:
            self._refresh(k)
        self._apply_dependencies()
        self._dirty = bool(self.changes())
        self.dirty_changed.emit(self._dirty)

    def _apply_dependencies(self) -> None:
        """Grey out fields that the current values make unused: the
        placement-search fields unless strategy == 'search', and each colour
        range that its *_color_mode doesn't select."""
        if 'search.strategy' in self.rows:
            on = self.rows['search.strategy'].editor.value() == 'search'
            for k, row in self.rows.items():
                if k.startswith('search.') and k != 'search.strategy':
                    row.container.setEnabled(on)
                    row.label.setEnabled(on)
        for mode_key, ranges in MODE_RANGES.items():
            if mode_key not in self.rows:
                continue
            mode = self.rows[mode_key].editor.value()
            for value, key in ranges.items():
                if key not in self.rows:
                    continue
                row, on = self.rows[key], value == mode
                row.container.setEnabled(on)
                row.label.setEnabled(on)
                tip = self.rows[key].editor.toolTip().split('<br><i>')[0]
                note = '' if on else f"<br><i>Not used: {mode_key} is '{mode}'.</i>"
                row.label.setToolTip(tip + note)

    def apply_filter(self, show_advanced: bool, text: str) -> None:
        text = text.lower().strip()
        for box_title, box in self.groups.items():
            form: QFormLayout = box.layout()
            visible_any = False
            for k, row in self.rows.items():
                if row.spec.section != box_title:
                    continue
                show = (show_advanced or not row.spec.meta.get('advanced', False)) and \
                    (not text or text in k.lower() or text in row.spec.doc.lower())
                form.setRowVisible(row.container, show)
                visible_any |= show
            box.setVisible(visible_any)

    def save(self) -> int:
        changes = self.changes()
        if not changes:
            return 0
        problems = self.problems()
        if problems:
            raise ValueError('; '.join(problems))
        merge_save(self.path, changes, validate=self.cls.load)
        self.load(self.path)
        self.saved.emit(self.path)
        return len(changes)

    def revert(self) -> None:
        if self.path is not None:
            self.load(self.path)

    def import_file(self, path: Path) -> int:
        """Put the values of another config file of this stage into the form,
        as unsaved edits (Save writes them into the profile's own file, which
        keeps its comments). Returns how many values differ from the saved file."""
        other = self.cls.load(path)
        for key, row in self.rows.items():
            if row.spec.meta.get('set_by_pipeline'):
                continue
            row.editor.blockSignals(True)
            row.editor.set_value(copy.deepcopy(get_value(other, key)))
            row.editor.blockSignals(False)
        self._refresh_all()
        self.edited.emit()
        return len(self.changes())

    def export_file(self, path: Path) -> None:
        """Write every value on screen (saved or not) to a new JSON file."""
        self.current_config().save(path)


class ConfigTab(QWidget):
    profiles_changed = Signal(object)   # path of a newly created profile

    def __init__(self, parent=None):
        super().__init__(parent)
        self.profile: Profile | None = None
        v = QVBoxLayout(self)

        top = QHBoxLayout()
        self.title = QLabel('No profile')
        self.title.setStyleSheet('font-weight: bold')
        top.addWidget(self.title)
        top.addStretch(1)
        self.filter_edit = QLineEdit(placeholderText='Filter fields (name or description)…')
        self.filter_edit.setMaximumWidth(320)
        top.addWidget(self.filter_edit)
        self.advanced_check = QCheckBox('Show advanced')
        top.addWidget(self.advanced_check)
        v.addLayout(top)

        self.help_view = QTextBrowser()
        self.help_view.setMaximumHeight(150)
        self.help_view.setPlaceholderText('Hover over a field to see what it does.')

        self.stage_tabs = QTabWidget()
        self.forms: dict[str, StageForm] = {}
        self.device_preview: DevicePreview | None = None
        for stage, (_, _, label) in STAGES.items():
            form = StageForm(stage, self.help_view)
            form.dirty_changed.connect(lambda d, s=stage: self._mark_tab(s, d))
            self.forms[stage] = form
            page = form
            if stage == 'contacts':
                # the Hall / Ring the current values produce, beside the form
                self.device_preview = DevicePreview()
                page = QSplitter(Qt.Orientation.Horizontal)
                page.addWidget(form)
                page.addWidget(self.device_preview)
                page.setSizes([560, 760])
                form.edited.connect(self._update_device_preview)
                form.dirty_changed.connect(self._update_device_preview)
            self.stage_tabs.addTab(page, label)
        v.addWidget(self.stage_tabs, 1)
        v.addWidget(self.help_view)

        buttons = QHBoxLayout()
        self.status = QLabel()
        buttons.addWidget(self.status, 1)
        self.revert_btn = QPushButton('Revert')
        self.revert_btn.clicked.connect(self.revert)
        self.save_btn = QPushButton('Save changes')
        self.save_btn.setStyleSheet('font-weight: bold')
        self.save_btn.clicked.connect(self.save)
        self.save_as_btn = QPushButton('Save as new profile…')
        self.save_as_btn.clicked.connect(self.save_as_new_profile)
        self.import_btn = QPushButton('Import stage config…')
        self.import_btn.setToolTip("Load another config file of the stage shown into this form, as unsaved "
                                   "edits; Save changes then writes them into the profile's file.")
        self.import_btn.clicked.connect(self._import_dialog)
        self.export_btn = QPushButton('Export stage config…')
        self.export_btn.setToolTip('Write the stage shown, with every value on screen (saved or not), '
                                   'to a new JSON file.')
        self.export_btn.clicked.connect(self._export_dialog)
        self.export_profile_btn = QPushButton('Export profile…')
        self.export_profile_btn.setToolTip('Write the top-level profile and its three stage configs '
                                           '(values on screen) into a folder.')
        self.export_profile_btn.clicked.connect(self._export_profile_dialog)
        for b in (self.import_btn, self.export_btn, self.export_profile_btn):
            buttons.addWidget(b)
        buttons.addSpacing(16)
        for b in (self.revert_btn, self.save_btn, self.save_as_btn):
            buttons.addWidget(b)
        v.addLayout(buttons)

        self.filter_edit.textChanged.connect(self._apply_filter)
        self.advanced_check.toggled.connect(self._apply_filter)
        self._apply_filter()

    def _apply_filter(self) -> None:
        for f in self.forms.values():
            f.apply_filter(self.advanced_check.isChecked(), self.filter_edit.text())

    def _mark_tab(self, stage: str, dirty: bool) -> None:
        i = list(self.forms).index(stage)
        self.stage_tabs.setTabText(i, STAGES[stage][2] + (' •' if dirty else ''))
        any_dirty = self.is_dirty()
        self.save_btn.setEnabled(any_dirty)
        self.revert_btn.setEnabled(any_dirty)
        self.status.setText('Unsaved changes' if any_dirty else '')

    def is_dirty(self) -> bool:
        return any(f.changes() for f in self.forms.values() if f.loaded is not None)

    def set_profile(self, profile: Profile | None) -> None:
        self.profile = profile
        if profile is None:
            self.title.setText('No profile')
            return
        self.title.setText(f"Profile: {profile.name}")
        for stage, form in self.forms.items():
            try:
                form.load(profile.stage_configs[stage])
            except Exception as e:  # noqa: BLE001
                form.file_label.setText(f"<span style='color:#c62828'>Cannot load "
                                        f"{profile.stage_configs[stage]}: {e}</span>")
        self._update_device_preview(first=True)
        self._apply_filter()

    def _update_device_preview(self, *_, first: bool = False) -> None:
        form = self.forms['contacts']
        if self.device_preview is not None and form.loaded is not None:
            self.device_preview.set_config(form.current_config(), first=first)

    def save(self) -> bool:
        saved = []
        for stage, form in self.forms.items():
            try:
                n = form.save()
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, 'Not saved', f"{STAGES[stage][2]}: {e}")
                return False
            if n:
                saved.append(f"{STAGES[stage][2]} ({n} value{'s' if n > 1 else ''})")
        self.status.setText('Saved: ' + ', '.join(saved) if saved else 'Nothing to save')
        return True

    def revert(self) -> None:
        for f in self.forms.values():
            f.revert()

    def current_stage(self) -> str:
        return list(self.forms)[self.stage_tabs.currentIndex()]

    def _import_dialog(self) -> None:
        stage = self.current_stage()
        form = self.forms[stage]
        if form.loaded is None:
            return
        start = str(form.path.parent if form.path else REPO)
        p, _ = QFileDialog.getOpenFileName(self, f'Import {STAGES[stage][2]} config', start, 'JSON (*.json)')
        if not p:
            return
        try:
            n = form.import_file(Path(p))
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, 'Not imported', f'{Path(p).name} is not a valid {STAGES[stage][2]} '
                                f'config:\n{e}')
            return
        self.status.setText(f'Imported {Path(p).name} into {STAGES[stage][2]}: {n} value(s) differ from '
                            f'{form.path.name} (unsaved; Save changes to keep them)')

    def _export_dialog(self) -> None:
        stage = self.current_stage()
        form = self.forms[stage]
        if form.loaded is None:
            return
        start = str((form.path.parent if form.path else REPO) / f'{form.path.stem}_export.json')
        p, _ = QFileDialog.getSaveFileName(self, f'Export {STAGES[stage][2]} config', start, 'JSON (*.json)')
        if not p:
            return
        if form.path is not None and Path(p).resolve() == form.path.resolve():
            QMessageBox.warning(self, 'Not exported', "That is the profile's own file: use Save changes, "
                                "which keeps its comments.")
            return
        form.export_file(Path(p))
        self.status.setText(f'Exported {STAGES[stage][2]} to {p}')

    def export_profile(self, folder: Path, name: str) -> Path:
        """Write <name>.json (top level) + <name>_<stage>.json into folder,
        with the values on screen; the top level points at the stage files
        by absolute path, so it runs from anywhere."""
        folder.mkdir(parents=True, exist_ok=True)
        top = json.loads(Path(self.profile.path).read_text(encoding='utf-8'))
        keys = {'detection': 'flake_detection_config_path', 'grid': 'grid_preperation_config_path',
                'contacts': 'contact_placement_config_path'}
        for stage, form in self.forms.items():
            out = folder / f'{name}_{stage}.json'
            form.export_file(out)
            top[keys[stage]] = str(out.resolve())
        if top.get('input_folder') and not Path(top['input_folder']).is_absolute():
            top['input_folder'] = str((REPO / top['input_folder']).resolve())
        path = folder / f'{name}.json'
        path.write_text(json.dumps(top, indent=2) + '\n', encoding='utf-8')
        return path

    def _export_profile_dialog(self) -> None:
        if self.profile is None:
            return
        d = QFileDialog.getExistingDirectory(self, 'Export profile into folder', str(REPO))
        if not d:
            return
        name, ok = QInputDialog.getText(self, 'Export profile', 'File name prefix:', text=self.profile.name)
        if not ok or not name.strip():
            return
        path = self.export_profile(Path(d), name.strip())
        self.status.setText(f'Exported profile to {path} (open it in the Run tab with Open…)')

    def save_as_new_profile(self) -> None:
        if self.profile is None:
            return
        name, ok = QInputDialog.getText(self, 'New profile', 'Name (e.g. a chip codename):')
        name = name.strip()
        if not ok or not name:
            return
        try:
            new_path = create_profile_copy(self.profile, name, {s: f.changes() for s, f in self.forms.items()})
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, 'Not created', str(e))
            return
        # the edits went into the copy; the original files stay as they were
        for f in self.forms.values():
            f.revert()
        self.status.setText(f'Created profile {name}')
        self.profiles_changed.emit(new_path)


def create_profile_copy(profile: Profile, name: str, changes: dict[str, dict]) -> Path:
    """config/<name>.json plus <stage>/config/<name>.json for each stage,
    copied from `profile` with `changes` (stage -> dotted changes) applied.
    Refuses to overwrite any existing file."""
    if any(c in name for c in '\\/:*?"<>|'):
        raise ValueError(f"not a valid file name: {name!r}")
    targets = {s: p.parent / f"{name}.json" for s, p in profile.stage_configs.items()}
    top = CONFIG_DIR / f"{name}.json"
    existing = [str(p) for p in [top, *targets.values()] if p.exists()]
    if existing:
        raise FileExistsError('already exists: ' + ', '.join(existing))
    for stage, src in profile.stage_configs.items():
        shutil.copyfile(src, targets[stage])
        if changes.get(stage):
            merge_save(targets[stage], changes[stage], validate=stage_class(stage).load)
    shutil.copyfile(profile.path, top)
    rel = {s: str(p.resolve().relative_to(REPO)).replace('\\', '/') for s, p in targets.items()}
    merge_save(top, {'flake_detection_config_path': rel['detection'],
                     'grid_preperation_config_path': rel['grid'],
                     'contact_placement_config_path': rel['contacts']})
    json.loads(top.read_text(encoding='utf-8'))
    return top
