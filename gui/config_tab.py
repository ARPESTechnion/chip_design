"""
Stage config forms: one generated form per stage config of the profile, each
shown in its stage's tab (StagePage) beside that stage's tool.

The settings are in drop-down menus (gui/form_menus.py): click a menu (e.g.
Hall bars) for its categories, a category (e.g. Pads) for its settings, and
again to close; "Open all" on a menu's right opens all its categories. A • on a closed one means it holds an unsaved change; the
filter opens whatever matches and closes it again when cleared.

Values highlighted in yellow differ from the dataclass default (with a
"↺ default" button right after the field); a • marks an unsaved change. Save patches only the changed
values into the JSON file (config_io.merge_save), so comments and layout stay.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox,
    QPushButton, QScrollArea, QSplitter, QTextBrowser, QToolButton, QVBoxLayout, QWidget,
)

from config_io import merge_save

from .services.config_schema import (
    STAGES, FieldSpec, fields_for, get_value, set_value, stage_class, to_json_value,
)
from .services.profiles import CONFIG_DIR, REPO, Profile, list_profiles, load_profile
from .device_preview import DevicePreview
from .form_menus import menus_for
from .widgets import JsonEditor, TextEditor, make_editor

TAB_NAMES = {'detection': 'Flake detection', 'grid': 'Grid preparation', 'contacts': 'Contact placement'}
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
    'color_mode': {'rgb': ('rgb_range', 'extra_rgb_ranges'), 'hsv': ('hsv_range', 'extra_hsv_ranges')},
    'substrate_color_mode': {'rgb': 'substrate_rgb_range', 'hsv': 'substrate_hsv_range'},
    'marker_color_mode': {'rgb': 'marker_rgb_range', 'hsv': 'marker_hsv_range'},
}


class _Row:
    def __init__(self, spec: FieldSpec, label: QLabel, editor, reset: QToolButton, container: QWidget,
                 form: QFormLayout):
        self.spec, self.label, self.editor, self.reset, self.container = spec, label, editor, reset, container
        self.form = form           # the layout holding this row


class Section(QWidget):
    """A drop-down: a header that opens / closes the body under it on click.
    With sub-sections (add_sub), a button on the header's right opens / closes them all."""

    changed = Signal()             # opened, closed or marked

    def __init__(self, title: str, level: int):
        super().__init__()
        self.title = title
        self.keys: list[str] = []      # every field inside, sub-sections included
        self._open = False             # as the user left it
        self._forced = False           # opened by the filter, not by the user
        self._unsaved = False
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)
        self.header = QPushButton()
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        look = ('font-weight: bold; padding: 7px 8px; background: palette(button); '
                'border: 1px solid palette(mid); border-radius: 4px' if level == 0 else
                'padding: 5px 8px; background: transparent; border: none; '
                'border-bottom: 1px solid palette(mid)')
        self.header.setStyleSheet(f'QPushButton {{ text-align: left; {look} }}'
                                  'QPushButton:hover, QPushButton:focus { color: #1565c0 }')
        self.header.clicked.connect(self.toggle)
        self.subs: list[Section] = []
        self.all_btn = QPushButton()
        self.all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.all_btn.setStyleSheet('QPushButton { color: #1565c0; background: transparent; border: none; '
                                   'padding: 7px 8px } QPushButton:hover, QPushButton:focus '
                                   '{ text-decoration: underline }')
        self.all_btn.clicked.connect(self.toggle_all)
        self.all_btn.hide()
        self.bar = QWidget()
        top = QHBoxLayout(self.bar)
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(2)
        top.addWidget(self.header, 1)
        top.addWidget(self.all_btn)
        v.addWidget(self.bar, 0, Qt.AlignmentFlag.AlignLeft)
        self.body = QWidget()
        v.addWidget(self.body)
        self._update()

    def is_open(self) -> bool:
        return self._open or self._forced

    def toggle(self) -> None:
        self._open, self._forced = not self.is_open(), False
        self._update()

    def add_sub(self, sub: Section) -> None:
        self.subs.append(sub)
        sub.changed.connect(self.refresh_all_btn)
        self.all_btn.show()
        self.refresh_all_btn()

    def all_open(self) -> bool:
        """This section and every sub-section shown in it (advanced ones may be hidden) are open."""
        return self.is_open() and all(s.is_open() for s in self.subs if not s.isHidden())

    def toggle_all(self) -> None:
        """Open this section with everything in it, or, if it all is open, close it all."""
        on = not self.all_open()
        for sec in [self, *self.subs]:
            sec._open, sec._forced = on, False
            sec._update()

    def refresh_all_btn(self) -> None:
        self.all_btn.setText('Close all' if self.all_open() else 'Open all')

    def force_open(self, on: bool) -> None:
        self._forced = on
        self._update()

    def set_unsaved(self, on: bool) -> None:
        self._unsaved = on
        self._update()

    def _update(self) -> None:
        self.body.setVisible(self.is_open())
        text = f"{'▾' if self.is_open() else '▸'}  {self.title}{'  •' if self._unsaved else ''}"
        self.header.setText(text.replace('&', '&&'))
        self.refresh_all_btn()
        self.changed.emit()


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
        self._mode_hidden: set[str] = set()    # colour ranges the chosen *_color_mode doesn't use
        self._filter = (False, '')             # (show_advanced, text) of the last apply_filter

        v = QVBoxLayout(self)
        self.file_label = QLabel()
        self.file_label.setWordWrap(True)
        self.file_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.file_label)

        scroll = self.scroll_area = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        self.body_layout = QVBoxLayout(body)
        self.body_layout.setSpacing(4)
        self.menus: dict[str, Section] = {}                    # menu title -> section
        self.categories: dict[tuple[str, str], Section] = {}   # (menu, category) -> section
        by_key = {spec.key: spec for spec in self.specs}
        for menu, cats in menus_for(stage, list(by_key)):
            top = self.menus[menu] = Section(menu, 0)
            inside = QVBoxLayout(top.body)
            inside.setContentsMargins(10, 2, 0, 8)
            inside.setSpacing(2)
            for cat, keys in cats:
                form = QFormLayout()
                form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
                if cat is None:                                # one group only: no second click
                    inside.addLayout(form)
                else:
                    sub = self.categories[menu, cat] = Section(cat, 1)
                    sub.keys = list(keys)
                    form.setContentsMargins(8, 4, 0, 8)
                    sub.body.setLayout(form)
                    inside.addWidget(sub)
                    top.add_sub(sub)
                top.keys += keys
                for key in keys:
                    self._add_row(form, by_key[key])
            self.body_layout.addWidget(top)
        self.body_layout.addStretch(1)
        scroll.setWidget(body)
        scroll.viewport().installEventFilter(self)
        v.addWidget(scroll, 1)

    def _add_row(self, form: QFormLayout, spec: FieldSpec) -> None:
        label = QLabel(spec.key.split('.', 1)[-1] if '.' in spec.key else spec.name)
        tip = spec.doc or '(no description)'
        label.setToolTip(f"<b>{spec.key}</b><br>{tip}")
        ed = make_editor(spec)
        ed.setToolTip(label.toolTip())
        reset = QToolButton(text='↺ default')
        reset.setToolTip(f"Reset to default: {to_json_value(spec.default)!r}")
        reset.setStyleSheet('color: #1565c0')
        reset.clicked.connect(lambda _=False, s=spec: self.rows[s.key].editor.set_value(copy.deepcopy(s.default)))
        container = QWidget()
        h = QHBoxLayout(container)
        h.setContentsMargins(0, 0, 0, 0)
        # the reset button sits right after the field: text-like editors fill the row,
        # compact ones (numbers, choices, ranges) keep their size and the stretch goes after the button
        inner = getattr(ed, 'inner', ed)
        wide = isinstance(inner, (TextEditor, JsonEditor))
        h.addWidget(ed, 1 if wide else 0)
        h.addWidget(reset)
        if not wide:
            h.addStretch(1)
        if spec.meta.get('set_by_pipeline'):
            ed.setEnabled(False)
            note = QLabel(f"({spec.meta['set_by_pipeline']})")
            note.setStyleSheet('color: #777')
            h.addWidget(note)
            reset.setEnabled(False)
        form.addRow(label, container)
        self.rows[spec.key] = _Row(spec, label, ed, reset, container, form)
        ed.changed.connect(lambda s=spec: self._on_edit(s))
        for w in (label, ed):
            w.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:
        from PySide6.QtCore import QEvent
        if obj is self.scroll_area.viewport():
            if event.type() == QEvent.Type.Resize:
                # headers keep the visible width, so a wide field can't push "Open all" out of view
                m = self.body_layout.contentsMargins()
                for menu in self.menus.values():
                    width = max(120, event.size().width() - m.left() - m.right())
                    menu.bar.setFixedWidth(width)
                    for sub in menu.subs:
                        sub.bar.setFixedWidth(width - menu.body.layout().contentsMargins().left())
            return False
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
            ed = row.editor     # OptionalEditor.problem skips its inner editor when 'none' is ticked
            p = ed.problem() if hasattr(ed, 'problem') else None
            if p:
                out.append(f"{k}: {p}")
        return out

    def _sections(self) -> list[Section]:
        return [*self.menus.values(), *self.categories.values()]

    def _mark_sections(self) -> set[str]:
        """Put the • on every section holding an unsaved change; returns the changed keys."""
        changed = set(self.changes()) if self.loaded is not None else set()
        for sec in self._sections():
            sec.set_unsaved(not changed.isdisjoint(sec.keys))
        return changed

    def _on_edit(self, spec: FieldSpec) -> None:
        self._refresh(spec.key)
        if spec.key == 'search.strategy' or spec.key in MODE_RANGES:
            self._apply_dependencies()
        dirty = bool(self._mark_sections())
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
        row.reset.setVisible(non_default and not row.spec.meta.get('set_by_pipeline'))

    def _refresh_all(self) -> None:
        for k in self.rows:
            self._refresh(k)
        self._apply_dependencies()
        self._dirty = bool(self._mark_sections())
        self.dirty_changed.emit(self._dirty)

    def _apply_dependencies(self) -> None:
        """Grey out the placement-search fields unless strategy == 'search',
        and hide each colour range that its *_color_mode doesn't select (RGB
        mode shows only the RGB ranges, HSV mode only the HSV ones)."""
        if 'search.strategy' in self.rows:
            on = self.rows['search.strategy'].editor.value() == 'search'
            for k, row in self.rows.items():
                if k.startswith('search.') and k != 'search.strategy':
                    row.container.setEnabled(on)
                    row.label.setEnabled(on)
        hidden = set()
        for mode_key, ranges in MODE_RANGES.items():
            if mode_key not in self.rows:
                continue
            mode = self.rows[mode_key].editor.value()
            for value, keys in ranges.items():
                for key in (keys,) if isinstance(keys, str) else keys:
                    if key in self.rows and value != mode:
                        hidden.add(key)
        if hidden != self._mode_hidden:
            self._mode_hidden = hidden
            self.apply_filter(*self._filter)

    def apply_filter(self, show_advanced: bool, text: str) -> None:
        text = text.lower().strip()
        text_changed = text != self._filter[1]
        self._filter = (show_advanced, text)
        visible = set()
        for k, row in self.rows.items():
            show = (show_advanced or not row.spec.meta.get('advanced', False)) and \
                (not text or text in k.lower() or text in row.spec.doc.lower()) and \
                k not in self._mode_hidden
            row.form.setRowVisible(row.container, show)
            if show:
                visible.add(k)
        for sec in self._sections():
            sec.setVisible(not visible.isdisjoint(sec.keys))
            if text_changed:           # matches are shown opened; clearing the text restores what was open
                sec.force_open(bool(text))
        for sec in self.menus.values():
            sec.refresh_all_btn()      # which categories are shown may have changed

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


class StagePage(QWidget):
    """One pipeline stage's tab: its config form (left) beside the tool that
    works on it (right): the detection test, the chip & grid view, the
    device preview. The form is the only editor of that stage's file."""

    dirty_changed = Signal(bool)

    def __init__(self, stage: str, parent=None):
        super().__init__(parent)
        self.stage = stage
        self.label = TAB_NAMES.get(stage, STAGES[stage][2])
        v = QVBoxLayout(self)

        self.title = QLabel('No profile')
        self.title.setStyleSheet('font-weight: bold')
        v.addWidget(self.title)
        # search + advanced sit right above the settings they act on (added in the left column below)
        self.filter_edit = QLineEdit(placeholderText='Filter fields (name or description)…')
        self.filter_edit.setClearButtonEnabled(True)
        self.advanced_check = QCheckBox('Show advanced')

        self.help_view = QTextBrowser()
        self.help_view.setMaximumHeight(130)
        self.help_view.setPlaceholderText('Hover over a field to see what it does.')
        self.form = StageForm(stage, self.help_view)
        self.form.dirty_changed.connect(self._on_dirty)

        self.split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        frow = QHBoxLayout()
        frow.addWidget(self.filter_edit, 1)
        frow.addWidget(self.advanced_check)
        lv.addLayout(frow)
        lv.addWidget(self.form, 1)
        lv.addWidget(self.help_view)
        buttons = QHBoxLayout()
        self.import_btn = QPushButton('Import…')
        self.import_btn.setToolTip(f"Load another {self.label} config file into this form, as unsaved edits; "
                                   "Save then writes them into the profile's file.")
        self.import_btn.clicked.connect(self._import_dialog)
        self.export_btn = QPushButton('Export…')
        self.export_btn.setToolTip('Write every value on screen (saved or not) to a new JSON file.')
        self.export_btn.clicked.connect(self._export_dialog)
        self.revert_btn = QPushButton('Revert')
        self.revert_btn.clicked.connect(self.form.revert)
        self.save_btn = QPushButton('Save')
        self.save_btn.setStyleSheet('font-weight: bold')
        self.save_btn.setToolTip("Save the changed values into the profile's file (comments and layout kept).")
        self.save_btn.clicked.connect(self.save)
        for b in (self.import_btn, self.export_btn):
            buttons.addWidget(b)
        buttons.addStretch(1)
        for b in (self.revert_btn, self.save_btn):
            buttons.addWidget(b)
        lv.addLayout(buttons)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setAlignment(Qt.AlignmentFlag.AlignTop)
        # fixed height: a message appearing must not resize the form above it
        self.status.setFixedHeight(2 * self.status.fontMetrics().lineSpacing() + 4)
        lv.addWidget(self.status)
        self.split.addWidget(left)
        v.addWidget(self.split, 1)
        self.tool: QWidget | None = None

        self.filter_edit.textChanged.connect(self.apply_filter)
        self.advanced_check.toggled.connect(self.apply_filter)
        self._on_dirty(False)

    def set_tool(self, widget: QWidget, sizes: tuple[int, int] = (480, 920)) -> None:
        self.tool = widget
        self.split.addWidget(widget)
        self.split.setStretchFactor(0, 0)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes(list(sizes))

    def apply_filter(self, *_) -> None:
        self.form.apply_filter(self.advanced_check.isChecked(), self.filter_edit.text())

    def _on_dirty(self, dirty: bool) -> None:
        self.save_btn.setEnabled(dirty)
        self.revert_btn.setEnabled(dirty)
        if dirty:
            self.status.setText('Unsaved changes')
        elif self.status.text() == 'Unsaved changes':
            self.status.setText('')
        self.dirty_changed.emit(dirty)

    def is_dirty(self) -> bool:
        return self.form.loaded is not None and bool(self.form.changes())

    def set_profile(self, profile: Profile | None) -> None:
        self.status.setText('')
        if profile is None:
            self.title.setText('No profile')
            return
        self.title.setText(f'{self.label} config of profile {profile.name}')
        try:
            self.form.load(profile.stage_configs[self.stage])
        except Exception as e:  # noqa: BLE001
            self.form.file_label.setText(f"<span style='color:#c62828'>Cannot load "
                                         f"{profile.stage_configs[self.stage]}: {e}</span>")
        self.apply_filter()

    def save(self) -> int | None:
        """Number of values saved, or None if the save failed."""
        changes = self.form.changes() if self.form.loaded is not None else {}
        try:
            n = self.form.save()
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, 'Not saved', f'{self.label}: {e}')
            return None
        if n:
            shown = ', '.join(sorted(changes)[:6]) + (' …' if len(changes) > 6 else '')
            self.status.setText(f"<span style='color:#2e7d32'>Saved {n} value(s) to {self.form.path.name}: "
                                f"{shown}</span>")
            self.status.setToolTip('\n'.join(f'{k} = {v}' for k, v in sorted(changes.items())))
        return n

    def _import_dialog(self) -> None:
        form = self.form
        if form.loaded is None:
            return
        start = str(form.path.parent if form.path else REPO)
        p, _ = QFileDialog.getOpenFileName(self, f'Import {self.label} config', start, 'JSON (*.json)')
        if not p:
            return
        try:
            n = form.import_file(Path(p))
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, 'Not imported', f'{Path(p).name} is not a valid {self.label} config:\n{e}')
            return
        self.status.setText(f'Imported {Path(p).name}: {n} value(s) differ from {form.path.name} '
                            '(unsaved; Save to keep them)')

    def _export_dialog(self) -> None:
        form = self.form
        if form.loaded is None:
            return
        start = str((form.path.parent if form.path else REPO) / f'{form.path.stem}_export.json')
        p, _ = QFileDialog.getSaveFileName(self, f'Export {self.label} config', start, 'JSON (*.json)')
        if not p:
            return
        if form.path is not None and Path(p).resolve() == form.path.resolve():
            QMessageBox.warning(self, 'Not exported', "That is the profile's own file: use Save, "
                                "which keeps its comments.")
            return
        form.export_file(Path(p))
        self.status.setText(f'Exported to {p}')


class StageConfigs(QObject):
    """The profile's three stage pages, and what acts on all of them: save /
    revert everything, export the profile, save it as a new profile."""

    profiles_changed = Signal(object)   # path of a newly created profile

    def __init__(self, parent=None):
        super().__init__(parent)
        self.profile: Profile | None = None
        self.pages: dict[str, StagePage] = {s: StagePage(s) for s in STAGES}
        self.forms: dict[str, StageForm] = {s: p.form for s, p in self.pages.items()}
        # the Hall / Ring the current contact values produce, beside the form
        self.device_preview = DevicePreview()
        self.pages['contacts'].set_tool(self.device_preview, (620, 740))
        form = self.forms['contacts']
        form.edited.connect(self._update_device_preview)
        form.dirty_changed.connect(self._update_device_preview)

    def _parent_widget(self) -> QWidget | None:
        p = self.parent()
        return p if isinstance(p, QWidget) else None

    def is_dirty(self) -> bool:
        return any(p.is_dirty() for p in self.pages.values())

    def dirty_stages(self) -> list[str]:
        return [p.label for p in self.pages.values() if p.is_dirty()]

    def set_profile(self, profile: Profile | None) -> None:
        self.profile = profile
        for page in self.pages.values():
            page.set_profile(profile)
        self._update_device_preview(first=True)

    def _update_device_preview(self, *_, first: bool = False) -> None:
        form = self.forms['contacts']
        if form.loaded is not None:
            self.device_preview.set_config(form.current_config(), first=first)

    def save(self) -> bool:
        return all(page.save() is not None for page in self.pages.values())

    def revert(self) -> None:
        for f in self.forms.values():
            f.revert()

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

    def export_profile_dialog(self) -> Path | None:
        if self.profile is None:
            return None
        w = self._parent_widget()
        d = QFileDialog.getExistingDirectory(w, 'Export profile into folder', str(REPO))
        if not d:
            return None
        name, ok = QInputDialog.getText(w, 'Export profile', 'File name prefix:', text=self.profile.name)
        if not ok or not name.strip():
            return None
        path = self.export_profile(Path(d), name.strip())
        QMessageBox.information(w, 'Profile exported', f'Wrote {path}\nand its three stage configs.\n\n'
                                'Open it later with Open… next to Profile.')
        return path

    def save_as_new_profile(self) -> None:
        if self.profile is None:
            return
        w = self._parent_widget()
        name, ok = QInputDialog.getText(w, 'New profile', 'Name (e.g. a chip codename):')
        name = name.strip()
        if not ok or not name:
            return
        try:
            new_path = create_profile_copy(self.profile, name, {s: f.changes() for s, f in self.forms.items()})
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(w, 'Not created', str(e))
            return
        # the edits went into the copy; the original files stay as they were
        self.revert()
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
