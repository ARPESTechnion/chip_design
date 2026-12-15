"""
Results tab: browse one output folder.

Summary (summarize_pipeline_run + timing.json), a per-image table (detection,
grid prep, contacts) and, for the selected image, its annotated detection
image, input image, marker centres, Otsu mask or reconstruction, plus its
scores.txt. An image that failed grid prep can be rerun from grid prep with
the alignment review window open.
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QPlainTextEdit, QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .image_view import ZoomView
from .services.results import OutputFolder, is_output_folder, load_output
from .services.settings import gui_settings

COLUMNS = ['Image', 'Flakes chosen / candidates', 'Best score', 'Grid prep', 'Contacts', 'Reason']
OK_BG, ALERT_BG, NONE_BG = QColor('#e3f1e3'), QColor('#f8dddd'), QColor('#f3f3f3')


def _fmt(v, nd=0) -> str:
    if v is None:
        return '—'
    if isinstance(v, float):
        return f'{v:.{nd}f}'
    return str(v)


def summary_html(out: OutputFolder) -> str:
    s, t = out.summary, out.timing
    info = out.run_info or {}
    head = []
    if info:
        head.append(f"profile <b>{info.get('profile', '?')}</b>")
        head.append(f"{info.get('state', '?')} {info.get('finished_at', '')}")
    if t.get('from_stage') and t.get('from_stage') != 'detection':
        head.append(f"last run from <b>{t['from_stage']}</b>")
    if t.get('stopped'):
        head.append("<span style='color:#c62828'>stopped early</span>")
    lines = [
        ('Detection', f"{_fmt(s.get('flakes_detected_chosen'))} flakes chosen in "
                      f"{_fmt(s.get('images_with_flakes'))} images "
                      f"({_fmt(s.get('flakes_candidates_total'))} candidates; "
                      f"{_fmt(s.get('images_total_in_input_folder') or t.get('n_images_input'))} input images)"),
        ('Grid prep', f"{_fmt(s.get('images_ok_grid_prep'))} / {_fmt(s.get('images_staged_for_grid_prep'))} "
                      f"images calibrated, {_fmt(s.get('images_placed'))} placed in the template, "
                      f"{_fmt(s.get('flakes_exported_to_grid_prep'))} flakes exported"),
        ('Contacts', f"{_fmt(s.get('flakes_with_contacts'))} / {_fmt(s.get('flakes_considered_for_contacts'))} "
                     f"flakes placed ({_fmt(s.get('flakes_with_jj', 0))} JJ, {_fmt(s.get('flakes_with_hall'))} Hall, "
                     f"{_fmt(s.get('flakes_with_ring'))} Ring)"),
    ]
    times = [f"{lbl} {t[k]:.0f}s" for k, lbl in (('flake_detection_seconds', 'detection'),
                                                  ('grid_preperation_seconds', 'grid prep'),
                                                  ('contact_placement_seconds', 'contacts'))
             if isinstance(t.get(k), (int, float))]
    if times:
        lines.append(('Time', ', '.join(times)))
    body = ''.join(f"<tr><td style='padding-right:12px'><b>{a}</b></td><td>{b}</td></tr>" for a, b in lines)
    return (f"<div style='color:#555'>{' · '.join(head)}</div>" if head else '') + f"<table>{body}</table>"


class ResultsTab(QWidget):
    # output folder, from_stage, review alignment, profile path (or None)
    rerun_requested = Signal(object, str, bool, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = gui_settings()
        self.out: OutputFolder | None = None
        v = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel('Output folder'))
        self.folder_edit = QLineEdit(placeholderText='A folder written by all_code.py --output …')
        self.folder_edit.returnPressed.connect(lambda: self.load(Path(self.folder_edit.text().strip())))
        top.addWidget(self.folder_edit, 1)
        browse = QPushButton('Browse…')
        browse.clicked.connect(self._browse)
        top.addWidget(browse)
        self.reload_btn = QPushButton('Reload')
        self.reload_btn.clicked.connect(lambda: self.out and self.load(self.out.path))
        top.addWidget(self.reload_btn)
        self.open_btn = QPushButton('Open folder')
        self.open_btn.clicked.connect(lambda: self.out and os.startfile(str(self.out.path)))
        top.addWidget(self.open_btn)
        v.addLayout(top)

        self.summary = QLabel('No output folder loaded.')
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.summary.setWordWrap(True)
        v.addWidget(self.summary)

        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._on_select)
        lv.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.alert_label = QLabel()
        row.addWidget(self.alert_label, 1)
        self.rerun_btn = QPushButton('Rerun from grid prep with alignment review')
        self.rerun_btn.setToolTip('Reruns grid prep and contacts on this folder and opens the marker-alignment '
                                  'window, so markers that were missed can be placed by hand.')
        self.rerun_btn.clicked.connect(self._rerun_alignment)
        row.addWidget(self.rerun_btn)
        lv.addLayout(row)
        split.addWidget(left)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        self.view_combo = QComboBox()
        self.view_combo.currentTextChanged.connect(self._show_view)
        bar.addWidget(QLabel('Show'))
        bar.addWidget(self.view_combo, 1)
        fit = QPushButton('Fit')
        bar.addWidget(fit)
        rv.addLayout(bar)
        self.view = ZoomView()
        fit.clicked.connect(self.view.fit)
        rv.addWidget(self.view, 3)
        self.scores = QPlainTextEdit(readOnly=True)
        self.scores.setPlaceholderText('scores.txt of the selected image (chosen flakes only)')
        self.scores.setMaximumHeight(170)
        rv.addWidget(self.scores, 1)
        split.addWidget(right)
        split.setSizes([620, 760])
        v.addWidget(split, 1)
        self._update_buttons()

        last = self.settings.value('results/last_folder', '')
        if last and is_output_folder(Path(last)):
            self.load(Path(last))

    # ------------------------------------------------------------------ load --

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, 'Output folder', self.folder_edit.text())
        if d:
            self.load(Path(d))

    def load(self, folder: Path) -> bool:
        folder = Path(folder)
        self.folder_edit.setText(str(folder))
        if not is_output_folder(folder):
            self.out = None
            self.summary.setText(f"<span style='color:#c62828'>Not a pipeline output folder: {folder}</span>")
            self.table.setRowCount(0)
            self._update_buttons()
            return False
        keep = self._selected_stem()
        self.out = load_output(folder)
        self.settings.setValue('results/last_folder', str(folder))
        self.summary.setText(summary_html(self.out))
        self.table.clearSelection()   # so re-selecting the same row still refreshes the image panel
        self._fill_table()
        if keep in self.out.rows:
            self.select_image(keep)
        elif self.table.rowCount():
            self.table.selectRow(0)
        self._update_buttons()
        return True

    def _fill_table(self) -> None:
        rows = list(self.out.rows.values())
        self.table.setRowCount(len(rows))
        alerts = 0
        for r, x in enumerate(rows):
            placed = sum(1 for m in x.contacts if m != 'none')
            modes = ', '.join(sorted({m for m in x.contacts if m != 'none'}))
            cells = [
                x.stem,
                f"{_fmt(x.chosen)} / {_fmt(x.candidates)}" + (f"  ({x.dark_spots} dark)" if x.dark_spots else ''),
                _fmt(x.best_score, 2) if x.best_score else '—',
                x.grid_status or 'not staged',
                f"{placed} / {len(x.contacts)}" + (f" ({modes})" if modes else '') if x.contacts else '—',
                x.grid_reason,
            ]
            bg = ALERT_BG if x.alert else OK_BG if x.grid_status == 'ok' else NONE_BG
            alerts += x.alert
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, x.stem)
                if c in (3, 5):
                    item.setBackground(bg)
                if c == 5:
                    item.setToolTip(text)
                self.table.setItem(r, c, item)
        self.alert_label.setText(f"<span style='color:#c62828'>{alerts} image(s) failed grid prep</span>"
                                 if alerts else '')

    # ------------------------------------------------------------- selection --

    def _selected_stem(self) -> str | None:
        items = self.table.selectedItems()
        return items[0].data(Qt.ItemDataRole.UserRole) if items else None

    def select_image(self, stem: str) -> None:
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) == stem:
                self.table.selectRow(r)
                return

    def _on_select(self) -> None:
        stem = self._selected_stem()
        if self.out is None or stem is None:
            return
        views = self.out.views(stem)
        current = self.view_combo.currentText()
        self.view_combo.blockSignals(True)
        self.view_combo.clear()
        for name, path in views.items():
            self.view_combo.addItem(name if path else f'{name} (none)')
        self.view_combo.blockSignals(False)
        names = [self.view_combo.itemText(i) for i in range(self.view_combo.count())]
        # keep the same kind of view while moving through the list, if it exists
        pick = current if current in names else next((n for n in names if not n.endswith('(none)')), names[0])
        self.view_combo.setCurrentText(pick)
        self._show_view(pick)
        self.scores.setPlainText(self.out.scores_text(stem) or
                                 '(no scores.txt: no flake was chosen in this image)')
        self._update_buttons()

    def _show_view(self, name: str) -> None:
        stem = self._selected_stem()
        if self.out is None or stem is None or not name:
            return
        path = self.out.views(stem).get(name.removesuffix(' (none)'))
        if path is None:
            self.view.show_message(f'{stem}: no {name.removesuffix(" (none)").lower()} image in this folder')
        else:
            self.view.set_image_file(path)

    # ----------------------------------------------------------------- rerun --

    def _update_buttons(self) -> None:
        ok = self.out is not None
        self.reload_btn.setEnabled(ok)
        self.open_btn.setEnabled(ok)
        self.rerun_btn.setEnabled(ok and (self.out.path / 'flake_detection_results' / 'results.json').exists())

    def _rerun_alignment(self) -> None:
        if self.out is None:
            return
        info = self.out.run_info or {}
        prof = Path(info['profile_path']) if info.get('profile_path') else None
        self.rerun_requested.emit(self.out.path, 'grid', True, prof)
