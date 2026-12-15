"""
Describes every field of the pipeline's config dataclasses, for generated
forms: dotted key, Python type, default, help text and section -- all read
from the code itself -- plus the GUI-only info in gui/field_meta.py (unit,
choices, widget, advanced, read-only).

  - help text = the string literal right after a field (PEP 257 attribute
    docstring); a docstring written once after a group of fields applies to
    every field of that group;
  - section = the "# ---- Title ---- #" banner above a field, or the nested
    dataclass's name (Hall / Ring / JJ / Placement search).
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import re
import typing
from dataclasses import dataclass
from pathlib import Path

STAGES = {
    # stage key: (module, class, label)
    'detection': ('flake_detection.config', 'DetectionConfig', 'Flake detection'),
    'grid': ('grid_preperation.config', 'CifExportConfig', 'Grid prep'),
    'contacts': ('contact_placement.config', 'ContactPlacementConfig', 'Contacts'),
}

NESTED_SECTION = {'hall': 'Hall bar', 'ring': 'Ring', 'jj': 'Josephson junction (JJ)', 'search': 'Placement search'}
"""Nested dataclass fields shown as their own section (not as range widgets)."""

RANGE_CLASSES = {'RGBRange', 'HSVRange'}
"""Nested dataclasses edited as ONE range widget rather than a sub-form."""


@dataclass
class FieldSpec:
    key: str                 # dotted, e.g. 'search.strategy'
    name: str                # last component
    type: object             # resolved type hint
    default: object
    doc: str
    section: str
    owner: type              # dataclass the field belongs to
    meta: dict               # from gui.field_meta (may be empty until merged)

    @property
    def base_type(self):
        t = self.type
        if typing.get_origin(t) is typing.Union:
            args = [a for a in typing.get_args(t) if a is not type(None)]
            return args[0] if len(args) == 1 else t
        return t

    @property
    def optional(self) -> bool:
        return typing.get_origin(self.type) is typing.Union and type(None) in typing.get_args(self.type)

    @property
    def choices(self) -> list | None:
        if self.meta.get('choices'):
            return list(self.meta['choices'])
        if typing.get_origin(self.base_type) is typing.Literal:
            return list(typing.get_args(self.base_type))
        return None

    @property
    def range_class(self) -> str | None:
        bt = self.base_type
        return bt.__name__ if dataclasses.is_dataclass(bt) and bt.__name__ in RANGE_CLASSES else None

    @property
    def range_list_class(self):
        """RGBRange / HSVRange for a list[RGBRange] / list[HSVRange] field, else None."""
        bt = self.base_type
        if typing.get_origin(bt) is list:
            args = typing.get_args(bt)
            if len(args) == 1 and dataclasses.is_dataclass(args[0]) and args[0].__name__ in RANGE_CLASSES:
                return args[0]
        return None


_BANNER = re.compile(r'^\s*#\s*-{5,}\s*#\s*$')


def _class_source_info(cls) -> tuple[dict[str, str], dict[str, str]]:
    """(field -> help text, field -> section) parsed from the class's source."""
    src_file = inspect.getsourcefile(cls)
    lines = Path(src_file).read_text(encoding='utf-8').splitlines()
    tree = ast.parse('\n'.join(lines))
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls.__name__)

    docs: dict[str, str] = {}
    pending: list[str] = []  # fields seen since the last docstring
    for stmt in node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            pending.append(stmt.target.id)
        elif (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
              and isinstance(stmt.value.value, str) and pending):
            text = inspect.cleandoc(stmt.value.value)
            for name in pending:
                docs[name] = text
            pending = []
        else:
            pending = []

    sections: dict[str, str] = {}
    current = ''
    field_lines = {s.lineno: s.target.id for s in node.body
                   if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)}
    i = node.lineno
    while i < node.end_lineno:
        line = lines[i - 1]
        if _BANNER.match(line):
            title_lines = []
            j = i + 1
            while j <= node.end_lineno and not _BANNER.match(lines[j - 1]):
                title_lines.append(lines[j - 1].strip().strip('#').strip())
                j += 1
            title = ' '.join(t for t in title_lines if t)
            current = re.split(r' -- |\.|\(|, ', title)[0].strip() or title
            i = j + 1
            continue
        if i in field_lines:
            sections[field_lines[i]] = current
        i += 1
    return docs, sections


def _walk(cls, prefix: str, section_default: str, meta_table: dict, stage: str) -> list[FieldSpec]:
    hints = typing.get_type_hints(cls)
    docs, sections = _class_source_info(cls)
    out: list[FieldSpec] = []
    for f in dataclasses.fields(cls):
        t = hints[f.name]
        default = (f.default if f.default is not dataclasses.MISSING
                   else f.default_factory() if f.default_factory is not dataclasses.MISSING else None)
        key = f"{prefix}{f.name}"
        if dataclasses.is_dataclass(t) and t.__name__ not in RANGE_CLASSES:
            out += _walk(t, key + '.', NESTED_SECTION.get(f.name, f.name), meta_table, stage)
            continue
        section = sections.get(f.name) or section_default
        out.append(FieldSpec(key, f.name, t, default, docs.get(f.name, ''), section, cls,
                             dict(meta_table.get(f"{stage}.{key}", {}))))
    return out


def stage_class(stage: str):
    import importlib
    mod, cls, _ = STAGES[stage]
    return getattr(importlib.import_module(mod), cls)


def fields_for(stage: str, meta_table: dict | None = None) -> list[FieldSpec]:
    if meta_table is None:
        from gui.field_meta import FIELD_META as meta_table
    return _walk(stage_class(stage), '', 'General', meta_table, stage)


def get_value(obj, key: str):
    for part in key.split('.'):
        obj = getattr(obj, part)
    return obj


def set_value(obj, key: str, value) -> None:
    *parents, last = key.split('.')
    for part in parents:
        obj = getattr(obj, part)
    setattr(obj, last, value)


def to_json_value(value):
    """What merge_save writes for a value (range dataclasses -> dicts)."""
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, list):
        return [to_json_value(v) for v in value]
    return value
