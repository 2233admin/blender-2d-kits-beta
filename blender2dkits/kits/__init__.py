# SPDX-License-Identifier: GPL-3.0-or-later
"""blender2dkits.kits - optional curated style & motion design packs built on the plugin contract.

    from blender2dkits import kits
    print(kits.list_kits())
    kits.load_kit('reion')
    kits.load_kit('inspection_boxes')

Or import a kit module directly (``from blender2dkits.kits import reion`` or
``from blender2dkits.kits import inspection_boxes``): calling any layer builder
automatically attributes it as a loaded plugin so saved ``.blend`` scenes reload
in a fresh Blender. Pure-NumPy sub-techniques remain importable even outside Blender
(without ``bpy``).
"""
from __future__ import annotations

import ast
from pathlib import Path

__all__ = ['KITS', 'discover', 'list_kits', 'load_kit']

_HERE = Path(__file__).resolve().parent


def _static_meta(file: Path):
    """Read PLUGIN dict statically without importing the module (safe with or without bpy)."""
    try:
        from .. import plugins
        return plugins._static_meta(file)
    except ImportError:
        pass
    try:
        tree = ast.parse(file.read_text(encoding='utf-8'))
    except Exception:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == 'PLUGIN':
                    try:
                        val = ast.literal_eval(node.value)
                        return val if isinstance(val, dict) else None
                    except Exception:
                        return None
    return None


def _scan():
    out = {}
    for child in sorted(_HERE.iterdir()):
        if child.name.startswith('_'):
            continue
        if child.is_dir() and (child / '__init__.py').is_file():
            file, mod = child / '__init__.py', f'{__name__}.{child.name}'
        elif child.is_file() and child.suffix == '.py':
            file, mod = child, f'{__name__}.{child.stem}'
        else:
            continue
        meta = _static_meta(file)
        if meta and isinstance(meta.get('id'), str):
            out[meta['id']] = {
                'id': meta['id'],
                'version': str(meta.get('version', '')),
                'module': mod,
                'doc': str(meta.get('doc', '')),
                'effects': list(meta.get('effects', []) or []),
                'layers': list(meta.get('layers', []) or []),
            }
    return out


KITS = tuple(sorted(_scan()))


def discover():
    """Return metadata dicts for every kit found under ``blender2dkits.kits`` without importing them."""
    table = _scan()
    return [table[k] for k in sorted(table)]


def list_kits():
    """Return sorted kit identifiers available under ``blender2dkits.kits``."""
    return sorted(_scan())


def load_kit(name):
    """Load a kit by id or module short name (e.g. ``'reion'``, ``'inspection_boxes'``) through ``blender2dkits.plugins``."""
    from .. import plugins
    key = str(name)
    table = _scan()
    if key in table:
        return plugins.load(table[key]['module'])
    for meta in table.values():
        if meta['module'].rsplit('.', 1)[-1] == key:
            return plugins.load(meta['module'])
    return plugins.load(key)
