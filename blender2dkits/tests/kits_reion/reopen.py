# SPDX-License-Identifier: GPL-3.0-or-later
"""Reopen helper for tests/kits_reion/run.py (fresh Blender, no manual kits.reion import)."""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get('BL_LAB_ROOT', Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))

import bpy
from blender2dkits import bake, core, plugins, readback

args = sys.argv[sys.argv.index('--') + 1:]
out, frames = Path(args[0]), [int(a) for a in args[1:]]
out.mkdir(parents=True, exist_ok=True)

info = {
    'pre_imported': 'blender2dkits.kits.reion' in sys.modules,
    'loaded_before': sorted(plugins.loaded()),
    'needed': plugins.needed(bpy.context.scene),
}
sc = bpy.context.scene
core.render(sc, frames, out)
info['loaded_after'] = {
    k: {'version': p.version, 'module': p.module, 'origin': p.origin}
    for k, p in plugins.loaded().items()
}
info['rows'] = len(readback.describe(sc))
info['stats'] = bake.last_stats
(out / 'info.json').write_text(json.dumps(info, default=str), encoding='utf-8')
