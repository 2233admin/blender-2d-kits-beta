# SPDX-License-Identifier: GPL-3.0-or-later
"""Refresh and render a saved tracefx .blend scene in a fresh Blender process with provider autoload."""
import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from blender2dkits import core, readback

assert 'blender2dkits.tracefx' not in sys.modules
out = Path(sys.argv[sys.argv.index('--') + 1])
out.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
scene.render.compositor_device = 'CPU'
core.render(scene, [1, 3, 5], out)
assert 'blender2dkits.tracefx' in sys.modules
(out / 'describe.json').write_text(json.dumps(readback.describe(scene)), encoding='utf-8')
