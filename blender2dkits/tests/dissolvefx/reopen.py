"""Refresh and render a saved scene in a new Blender with provider autoload."""
import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from blender2dkits import core, readback

assert 'blender2dkits.dissolvefx' not in sys.modules
out = Path(sys.argv[sys.argv.index('--') + 1])
scene = bpy.context.scene
core.render(scene, [1, 3, 5], out)
assert 'blender2dkits.dissolvefx' in sys.modules
(out / 'describe.json').write_text(json.dumps(readback.describe(scene)), encoding='utf-8')
