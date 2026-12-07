"""Render the saved fixture in a fresh process. The effect IDs must load their provider."""
import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from blender2dkits import core, readback

out = Path(sys.argv[sys.argv.index('--') + 1])
scene = bpy.context.scene
core.render(scene, [1, 2, 3], out)
scene.frame_set(1)
(out / 'effects.json').write_text(json.dumps(readback.describe(scene)[0]['effects']), encoding='utf-8')
