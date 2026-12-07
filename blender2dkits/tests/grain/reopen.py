"""Run by run.py in a FRESH Blender (tools/run.py --blend g.blend): render frames 1-4 and describe the scene.
Usage: python blender2dkits/tools/run.py --blend g.blend blender2dkits/tests/grain/reopen.py -- <out dir>"""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import core, readback

out = Path(sys.argv[sys.argv.index("--") + 1])
out.mkdir(parents=True, exist_ok=True)
sc = bpy.context.scene
core.render(sc, [1, 2, 3, 4], out)
(out / "rows.json").write_text(json.dumps(readback.describe(sc)))
