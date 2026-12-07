"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): re-render frames, write readback rows.
Usage: python blender2dkits/tools/run.py --blend x.blend blender2dkits/tests/shape/reopen.py -- <out_dir> <rows.json> <frame> [<frame> ...]"""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import core, readback

args = sys.argv[sys.argv.index("--") + 1:]
out, rows, frames = args[0], args[1], [int(a) for a in args[2:]]
Path(rows).write_text(json.dumps(readback.describe(bpy.context.scene)))
core.render(bpy.context.scene, frames, out)
