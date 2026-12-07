"""Run by tests/layout/run.py in a fresh Blender (--blend persist.blend): re-render frames and dump readback.describe."""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import core, readback

args = sys.argv[sys.argv.index("--") + 1:]
out, frames = args[0], [int(a) for a in args[1:]]
core.render(bpy.context.scene, frames, out)
Path(out, "describe.json").write_text(json.dumps(readback.describe(bpy.context.scene), sort_keys=True), encoding="utf-8")
