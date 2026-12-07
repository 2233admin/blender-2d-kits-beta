"""Run by run.py in a FRESH Blender (tools/run.py --blend bm.blend): print the stored blend, re-render frame 1 into the given folder.
Usage: python blender2dkits/tools/run.py --blend x.blend blender2dkits/tests/blend_modes/reopen.py -- <out_dir>"""
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import core

out = sys.argv[sys.argv.index("--") + 1]
print("MODE", bpy.data.objects["src"]["k2d_blend"])
core.render(bpy.context.scene, [1], out)
