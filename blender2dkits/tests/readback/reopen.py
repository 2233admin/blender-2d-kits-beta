"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): describe the scene and write the rows as JSON.
Usage: python blender2dkits/tools/run.py --blend x.blend blender2dkits/tests/readback/reopen.py -- <out.json>"""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import readback

out = Path(sys.argv[sys.argv.index("--") + 1])
out.write_text(json.dumps(readback.describe(bpy.context.scene)))
out.with_name(out.stem + "_text.md").write_text(readback.describe_text(bpy.context.scene))
