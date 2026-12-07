"""Run by run.py in a FRESH Blender (tools/run.py --blend vid.blend): re-render frames into the given folder.
Usage: python blender2dkits/tools/run.py --blend x.blend blender2dkits/tests/video/reopen.py -- <out_dir> <frame> [<frame> ...]"""
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import core

args = sys.argv[sys.argv.index("--") + 1:]
out, frames = args[0], [int(a) for a in args[1:]]
mov = [i.name for i in bpy.data.images if i.source == 'MOVIE']
print('[reopen] movie images:', mov)
if not mov:
    raise SystemExit('no movie image after reopen')
core.render(bpy.context.scene, frames, out)
