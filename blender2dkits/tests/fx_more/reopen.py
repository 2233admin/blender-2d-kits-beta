"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): re-render frames and dump the effect stacks.
Usage: python blender2dkits/tools/run.py --blend x.blend blender2dkits/tests/fx_more/reopen.py -- <out_dir> <frame> [<frame> ...]"""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import core, fx

args = sys.argv[sys.argv.index("--") + 1:]
out, frames = args[0], [int(a) for a in args[1:]]
core.render(bpy.context.scene, frames, out)
stacks = {n: json.loads(json.dumps(fx.stack(bpy.data.objects[n]), sort_keys=True)) for n in ("P1", "P2", "G")}
Path(out, "stacks.json").write_text(json.dumps(stacks, sort_keys=True))
