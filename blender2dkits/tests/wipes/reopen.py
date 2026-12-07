"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): re-render frames and dump readback.describe.
Usage: python tools/run.py --blend x.blend tests/wipes/reopen.py -- <out_dir> <frame> [<frame> ...]

It does NOT import blender2dkits.wipes: fx.BUILTIN_PROVIDERS makes core.render import it by itself."""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import core, fx, readback

assert 'blender2dkits.wipes' not in sys.modules   # the autoload (fx.BUILTIN_PROVIDERS) must bring it in by itself

args = sys.argv[sys.argv.index("--") + 1:]
out, frames = args[0], [int(a) for a in args[1:]]
core.render(bpy.context.scene, frames, out)
Path(out, "describe.json").write_text(json.dumps(readback.describe(bpy.context.scene), sort_keys=True))
