"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): re-render frames and dump readback.describe.
Usage: python tools/run.py --blend x.blend tests/stylefx/reopen.py -- <out_dir> <frame> [<frame> ...]

The stylefx effects must come back by themselves (fx.BUILTIN_PROVIDERS autoload). Until their ids are listed there,
this script imports blender2dkits.stylefx itself; once they are, it imports nothing extra."""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import core, fx, readback

if not {"find_edges", "scanlines", "edge_hollow", "ionization", "photomosh"}.issubset(fx.BUILTIN_PROVIDERS):  # not wired yet: import by hand
    print("[reopen] stylefx ids not in fx.BUILTIN_PROVIDERS yet: importing blender2dkits.stylefx", flush=True)
    from blender2dkits import stylefx  # noqa: F401

args = sys.argv[sys.argv.index("--") + 1:]
out, frames = args[0], [int(a) for a in args[1:]]
core.render(bpy.context.scene, frames, out)
Path(out, "describe.json").write_text(json.dumps(readback.describe(bpy.context.scene), sort_keys=True))
