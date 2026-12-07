"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): re-render frames and dump readback.describe.
Usage: python blender2dkits/tools/run.py --blend x.blend blender2dkits/tests/gradefx/reopen.py -- <out_dir> <frame> [<frame> ...]

TEMPORARY: imports blender2dkits.gradefx itself until its effect ids are listed in fx.BUILTIN_PROVIDERS (then the autoload
imports it and the import below is skipped, so the test proves the autoload)."""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import core, fx, readback

IDS = ('color_balance', 'lumetri', 'color_corrector', 'hue_curves', 'unsharp_mask', 'halation')
if not all(i in fx.BUILTIN_PROVIDERS for i in IDS):
    from blender2dkits import gradefx  # noqa: F401  (not wired into BUILTIN_PROVIDERS yet)
    print('[reopen] gradefx imported by hand (ids not in fx.BUILTIN_PROVIDERS yet)')
else:
    print('[reopen] relying on the fx.BUILTIN_PROVIDERS autoload')

args = sys.argv[sys.argv.index("--") + 1:]
out, frames = args[0], [int(a) for a in args[1:]]
core.render(bpy.context.scene, frames, out)
Path(out, "describe.json").write_text(json.dumps(readback.describe(bpy.context.scene), sort_keys=True))
