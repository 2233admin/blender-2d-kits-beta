"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): re-render frames and dump readback.describe.
Usage: python tools/run.py --blend x.blend tests/motionfx/reopen.py -- <out_dir> <frame> [<frame> ...]

It does NOT import blender2dkits.motionfx: fx.BUILTIN_PROVIDERS makes core.render import it by itself."""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy                                          # noqa: E402
from blender2dkits import core, fx, readback        # noqa: E402

assert 'blender2dkits.motionfx' not in sys.modules   # the autoload must bring it in by itself

args = sys.argv[sys.argv.index("--") + 1:]
out, frames = args[0], [int(a) for a in args[1:]]
core.render(bpy.context.scene, frames, out)
Path(out, "describe.json").write_text(json.dumps(readback.describe(bpy.context.scene), sort_keys=True))
sc = bpy.context.scene                              # motion blur state read from Blender's own settings (no motionfx import)
layers = sorted(o.name for o in sc.objects if 'k2d_z' in o and any(r['id'] == 'motion_blur' for r in json.loads(o.get('k2d_fx', '[]'))))
Path(out, "mb.json").write_text(json.dumps({'on': sc.render.use_motion_blur, 'layers': layers,
                                            'samples': sc.eevee.taa_render_samples}))
