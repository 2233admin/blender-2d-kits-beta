"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): re-render frames and write a summary.
Usage: python tools/run.py --blend x.blend tests/bake/reopen.py -- <out_dir> import|noimport <frame> [<frame> ...]
'import' imports port_effects first (re-registers the custom bake effects); 'noimport' does not and records the error."""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
from blender2dkits import bake, core, fx

args = sys.argv[sys.argv.index("--") + 1:]
out, mode, frames = Path(args[0]), args[1], [int(a) for a in args[2:]]
out.mkdir(parents=True, exist_ok=True)
info = {}
if mode == "import":
    import port_effects as pe
sc = bpy.context.scene
try:
    core.render(sc, frames, out)
except ValueError as e:
    info["error"] = str(e)
else:
    if mode == "import":
        o = bpy.data.objects["A"]
        info["stack"] = [[h.id, h.stage] for h in fx.of(o)]
        info["stats"] = bake.last_stats
        info["calls"] = pe.CALLS
        info["keys"] = sum(1 for fc in core._fcurves(o.animation_data.action) if fc.data_path.startswith('["k2d_fx_')
                           for _ in fc.keyframe_points)
(out / "info.json").write_text(json.dumps(info))
