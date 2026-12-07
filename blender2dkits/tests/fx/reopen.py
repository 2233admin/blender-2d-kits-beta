"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): re-render frames, write them and a stack summary.
Usage: python blender2dkits/tools/run.py --blend x.blend blender2dkits/tests/fx/reopen.py -- <out_dir> <frame> [<frame> ...]"""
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
rel = [i.name for i in bpy.data.images if i.source in ("FILE", "SEQUENCE") and i.filepath and not i.filepath.startswith("//")]
if rel:
    raise SystemExit("non-relative image paths after reopen")
core.render(bpy.context.scene, frames, out)
objs = bpy.data.objects
nkeys = sum(1 for n in ("A", "B", "G") for fc in core._fcurves(objs[n].animation_data.action)
            if fc.data_path.startswith('["k2d_fx_'))
info = {n: [h.id for h in fx.of(objs[n])] for n in ("A", "B", "G")}
info["keys"] = nkeys
Path(out, "info.json").write_text(json.dumps(info))
