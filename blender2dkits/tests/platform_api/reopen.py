"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): render frames, dump every k2dtest_* image and the layer rows.
Usage: python blender2dkits/tools/run.py --blend x.blend blender2dkits/tests/platform_api/reopen.py -- <out_dir> <frame> [<frame> ...]"""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
import probe_fx  # noqa: F401  (registers the test effect before the stack is read)
from blender2dkits import core, readback

args = sys.argv[sys.argv.index("--") + 1:]
out, frames = args[0], [int(a) for a in args[1:]]
core.render(bpy.context.scene, frames, out)
imgs = {i.name: i for i in bpy.data.images if i.name.startswith("k2dtest_")}
np.savez(Path(out) / "images.npz", **{n: core.data_array(i) for n, i in imgs.items()})
info = {n: dict(is_float=i.is_float, is_data=i.colorspace_settings.is_data, packed=bool(i.packed_file),
                size=list(i.size)) for n, i in imgs.items()}
info["rows"] = [dict(name=r["name"], kind=r["kind"], z=r["z"], blend=r["blend"], source=r.get("source"))
                for r in readback.describe(bpy.context.scene)]
Path(out, "info.json").write_text(json.dumps(info))
