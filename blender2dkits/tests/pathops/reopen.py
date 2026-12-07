"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): read the saved pathops scene back (does not import pathops).
Usage: python blender2dkits/tools/run.py --blend x.blend blender2dkits/tests/pathops/reopen.py -- <out.json>"""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import anim, core

out_path = sys.argv[sys.argv.index("--") + 1:][0]
sc = bpy.context.scene


def corners(o):
    dg = None
    for vl in sc.view_layers:
        if o.name in vl.objects:
            dg = vl.depsgraph
            break
    dg = dg or bpy.context.evaluated_depsgraph_get()
    dg.update()
    mw = o.evaluated_get(dg).matrix_world
    return [((mw @ q.co).x / core.S, -(mw @ q.co).y / core.S) for q in o.data.vertices]


sc.frame_set(10)
lb = bpy.data.objects["lb"]
fx_ = anim._find_fc(bpy.data.objects[lb["k2d_anim_rig"]], "location", 0)
out = {"child": corners(bpy.data.objects["chi"]), "loopinfo": anim.loop_info(lb), "v6": fx_.evaluate(6) / core.S}
sc.frame_set(1)
out["wig"] = [bool(bpy.data.objects[n].hide_render) for n in ("wig.f0001", "wig.f0002", "wig.f0003")]
out["pathops_imported"] = "blender2dkits.pathops" in sys.modules
Path(out_path).write_text(json.dumps(out))
