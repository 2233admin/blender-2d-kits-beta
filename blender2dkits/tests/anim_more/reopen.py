"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): evaluate the saved anim_more scene again.
Usage: python blender2dkits/tools/run.py --blend x.blend blender2dkits/tests/anim_more/reopen.py -- <expect.json> <out.json>"""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import anim, core, readback

a = sys.argv[sys.argv.index("--") + 1:]
expect = json.loads(Path(a[0]).read_text())
sc = bpy.context.scene
sc.frame_set(expect["frame"])


def eval_mw(o):
    """matrix_world evaluated in the view layer that renders `o` (after a render the layers live in per-pass view layers)."""
    sc_ = bpy.context.scene
    for vl in sc_.view_layers:
        for lc in vl.layer_collection.children:
            if not lc.exclude and o.name in lc.collection.objects:
                dg = vl.depsgraph
                dg.update()
                return o.evaluated_get(dg).matrix_world
    return o.matrix_world


def corners_px(name):
    o = bpy.data.objects[name]
    mw = eval_mw(o)
    return [((mw @ v.co).x / core.S, -(mw @ v.co).y / core.S) for v in o.data.vertices]


A = bpy.data.objects[bpy.data.objects["skew"]["k2d_anim_skew_rig"]]
drv = [fc.driver for fc in A.animation_data.drivers] + [fc.driver for fc in A.children[0].animation_data.drivers]
out = {k: corners_px(k) for k in ("skew", "loop1", "follow_bar", "g2", "wigpos")}
out.update({"loopinfo": anim.loop_info(bpy.data.objects["loop1"]), "skewinfo": anim.skew_info(bpy.data.objects["skew"]),
            "procs": anim.procs(bpy.data.objects["follow_bar"]),
            "simple": len(drv) == 6 and all(d.is_simple_expression and d.is_valid for d in drv)})
json.dumps(readback.describe(sc))
Path(a[1]).write_text(json.dumps(out))
print("reopen ok")
