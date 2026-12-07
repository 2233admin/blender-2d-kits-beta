"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): read back the keys of A and R after clear_keys.
Usage: python blender2dkits/tools/run.py --blend x.blend blender2dkits/tests/clear_keys/reopen.py -- <out.json>"""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import anim, readback

out = Path(sys.argv[sys.argv.index("--") + 1])
rows = {r["name"]: r for r in readback.describe(bpy.context.scene)}


def keyed(name):
    return sorted(k["path"] for k in rows[name].get("keys", []))


def fcpaths(idb):
    ad = getattr(idb, "animation_data", None)
    if not ad:
        return set()
    s = {fc.data_path for fc in ad.drivers}
    if ad.action:
        s |= {fc.data_path for fc in anim._fcurves(ad.action) if fc.keyframe_points}
    return s


orphans = []
ids = list(bpy.data.objects) + list(bpy.data.node_groups) + [m.node_tree for m in bpy.data.materials if m.node_tree]
for idb in ids:
    for dp in json.loads(idb.get("k2d_anim_curves", "{}")):
        if dp not in fcpaths(idb):
            orphans.append([idb.name, dp])
piv = bpy.data.objects[bpy.data.objects["A"][anim.core.RIG_PROP]]
out.write_text(json.dumps({"A": keyed("A"), "R": keyed("R"), "orphans": orphans, "rot_z": piv.rotation_euler[2],
                           "loc_x": bpy.data.objects["A"].location[0]}))
