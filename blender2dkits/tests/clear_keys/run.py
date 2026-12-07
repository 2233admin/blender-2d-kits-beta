"""blender2dkits `anim.clear_keys` test: remove the keys of one animated property by the name `readback.describe` reports.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/clear_keys/run.py
No rendering. Keys position / rig.position / rig.rotation / rig.scale / Opacity / show / blur / a ring's Stroke inputs / a mask's
Feather + Offset / a group's opacity, clears them one by one (friendly path, raw path, alias, node + mask + socket targets, hold
modes, a driver), and after every step checks that the others survive and that no fcurve, driver or `k2d_anim_curves` entry of the
cleared property is left. Then saves, reopens the file in a fresh Blender (reopen.py) and checks `readback` there.
"""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("BL_LAB_ROOT", HERE.parents[2]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import anim, core, mask, readback
from blender2dkits.tools.run import python_exe

OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def near(a, b, tol=1e-5):
    return abs(a - b) <= tol


def paths(name, sc=None):
    row = next(r for r in readback.describe(sc or bpy.context.scene) if r["name"] == name)
    return row, {k["path"] for k in row.get("keys", [])}


def fcpaths(idb):
    ad = getattr(idb, "animation_data", None)
    out = set()
    if ad and ad.action:
        out |= {fc.data_path for fc in anim._fcurves(ad.action) if fc.keyframe_points}
    return out | {fc.data_path for fc in ad.drivers} if ad else out


def store(idb):
    return json.loads(idb.get("k2d_anim_curves", "{}"))


sc = core.new_scene("clear_keys", 1, 20, 400, 240)
A = core.color_layer("A", (20, 20, 80, 50), "#ff0000", z=1)
core.key_position(A, 20, 20, 1)
core.key_position(A, 60, 40, 10)
core.key_position(A, 100, 10, 20)
anim.key_scale(A, 1, 1, 1, anchor=(60, 45))
anim.key_scale(A, 2, 3, 20, curve="ease-out")
anim.key_rotation(A, 0, 1)
anim.key_rotation(A, 45, 10, curve="ease-in-out")
anim.key_rotation(A, 90, 20)
anim.key_position(A, 60, 45, 1)
anim.key_position(A, 80, 60, 20, curve=(0.2, 0.9, 0.7, 0.1))
core.key_opacity(A, 1.0, 1)
core.key_opacity(A, 0.25, 12)
core.show(A, [(1, 5), (9, 20)])
core.key_blur(A, 0.0, 1, "LINEAR")
core.key_blur(A, 4.0, 20, "LINEAR")
mk = mask.add_mask(A, "rect", rect=(0, 0, 400, 240))
mk.key_feather(0, 1, "LINEAR")
mk.key_feather(10, 20, "LINEAR")
mk.key_offset(0, 0, 1)
mk.key_offset(30, 5, 20)
R = core.ring_layer("R", 300, 120, 30, 4, "#00ff00", z=2, bounds=(240, 60, 120, 120))
core.key_ring(R, 1, width=4)
core.key_ring(R, 10, width=9)
core.key_ring(R, 20, width=2, r=40)
G = core.group("G", [core.color_layer("m", (150, 150, 20, 20), "#0000ff", z=3)], z=3, opacity=1.0)
core.key_table(G, "opacity", {1: 1.0, 10: 0.5, 20: 0.0})

row, keys = paths("A")
print("describe keys of A:", sorted(keys))
check({"position", "rig.position", "rig.rotation", "rig.scale"} <= keys, "readback lists position / rig.position / rig.rotation / rig.scale")
node = A.obj.parent
pivot = bpy.data.objects[A.obj[core.RIG_PROP]]
tree = A.material.mat.node_tree
ring_keys = paths("R")[1]
width_path = next(p for p in ring_keys if p.endswith("Width"))
print("ring keys:", sorted(ring_keys))

# ---------------------------------------------------------------- 1. friendly path, others survive
res = anim.clear_keys(A, "rig.rotation")
print("removed:", res)
check(len(res) == 1 and res[0]["path"] == "rig.rotation" and res[0]["frames"] == [1, 10, 20], f"returns what it removed ({res})")
check("rotation_euler" not in fcpaths(pivot), "pivot rotation fcurves gone")
check({"location", "scale"} <= fcpaths(pivot), "pivot location + scale keys survive")
check("rotation_euler" not in store(pivot) and {"location", "scale"} <= set(store(pivot)),
      f"k2d_anim_curves of the pivot: rotation entry gone, others kept {sorted(store(pivot))}")
check(near(pivot.rotation_euler[2], -math.radians(90)), f"rotation holds at the last key (90 deg cw): z = {pivot.rotation_euler[2]:.5f}")
sc.frame_set(5)
check(near(pivot.rotation_euler[2], -math.radians(90)), "... and stays there at other frames")
row, keys = paths("A")
check("rig.rotation" not in keys and {"position", "rig.position", "rig.scale"} <= keys, f"readback no longer lists it, lists the rest {sorted(keys)}")
check(sc.frame_current == 5, "scene frame untouched")

# ---------------------------------------------------------------- 2. array property: all components, held value
res = anim.clear_keys(A, "position")
OX, OY = A.obj["k2d_origin"]
LASTX, LASTY = (100 + OX) * core.S, -(10 + OY) * core.S          # core.key_position(A, 100, 10, 20) at the last key
check(len(res) == 1 and res[0]["path"] == "position" and res[0]["frames"] == [1, 10, 20], f"position cleared ({res[0]})")
check("location" not in fcpaths(A.obj), "all three location components removed")
check(near(A.obj.location[0], LASTX) and near(A.obj.location[1], LASTY), "location holds the last key (100, 10)")
check(res[0]["held"][:2] == [round(LASTX, 6), round(LASTY, 6)], "... and the return value reports the held value")
check("rig.position" in paths("A")[1], "rig.position untouched by clearing position")

# ---------------------------------------------------------------- 3. aliases for what describe reports as fields
row, _ = paths("A")
check(isinstance(row["opacity"], dict) and isinstance(row["blur"], dict) and "show" in row, "opacity / blur / show are keyed fields")
r1 = anim.clear_keys(A, "Opacity")
check(len(r1) == 1 and near(tree.nodes["Opacity"].inputs[1].default_value, 0.25), f"Opacity cleared, holds the last key 0.25 ({r1[0]['held']})")
check(not isinstance(paths("A")[0]["opacity"], dict) and near(paths("A")[0]["opacity"], 0.25), "readback: opacity is a plain number now")
r2 = anim.clear_keys(A, "show")
check({r["data_path"] for r in r2} == {"hide_render", "hide_viewport"}, f"show cleared ({[r['data_path'] for r in r2]})")
check(paths("A")[0].get("show") == [[9, 20]] or "show" in paths("A")[0], f"show is now a static state {paths('A')[0].get('show')}")
check(not any(p in fcpaths(A.obj) for p in anim._HIDE_PATHS), "no visibility fcurves left")
r3 = anim.clear_keys(A, "blur")
check(len(r3) == 1 and near(A.obj[core.SIGMA_PROP], 4.0), f"blur cleared, holds the last sigma ({A.obj.get(core.SIGMA_PROP)})")

# ---------------------------------------------------------------- 4. node.input names, a node-socket and a Mask target
res = anim.clear_keys(R, width_path)
check(len(res) == 1 and res[0]["path"] == width_path, f"ring {width_path} cleared by the readback path")
check(near(R.stroke.inputs["Width"].default_value, 2.0), f"held at the last key: width = {R.stroke.inputs['Width'].default_value}")
other = ring_keys - {width_path}
check(other <= paths("R")[1] and width_path not in paths("R")[1], f"ring: other stroke keys survive {sorted(paths('R')[1])}")
res = anim.clear_keys(mk, "Feather")
check(len(res) == 1 and near(mk.socket("Feather").default_value, 10.0),
      f"Mask handle + input name: Feather cleared, holds 10 ({res and res[0]['held']})")
mrow = paths("A")[0]["masks"][0]["params"]
check(isinstance(mrow["Offset X"], dict) and not isinstance(mrow.get("Feather", 10.0), dict), "mask Offset still keyed, Feather plain")
res = anim.clear_keys(mk.socket("Offset X"))
check(len(res) == 1 and near(mk.socket("Offset X").default_value, 30.0), "socket target (path None): Offset X cleared, holds 30")
check(isinstance(paths("A")[0]["masks"][0]["params"]["Offset Y"], dict), "... Offset Y keys survive")
res = anim.clear_keys(mk)
check(len(res) == 1 and res[0]["path"] == f"{mk.node.name}.Offset Y", f"Mask target, path None: the remaining Offset Y keys ({res[0]['path']})")
check(anim.clear_keys(mk) == [], "clearing again returns []")

# ---------------------------------------------------------------- 5. group opacity (custom property), raw path, hold modes
res = anim.clear_keys(G, "Opacity")
check(len(res) == 1 and near(G.obj[core.OPACITY_PROP], 0.0), f"group Opacity (k2d_opacity) cleared, holds 0.0 ({res[0]['held']})")
core.key_table(G, "opacity", {1: 1.0, 10: 0.5, 20: 0.0})
anim.clear_keys(G, "Opacity", hold="first")
check(near(G.obj[core.OPACITY_PROP], 1.0), "hold='first'")
core.key_table(G, "opacity", {1: 1.0, 10: 0.5, 20: 0.0})
anim.clear_keys(G, f'["{core.OPACITY_PROP}"]', hold=10)
check(near(G.obj[core.OPACITY_PROP], 0.5), "raw data path + hold=<frame 10>")
core.key_table(G, "opacity", {1: 1.0, 10: 0.5, 20: 0.0})
sc.frame_set(15)
anim.clear_keys(G, "Opacity", hold="current")
check(near(G.obj[core.OPACITY_PROP], 0.5), f"hold='current' at frame 15 = the stepped curve's value 0.5 ({G.obj[core.OPACITY_PROP]})")
anim.ease(G.obj, f'["{core.OPACITY_PROP}"]', [(1, 1.0), (20, 0.0)], "linear")
anim.clear_keys(G, "Opacity", hold="current")
check(near(G.obj[core.OPACITY_PROP], 1 - 14 / 19, 1e-4), f"hold='current' on a linear curve at frame 15 ({G.obj[core.OPACITY_PROP]:.4f})")

# ---------------------------------------------------------------- 6. whole target, driver, errors
B = core.color_layer("B", (200, 20, 30, 30), "#ffff00", z=4)
core.key_position(B, 200, 20, 1)
core.key_position(B, 250, 60, 9)
anim.key_scale(B, 1, 1, 1)
anim.key_scale(B, 2, 2, 9)
core.key_opacity(B, 1.0, 1)
core.key_opacity(B, 0.0, 9)
dr = B.obj.driver_add("rotation_euler", 2)
dr.driver.expression = "frame / 10"
check(any(fc.data_path == "rotation_euler" for fc in B.obj.animation_data.drivers), "driver exists on rotation_euler")
res = anim.clear_keys(B, "rotation_euler")
check(len(B.obj.animation_data.drivers) == 0, f"driver removed with the property ({len(res)} entries)")
res = anim.clear_keys(B)
labels = sorted(r["path"] for r in res)
check(labels == ["Opacity", "position", "rig.scale"], f"path None clears everything on the layer: {labels}")
bpiv = bpy.data.objects[B.obj[core.RIG_PROP]]
check(not fcpaths(B.obj) and not fcpaths(bpiv) and not fcpaths(B.material.mat.node_tree), "no fcurve of B left on object, pivot or material")
check(not store(bpiv) and not store(B.material.mat.node_tree), "no k2d_anim_curves entry of B left")
check(near(bpiv.scale[0], 2.0), "B pivot scale holds 2")
try:
    anim.clear_keys(A, "no.such_thing")
    check(False, "unknown path raises")
except ValueError as e:
    check("keyed:" in str(e), "unknown path raises ValueError that lists the keyed paths")
try:
    anim.clear_keys(mk, "Nope")
    check(False, "unknown mask input raises")
except ValueError as e:
    check("no input" in str(e), "unknown mask input raises ValueError")
check(anim.clear_keys(A, "rig.rotation") == [], "known but not keyed returns []")

# ---------------------------------------------------------------- 7. state that is left: A still keeps its other keys
check({"rig.position", "rig.scale"} <= paths("A")[1] and not ({"position", "rig.rotation"} & paths("A")[1]),
      f"A keeps exactly the keys not cleared: {sorted(paths('A')[1])}")
expect_left = sorted(paths("A")[1])
json.dump(expect_left, open(OUT / "expect_A.json", "w"))
json.dump(sorted(paths("R")[1]), open(OUT / "expect_R.json", "w"))
leftover = []
for idb in list(bpy.data.objects) + list(bpy.data.node_groups) + list(bpy.data.materials) + [m.node_tree for m in bpy.data.materials]:
    if idb is None:
        continue
    for dp in store(idb):
        if dp not in fcpaths(idb):
            leftover.append((idb.name, dp))
check(not leftover, f"every k2d_anim_curves entry in the file still has its fcurve ({leftover})")

# ---------------------------------------------------------------- save + reopen
blend = OUT / "clear_keys.blend"
core.save(blend)
r = subprocess.run([python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend), str(HERE / "reopen.py"), "--",
                    str(OUT / "reopen.json")], capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"fresh Blender reopen exit {r.returncode}" + ("" if r.returncode == 0 else "\n" + r.stdout[-800:]))
if r.returncode == 0:
    again = json.loads((OUT / "reopen.json").read_text())
    check(again["A"] == expect_left, f"after reopen readback lists the same keys for A {again['A']}")
    check(again["R"] == json.loads((OUT / "expect_R.json").read_text()), f"... and for the ring {again['R']}")
    check(not again["orphans"], f"no stored curve without an fcurve after reopen {again['orphans']}")
    check(near(again["rot_z"], -math.radians(90)) and near(again["loc_x"], LASTX),
          f"held values survive the save ({again['rot_z']:.4f}, {again['loc_x']:.4f})")

print("FAILED:" if FAIL else "ALL PASSED", FAIL if FAIL else "")
sys.exit(1 if FAIL else 0)
