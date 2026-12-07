"""blender2dkits.easing test: Remotion's Easing / interpolate / spring / measureSpring / interpolateColors.

Run from the repo:  python tools/run.py tests/easing/run.py
1. maths.py: the Python port vs the REAL remotion package (node + the remotion npm package, read-only; ref.js dumps ref.json;
   SKIPPED with a message when either is missing, see maths.py for where the package is looked up):
   52 easings x 79 t, 568 interpolate cases x 69 frames (multi-segment, per-segment easing lists, all four extrapolations,
   posterize, perceptual-scale, spring tail), 56 spring configs (fps 30/60/24/12, from/to, durationInFrames, delay, reverse,
   overshootClamping, fractional and negative frames), measureSpring, 12 colour ranges (hex/rgb/hsl/oklch/lab/hwb/names).
2. Blender: key_spring / key_interpolate / key_color bake one CONSTANT key per frame: fcurve values at every frame vs the
   Python functions on an opacity socket, a vector RNA property, a colour property and a colour socket; plus one tiny render
   (opacity and position keyed, pixel values at three frames).
"""
import os
import shutil
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from blender2dkits import anim, core, easing as E
import maths

OUT = Path(__file__).resolve().parent / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


# ------------------------------------------------------------------ 1. maths vs remotion
ref = maths.load_ref(OUT / "ref.json")          # None (and a SKIP line) without node or the remotion package
if ref is not None:
    check(ref["version"] == E.REMOTION_VERSION, f"reference package version {ref['version']} == easing.REMOTION_VERSION")
    maths.run(check, ref)

# ------------------------------------------------------------------ 2. Blender
W, H = 320, 180
sc = core.new_scene("easing", 0, 60, W, H, fps=30)
core.color_layer("bg", (0, 0, W, H), "#000000", z=1)
fg = core.color_layer("fg", (40, 40, 100, 100), "#ffffff", z=2)
CFG = {"damping": 20}                                           # zeta = 1: no overshoot, monotonic
E.key_spring(fg, "opacity", (0, 60), config=CFG)                # fps from the scene (30)
POS = E.Easing.out(E.Easing.cubic)
E.key_interpolate(fg, "position", (0, 30), [0, 30], [(40, 40), (200, 80)], easing=POS, extrapolate_right="clamp")


def fcurves(owner, data_path_part):
    ad = owner.animation_data
    return [f for f in anim._fcurves(ad.action) if data_path_part in f.data_path]


tree = fg.material.mat.node_tree
fc = fcurves(tree, "default_value")[0]
err = max(abs(fc.evaluate(f) - E.spring(f, 30, CFG)) for f in range(0, 61))
check(err < 1e-6, f"key_spring on the opacity socket: fcurve vs spring() at 61 frames, max err {err:.2e}")
check(all(kp.interpolation == "CONSTANT" for kp in fc.keyframe_points) and len(fc.keyframe_points) == 61,
      "key_spring wrote 61 CONSTANT keys")

# vector RNA property, tuple from_/to
em = bpy.data.objects.new("em", None)
sc.collection.objects.link(em)
CFG2 = {"damping": 8, "stiffness": 150}
E.key_spring(em, "location", (0, 40), config=CFG2, from_=(0, 1, -2), to=(3, 5, 0), fps=24, delay=3)
worst = 0
for i, (a, b) in enumerate([(0, 3), (1, 5), (-2, 0)]):
    f = fcurves(em, "location")
    c = next(x for x in f if x.array_index == i)
    worst = max(worst, max(abs(c.evaluate(fr) - E.spring(fr, 24, CFG2, a, b, delay=3)) for fr in range(0, 41)))
check(worst < 1e-6, f"key_spring on 'location' (tuple from/to, delay, fps 24): max err {worst:.2e}")

# interpolate with a per-segment easing list on a vector property
E.key_interpolate(em, "scale", (0, 50), [0, 20, 50], [(1, 1, 1), (2, 3, 4), (0, 0, 1)],
                  easing=[E.Easing.in_out(E.Easing.quad), E.Easing.bounce], extrapolate_left="clamp", extrapolate_right="clamp")
worst = 0
for i, vals in enumerate([(1, 2, 0), (1, 3, 0), (1, 4, 1)]):
    c = next(x for x in fcurves(em, "scale") if x.array_index == i)
    worst = max(worst, max(abs(c.evaluate(fr) - E.interpolate(fr, [0, 20, 50], list(vals), easing=[E.Easing.in_out(E.Easing.quad), E.Easing.bounce],
                                                              extrapolate_left="clamp", extrapolate_right="clamp")) for fr in range(0, 51)))
check(worst < 1e-6, f"key_interpolate on 'scale' (3 keys, easing list): max err {worst:.2e}")

# colours: object colour property and a colour node socket
IN, COLS = [0, 10, 30], ["#ff0000", "rgba(0, 128, 255, 0.5)", "rebeccapurple"]
E.key_color(em, "color", (0, 40), IN, COLS)
mat = bpy.data.materials.new("m")
mat.use_nodes = True
rgb = mat.node_tree.nodes.new("ShaderNodeRGB")
E.key_color(rgb.outputs[0], "default_value", (0, 40), IN, COLS, easing=E.Easing.out(E.Easing.cubic))
worst = 0
for i in range(4):
    c = next(x for x in fcurves(em, "color") if x.array_index == i)
    for fr in range(0, 41):
        r, g, b, a = E.interpolate_colors(fr, IN, COLS)
        worst = max(worst, abs(c.evaluate(fr) - (r / 255, g / 255, b / 255, a)[i]))
check(worst < 1e-6, f"key_color on an object colour property (names, rgba, 3 stops): max err {worst:.2e}")
worst = 0
for i in range(4):
    c = next(x for x in fcurves(mat.node_tree, "default_value") if x.array_index == i)
    for fr in range(0, 41):
        r, g, b, a = E.interpolate_colors(fr, IN, COLS, E.Easing.out(E.Easing.cubic))
        worst = max(worst, abs(c.evaluate(fr) - (r / 255, g / 255, b / 255, a)[i]))
check(worst < 1e-6, f"key_color on a colour node socket (eased): max err {worst:.2e}")

# ------------------------------------------------------------------ 3. tiny render
FR = [4, 10, 30]
paths = core.render(sc, FR, OUT / "r")
worst_v, worst_x = 0.0, 0.0
for f, p in zip(FR, paths):
    img = core._pixels(p)
    a = E.spring(f, 30, CFG)
    x0 = E.interpolate(f, [0, 30], [40, 200], easing=POS, extrapolate_right="clamp")
    y0 = E.interpolate(f, [0, 30], [40, 80], easing=POS, extrapolate_right="clamp")
    cy = int(round(y0 + 50))
    row = img[cy, :, 0]
    inside = row[int(round(x0)) + 50]
    left = int(np.argmax(row > inside / 2))
    worst_v = max(worst_v, abs(inside - a * 255))
    worst_x = max(worst_x, abs(left - round(x0)))
    print(f"INFO frame {f}: opacity {a:.4f} -> pixel {inside:.1f} (want {a * 255:.1f}); left edge {left} (want {x0:.2f})")
check(worst_v <= 1.0, f"render: keyed spring opacity, max |pixel - expected| = {worst_v:.2f} level(s)")
check(worst_x <= 1.0, f"render: keyed eased position, left edge within {worst_x:.0f} px")

print("FAILED:" if FAIL else "ALL PASSED", FAIL if FAIL else "")
sys.exit(1 if FAIL else 0)
