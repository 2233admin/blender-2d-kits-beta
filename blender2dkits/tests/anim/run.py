"""blender2dkits.anim test: anchored scale / rotation / position, CSS easing mapped to Blender keyframes.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/anim/run.py
1. Anchored transforms: a white rectangle on black, keys for scale / rotation / position about an anchor outside the
   layer; rendered corner positions (from area, centroid and second moments of the rendered rectangle) vs analytic
   positions, tolerance 0.5 px, including mid-key frames with easing.
2. Easing: for every preset and several custom cubic-beziers (incl. overshoot, decreasing, 3-key per-segment curves)
   the fcurve value at every frame vs the CSS cubic-bezier solution (independent bisection here), tolerance 0.5 % of
   the value range; on object properties and on a node-socket opacity; plus a render check of the eased opacity.
"""
import math
import os
import shutil
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import anim, core

OUT = Path(__file__).resolve().parent / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
W, H = 1280, 720
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


# ------------------------------------------------------------------ independent CSS reference
def css(curve, t):
    """cubic-bezier(x1,y1,x2,y2) timing function by bisection (reference, written separately from anim.py)."""
    if curve == "step":
        return 1.0 if t >= 1 else 0.0
    x1, y1, x2, y2 = curve
    if t <= 0:
        return 0.0
    if t >= 1:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        s = (lo + hi) / 2
        x = 3 * s * (1 - s) ** 2 * x1 + 3 * s * s * (1 - s) * x2 + s ** 3
        lo, hi = (s, hi) if x < t else (lo, s)
    s = (lo + hi) / 2
    return 3 * s * (1 - s) ** 2 * y1 + 3 * s * s * (1 - s) * y2 + s ** 3


PRESET = {"linear": (0, 0, 1, 1), "ease": (.25, .1, .25, 1), "ease-in": (.42, 0, 1, 1), "ease-out": (0, 0, .58, 1),
          "ease-in-out": (.42, 0, .58, 1), "step": "step"}


def lerp(a, b, e):
    return a + (b - a) * e


# ------------------------------------------------------------------ corner measurement
def measure_corners(img, ref=255.0):
    """Corners of the (single, convex, rectangular) white shape in an RGB frame, sub-pixel, from moments."""
    c = img[..., 0] / ref
    ys, xs = np.nonzero(c > 0.001)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    c = c[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    px, py = xx + .5, yy + .5
    area = c.sum()
    cx, cy = (c * px).sum() / area, (c * py).sum() / area
    dx, dy = px - cx, py - cy
    cov = np.array([[(c * dx * dx).sum(), (c * dx * dy).sum()], [(c * dx * dy).sum(), (c * dy * dy).sum()]]) / area
    vals, vecs = np.linalg.eigh(cov)
    b, a = np.sqrt(12 * vals)                               # b <= a (side lengths)
    u, v = vecs[:, 1], vecs[:, 0]
    return [(cx + su * a / 2 * u[0] + sv * b / 2 * v[0], cy + su * a / 2 * u[1] + sv * b / 2 * v[1])
            for su in (-1, 1) for sv in (-1, 1)]


def match_error(est, exp):
    d = [min(math.hypot(ex - x, ey - y) for ex, ey in est) for x, y in exp]
    return max(d)


def transform(rect, anchor, pos, sx, sy, deg):
    x, y, w, h = rect
    ax, ay = anchor
    th = math.radians(deg)
    out = []
    for px, py in ((x, y), (x + w, y), (x + w, y + h), (x, y + h)):
        vx, vy = (px - ax) * sx, (py - ay) * sy
        out.append((pos[0] + vx * math.cos(th) - vy * math.sin(th), pos[1] + vx * math.sin(th) + vy * math.cos(th)))
    return out


def new_case(name, frames, rect, ):
    sc = core.new_scene(name, frames[0], frames[-1], W, H)
    core.color_layer("bg", (0, 0, W, H), "#000000", z=1)
    return sc, core.color_layer("box", rect, "#ffffff", z=2)


def render_corners(sc, frames, sub):
    paths = core.render(sc, frames, OUT / sub)
    return {f: measure_corners(core._pixels(p)) for f, p in zip(frames, paths)}


# ------------------------------------------------------------------ 1. anchored transforms
R = (500, 300, 240, 120)

# scale about an anchor outside the layer, linear
sc, L = new_case("scale", [1, 2, 3, 4, 5], R)
anim.key_scale(L, 1, 1, 1, anchor=(420, 260))
anim.key_scale(L, 1.5, 0.8, 5)
est = render_corners(sc, [1, 2, 3, 4, 5], "scale")
for f in (1, 2, 3, 4, 5):
    e = f - 1
    sx, sy = lerp(1, 1.5, e / 4), lerp(1, 0.8, e / 4)
    err = match_error(est[f], transform(R, (420, 260), (420, 260), sx, sy, 0))
    check(err <= 0.5, f"scale about (420,260) frame {f}: s=({sx:.3f},{sy:.3f}) corner error {err:.3f} px")

# rotation about an anchor outside the layer (arc, not chord), linear, 60 degrees
sc, L = new_case("rotation", [1, 2, 3, 4, 5], R)
anim.key_rotation(L, 0, 1, anchor=(800, 420))
anim.key_rotation(L, 60, 5)
est = render_corners(sc, [1, 2, 3, 4, 5], "rotation")
for f in (1, 2, 3, 4, 5):
    deg = 60 * (f - 1) / 4
    err = match_error(est[f], transform(R, (800, 420), (800, 420), 1, 1, deg))
    check(err <= 0.5, f"rotation about (800,420) frame {f}: {deg:.1f} deg cw, corner error {err:.3f} px")

# negative rotation + anchor inside the layer
sc, L = new_case("rotation_in", [1, 2], R)
anim.key_rotation(L, 0, 1, anchor=(560, 340))
anim.key_rotation(L, -35, 2)
est = render_corners(sc, [1, 2], "rotation_in")
err = match_error(est[2], transform(R, (560, 340), (560, 340), 1, 1, -35))
check(err <= 0.5, f"rotation -35 deg about (560,340) (inside): corner error {err:.3f} px")

# scale + rotation + position, three different curves, anchor on a layer corner
sc, L = new_case("combined", list(range(1, 8)), R)
A = (500, 300)
CS, CR, CP = "ease-in-out", "ease", (0.2, 0.9, 0.7, 0.1)
anim.key_scale(L, 1, 1, 1, anchor=A, curve=CS)
anim.key_scale(L, 1.6, 0.7, 7)
anim.key_rotation(L, 0, 1, curve=CR)
anim.key_rotation(L, 50, 7)
anim.key_position(L, A[0], A[1], 1, curve=CP)
anim.key_position(L, A[0] + 200, A[1] - 60, 7)
est = render_corners(sc, list(range(1, 8)), "combined")
worst = 0
for f in range(1, 8):
    t = (f - 1) / 6
    es, er, ep = css(PRESET[CS], t), css(PRESET[CR], t), css(CP, t)
    exp = transform(R, A, (A[0] + 200 * ep, A[1] - 60 * ep), lerp(1, 1.6, es), lerp(1, 0.7, es), 50 * er)
    err = match_error(est[f], exp)
    worst = max(worst, err)
    check(err <= 0.5, f"scale+rotation+position (3 curves) frame {f}: corner error {err:.3f} px")
check(anim.anchor_of(L) == (500.0, 300.0), "anchor_of returns the fixed anchor")
try:
    anim.key_scale(L, 2, 2, 3, anchor=(1, 1))
    check(False, "changing the anchor after rigging must raise")
except ValueError as e:
    check(True, f"changing the anchor raises ValueError ({e})")


# a layer in its own render pass (screen blend) and a poly layer with the default (bbox centre) anchor
sc = core.new_scene("passes", 1, 2, W, H)
core.color_layer("bg", (0, 0, W, H), "#000000", z=1)
L = core.color_layer("box", R, "#ffffff", z=2, blend="screen")
anim.key_rotation(L, 0, 1, anchor=(800, 420))
anim.key_rotation(L, 30, 2)
est = render_corners(sc, [1, 2], "screen_pass")
err = match_error(est[2], transform(R, (800, 420), (800, 420), 1, 1, 30))
check(err <= 0.5, f"rotation on a screen-blend layer (own view layer): corner error {err:.3f} px")
sc = core.new_scene("poly", 1, 2, W, H)
core.color_layer("bg", (0, 0, W, H), "#000000", z=1)
quad = [(500, 300), (740, 300), (740, 420), (500, 420)]
L = core.poly_layer("quad", quad, "#ffffff", z=2)
anim.key_rotation(L, 0, 1)
anim.key_rotation(L, 40, 2)
est = render_corners(sc, [1, 2], "poly")
err = match_error(est[2], transform(R, (620, 360), (620, 360), 1, 1, 40))
check(err <= 0.5 and abs(anim.anchor_of(L)[0] - 620) < 1e-3 and abs(anim.anchor_of(L)[1] - 360) < 1e-3, f"rotation on a poly layer, default anchor = bbox centre ({anim.anchor_of(L)[0]:.2f}, {anim.anchor_of(L)[1]:.2f}): corner error {err:.3f} px")

# ------------------------------------------------------------------ 2. easing, fcurve level
core.new_scene("ease", 1, 31, W, H)
F0, F1 = 1, 31


def fc_of(idb, path, index=0):
    for fc in anim._fcurves(idb.animation_data.action):
        if fc.data_path == path and fc.array_index == index:
            return fc
    raise KeyError(path)


def run_ease(label, curve, ref_curve, v0=0.0, v1=100.0):
    obj = bpy.data.objects.new(f"e_{label}", None)
    bpy.context.scene.collection.objects.link(obj)
    anim.ease(obj, "location", [(F0, (v0, 0, 0)), (F1, (v1, 0, 0))], curve)
    fc = fc_of(obj, "location", 0)
    rng = abs(v1 - v0)
    err = 0.0
    for f in range(F0, F1 + 1):
        want = lerp(v0, v1, css(ref_curve, (f - F0) / (F1 - F0)))
        err = max(err, abs(fc.evaluate(f) - want))
    check(err / rng <= 0.005, f"ease {label}: max |fcurve - CSS| over {F1 - F0 + 1} frames = {err / rng * 100:.4f} % of range")
    return err / rng


for name, ref in PRESET.items():
    run_ease(name, name, ref)
CUSTOM = {"cubic-bezier(.17,.67,.83,.67)": (.17, .67, .83, .67), "cubic-bezier(0.34,1.56,0.64,1)": (.34, 1.56, .64, 1),
          "cubic-bezier(.7,-.4,.3,1.4)": (.7, -.4, .3, 1.4), "cubic-bezier(1,0,0,1)": (1, 0, 0, 1)}
for i, (s, ref) in enumerate(CUSTOM.items()):
    run_ease(f"custom{i}", s, ref)
run_ease("tuple", (0.1, 0.8, 0.9, 0.2), (0.1, 0.8, 0.9, 0.2))
run_ease("decreasing", "ease-in-out", PRESET["ease-in-out"], v0=250.0, v1=-30.0)
try:
    anim.parse_curve((1.5, 0, 0, 1))
    check(False, "x1 outside 0..1 must raise")
except ValueError:
    check(True, "cubic-bezier with x outside 0..1 raises ValueError")

# 3 keys, per-segment curves, plus key insertion afterwards keeps earlier handles right
obj = bpy.data.objects.new("e_multi", None)
bpy.context.scene.collection.objects.link(obj)
anim.ease(obj, "location", [(1, (0, 0, 0)), (11, (60, 0, 0)), (31, (20, 0, 0))], ["ease-in", "ease-out"])
anim.ease(obj, "scale", [(1, (1, 1, 1)), (31, (3, 3, 3))], "ease")          # second property on the same object
fc = fc_of(obj, "location", 0)
err = 0.0
for f in range(1, 32):
    if f <= 11:
        want = lerp(0, 60, css(PRESET["ease-in"], (f - 1) / 10))
    else:
        want = lerp(60, 20, css(PRESET["ease-out"], (f - 11) / 20))
    err = max(err, abs(fc.evaluate(f) - want))
check(err / 60 <= 0.005, f"ease 3 keys / 2 curves: max error {err / 60 * 100:.4f} % of the largest segment (60)")
fcs = fc_of(obj, "scale", 2)
err = max(abs(fcs.evaluate(f) - lerp(1, 3, css(PRESET["ease"], (f - 1) / 30))) for f in range(1, 32))
check(err / 2 <= 0.005, f"ease on array index 2 of scale: max error {err / 2 * 100:.4f} %")

# ------------------------------------------------------------------ 3. node-socket opacity (fcurve + render)
sc = core.new_scene("opacity", 1, 11, W, H)
core.color_layer("bg", (0, 0, W, H), "#102030", z=1)
op = core.color_layer("fg", (100, 100, 800, 400), "#f0c030", z=2)
anim.ease(op.opacity_socket, "default_value", [(1, 0.0), (11, 1.0)], "cubic-bezier(.3,0,.1,1)")
tree = op.material.mat.node_tree
fc = next(f for f in anim._fcurves(tree.animation_data.action) if "Opacity" in f.data_path or "nodes" in f.data_path)
err = max(abs(fc.evaluate(f) - css((.3, 0, .1, 1), (f - 1) / 10)) for f in range(1, 12))
check(err <= 0.005, f"socket opacity fcurve ({fc.data_path}): max error {err * 100:.4f} % of range")
paths = core.render(sc, list(range(1, 12)), OUT / "opacity")
bg, fg = np.array([16.0, 32.0, 48.0]), np.array([240.0, 192.0, 48.0])
worst = 0
for f, p in zip(range(1, 12), paths):
    img = core._pixels(p)
    want = bg + (fg - bg) * css((.3, 0, .1, 1), (f - 1) / 10)
    worst = max(worst, np.abs(img[300, 500] - want).max())
check(worst <= 1.0, f"rendered eased opacity over 11 frames: max |pixel - expected| = {worst:.1f} level(s)")

# ------------------------------------------------------------------ 4. film curves, in_hold_out, 3D camera, optical zoom
from blender2dkits import curves

sc = core.new_scene("hold", 1, 200, 320, 180)
core.color_layer("bg", (0, 0, 320, 180), "#000000", z=1)


def newobj(name):
    o = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(o)
    return o


# in_hold_out: enter (expo out) - drift - exit (cubic in), evaluated against curves.value on every frame
o = newobj("hold-obj")
anim.in_hold_out(o, "location", (1, 25, 121, 145), ((-8, 0, 0), (0, 0, 0), (1, 0, 0), (9, 0, 0)))
fx = fc_of(o, "location", 0)
ref = lambda f: (-8 + 8 * curves.value("ease-out-expo", (f - 1) / 24) if f < 25 else
                 curves.value("drift", (f - 25) / 96) if f < 121 else 1 + 8 * curves.value("ease-in-cubic", (f - 121) / 24))
err = max(abs(fx.evaluate(f) - ref(f)) for f in range(1, 146))
check(err < 1.5e-3, f"in_hold_out: three segments vs curves.value on 145 frames, max error {err:.2e} (range 17)")
check([round(k.co[0]) for k in fx.keyframe_points] == [1, 25, 121, 145], "in_hold_out: four keys at the requested frames")
for bad in (dict(frames=(1, 25, 25, 40)), dict(frames=(1, 2, 3)), dict(curves=("ease-out",))):
    try:
        anim.in_hold_out(o, "scale", **{**dict(frames=(1, 25, 121, 145), values=(0, 1, 1, 0)), **bad})
    except ValueError:
        continue
    check(False, f"in_hold_out accepted {bad}")
check(True, "in_hold_out rejects non-increasing frames and wrong counts")

# 3D camera: anim.ease keys a camera object's location and the lens on its data with the cinema curve
cam = bpy.data.cameras.new("cam")
cob = bpy.data.objects.new("cam", cam)
bpy.context.scene.collection.objects.link(cob)
anim.ease(cob, "location", [(1, (0, -10, 2)), (61, (0, -4, 2))], "cinema")
anim.ease(cam, "lens", [(1, 24.0), (61, 50.0)], "cinema")
loc, lens = fc_of(cob, "location", 1), fc_of(cam, "lens")
err = max(max(abs(loc.evaluate(f) - (-10 + 6 * curves.value("cinema", (f - 1) / 60))) for f in range(1, 62)),
          max(abs(lens.evaluate(f) - (24 + 26 * curves.value("cinema", (f - 1) / 60))) for f in range(1, 62)) / 26 * 6)
check(err < 5e-4, f"camera location and lens eased with cinema vs curves.value: max error {err:.2e}")
speed = [loc.evaluate(f + 1) - loc.evaluate(f) for f in range(1, 61)]
check(14 <= speed.index(max(speed)) + 1 <= 27, f"camera speed peaks at frame {speed.index(max(speed)) + 2} of 61 (t = {(speed.index(max(speed)) + .5) / 60:.2f})")

# ease_lens: 1/lens follows the curve; optical=False is the plain F-curve
cam2 = bpy.data.cameras.new("cam2")
anim.ease_lens(cam2, [(1, 24), (61, 50)], "cinema")
fl = fc_of(cam2, "lens")
err = max(abs(1 / fl.evaluate(f) - (1 / 24 + (1 / 50 - 1 / 24) * curves.value("cinema", (f - 1) / 60))) for f in range(1, 62))
check(err < 1e-6 and len(fl.keyframe_points) == 61, f"ease_lens optical: 1/lens vs curve max error {err:.2e}, 61 keys")
cam3 = bpy.data.cameras.new("cam3")
anim.ease_lens(cam3, [(1, 24), (61, 50)], "cinema", optical=False)
check(len(fc_of(cam3, "lens").keyframe_points) == 2 and abs(fc_of(cam3, "lens").evaluate(31) - (24 + 26 * curves.value("cinema", .5))) < 1e-3,
      "ease_lens optical=False keeps two keys")

# a ramp with a linear middle segment keeps its Bezier neighbours (Blender used to bend them)
o2 = newobj("ramp-obj")
r = curves.ramp([(1, 6, "ease-out-expo"), (3, 1, "linear"), (1, 3, "ease-in-cubic")])
keys, per = r.keys(1, 121, 0, 500)
anim.ease(o2, "location", [(f, (v, 0, 0)) for f, v in keys], per)
fr_ = fc_of(o2, "location", 0)
err = max(abs(500 * r((f - 1) / 120) - fr_.evaluate(f)) for f in range(1, 122))
check(err < .05, f"expo / linear / cubic segments keep their shape: max error {err:.3f} of 500")
o3 = newobj("step-obj")
anim.ease(o3, "location", [(1, (0, 0, 0)), (21, (10, 0, 0)), (41, (10, 0, 0)), (61, (20, 0, 0))], ["ease-out-cubic", "step", "ease-in-cubic"])
fs = fc_of(o3, "location", 0)
err = max(abs(fs.evaluate(f) - 10 * curves.value("ease-out-cubic", (f - 1) / 20)) for f in range(1, 21))
err2 = max(abs(fs.evaluate(f) - (10 + 10 * curves.value("ease-in-cubic", (f - 41) / 20))) for f in range(41, 62))
check(err < 1e-3 and err2 < 1e-3, f"Bezier either side of a step segment: max error {max(err, err2):.2e} of 10")

# ------------------------------------------------------------------ result
print("FAILED:" if FAIL else "ALL PASSED", FAIL if FAIL else "")
sys.exit(1 if FAIL else 0)
