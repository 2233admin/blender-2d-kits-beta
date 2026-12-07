"""blender2dkits.anim.parallax test: virtual-camera pan + zoom turned into per-layer 2D transforms.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/parallax/run.py
Layers (white box on black, one scene each, same camera keys) with factors 0, 0.4, 1 and 1.8; camera = 3 keys with
pan + zoom and a different CSS curve per segment. Rendered corners (moments of the rendered rectangle) are compared with
the formula  p' = c + s (p - c) - pan f,  s = 1 + (zoom - 1) f  (independent reference below): exact evaluated geometry
(0.01 px), rendered centroid (0.6 px) and rendered corners (0.75 px, see verify).
Then composition with the layer's own animation (anim.key_scale / key_rotation / key_position), parallax applied before
or after it, inside a group, on a group, with an explicit zoom centre; plus read-back of the k2d_ custom props.
"""
import json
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
NPASS = 0
WORST = 0.0
WORST_GEO = 0.0


def check(ok, msg):
    global NPASS
    print(("PASS " if ok else "FAIL ") + msg)
    if ok:
        NPASS += 1
    else:
        FAIL.append(msg)


def css(curve, t):
    """cubic-bezier timing function by bisection (reference, independent of anim.py)."""
    if curve == "linear":
        curve = (0, 0, 1, 1)
    if curve == "ease-in-out":
        curve = (.42, 0, .58, 1)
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


def measure_corners(img):
    c = img[..., 0] / 255.0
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
    b, a = np.sqrt(12 * vals)
    u, v = vecs[:, 1], vecs[:, 0]
    return [(cx + su * a / 2 * u[0] + sv * b / 2 * v[0], cy + su * a / 2 * u[1] + sv * b / 2 * v[1])
            for su in (-1, 1) for sv in (-1, 1)]


def match_error(est, exp):
    return max(min(math.hypot(ex - x, ey - y) for ex, ey in est) for x, y in exp)


def lerp(a, b, e):
    return a + (b - a) * e


R = (500, 300, 200, 100)
REST = [(R[0], R[1]), (R[0] + R[2], R[1]), (R[0] + R[2], R[1] + R[3]), (R[0], R[1] + R[3])]
CAM = [(1, 0, 0, 1.0, "ease-in-out"), (13, 180, -60, 1.5, (0.2, 0.9, 0.7, 0.1)), (25, 120, 40, 1.2)]
FRAMES = [1, 4, 7, 13, 19, 25]
OWN_A = (500, 300)
C0 = (W / 2, H / 2)


def camera(frame):
    """(pan_x, pan_y, zoom) of the virtual camera at `frame` from CAM (reference)."""
    for k, n in zip(CAM, CAM[1:]):
        if k[0] <= frame <= n[0]:
            e = css(k[4], (frame - k[0]) / (n[0] - k[0]))
            return lerp(k[1], n[1], e), lerp(k[2], n[2], e), lerp(k[3], n[3], e)


def expected(corners, frame, f, center):
    px, py, z = camera(frame)
    s = 1 + (z - 1) * f
    return [(center[0] + s * (x - center[0]) - px * f, center[1] + s * (y - center[1]) - py * f) for x, y in corners]


def own_corners(frame):
    """Rest rect through the layer's own animation (scale 1->1.3, rotate 0->40 cw, anchor moves), frames 1..25 linear."""
    t = (frame - 1) / 24
    sx = lerp(1, 1.3, t)
    th = math.radians(40 * t)
    ax, ay = OWN_A
    pos = (ax + 100 * t, ay + 40 * t)
    out = []
    for qx, qy in REST:
        vx, vy = (qx - ax) * sx, (qy - ay) * sx
        out.append((pos[0] + vx * math.cos(th) - vy * math.sin(th), pos[1] + vx * math.sin(th) + vy * math.cos(th)))
    return out


def own_anim(L):
    anim.key_scale(L, 1, 1, 1, anchor=OWN_A)
    anim.key_scale(L, 1.3, 1.3, 25)
    anim.key_rotation(L, 0, 1)
    anim.key_rotation(L, 40, 25)
    anim.key_position(L, OWN_A[0], OWN_A[1], 1)
    anim.key_position(L, OWN_A[0] + 100, OWN_A[1] + 40, 25)


def new_case(name):
    core.new_scene(name, 1, 25, W, H)
    core.color_layer("bg", (0, 0, W, H), "#000000", z=1)
    return core.color_layer("box", R, "#ffffff", z=2)


def centroid(img):
    c = img[..., 0] / 255.0
    yy, xx = np.mgrid[0:c.shape[0], 0:c.shape[1]]
    return (c * (xx + .5)).sum() / c.sum(), (c * (yy + .5)).sum() / c.sum()


def world_corners(frame):
    """Exact evaluated corners (frame px) of the box plane at `frame`, through the whole parent chain."""
    sc = bpy.context.scene
    sc.frame_set(frame)
    ob = bpy.data.objects["box"]
    vl = next((v for v in sc.view_layers if ob.name in v.objects and not ob.hide_get(view_layer=v)), sc.view_layers[0])
    dg = vl.depsgraph       # layers/groups may live in their own render view layer
    dg.update()
    o = ob.evaluated_get(dg)
    pts = [o.matrix_world @ v.co for v in o.data.vertices]
    return [(p.x / core.S, -p.y / core.S) for p in pts]


def verify(sub, frames, rest_fn, f, center):
    """Compare the box with the formula applied to rest_fn(frame): (a) exact evaluated geometry <= 0.01 px, (b) rendered
    centroid <= 0.6 px, (c) rendered corners (moments) <= 0.75 px (axis-aligned edges at fractional positions are
    anti-aliased by the layer shader with up to ~0.6 px of corner bias, same renderer as tests/anim)."""
    global WORST, WORST_GEO
    wg = 0.0
    for fr in frames:       # before rendering: finalize() may restructure the scene for the compositor
        exp = expected(rest_fn(fr), fr, f, center)
        geo = world_corners(fr)
        wg = max(wg, match_error(geo, exp), match_error(exp, geo))
    paths = core.render(bpy.context.scene, frames, OUT / sub)
    wc = wk = 0.0
    for fr, p in zip(frames, paths):
        exp = expected(rest_fn(fr), fr, f, center)
        img = core._pixels(p)
        cx, cy = centroid(img)
        ec = (sum(q[0] for q in exp) / 4, sum(q[1] for q in exp) / 4)
        wc = max(wc, math.hypot(cx - ec[0], cy - ec[1]))
        wk = max(wk, match_error(measure_corners(img), exp))
    WORST, WORST_GEO = max(WORST, wk), max(WORST_GEO, wg)
    check(wg <= 0.01, f"{sub} frames {frames}: exact geometry error {wg:.5f} px")
    check(wc <= 0.6, f"{sub}: rendered centroid error {wc:.3f} px")
    check(wk <= 0.75, f"{sub}: rendered corner error {wk:.3f} px")


# ------------------------------------------------------------------ 1. four factors, default centre
for name, f in (("sky_f0", 0.0), ("far_f0.4", 0.4), ("scene_f1", 1.0), ("near_f1.8", 1.8)):
    L = new_case(name)
    anim.parallax([(L, f)], CAM)
    verify(name, FRAMES, lambda fr: REST, f, C0)

# ------------------------------------------------------------------ 2. composition with the layer's own animation
cen = (900, 200)
L = new_case("own_then_parallax")
own_anim(L)
anim.parallax([(L, 0.6)], CAM, center=cen)
verify("own_then_parallax", FRAMES, own_corners, 0.6, cen)

L = new_case("parallax_then_own")
anim.parallax([(L, 0.6)], CAM, center=cen)
own_anim(L)
verify("parallax_then_own", FRAMES, own_corners, 0.6, cen)

# own animation on the object itself (core.key_position) is carried by the parallax empty as well
L = new_case("own_core_key")
core.key_position(L, R[0] + 40, R[1] + 20, 1)   # rect: absolute top-left px
anim.parallax([(L, 1.8)], CAM)
verify("own_core_key", [1, 13, 25], lambda fr: [(x + 40, y + 20) for x, y in REST], 1.8, C0)

# ------------------------------------------------------------------ 3. groups
L = new_case("layer_in_group")
anim.parallax([(L, 0.5)], CAM)
core.group("g", [L])                   # grouped AFTER parallax
own_anim(L)                            # own animation after both
verify("layer_in_group", FRAMES, own_corners, 0.5, C0)

L = new_case("group_target")
g = core.group("g", [L])
own_anim(L)
anim.parallax([(g, 0.5)], CAM)
verify("group_target", FRAMES, own_corners, 0.5, C0)
# the group is rigged afterwards (identity keys): its pivot is inserted between parallax and group empty
anim.key_scale(g, 1, 1, 1, anchor=(600, 350))
anim.key_scale(g, 1, 1, 25, anchor=(600, 350))
verify("group_rigged_later", [7, 25], own_corners, 0.5, C0)

# ------------------------------------------------------------------ 4. read-back, re-call, validation
L = new_case("props")
e = anim.parallax([(L, 0.25)], CAM, center=(700, 300))[0]
info = anim.parallax_info(L)
check(info is not None and info["factor"] == 0.25 and info["center"] == (700.0, 300.0),
      f"parallax_info factor/centre: {info and (info['factor'], info['center'])}")
check(info is not None and len(info["keys"]) == 3 and info["keys"][0][:4] == (1.0, 0.0, 0.0, 1.0) and info["keys"][2][3] == 1.2,
      "parallax_info keys round-trip")
check(e["k2d_parallax_factor"] == 0.25 and json.loads(e["k2d_parallax_keys"])[1][1] == 180.0
      and L.obj["k2d_parallax_rig"] == e.name, "k2d_parallax_* custom props on the empty / layer")
anim.parallax([(L, 0.25)], [(1, 0, 0, 1), (5, 10, 0, 1)], center=(700, 300))
n_loc = sum(len(fc.keyframe_points) for fc in anim._fcurves(e.animation_data.action) if fc.data_path == "location")
check(n_loc == 6 and len(anim.parallax_info(L)["keys"]) == 2,
      f"calling parallax again replaces the keys ({n_loc} location keys, 2 camera keys)")
for bad, what in ((lambda: anim.parallax([(L, 1)], CAM, center=(1, 1)), "different centre"),
                  (lambda: anim.parallax([(L, 1)], []), "no keys"),
                  (lambda: anim.parallax([(L, -2)], [(1, 0, 0, 2)]), "scale <= 0")):
    try:
        bad()
        check(False, f"{what} must raise ValueError")
    except ValueError as ex:
        check(True, f"{what} raises ValueError ({ex})")

print(f"max exact geometry error {WORST_GEO:.5f} px, max rendered corner error {WORST:.3f} px; {NPASS} PASS, {len(FAIL)} FAIL")
print("FAILED:" if FAIL else "ALL PASSED", FAIL if FAIL else "")
sys.exit(1 if FAIL else 0)
