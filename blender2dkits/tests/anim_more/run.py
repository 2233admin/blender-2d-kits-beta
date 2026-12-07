"""blender2dkits anim procedural helpers test: stagger, wiggle (Noise modifier), loop (Cycles modifier), follow_path (Follow Path
constraint), key_skew (custom properties -> drivers -> Copy Transforms).

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/anim_more/run.py
0. pure Python: stagger_frames for every order against independent expectations.
1. one scene, each helper on its own white layer over black. The native setup is inspected (modifier / constraint / driver
   parameters and the documented mapping). Expected geometry comes from Blender itself: the layer's corners from the evaluated
   matrix_world after frame_set (and fcurve.evaluate for values). Where a closed form exists it is compared too (stagger keys,
   loop semantics, skew matrix: tight; circle / polyline path: Blender's path sampling, loose). Rendered frames are then checked
   against Blender's own geometry: pixels more than 0.75 px inside the polygon white, more than 0.75 px outside black, centroid
   within 0.75 px (aa=False edges snap to pixel centres), bar angle within 0.5 deg; opacity cases compare the code value with 255 * opacity (+-1).
2. readback / procs / loop_info / skew_info, then save + reopen in a fresh Blender (reopen.py): same corners, same info.
Prints PASS / FAIL lines, exits non-zero on failure.
"""
import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import anim, core, readback
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
NPASS = [0]
MAXERR = {}


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if ok:
        NPASS[0] += 1
    else:
        FAIL.append(msg)


def note(kind, v):
    MAXERR[kind] = max(MAXERR.get(kind, 0.0), float(v))


def css(curve, t):
    P = {"linear": (0, 0, 1, 1), "ease-in-out": (.42, 0, .58, 1), "ease-out": (0, 0, .58, 1)}
    x1, y1, x2, y2 = P.get(curve, curve)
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


def loop_value(v, first, last, f, mode, count=None):
    """docs/anim.md loop semantics (measured on Blender 5.3): play n covers (first + nP, first + (n+1)P]; a play's end frame shows
    that play's end value; 'offset' adds n * (v(last) - v(first)); after `count` plays the last key's value holds."""
    if f <= last:
        return v(f)
    P = last - first
    n = math.floor((f - first) / P)
    tau = (f - first) - n * P
    if tau == 0:
        n, tau = n - 1, P
    if count is not None and n >= count:
        return v(last)
    if mode == "pingpong" and n % 2 == 1:
        return v(last - tau)
    if mode == "offset":
        return v(first + tau) + n * (v(last) - v(first))
    return v(first + tau)


def rot(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])     # px, y down: clockwise on screen


def fcs(idb, path):
    return sorted([fc for fc in anim._fcurves(idb.animation_data.action) if fc.data_path == path], key=lambda f: f.array_index)


# ------------------------------------------------------------------ 0. pure Python
check(anim.stagger_frames(5, 3, 1, "center") == [7, 4, 1, 4, 7], "stagger center n=5 every 3 start 1")
check(anim.stagger_frames(4, 2, 0, "center") == [2, 0, 0, 2], "stagger center n=4 -> middle two first")
check(anim.stagger_frames(5, 1, 0, "edges") == [0, 1, 2, 1, 0], "stagger edges n=5")
check(anim.stagger_frames(4, 1, 10, "reverse") == [13, 12, 11, 10], "stagger reverse")
check(anim.stagger_frames(3, 2.5, 1, "index") == [1, 3.5, 6], "stagger index, fractional every")
check(anim.stagger_frames(3, 2, 1, [2, 0, 1]) == [5, 1, 3], "stagger explicit ranks")
perm = list(range(6))
random.Random(11).shuffle(perm)
want = [0] * 6
for k, i in enumerate(perm):
    want[i] = 1 + 2 * k
check(anim.stagger_frames(6, 2, 1, "random", seed=11) == want, f"stagger random seed 11 = Random(11).shuffle ranks {want}")
try:
    anim.stagger_frames(3, 1, 0, "sideways")
    check(False, "unknown order raises")
except ValueError:
    check(True, "unknown order raises ValueError")

# ------------------------------------------------------------------ 1. scene
W, H = 1280, 720
sc = core.new_scene("anim_more", 1, 40, W, H)
core.color_layer("bg", (0, 0, W, H), "#000000", z=0)
WH = "#ffffff"
FPS = 30
FRAMES = [1, 5, 9, 13, 15, 21, 22, 27, 33, 40]
CASES = []      # name, layer, frames, region (x0, y0, x1, y1), analytic fn(frame) -> corners or None, analytic tol px, has angle
OPAC = []       # name, frames, fn(frame) -> opacity, rect

# --- stagger, data spec (opacity), order center
SQ = [core.color_layer(f"st{i}", (20 + 60 * i, 20, 40, 40), WH, z=1 + i) for i in range(5)]
res = anim.stagger(SQ, [("opacity", 0, 0, "linear"), ("opacity", 1, 8)], every=3, start=1, order="center")
check([f for _, f in res] == [7, 4, 1, 4, 7], f"stagger returns start frames {[f for _, f in res]}")
for i, s in enumerate([7, 4, 1, 4, 7]):
    OPAC.append((f"stagger spec #{i}", [1, 5, 9, 13], lambda f, s=s: min(1, max(0, (f - s) / 8)), (20 + 60 * i, 20, 40, 40)))

# --- stagger, callable (core.key_offset), order random
SQ2 = [core.color_layer(f"sr{i}", (20 + 60 * i, 90, 30, 30), WH, z=10 + i) for i in range(4)]


def drop(L, f):
    core.key_offset(L, 0, 0, f, curve="linear")
    core.key_offset(L, 0, 30, f + 6)


anim.stagger(SQ2, drop, every=4, start=1, order="random", seed=5)
for i, s in enumerate(anim.stagger_frames(4, 4, 1, "random", seed=5)):
    x0 = 20 + 60 * i

    def poly(f, x0=x0, s=s):
        dy = 30 * min(1, max(0, (f - s) / 6))
        return [(x0, 90 + dy), (x0 + 30, 90 + dy), (x0 + 30, 120 + dy), (x0, 120 + dy)]
    CASES.append((f"stagger callable #{i} (start {s:g})", SQ2[i], [1, 5, 9, 13], (x0 - 6, 84, x0 + 36, 156), poly, 1e-3, False))

# --- wiggle position (Noise modifiers on the pivot's location x / y), restricted to frames 5..40
WP = core.color_layer("wigpos", (405, 65, 30, 30), WH, z=20)
mods = anim.wiggle(WP, "position", (25, 15), 2, (5, 40), seed=3, octaves=2)
m0, m1 = mods
ok = (len(mods) == 2 and m0.type == "NOISE" and m0.blend_type == "REPLACE" and abs(m0.strength - 3 * 25 * core.S) < 1e-6
      and abs(m1.strength - 3 * 15 * core.S) < 1e-6 and abs(m0.scale - 1.5 * FPS / 2) < 1e-6 and m0.depth == 1
      and abs(m0.phase - 31) < 1e-6 and abs(m1.phase - 34) < 1e-6 and abs(m0.roughness - 0.5) < 1e-6
      and m0.use_restricted_range and (m0.frame_start, m0.frame_end) == (5, 40))
check(ok, f"wiggle mapping: strength 3*amp, scale 1.5*fps/freq, phase 1+10*seed+3*ch, depth octaves-1, range "
          f"({m0.strength:.4f}, {m0.scale}, {m0.phase}/{m1.phase}, {m0.depth}, {m0.frame_start}-{m0.frame_end})")
emp = bpy.data.objects[WP.obj["k2d_anim_rig"]]
fx_, fy_ = fcs(emp, "location")[:2]
dev = [(fx_.evaluate(f) / core.S - 420, -fy_.evaluate(f) / core.S - 80) for f in range(5, 41)]
mx = max(abs(d[0]) for d in dev), max(abs(d[1]) for d in dev)
check(8 < mx[0] < 40 and 4 < mx[1] < 25, f"wiggle swings about +-amplitude (max |dx| {mx[0]:.1f} for 25, |dy| {mx[1]:.1f} for 15)")
check(all(abs(fx_.evaluate(f) / core.S - 420) < 1e-4 for f in (1, 2, 3, 4)), "wiggle: no noise before its frame range (base = anchor)")
CASES.append(("wiggle position", WP, FRAMES, (350, 20, 490, 140), None, 0, False))

# --- wiggle opacity on a 0.5 layer (+ Limits 0..1)
WO = core.color_layer("wigop", (520, 20, 40, 40), WH, z=21, opacity=0.5)
anim.wiggle(WO, "opacity", 0.3, 3, seed=1)
ofc = fcs(WO.opacity_socket.id_data, WO.opacity_socket.path_from_id("default_value"))[0]
check([m.type for m in ofc.modifiers] == ["NOISE", "LIMITS"], f"wiggle opacity: Noise + Limits modifiers {[m.type for m in ofc.modifiers]}")
OPAC.append(("wiggle opacity (expected = fcurve.evaluate)", FRAMES, lambda f: ofc.evaluate(f), (520, 20, 40, 40)))

# --- wiggle rotation riding on a keyed rotation 0 -> 90
WR = core.color_layer("wigrot", (600, 74, 80, 12), WH, z=22)
anim.key_rotation(WR, 0, 1)
anim.key_rotation(WR, 90, 40)
anim.wiggle(WR, "rotation", 10, 1, seed=4)
rfc = fcs(bpy.data.objects[WR.obj["k2d_anim_rig"]], "rotation_euler")[2]
d = max(abs(-math.degrees(rfc.evaluate(f)) - 90 * (f - 1) / 39) for f in range(1, 41))
check(2 < d < 16, f"wiggle rotation rides on the keyed 0->90 (max deviation {d:.2f} deg for amplitude 10)")
CASES.append(("wiggle rotation over keyed rotation", WR, FRAMES, (590, 30, 690, 130), None, 0, True))

# --- loop: repeat forever, offset, pingpong x2, opacity repeat
LP = []
for j, (mode, count) in enumerate((("repeat", None), ("pingpong", 2), ("offset", None))):
    L = core.color_layer(f"loop{j}", (745, 25 + 50 * j, 30, 30), WH, z=30 + j)
    anim.key_position(L, 760, 40 + 50 * j, 1)
    anim.key_position(L, 860 if mode != "offset" else 780, 40 + 50 * j, 11)
    anim.loop(L, "rig.position", mode, count)
    LP.append(L)
    vx = (lambda f: 760 + 10 * (f - 1)) if mode != "offset" else (lambda f: 760 + 2 * (f - 1))
    w = 1 if mode != "offset" else 3
    CASES.append((f"loop {mode} count={count}", L, FRAMES + [11, 12, 31, 32], (735, 15 + 50 * j, 885 if mode != "offset" else 885, 65 + 50 * j),
                  lambda f, j=j, mode=mode, count=count, vx=vx: [(x, y) for x, y in
                  [(loop_value(vx, 1, 11, f, mode, count) - 15, 25 + 50 * j), (loop_value(vx, 1, 11, f, mode, count) + 15, 25 + 50 * j),
                   (loop_value(vx, 1, 11, f, mode, count) + 15, 55 + 50 * j), (loop_value(vx, 1, 11, f, mode, count) - 15, 55 + 50 * j)]],
                  1e-3, False))
LO = core.color_layer("loopop", (920, 20, 40, 40), WH, z=34)
core.key_opacity(LO, 0, 1, curve="linear")
core.key_opacity(LO, 1, 11)
lo_res = anim.loop(LO, "Opacity", "repeat")
check(len(lo_res) == 1 and lo_res[0]["path"] == "Opacity" and lo_res[0]["mode"] == "repeat", f"loop on 'Opacity' -> {lo_res}")
OPAC.append(("loop opacity repeat", FRAMES + [11, 12, 31, 32], lambda f: loop_value(lambda g: (g - 1) / 10, 1, 11, f, "repeat"),
             (920, 20, 40, 40)))
try:
    anim.loop(LO, "nope")
    check(False, "loop unknown path raises")
except ValueError:
    check(True, "loop unknown path raises ValueError")

# --- follow_path: SVG circle (two arcs), ease-in-out, offset 0.25, orient=True (bar)
CIRC = "M 420 420 A 120 120 0 1 1 180 420 A 120 120 0 1 1 420 420 Z"
FB = core.color_layer("follow_bar", (390, 413, 60, 14), WH, z=40)
cobj = anim.follow_path(FB, CIRC, (1, 40), curve="ease-in-out", orient=True, offset=0.25)
fbe = bpy.data.objects[FB.obj["k2d_anim_rig"]]
con = fbe.constraints.get("k2d_follow")
check(con is not None and con.type == "FOLLOW_PATH" and con.target == cobj and con.use_curve_follow and cobj.type == "CURVE"
      and cobj.data.splines[0].use_cyclic_u and cobj.hide_render, "follow_path: Follow Path constraint on a cyclic Bezier curve object")
efc = fcs(cobj.data, "eval_time")[0]
check(abs(efc.evaluate(1) - 25) < 1e-4 and abs(efc.evaluate(40) - 125) < 1e-4 and
      abs(efc.evaluate(14) - 100 * (0.25 + css("ease-in-out", 13 / 39))) < 0.05,
      f"follow_path: curve eval_time keyed offset*D -> (offset+1)*D with the CSS easing ({efc.evaluate(14):.3f})")


def circ_bar(f):
    u = 0.25 + css("ease-in-out", (f - 1) / 39)
    R = rot(360 * u + 90)
    c = np.array([300 + 120 * math.cos(2 * math.pi * u), 420 + 120 * math.sin(2 * math.pi * u)])
    return [tuple(c + R @ np.array(p)) for p in ((-30, -7), (30, -7), (30, 7), (-30, 7))]


CASES.append(("follow_path circle ease-in-out orient", FB, FRAMES, (140, 260, 460, 580), circ_bar, 0.6, True))

# --- follow_path: point list, linear
FP = core.color_layer("follow_pts", (508, 288, 24, 24), WH, z=41)
anim.follow_path(FP, [(520, 300), (820, 300), (820, 440)], (1, 30))


def pts_at(f):
    s = 440 * min(1, max(0, (f - 1) / 29))
    cx, cy = (520 + s, 300) if s <= 300 else (820, 300 + s - 300)
    return [(cx - 12, cy - 12), (cx + 12, cy - 12), (cx + 12, cy + 12), (cx - 12, cy + 12)]


CASES.append(("follow_path point list linear", FP, FRAMES, (495, 280, 845, 465), pts_at, 0.6, False))

# --- follow_path: cubic, ease-out (rendered vs Blender only)
FC_ = core.color_layer("follow_cubic", (1110, 90, 20, 20), WH, z=42)
anim.follow_path(FC_, "M 1120 100 C 1250 100 1250 300 1150 300", (1, 40), curve="ease-out", orient=30)
CASES.append(("follow_path cubic ease-out orient+30", FC_, FRAMES, (1090, 75, 1270, 325), None, 0, False))

# --- skew + rotation + scale on one rect, eased
SK = core.color_layer("skew", (940, 420, 120, 60), WH, z=50)
anim.key_skew(SK, 0, 0, 1, curve="ease-in-out")
anim.key_skew(SK, 30, -10, 21)
anim.key_rotation(SK, 0, 1)
anim.key_rotation(SK, 20, 21)
anim.key_scale(SK, 1, 1, 1)
anim.key_scale(SK, 1.2, 0.8, 21)
A = bpy.data.objects[SK.obj["k2d_anim_skew_rig"]]
drv = [fc.driver for fc in A.animation_data.drivers] + [fc.driver for fc in A.children[0].animation_data.drivers]
check(len(drv) == 6 and all(d.is_simple_expression and d.is_valid for d in drv), "skew: 6 drivers, all Blender simple expressions")
check(SK.obj.constraints["k2d_skew"].mix_mode == "BEFORE_FULL", "skew: Copy Transforms constraint 'Before Original (Full)'")


def sk_poly(f, rect=(940, 420, 120, 60), a=(1000, 450)):
    t = min(1, max(0, (f - 1) / 20))
    e = css("ease-in-out", t)
    K = np.array([[1, math.tan(math.radians(30 * e))], [math.tan(math.radians(-10 * e)), 1]])
    M = rot(20 * t) @ np.diag([1 + .2 * t, 1 - .2 * t]) @ K
    x, y, w, h = rect
    return [tuple(np.array(a) + M @ (np.array(p) - a)) for p in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))]


CASES.append(("key_skew eased + key_rotation + key_scale", SK, FRAMES, (870, 340, 1130, 560), sk_poly, 1e-3, False))

# --- group skew (hard cut at 9): two squares, anchor = group centre
G1 = core.color_layer("g1", (760, 580, 30, 30), WH, z=60)
G2 = core.color_layer("g2", (820, 600, 30, 30), WH, z=61)
GR = core.group("grp", [G1, G2], z=60)
anim.key_skew(GR, 0, 0, 1)
anim.key_skew(GR, 25, 0, 9)
GA = anim.anchor_of(GR)
check(abs(GA[0] - 805) < 1e-4 and abs(GA[1] - 605) < 1e-4, f"group anchor = centre of members {GA}")
for L, (x, y) in ((G1, (760, 580)), (G2, (820, 600))):
    def gpoly(f, x=x, y=y):
        tx = math.tan(math.radians(25)) if f >= 9 else 0.0
        return [(px + tx * (py - GA[1]), py) for px, py in ((x, y), (x + 30, y), (x + 30, y + 30), (x, y + 30))]
    CASES.append((f"group key_skew cut ({L.obj.name})", L, FRAMES, (x - 25, y - 4, x + 50, y + 34), gpoly, 1e-3, False))


# ------------------------------------------------------------------ Blender's own geometry (evaluated matrices)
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


def corners_px(L):
    o = L.obj if hasattr(L, "obj") else L
    mw = eval_mw(o)
    return [((mw @ v.co).x / core.S, -(mw @ v.co).y / core.S) for v in o.data.vertices]


def order_like(got, want):
    return [min(got, key=lambda g: math.hypot(g[0] - w[0], g[1] - w[1])) for w in want]


def match(got, want):
    return max(min(math.hypot(g[0] - w[0], g[1] - w[1]) for g in got) for w in want)


allf = sorted({f for c in CASES for f in c[2]} | {f for c in OPAC for f in c[1]})
BL = {}                  # (case name, frame) -> Blender's corners
for f in allf:
    sc.frame_set(f)
    for c in CASES:
        if f in c[2]:
            BL[(c[0], f)] = corners_px(c[1])
for nm, L, frs, reg, fn, tol, _ in CASES:
    if fn is None:
        continue
    e = max(match(BL[(nm, f)], fn(f)) for f in frs)
    note("analytic vs Blender px" + (" (path sampling)" if tol > 0.01 else ""), e)
    check(e < tol, f"{nm}: Blender's evaluated corners vs closed form, max {e:.4f} px (limit {tol})")
sc.frame_set(1)

# ------------------------------------------------------------------ render, checked against Blender's geometry
paths = dict(zip(allf, core.render(sc, allf, OUT / "render")))
pix = {f: core.pixels(p).astype(float) for f, p in paths.items()}


def poly_sd(poly, X, Y):
    P = np.array(poly, float)
    c = P.mean(0)
    P = P[np.argsort(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))]          # convex polygon, sorted around its centre
    d = np.full(X.shape, np.inf)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        ex, ey = b - a
        d = np.minimum(d, (ex * (Y - a[1]) - ey * (X - a[0])) / math.hypot(ex, ey))
    return d


def bar_angle(I, X, Y):
    m = I.sum()
    cx, cy = (I * X).sum() / m, (I * Y).sum() / m
    cov = np.array([[(I * (X - cx) ** 2).sum(), (I * (X - cx) * (Y - cy)).sum()],
                    [(I * (X - cx) * (Y - cy)).sum(), (I * (Y - cy) ** 2).sum()]]) / m
    w, v = np.linalg.eigh(cov)
    return math.degrees(math.atan2(v[1, 1], v[0, 1]))


for nm, L, frs, (x0, y0, x1, y1), fn, tol, has_angle in CASES:
    bad, cerr, aerr = [], 0.0, 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    X, Y = xx + 0.5, yy + 0.5
    for f in frs:
        poly = BL[(nm, f)]
        img = pix[f][y0:y1, x0:x1, 0]
        sd = poly_sd(poly, X, Y)
        nin, nout = int(((sd > 0.75) & (img < 254)).sum()), int(((sd < -0.75) & (img > 1)).sum())
        if nin or nout:
            bad.append((f, nin, nout))
        I = img / 255.0
        m = max(I.sum(), 1e-9)
        P = np.array(poly)
        cerr = max(cerr, math.hypot((I * X).sum() / m - P[:, 0].mean(), (I * Y).sum() / m - P[:, 1].mean()))
        if has_angle:
            Ps = sorted(poly, key=lambda p: math.atan2(p[1] - P[:, 1].mean(), p[0] - P[:, 0].mean()))
            e1 = max(((Ps[i], Ps[(i + 1) % 4]) for i in range(4)), key=lambda e: math.dist(*e))
            want = math.degrees(math.atan2(e1[1][1] - e1[0][1], e1[1][0] - e1[0][0]))
            aerr = max(aerr, abs((bar_angle(I, X, Y) - want + 90) % 180 - 90))
    note("render centroid px", cerr)
    check(not bad, f"{nm}: rendered inside/outside pixels vs Blender's geometry at {frs} (bad: {bad})")
    check(cerr < 0.75, f"{nm}: rendered centroid vs Blender's, max {cerr:.3f} px (edges snap to pixel centres: <= 0.5 per axis)")
    if has_angle:
        note("render angle deg", aerr)
        check(aerr < 0.5, f"{nm}: rendered angle vs Blender's, max {aerr:.3f} deg")

for nm, frs, fn, (x, y, w, h) in OPAC:
    errs = [abs(pix[f][y + 4:y + h - 4, x + 4:x + w - 4, :].mean() - 255 * fn(f)) for f in frs]
    note("opacity code", max(errs))
    check(max(errs) <= 1.0, f"{nm}: code value vs 255*opacity at {frs}: max {max(errs):.3f}")

# ------------------------------------------------------------------ 2. readback, procs, info, save + reopen
rows = {r["name"]: r for r in readback.describe(sc)}
json.dumps(rows)
helpers = [n for n in rows if n.endswith((".skew", ".skew.r", ".path", ".xform"))]
check(not helpers, f"helper empties / path curves are not reported as layers {helpers}")
kl = {k["path"]: k for k in rows["loop0"].get("keys", [])}
check(kl["rig.position"]["frames"] == [1, 11], "readback of a looped property shows its keys only (first cycle)")
ks = {k["path"]: k for k in rows["skew"].get("keys", [])}
check(ks.get('["k2d_skew_x"]', {}).get("values") == [0.0, 30.0] and ks['["k2d_skew_x"]']["curves"] == ["ease-in-out"],
      f"readback lists the skew keys with their curve {ks.get('[\"k2d_skew_x\"]')}")
li = anim.loop_info(LP[1])
check(li == [{"path": "rig.position", "data_path": "location", "mode": "pingpong", "count": 2, "span": [1.0, 11.0]}], f"loop_info {li}")
check(anim.loop_info(LP[2])[0]["mode"] == "offset", "loop_info reports 'offset'")
check([p["fn"] for p in anim.procs(WP)] == ["wiggle"] and anim.procs(SQ[2])[0]["frame"] == 1, "procs log (wiggle, stagger frame)")
si = anim.skew_info(SK)
check(si["skew_x"]["values"] == [0.0, 30.0] and si["skew_y"]["values"] == [0.0, -10.0] and si["skew_x"]["curves"] == [[0.42, 0.0, 0.58, 1.0]],
      f"skew_info {si}")
anim.loop(LP[0], "rig.position", None)
check(anim.loop_info(LP[0]) == [], "loop(mode=None) removes the loop")
anim.loop(LP[0], "rig.position", "repeat")
try:
    anim.follow_path(LP[0], [(0, 0), (10, 0)], (1, 5))
    check(False, "follow_path on a pivot with position keys raises")
except ValueError:
    check(True, "follow_path on a pivot with rig.position keys raises ValueError")
cl = anim.clear_keys(SK, '["k2d_skew_y"]')
check(len(cl) == 1 and abs(SK.obj["k2d_skew_y"] + 10) < 1e-6, "clear_keys works on a skew property (holds -10)")

EXP_F = 27
sc.frame_set(EXP_F)
expect = {k: corners_px(L) for k, L in (("skew", SK), ("loop1", LP[1]), ("follow_bar", FB), ("g2", G2), ("wigpos", WP))}
expect.update({"loopinfo": anim.loop_info(LP[1]), "skewinfo": anim.skew_info(SK), "procs": anim.procs(FB), "frame": EXP_F})
sc.frame_set(1)
json.dump(expect, open(OUT / "expect.json", "w"))
blend = OUT / "anim_more.blend"
core.save(blend)


r = subprocess.run([python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend), str(HERE / "reopen.py"), "--",
                    str(OUT / "expect.json"), str(OUT / "reopen.json")], capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"fresh Blender reopen exit {r.returncode}" + ("" if r.returncode == 0 else "\n" + r.stdout[-1500:] + r.stderr[-800:]))
if r.returncode == 0:
    got = json.loads((OUT / "reopen.json").read_text())
    for k in ("skew", "loop1", "follow_bar", "g2", "wigpos"):
        e = match(got[k], expect[k])
        note("reopen px", e)
        check(e < 1e-3, f"after reopen, {k} corners at frame {EXP_F} unchanged ({e:.1e} px)")
    for k in ("loopinfo", "skewinfo", "procs"):
        check(got[k] == expect[k], f"after reopen, {k} reads back the same")
    check(got["simple"], "after reopen every skew driver is still a valid simple expression")

print("\nmax errors:", {k: round(v, 5) for k, v in MAXERR.items()})
print(f"\n{NPASS[0]} PASS, {len(FAIL)} FAIL")
print("RESULT:", "FAILED %d" % len(FAIL) if FAIL else "all passed")
sys.exit(1 if FAIL else 0)
