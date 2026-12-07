"""blender2dkits pathops + anim additions test (wave 6, light suite).

Run: python local_env.py run tests/pathops/run.py   (from the folder that contains blender2dkits/)
0. pure Python path operators against closed forms: Offset Paths (miter / round / bevel areas, shrink, vanish, circle radius,
   concave corner cleanup, hole, open outline, miter limit), Round Corners (area, length, clamp), Zig Zag (exact points),
   Wiggle Paths (deterministic, bounded, correlation 1 = rigid, continuous in time).
1. Blender: rendered coverage of an offset and a rounded path layer vs the closed-form area; wiggle_path_frames (one layer
   per frame, core.show, a keyed size); anim.loop before= (loopIn), anim.shake (Noise modifiers), anim.parent (keep
   transform, follows the parent's rig, own keys in the parent frame, rendered through a separate pass, rules).
2. save + reopen in a fresh Blender (reopen.py, does not import pathops): same child corners, loops, per-frame visibility.
Prints PASS / FAIL lines, exits non-zero on failure.
"""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import anim, core, pathops as po, shape
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL, NPASS, MAXERR = [], [0], {}


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if ok:
        NPASS[0] += 1
    else:
        FAIL.append(msg)


def note(kind, v):
    MAXERR[kind] = max(MAXERR.get(kind, 0.0), float(v))


def rel(a, b):
    return abs(a - b) / abs(b)


# ------------------------------------------------------------------ 0. pure Python
SQ = "M100 100 H200 V200 H100 Z"
r = po.offset_path(SQ, 10, "miter")
check(r == "M90 90 L210 90 L210 210 L90 210 Z", f"offset miter square -> exact 120 px square ({r})")
e = rel(po.polygon_area(po.offset_path(SQ, 10, "round"), tol=0.01), 100 ** 2 + 4 * 100 * 10 + math.pi * 100)
note("offset area rel", e)
check(e < 2e-4, f"offset round square: area vs 100^2 + 4*100*10 + pi*10^2 (rel {e:.1e})")
check(po.polygon_area(po.offset_path(SQ, 10, "bevel")) == 120 ** 2 - 4 * 50, "offset bevel square: corners cut by 10 px")
check(po.offset_path(SQ, -10) == "M110 110 L190 110 L190 190 L110 190 Z", "offset -10 shrinks to the 80 px square")
check(po.offset_path(SQ, -60) == "", "offset -60 (past half the width) leaves nothing")
CIRC = "M200 100 A100 100 0 1 1 0 100 A100 100 0 1 1 200 100 Z"
P = po.polygons(po.offset_path(CIRC, 15, "round"), 0.01)[0][0]
e = max(abs(math.hypot(x - 100, y - 100) - 115) for x, y in P)
note("offset circle px", e)
check(e < 0.02, f"offset circle r=100 by 15: every point at radius 115 (max err {e:.4f} px)")
LSH = "M0 0 H100 V20 H20 V100 H0 Z"
check(po.offset_path(LSH, 10) == "M30 30 L30 110 L-10 110 L-10 -10 L110 -10 L110 30 Z",
      "offset L-shape +10 miter: concave corner overlap removed (exact)")
ring = po.offset_path("M0 0 H100 V100 H0 Z M30 30 V70 H70 V30 Z", 5)
check(ring == "M-5 -5 L105 -5 L105 105 L-5 105 Z M35 35 L35 65 L65 65 L65 35 Z", f"offset with a hole: hole shrinks ({ring})")
check(po.offset_path("M0 0 H100 V100 H0 Z M30 30 V70 H70 V30 Z", 25) == "M-25 -25 L125 -25 L125 125 L-25 125 Z",
      "offset: a hole narrower than 2 * amount vanishes")
e = rel(po.polygon_area(po.offset_path("M0 0 L100 0", 10, "round"), tol=0.01), 2000 + math.pi * 100)
check(e < 2e-4, f"offset of an open line = capsule outline (round caps), area rel {e:.1e}")
TRI = "M0 0 L100 10 L0 20 Z"
xb = max(x for x, _ in po.polygons(po.offset_path(TRI, 10, "miter", 4))[0][0])
xm = max(x for x, _ in po.polygons(po.offset_path(TRI, 10, "miter", 20))[0][0])
want = 100 + 10 / math.sin(math.atan2(10, 100))
check(xb < 111 and abs(xm - want) < 1e-3, f"miter limit: 4 -> bevel at the 11 deg tip (x {xb:.2f}), 20 -> miter tip at {xm:.3f} (want {want:.3f})")

rc = po.round_corners(SQ, 20)
e = rel(po.polygon_area(rc, tol=0.005), 100 ** 2 - (4 - math.pi) * 20 ** 2)
note("round area rel", e)
check(e < 1e-4 and rc.count("A20 20") == 4, f"round_corners square r=20: 4 arcs, area rel err {e:.1e}")
e = abs(shape.path_length(rc, tol=0.0005) - (4 * 60 + 2 * math.pi * 20))
check(e < 0.01, f"round_corners length = 4*60 + 2*pi*20 (err {e:.4f} px)")
check("A50 50" in po.round_corners(SQ, 80), "round_corners clamps: r=80 on a 100 px square -> r=50 arcs")
check(po.round_corners("M0 0 C10 0 20 10 30 30 L60 30", 10) == "M0 0 C10 0 20 10 30 30 L60 30",
      "round_corners leaves curve / line corners alone")

check(po.zig_zag("M0 0 H100", 5, 4) == "M0 5 L20 -5 L40 5 L60 -5 L80 5 L100 -5", "zig_zag line: 4 ridges, +-5 px alternating")
zs = po.zig_zag("M0 0 H100", 5, 4, smooth=True)
check(zs.count("C") == 5 and zs.startswith("M0 5"), "zig_zag smooth: one cubic per point gap")
zq = po.polygons(po.zig_zag(SQ, 3, 1))[0][0]
check(len(zq) == 8, f"zig_zag closed square, 1 ridge: 8 points ({len(zq)})")

w1 = po.wiggle_path(SQ, 8, 3, 10, 30, 2, seed=1)
check(w1 == po.wiggle_path(SQ, 8, 3, 10, 30, 2, seed=1) and w1 != po.wiggle_path(SQ, 8, 3, 10, 30, 2, seed=2),
      "wiggle_path: same args -> same path, other seed -> other path")
base = po.polygons(po.zig_zag(SQ, 0, 3))[0][0]
mx, step = 0.0, 0.0
for f in range(1, 31):
    a = po.polygons(po.wiggle_path(SQ, 8, 3, f, 30, 2, seed=1))[0][0]
    b = po.polygons(po.wiggle_path(SQ, 8, 3, f + 1, 30, 2, seed=1))[0][0]
    mx = max(mx, max(max(abs(p[0] - q[0]), abs(p[1] - q[1])) for p, q in zip(a, base)))
    step = max(step, max(math.dist(p, q) for p, q in zip(a, b)))
check(len(a) == len(base) and 2 < mx <= 8, f"wiggle_path: 16 points, per-axis offset <= size 8 (max {mx:.2f})")
check(step < 0.35 * 8 * math.sqrt(2), f"wiggle_path: frame-to-frame move small at 2 wiggles/s (max {step:.2f} px)")
wr = po.polygons(po.wiggle_path(SQ, 8, 3, 10, 30, 2, seed=1, correlation=1.0))[0][0]
offs = {(round(p[0] - q[0], 3), round(p[1] - q[1], 3)) for p, q in zip(wr, base)}
check(len(offs) == 1, f"wiggle_path correlation 1: the whole path moves together ({offs})")

# ------------------------------------------------------------------ 1. Blender scene
W, H = 256, 160
sc = core.new_scene("pathops", 1, 12, W, H)
core.color_layer("bg", (0, 0, W, H), "#000000", z=0)
shape.path_layer("off", po.offset_path("M20 30 H60 V70 H20 Z", 10, "round"), fill="#ffffff", z=1)
shape.path_layer("rnd", po.round_corners("M100 20 H160 V80 H100 Z", 15), fill="#ffffff", z=2)
WD = "M190 30 H230 V70 H190 Z"
WL = po.wiggle_path_frames("wig", WD, (1, 3), size=lambda f: 2.0 * f, detail=2, wiggles_per_second=3, seed=4, fill="#ffffff", z=3)
check(len(WL) == 3 and [L.obj["k2d_pathops_frame"] for L in WL] == [1, 2, 3], "wiggle_path_frames: one path layer per frame")
hid = {L.name: [bool(L.obj.animation_data.action and anim._find_fc(L.obj, "hide_render", -1).evaluate(f)) for f in (1, 2, 3, 4)]
       for L in WL}
check(hid == {"wig.f0001": [False, True, True, True], "wig.f0002": [True, False, True, True], "wig.f0003": [True, True, False, True]},
      f"wiggle_path_frames: core.show keys show each layer on its own frame only {hid}")
s1, s3 = (json.loads(L.obj["k2d_source"])["d"] for L in (WL[0], WL[2]))
check(s1 != s3 and json.loads(WL[0].obj["k2d_pathops"])["size"] is None, "keyed size (a function of the frame) changes the baked path")

# --- anim.loop before= (loopIn)
LB = core.color_layer("lb", (0, 120, 10, 10), "#000000", z=5, opacity=0.0)
anim.key_position(LB, 100, 50, 11)
anim.key_position(LB, 200, 50, 21)
fx_ = anim._find_fc(anim.rig(LB), "location", 0)
v = lambda f: fx_.evaluate(f) / core.S
anim.loop(LB, "rig.position", None, before="repeat")
m = fx_.modifiers[0]
check(m.mode_before == "REPEAT" and m.mode_after == "NONE" and abs(v(6) - v(16)) < 1e-6 and abs(v(30) - 200) < 1e-6,
      f"loopIn('cycle'): before = Repeat, nothing after (v6 {v(6):.3f} = v16 {v(16):.3f}; v30 {v(30):.3f})")
li = anim.loop_info(LB)
check(li[0]["before"] == "repeat" and li[0]["mode"] is None and li[0]["before_count"] is None, f"loop_info reads loopIn {li}")
res = anim.loop(LB, "rig.position", "pingpong", before="offset", before_count=3)
check(len(fx_.modifiers) == 1 and abs(v(6) - (v(16) - 100)) < 1e-6 and abs(v(26) - v(16)) < 1e-6
      and fx_.modifiers[0].cycles_before == 2 and res[0]["before"] == "offset",
      f"loopIn('offset') + loopOut('pingpong') on one Cycles modifier (v6 {v(6):.2f}, v26 {v(26):.2f}, v16 {v(16):.2f})")
LB2 = core.color_layer("lb2", (20, 120, 10, 10), "#000000", z=6, opacity=0.0)
anim.key_position(LB2, 10, 10, 1)
anim.key_position(LB2, 20, 10, 5)
r2 = anim.loop(LB2, "rig.position", "repeat")
m2 = anim._find_fc(anim.rig(LB2), "location", 0).modifiers[0]
check(m2.mode_before == "NONE" and m2.mode_after == "REPEAT" and "before" not in r2[0] and "before" not in anim.loop_info(LB2)[0],
      "loop without before= unchanged (Before Mode None, same result keys)")

# --- anim.shake
LS = core.color_layer("ls", (40, 120, 10, 10), "#000000", z=7, opacity=0.0)
mods = anim.shake(LS, 6, 4, frequency=3, seed=2)
emp = anim.rig(LS)
check(len(mods) == 3 and abs(mods[0].strength - 3 * 6 * core.S) < 1e-6 and abs(mods[0].scale - 1.5 * 30 / 3) < 1e-6
      and abs(mods[2].strength - 3 * math.radians(4)) < 1e-6 and mods[2].phase != mods[0].phase,
      "shake: Noise on x, y, rotation; strength 3 * amp, scale 1.5 * fps / freq, rotation on its own phase")
fxs = anim._find_fc(emp, "location", 0)
dev = max(abs(fxs.evaluate(f) - fxs.keyframe_points[0].co[1]) / core.S for f in range(1, 241))
fr = anim._find_fc(emp, "rotation_euler", 2)
devr = max(abs(math.degrees(fr.evaluate(f))) for f in range(1, 241))
note("shake peak / amp", dev / 6)
check(0.4 * 6 < dev < 1.6 * 6 and 0.4 * 4 < devr < 1.6 * 4, f"shake: x peak {dev:.2f} px (amp 6), rotation peak {devr:.2f} deg (amp 4)")
check(anim.procs(LS)[-1]["fn"] == "shake", "shake logged in procs")

# --- anim.parent
PA = core.color_layer("par", (40, 40, 40, 20), "#ffffff", z=10, opacity=0.0)   # an invisible parent (AE null)
CH = core.color_layer("chi", (90, 40, 20, 20), "#ffffff", z=11, blend="screen")     # its own pass: parent in another collection
core.key_opacity(CH, 0.0, 1)    # hard cut: invisible on frame 2, seen on frame 10 (core.show would drop it from the depsgraph)
core.key_opacity(CH, 1.0, 10)
anim.key_position(PA, 60, 50, 1, curve="ease-in-out")
anim.key_position(PA, 80, 70, 10)
anim.key_rotation(PA, 0, 1)
anim.key_rotation(PA, 90, 10)
sc.frame_set(1)
anim.parent(CH, PA)
anim.key_position(CH, 100, 50, 1)
anim.key_position(CH, 110, 50, 10)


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


def rotp(p, deg):
    a = math.radians(deg)
    return (math.cos(a) * p[0] - math.sin(a) * p[1], math.sin(a) * p[0] + math.cos(a) * p[1])   # clockwise on screen (y down)


def expect_child(f):
    t = (f - 1) / 9.0
    s = anim.cubic_bezier_value((0.42, 0, 0.58, 1), t)
    px, py = 60 + 20 * s, 50 + 20 * s
    own = 10 * t
    out = []
    for cx, cy in ((90, 40), (110, 40), (110, 60), (90, 60)):
        q = rotp((cx + own - 60, cy - 50), 90 * t)
        out.append((px + q[0], py + q[1]))
    return out


def err(got, want):
    return max(min(math.dist(g, w) for g in got) for w in want)


sc.frame_set(1)
e1 = err(corners(CH.obj), [(90, 40), (110, 40), (110, 60), (90, 60)])
errs = []
for f in (4, 7, 10):
    sc.frame_set(f)
    errs.append(err(corners(CH.obj), expect_child(f)))
note("parent px", max(errs + [e1]))
check(e1 < 1e-4, f"parent keeps the child in place at the parenting frame ({e1:.1e} px)")
check(max(errs) < 1e-3, f"child follows the parent's rig (move + 90 deg) plus its own keys in the parent frame ({max(errs):.1e} px)")
check(anim.parent_of(CH) == "par" and CH.obj.parent.name == "chi.xform" and CH.obj.parent.parent is PA.obj,
      "native hierarchy: par -> chi.xform (pivot) -> chi; parent_of reads it")
for nm, fn in (("cycle", lambda: anim.parent(PA, CH)),
               ("group", lambda: anim.parent(core.group("gg", [core.color_layer("g1", (0, 0, 4, 4), "#000000", z=12, opacity=0.0)]).members[0], PA))):
    try:
        fn()
        check(False, f"parent {nm} raises")
    except ValueError:
        check(True, f"parent refuses a {nm} (ValueError)")
C2 = core.color_layer("c2", (200, 120, 10, 10), "#ffffff", z=13)
sc.frame_set(1)
anim.parent(C2, PA)
anim.parent(C2, None)
sc.frame_set(10)
e2 = err(corners(C2.obj), [(200, 120), (210, 120), (210, 130), (200, 130)])
check(e2 < 1e-4 and anim.parent_of(C2) is None, f"parent(child, None) detaches ({e2:.1e} px)")

# --- render frames 2 and 10
sc.frame_set(1)
paths = dict(zip((2, 10), core.render(sc, (2, 10), OUT / "render")))
pix = {f: core.pixels(p)[..., 0] / 255.0 for f, p in paths.items()}
for nm, (x0, y0, x1, y1), want in (("offset round", (0, 10, 85, 95), 40 ** 2 + 4 * 40 * 10 + math.pi * 100),
                                   ("round corners", (90, 10, 170, 90), 60 ** 2 - (4 - math.pi) * 15 ** 2)):
    got = pix[2][y0:y1, x0:x1].sum()
    note("render area rel", rel(got, want))
    check(rel(got, want) < 0.005, f"rendered {nm}: coverage {got:.1f} vs closed form {want:.1f} px^2")
wa = po.polygon_area(po.wiggle_path(WD, 4.0, 2, 2, 30, 3, 4))
got = pix[2][10:100, 175:250].sum()
note("render area rel", rel(got, wa))
check(rel(got, wa) < 0.01, f"rendered wiggle frame 2 (only its layer shown): coverage {got:.1f} vs polygon {wa:.1f} px^2")
exp = expect_child(10)
yy, xx = np.mgrid[95:150, 50:110]
I = pix[10][95:150, 50:110]
cx, cy = (I * (xx + 0.5)).sum() / I.sum(), (I * (yy + 0.5)).sum() / I.sum()
ec = math.hypot(cx - sum(p[0] for p in exp) / 4, cy - sum(p[1] for p in exp) / 4)
note("render child centroid px", ec)
check(ec < 0.75 and abs(I.sum() - 400) < 8, f"rendered child (screen pass) at the parented position: centroid err {ec:.3f} px, area {I.sum():.1f}")

# ------------------------------------------------------------------ 2. save + reopen
sc.frame_set(10)
expect = {"child": corners(CH.obj), "loopinfo": anim.loop_info(LB), "v6": v(6)}
(OUT / "expect.json").write_text(json.dumps(expect))
blend = core.save(OUT / "pathops.blend")
r = subprocess.run([python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend), str(HERE / "reopen.py"), "--",
                    str(OUT / "reopen.json")], capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"fresh Blender reopen exit {r.returncode}" + ("" if r.returncode == 0 else "\n" + r.stdout[-1500:] + r.stderr[-800:]))
if r.returncode == 0:
    got = json.loads((OUT / "reopen.json").read_text())
    e = err(got["child"], expect["child"])
    check(e < 1e-3, f"after reopen the parented child is at the same place at frame 10 ({e:.1e} px)")
    check(got["loopinfo"] == expect["loopinfo"] and abs(got["v6"] - expect["v6"]) < 1e-6, "after reopen loopIn reads back the same")
    check(got["wig"] == [False, True, True], f"after reopen only wig.f0001 is shown at frame 1 {got['wig']}")
    check(got["pathops_imported"] is False, "reopen did not import pathops (baked path layers need no module)")

print("\nmax errors:", {k: round(v_, 6) for k, v_ in MAXERR.items()})
print(f"\n{NPASS[0]} PASS, {len(FAIL)} FAIL")
print("RESULT:", "FAILED %d" % len(FAIL) if FAIL else "all passed")
sys.exit(1 if FAIL else 0)
