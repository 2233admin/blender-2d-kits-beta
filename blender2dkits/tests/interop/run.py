"""blender2dkits interop test: groups (core) x anchored transforms (anim) x masks (mask) x text x sequence, together.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/interop/run.py
(a) rig then group, (b) group then rig: same hierarchy, rotated + scaled rect corners within 0.5 px of the analytic
    positions, group opacity 50 % composites as a group (full frame vs numpy, 1 level, edge band excluded);
(c) a whole group rotated / scaled about an anchor (explicit and default anchor), and a group nested in a group;
(d) a rigged + grouped text layer: edit + refresh_all, then an engine switch: pivot, group, z, blend, blur, keys kept;
(e) a sequence layer in a group with a follow=True mask and a rotation key: the mask edges follow, frames stay exact;
(f) group + track matte + animated blur together (with pivots in the hierarchy) still behave as tests/groups.
Prints numbers, exits non-zero on failure.
"""
import math
import os
import shutil
import sys
import time
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sequence"))
import bpy
import numpy as np
from common import write_png
from blender2dkits import anim, blur, core, mask, sequence, text

TEXT_FONT = text.any_font("Barlow")      # raster text needs a font plus Node + sharp; the text section is skipped without
HAVE_TEXT = TEXT_FONT is not None and not text.missing_requirements()

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
text.set_raster_dir(OUT / "raster")
FAIL = []
T0 = time.time()


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def rend(sc, frames, name):
    paths = core.render(sc, frames, OUT / name)
    return [core._pixels(p) for p in paths]


def maxdiff(a, b):
    return float(np.abs(a - b).max())


# ------------------------------------------------------------------ geometry (analytic references)
def tp(p, anchor, pos, sx, sy, deg):
    """One rig step: scale (sx, sy) about `anchor`, rotate `deg` clockwise (y down), put the anchor at `pos`."""
    th = math.radians(deg)
    vx, vy = (p[0] - anchor[0]) * sx, (p[1] - anchor[1]) * sy
    return (pos[0] + vx * math.cos(th) - vy * math.sin(th), pos[1] + vx * math.sin(th) + vy * math.cos(th))


def chain(pts, steps):
    for st in steps:
        pts = [tp(p, *st) for p in pts]
    return pts


def rect_pts(r):
    x, y, w, h = r
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def pixel_grid(w, h):
    yy, xx = np.mgrid[0:h, 0:w]
    return xx + 0.5, yy + 0.5


def inside_quad(pts, X, Y):
    s = np.ones(X.shape, bool)
    sign = None
    n = len(pts)
    crosses = []
    for k in range(n):
        (x1, y1), (x2, y2) = pts[k], pts[(k + 1) % n]
        crosses.append((x2 - x1) * (Y - y1) - (y2 - y1) * (X - x1))
    pos = np.all([c >= 0 for c in crosses], axis=0)
    neg = np.all([c <= 0 for c in crosses], axis=0)
    return pos | neg


def edge_dist(pts, X, Y):
    best = np.full(X.shape, 1e9)
    n = len(pts)
    for k in range(n):
        (x1, y1), (x2, y2) = pts[k], pts[(k + 1) % n]
        ex, ey = x2 - x1, y2 - y1
        t = np.clip(((X - x1) * ex + (Y - y1) * ey) / (ex * ex + ey * ey), 0, 1)
        best = np.minimum(best, np.hypot(X - (x1 + t * ex), Y - (y1 + t * ey)))
    return best


def measure_corners(c):
    """Corners of the single convex rectangular shape whose coverage map is `c` (0..1), sub-pixel, from moments."""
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


def key_xf(target, frame, anchor, pos, sx, sy, deg):
    anim.key_scale(target, sx, sy, frame, anchor=anchor)
    anim.key_rotation(target, deg, frame, anchor=anchor)
    anim.key_position(target, pos[0], pos[1], frame, anchor=anchor)


def keys_of(idb):
    ad = getattr(idb, "animation_data", None)
    if not (ad and ad.action):
        return []
    return sorted((fc.data_path, fc.array_index, [(round(k.co[0], 3), round(k.co[1], 5)) for k in fc.keyframe_points])
                  for fc in core._fcurves(ad.action))


def world(sc, obj, frame):
    """World matrix at `frame`. A layer object that finalize moved into a pass collection is not evaluated in the
    active view layer, so go through its parent (pivot / group empties live in the master collection)."""
    sc.frame_set(frame)
    bpy.context.view_layer.update()
    m = obj.parent.matrix_world @ obj.matrix_parent_inverse @ obj.matrix_basis if obj.parent else obj.matrix_basis
    return np.array([list(r) for r in m])


# ================================================================== (a) / (b) rig <-> group, group opacity
W, H = 640, 480
BG = (0.20, 0.60, 0.90)
RA, CA = (100, 100, 160, 100), (1.0, 0.2, 0.2)
RB, CB = (180, 140, 160, 100), (0.2, 1.0, 0.3)
XA = ((180, 150), (200, 140), 1.25, 0.8, 30)          # anchor, new anchor position, sx, sy, degrees
XB = ((260, 190), (250, 200), 0.9, 1.1, -20)


def scene_ab(order):
    sc = core.new_scene("interop_" + order, 1, 2, W, H)
    core.color_layer("bg", (0, 0, W, H), BG, z=1)
    a = core.color_layer("A", RA, CA, z=2)
    b = core.color_layer("B", RB, CB, z=3)
    g = None

    def xf():
        for lay, x in ((a, XA), (b, XB)):
            anchor = x[0]
            key_xf(lay, 1, anchor, anchor, 1, 1, 0)
            key_xf(lay, 2, anchor, x[1], x[2], x[3], x[4])
    if order == "rig_then_group":
        xf()
        g = core.group("grp", [a, b], z=2, opacity=0.5)
    else:
        g = core.group("grp", [a, b], z=2, opacity=0.5)
        xf()
    return sc, a, b, g


def expected_ab(frame):
    if frame == 1:
        qa, qb = rect_pts(RA), rect_pts(RB)
    else:
        qa = chain(rect_pts(RA), [(XA[0], XA[1], XA[2], XA[3], XA[4])])
        qb = chain(rect_pts(RB), [(XB[0], XB[1], XB[2], XB[3], XB[4])])
    X, Y = pixel_grid(W, H)
    ia, ib = inside_quad(qa, X, Y), inside_quad(qb, X, Y)
    reliable = (edge_dist(qa, X, Y) > 1.5) & (edge_dist(qb, X, Y) > 1.5)
    alpha = (ia | ib).astype(float)
    rgb = np.zeros((H, W, 3))
    rgb[ia] = CA
    rgb[ib] = CB
    out = np.array(BG) + 0.5 * alpha[..., None] * (rgb - np.array(BG))
    return np.rint(out * 255), reliable, ia & ib & reliable


res_ab = {}
for order in ("rig_then_group", "group_then_rig"):
    sc, a, b, g = scene_ab(order)
    for lay in (a, b):
        piv = lay.obj.parent
        check(piv is not None and piv.name == lay.name + ".xform" and piv.parent is g.obj,
              f"{order}: {lay.name} hangs group -> pivot -> layer (parent {piv and piv.name}, grandparent "
              f"{piv and piv.parent and piv.parent.name})")
    mem = [m.name for m in g.members]
    check(mem == ["A", "B"], f"{order}: group members {mem} (pivots are not layers)")
    fr = rend(sc, [1, 2], order)
    res_ab[order] = fr
    for f in (1, 2):
        want, reliable, overlap = expected_ab(f)
        d = maxdiff(fr[f - 1][reliable], want[reliable])
        check(d <= 1, f"{order}: frame {f} vs numpy (group 50 %), {int(reliable.sum())} px compared "
                      f"({int(overlap.sum())} in the overlap): max diff {d:.0f} level(s)")
d = maxdiff(res_ab["rig_then_group"][1], res_ab["group_then_rig"][1])
check(d <= 1, f"(a) and (b) render the same frame 2: max diff {d:.0f} level(s)")
# per-layer 50 % would differ in the overlap by ~51 levels: the group really is composited first
sc, a, b, g = scene_ab("group_then_rig")
want2, reliable, overlap = expected_ab(2)
ov = res_ab["group_then_rig"][1][overlap]
per_layer = np.rint((np.array(BG) * 0.5 + np.array(CB) * 0.5) * 255)
check(ov.shape[0] > 100 and maxdiff(ov, per_layer) <= 1,
      f"overlap pixels = 0.5 * B + 0.5 * bg {per_layer.astype(int).tolist()} (A does not show through B), {ov.shape[0]} px")

# corners of rotated + scaled rects (black background, no group opacity, to isolate the geometry)
for order in ("rig_then_group", "group_then_rig"):
    sc = core.new_scene("interop_corners", 1, 2, W, H)
    core.color_layer("bg", (0, 0, W, H), "#000000", z=1)
    a = core.color_layer("A", RA, (1, 0, 0), z=2)
    b = core.color_layer("B", (400, 300, 160, 100), (0, 1, 0), z=3)
    xb = ((480, 350), (470, 340), 0.9, 1.1, -20)

    def xf2():
        key_xf(a, 1, XA[0], XA[0], 1, 1, 0)
        key_xf(a, 2, XA[0], XA[1], XA[2], XA[3], XA[4])
        key_xf(b, 1, xb[0], xb[0], 1, 1, 0)
        key_xf(b, 2, xb[0], xb[1], xb[2], xb[3], xb[4])
    if order == "rig_then_group":
        xf2()
        core.group("grp", [a, b], z=2)
    else:
        core.group("grp", [a, b], z=2)
        xf2()
    f1, f2 = rend(sc, [1, 2], "corners_" + order)
    for nm, ch, r0, x in (("A", 0, RA, XA), ("B", 1, (400, 300, 160, 100), xb)):
        e1 = match_error(measure_corners(f1[..., ch] / 255), rect_pts(r0))
        e2 = match_error(measure_corners(f2[..., ch] / 255), chain(rect_pts(r0), [x]))
        check(e1 <= 0.5 and e2 <= 0.5, f"{order}: {nm} corners rest {e1:.3f} px, rotated+scaled {e2:.3f} px (limit 0.5)")

# ================================================================== (c) rotate / scale a group, nested group
RA3, RB3, RC3 = (60, 60, 100, 60), (200, 60, 90, 70), (120, 260, 120, 70)
G1X = ((170, 100), (190, 130), 1.2, 0.8, 25)
G2X = ((320, 240), (330, 250), 0.8, 0.8, -12)
sc = core.new_scene("interop_group_xf", 1, 2, W, H)
core.color_layer("bg", (0, 0, W, H), "#000000", z=1)
a = core.color_layer("A", RA3, (1, 0, 0), z=2)
b = core.color_layer("B", RB3, (0, 1, 0), z=3)
c = core.color_layer("C", RC3, (0, 0, 1), z=4)
g1 = core.group("G1", [a, b], z=2)
g2 = core.group("G2", [g1, c], z=2)
key_xf(g1, 1, G1X[0], G1X[0], 1, 1, 0)
key_xf(g1, 2, *G1X)
key_xf(g2, 1, G2X[0], G2X[0], 1, 1, 0)
key_xf(g2, 2, *G2X)
check(g1.obj.parent.name == "G1.xform" and g1.obj.parent.parent is g2.obj and g2.obj.parent.name == "G2.xform",
      "nested: G2.xform -> G2 -> G1.xform -> G1 -> pivots/layers")
check([m.name for m in g1.members] == ["A", "B"] and [m.name for m in g2.members] == ["G1", "C"],
      "members of the nested groups are layers / groups, not pivots")
fr = rend(sc, [1, 2], "group_xf")
for fi in (0, 1):
    row = []
    for nm, ch, r0, steps in (("A", 0, RA3, [G1X, G2X]), ("B", 1, RB3, [G1X, G2X]), ("C", 2, RC3, [G2X])):
        want = chain(rect_pts(r0), steps if fi else [])
        e = match_error(measure_corners(fr[fi][..., ch] / 255), want)
        row.append(f"{nm} {e:.3f}")
        check(e <= 0.5, f"frame {fi + 1} {nm}: corners vs analytic ({'nested ' if nm != 'C' else ''}group transform"
                        f"{'s' if nm != 'C' else ''}) {e:.3f} px")
    print("   corner errors (px): " + ", ".join(row))

# default anchor of a group = centre of its members' bounding box
RA4, RB4 = (60, 100, 100, 60), (200, 100, 90, 70)
sc = core.new_scene("interop_group_default", 1, 2, W, H)
core.color_layer("bg", (0, 0, W, H), "#000000", z=1)
a = core.color_layer("A", RA4, (1, 0, 0), z=2)
b = core.color_layer("B", RB4, (0, 1, 0), z=3)
g = core.group("G", [a, b], z=2)
anim.key_rotation(g, 0, 1)
anim.key_rotation(g, 40, 2)
DEF_ANCHOR = (175.0, 135.0)                       # bbox of A (60..160) and B (200..290), y 100..170
ca = anim.anchor_of(g)
check(abs(ca[0] - DEF_ANCHOR[0]) < 1e-3 and abs(ca[1] - DEF_ANCHOR[1]) < 1e-3,
      f"default group anchor = bbox centre of the members: {ca} (want {DEF_ANCHOR})")
fr = rend(sc, [1, 2], "group_default")
for nm, ch, r0 in (("A", 0, RA4), ("B", 1, RB4)):
    e = match_error(measure_corners(fr[1][..., ch] / 255), chain(rect_pts(r0), [(DEF_ANCHOR, DEF_ANCHOR, 1, 1, 40)]))
    check(e <= 0.5, f"group rotated 40 deg about its default anchor, {nm}: corners {e:.3f} px")
# errors that must stay
try:
    anim.rig(a, anchor=(1, 1))
    check(True, "layer already rigged through the group keeps working")
except ValueError as e:
    check(False, f"unexpected error {e}")
sc = core.new_scene("interop_parent_err", 1, 1, 64, 64)
child = core.color_layer("child", (0, 0, 10, 10), "#ffffff", z=2)
other = bpy.data.objects.new("foreign", None)
sc.collection.objects.link(other)
child.obj.parent = other
try:
    anim.rig(child)
    check(False, "a layer under a foreign parent must still raise")
except ValueError as e:
    check("already has a parent" in str(e), f"foreign parent still raises ValueError ({e})")

if HAVE_TEXT:
    # ================================================================== (d) text: rigged + grouped, refresh, engine switch
    TW, TH = 640, 360
    sc = core.new_scene("interop_text", 1, 3, TW, TH)
    core.color_layer("bg", (0, 0, TW, TH), "#000000", z=1)
    back = core.color_layer("back", (0, 0, TW, TH), (0.2, 0.2, 0.2), z=2)
    t = text.text_layer("t", "HELLO", TEXT_FONT, 110, x=60, y=220, color="#808080", z=3, blend="screen", blur=1.5)
    anim.key_scale(t, 1, 1, 1, anchor=(200, 170))
    anim.key_rotation(t, 0, 1)
    anim.key_rotation(t, 30, 2)
    anim.key_scale(t, 1.2, 1.2, 2)
    core.key_opacity(t, 1.0, 1)
    core.key_opacity(t, 0.5, 3)
    g = core.group("G", [back, t], z=2, opacity=0.5)
    pivot = t.parent
    INK = 0.5 * (0.2 + 128 / 255 - 0.2 * 128 / 255) * 255          # screen of #808080 over 0.2 grey, group 50 %
    BACK = 0.5 * 0.2 * 255


    def snap(o):
        p = o.parent
        return {"pivot": p, "pivot_name": p.name, "group_parent": p.parent, "anchor": anim.anchor_of(o),
                "z": o["k2d_z"], "blend": o["k2d_blend"], "blur": core.layer_blur(o), "group": o["k2d_group"],
                "rig": o["k2d_anim_rig"], "pinv": np.array([list(r) for r in o.matrix_parent_inverse]),
                "pinv_pivot": np.array([list(r) for r in p.matrix_parent_inverse]),
                "keys_pivot": keys_of(p), "keys_obj": keys_of(o), "keys_mat": keys_of(o.active_material.node_tree),
                "w1": world(sc, o, 1), "w2": world(sc, o, 2), "wp2": world(sc, p, 2)}


    def same(s0, s1, label):
        bad = []
        for k in s0:
            if isinstance(s0[k], np.ndarray):
                if not np.allclose(s0[k], s1[k], atol=1e-6):
                    bad.append(k)
            elif s0[k] != s1[k]:
                bad.append(k)
        check(not bad, f"{label}: pivot, group, z, blend, blur, anchor, keys (pivot / object / opacity) and world "
                       f"matrices unchanged" + (f"; differs: {bad}" if bad else ""))


    def ink_stats(img):
        ink = (np.abs(img - INK).max(axis=2) <= 1.5).sum()
        return int(ink), float(img.max())


    s0 = snap(t)
    f1, f2 = rend(sc, [1, 2], "text_0")
    n1, m1 = ink_stats(f1)
    n2, m2 = ink_stats(f2)
    check(n1 > 800 and n2 > 800 and m1 <= INK + 1.5 and m2 <= INK + 1.5,
          f"raster text in the group: {n1} / {n2} px at the group-composited screen value {INK:.1f} (max {m1:.0f} / {m2:.0f})")
    before = rend(sc, [2], "text_before_edit")[0]
    t["k2d_text_text"] = "HELLO CAT"
    t["k2d_text_size_px"] = 90.0
    changed = text.refresh_all(sc)
    check(len(changed) == 1 and changed[0] is t, "refresh_all rebuilt the edited text layer (same object)")
    s1 = snap(t)
    same(s0, s1, "after edit + refresh_all")
    (after,) = rend(sc, [2], "text_after_edit")
    check(maxdiff(before, after) > 20, f"the edit changed the picture (max diff {maxdiff(before, after):.0f})")
    n, m = ink_stats(after)
    check(n > 800 and m <= INK + 1.5, f"edited text still group-composited: {n} ink px, max {m:.0f}")
    t["k2d_text_engine"] = "native"
    t2 = text.refresh_text(t)
    check(t2 is not t and t2.name == "t" and t2 in g.members, "engine switch: new object, same name, still a group member")
    s2 = snap(t2)
    same(s1, s2, "after engine switch raster -> native")
    check(t2.parent is pivot and pivot.parent is g.obj, "engine switch: the very same pivot empty is still between group and layer")
    (nat,) = rend(sc, [2], "text_native")
    n, m = ink_stats(nat)
    check(n > 300 and m <= INK + 1.5, f"native text in the group: {n} ink px at {INK:.1f}, max {m:.0f}")
    backpx = nat[5, 5, 0]
    check(abs(backpx - BACK) <= 1, f"group backdrop pixel {backpx:.0f} = 0.5 * 0.2 * 255 = {BACK:.1f}")
    t2["k2d_text_engine"] = "raster"
    t3 = text.refresh_text(t2)
    s3 = snap(t3)
    same(s2, s3, "after engine switch native -> raster")
    f3 = rend(sc, [3], "text_back")[0]
    n3, m3 = ink_stats(f3)
    check(m3 < INK - 5, f"frame 3 (opacity key 0.5 survived the switches): max {m3:.0f} < {INK:.1f}")
else:
    print('SKIP text sections: no usable font or Node+sharp (see docs/install.md)')

# ================================================================== (e) sequence in a group, follow mask, rotation
SRC = OUT / "seq_src"
SRC.mkdir()
IMG = {}
for n in range(1, 5):
    IMG[n] = np.random.default_rng(40 + n).integers(128, 256, (90, 160, 3)).astype(np.uint8)   # bright: coverage = out / img
    write_png(SRC / f"s{n:03d}.png", IMG[n])
EW, EH = 640, 400
LR = (240, 130, 160, 90)                       # layer rect, centre (320, 175)
MR = (270, 150, 100, 50)                       # mask rect in the layer's rest frame
CEN = (320, 175)
ANG = 25.0


def seq_scene(follow, mask_first=True):
    sc = core.new_scene("interop_seq", 1, 4, EW, EH)
    core.color_layer("bg", (0, 0, EW, EH), "#000000", z=1)
    L = sequence.sequence_layer("seq", str(SRC / "s%03d.png"), LR, z=2, start_frame=1)
    m = mask.add_mask(L, "rect", rect=MR, follow=follow) if mask_first else None
    g = core.group("gs", [L], z=2)
    anim.key_rotation(L, 0, 1, anchor=CEN)
    anim.key_rotation(L, ANG, 2, anchor=CEN)
    anim.key_rotation(L, ANG, 4, anchor=CEN)
    if m is None:
        m = mask.add_mask(L, "rect", rect=MR, follow=follow)
    return sc, L, g, m


def sample_layer(img, frame_img, deg):
    """Expected layer image: inverse rotation about CEN, bilinear texture lookup (texel centres at +0.5).
    Returns (values HxWx3, inside-layer mask, rest-frame coordinates)."""
    X, Y = pixel_grid(EW, EH)
    th = math.radians(deg)
    qx, qy = X - CEN[0], Y - CEN[1]
    rx = CEN[0] + qx * math.cos(th) + qy * math.sin(th)          # inverse of tp(): rotate by -deg
    ry = CEN[1] - qx * math.sin(th) + qy * math.cos(th)
    u, v = rx - LR[0] - 0.5, ry - LR[1] - 0.5
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = (u - u0)[..., None], (v - v0)[..., None]
    h, w = frame_img.shape[:2]
    out = np.zeros((EH, EW, 3))
    ok = (rx >= LR[0] + 0.5) & (rx <= LR[0] + LR[2] - 0.5) & (ry >= LR[1] + 0.5) & (ry <= LR[1] + LR[3] - 0.5)
    uc, vc = np.clip(u0, 0, w - 1), np.clip(v0, 0, h - 1)
    uc1, vc1 = np.clip(u0 + 1, 0, w - 1), np.clip(v0 + 1, 0, h - 1)
    f = frame_img.astype(float)
    out = (f[vc, uc] * (1 - fu) * (1 - fv) + f[vc, uc1] * fu * (1 - fv) + f[vc1, uc] * (1 - fu) * fv
           + f[vc1, uc1] * fu * fv)
    return out, ok, (rx, ry)


def rect_edge_dist(r, rx, ry):
    x, y, w, h = r
    dx = np.maximum(np.maximum(x - rx, rx - (x + w)), 0)
    dy = np.maximum(np.maximum(y - ry, ry - (y + h)), 0)
    inside = (rx >= x) & (rx <= x + w) & (ry >= y) & (ry <= y + h)
    d_in = np.minimum(np.minimum(rx - x, x + w - rx), np.minimum(ry - y, y + h - ry))
    return inside, np.where(inside, d_in, np.hypot(dx, dy))


def chord_edges(cov, row, lo, hi):
    """(left, right) edge x of the 0..1 coverage in row `row` near expected lo / hi, area-based."""
    r = cov[row]
    a0, a1 = int(lo) - 6, int(lo) + 7
    full = [i for i in range(a0, a1) if r[i] > 0.98]
    left = full[0] - r[a0:full[0]].sum()
    b0, b1 = int(hi) - 6, int(hi) + 7
    full = [i for i in range(b0, b1) if r[i] > 0.98]
    right = full[-1] + 1 + r[full[-1] + 1:b1].sum()
    return left, right


sc, L, g, m = seq_scene(True)
check(L.obj.parent.name == "seq.xform" and L.obj.parent.parent is g.obj, "sequence layer: group -> pivot -> layer")
frames = rend(sc, [1, 2, 3, 4], "seq_follow")
# frame 1 (no rotation): pixel exact against numpy, mask rect hard-edged on whole pixels
want = np.zeros((EH, EW, 3))
want[MR[1]:MR[1] + MR[3], MR[0]:MR[0] + MR[2]] = IMG[1][MR[1] - LR[1]:MR[1] - LR[1] + MR[3],
                                                       MR[0] - LR[0]:MR[0] - LR[0] + MR[2]]
d = maxdiff(frames[0], want)
check(d <= 1, f"frame 1 (rotation 0): sequence frame 1 inside the mask, black outside: max diff {d:.0f} level(s)")
# rotated frames: right file shown, interior vs numpy bilinear, mask edge position
errs = []
for fi in (1, 2, 3):
    img = frames[fi]
    errs_f = {}
    for n in range(1, 5):
        exp, ok, (rx, ry) = sample_layer(None, IMG[n], ANG)
        inside, dist = rect_edge_dist(MR, rx, ry)
        reliable = ok & (dist > 2.0)
        want = np.where(inside[..., None], exp, 0.0)
        errs_f[n] = (maxdiff(img[reliable], want[reliable]), float(np.abs(img[reliable] - want[reliable]).mean()))
    best = min(errs_f, key=lambda k: errs_f[k][1])
    others = min(errs_f[k][1] for k in errs_f if k != fi + 1)
    check(best == fi + 1 and errs_f[fi + 1][0] <= 2.0 and others > 20 * errs_f[fi + 1][1],
          f"frame {fi + 1} (rotated {ANG:.0f} deg): shows sequence frame {best}; interior vs numpy bilinear max "
          f"{errs_f[fi + 1][0]:.2f} level(s), mean {errs_f[fi + 1][1]:.3f}; wrong frames mean >= {others:.1f} (> 20x)")
    # mask edge position: rows between the 2nd and 3rd corner of the rotated mask rectangle
    exp, ok, (rx, ry) = sample_layer(None, IMG[fi + 1], ANG)
    cov = np.clip(img[..., 1] / np.maximum(exp[..., 1], 1.0), 0, 1)
    quad = chain(rect_pts(MR), [(CEN, CEN, 1, 1, ANG)])
    ys = sorted(p[1] for p in quad)
    rows = list(range(int(ys[0]) + 4, int(ys[1]) - 3, 3)) + list(range(int(ys[2]) + 4, int(ys[3]) - 3, 3))
    worst = 0.0
    for row in rows:
        yc = row + 0.5
        xs = []
        for k in range(4):
            (x1, y1), (x2, y2) = quad[k], quad[(k + 1) % 4]
            if (y1 - yc) * (y2 - yc) < 0:
                xs.append(x1 + (yc - y1) * (x2 - x1) / (y2 - y1))
        lo, hi = min(xs), max(xs)
        try:
            left, right = chord_edges(cov, row, lo, hi)
        except (IndexError, ValueError):
            left, right = -1e3, 1e3
        worst = max(worst, abs(left - lo), abs(right - hi))
    errs.append(worst)
    check(worst <= 1.0, f"frame {fi + 1}: follow mask edges within {worst:.3f} px of the rotated rectangle "
                        f"({len(rows)} rows, limit 1 px)")
# mask added after rig/group gives the same picture
sc, L, g, m = seq_scene(True, mask_first=False)
other = rend(sc, [1, 2], "seq_follow_late")
d = max(maxdiff(other[0], frames[0]), maxdiff(other[1], frames[1]))
check(d <= 1, f"mask added after group + rig renders the same frames 1-2: max diff {d:.0f}")
# default behaviour unchanged: follow=False stays in the frame
sc, L, g, m = seq_scene(False)
fixed = rend(sc, [1, 2], "seq_fixed")
check(maxdiff(fixed[0], frames[0]) <= 1, "follow=False at rotation 0 equals follow=True (same picture)")
exp, ok, _ = sample_layer(None, IMG[2], ANG)
cov = np.clip(fixed[1][..., 1] / np.maximum(exp[..., 1], 1.0), 0, 1)
left, right = chord_edges(cov, 175, MR[0], MR[0] + MR[2])
check(abs(left - MR[0]) <= 0.7 and abs(right - (MR[0] + MR[2])) <= 0.7,
      f"follow=False, rotated layer: mask stays at x {MR[0]}..{MR[0] + MR[2]} (measured {left:.2f}..{right:.2f})")

# ================================================================== (f) group + matte + animated blur, pivots in the hierarchy
FW, FH = 1024, 64
S1, S4 = 4.78, 7.40


def scene_f(rigged, opacity=1.0):
    sc = core.new_scene("interop_f", 1, 4, FW, FH)
    core.color_layer("black", (0, 0, FW, FH), "#000000", z=1)
    m1 = core.color_layer("w1", (300, 0, 300, FH), "#ffffff", z=2)
    m2 = core.color_layer("w2", (590, 0, 434, FH), "#ffffff", z=3)
    src = core.color_layer("src", (100, 0, 600, FH), "#ffffff", z=1.5)
    g = core.group("gf", [m1, m2], z=2, opacity=opacity)
    if rigged:
        anim.key_scale(m1, 1, 1, 1)
        anim.key_rotation(m2, 0, 1)
        anim.key_scale(g, 1, 1, 1, anchor=(512, 32))
        anim.key_rotation(g, 0, 1)
    core.key_blur(g, S1, 1, "LINEAR")
    core.key_blur(g, S4, 4, "LINEAR")
    core.matte(g, src, "alpha")
    return sc


fr = rend(scene_f(True), [1, 2, 3, 4], "f_rigged")
plain = rend(scene_f(False), [1, 2, 3, 4], "f_plain")
d = max(maxdiff(a, b) for a, b in zip(fr, plain))
check(d <= 1, f"group + matte + keyed blur with pivots in the hierarchy == same scene without rigs: max diff {d:.0f} level(s)")
for f in (1, 2, 3, 4):
    sig_want = S1 + (S4 - S1) * (f - 1) / 3
    sig = blur.step_sigma(fr[f - 1][32, 300 - 80:300 + 80, 0])
    check(abs(sig - sig_want) <= 0.02 * sig_want, f"frame {f}: blur edge sigma {sig:.3f} (want {sig_want:.3f}, 2 %)")
row = fr[0][32, :, 0]
check(row[699] == 255 and row[700] == 0 and row[900] == 0 and row[500] == 255,
      f"matte: group inside x < 700 ({row[500]:.0f}, {row[699]:.0f}), hard cut at 700 ({row[700]:.0f}), "
      f"nothing beyond ({row[900]:.0f})")
fr5 = rend(scene_f(True, 0.5), [1, 4], "f_rigged_half")
pl5 = rend(scene_f(False, 0.5), [1, 4], "f_plain_half")
d = max(maxdiff(a, b) for a, b in zip(fr5, pl5))
row = fr5[0][32, :, 0]
check(d <= 1 and abs(row[500] - 127.5) <= 1 and row[700] == 0,
      f"same with group opacity 50 %: rigged == plain (max diff {d:.0f}), inside {row[500]:.0f}, cut {row[700]:.0f}")

print(f"total {time.time() - T0:.1f}s; failures: {len(FAIL)}")
sys.exit(1 if FAIL else 0)
