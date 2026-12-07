"""blender2dkits.comp test. Run from the repo root:  python tools/run.py tests/comp/run.py

Small scenes (240 x 120 / 200 x 100), 8-bit code values, expected pixels from formulas (numpy), tolerance 1 level unless noted.
 1. adjustment layer: effects act on everything below (same parent) and nothing above; opacity = mix with the unadjusted
    picture; keyed opacity; blur (Gaussian edge formula); inside a group only that group's lower members; update_adjustment
 2. clip_to_below: the clipped layer only where the base is (anti-aliased triangle base, coverage read from a base-only
    render), base still drawn; a clipping chain shares the base; layer_below
 3. precomp, mode 'native' (group + NLA strips) and 'render' (PNG cache): a square that moves 10 px per precomp frame;
    start / offset / speed / loop / pingpong / duration read back at 12 parent frames vs hand formulas (and vs
    precomp_timeline); nested animated precomp; half-transparent content == the same layer drawn directly; nested precomp
    with an adjustment layer inside; parent layers rendered before the precomp stay right; the private scene is gone;
    new_scene inside build is refused; native: keys really are NLA strips, size scaling + frame clip; render: cache hit;
    both modes give the same frames
 4. series: two precomps and an image sequence back to back (gap, overlap), visible only in their slots
 5. readback rows; save + reopen in a fresh Blender: frames identical, rows identical
 6. errors
"""
import json
import math
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import comp, core, fx, readback, sequence
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
comp.set_cache_dir(OUT / "cache")
FAIL = []
MAXERR = {}


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def note_err(tag, v):
    MAXERR[tag] = max(MAXERR.get(tag, 0.0), float(v))


def code(hexs):
    return np.array(core.rgba(hexs)[:3]) * 255


def rend(sc, frames, name):
    paths = core.render(sc, frames, OUT / name)
    return {f: core.pixels(p) for f, p in zip(frames, paths)}


def near(got, want, tol=1.0, tag="px"):
    d = float(np.abs(np.asarray(got, float) - np.asarray(want, float)).max())
    note_err(tag, d)
    return d <= tol, d


BG, A, C = "#204080", "#ff8000", "#36c5f0"
cBG, cA, cC = code(BG), code(A), code(C)
W, H = 240, 120

# ================================================================== 1. adjustment layer
sc = core.new_scene("adj", 1, 2, W, H)
core.color_layer("bg", (0, 0, W, H), BG, z=0)
core.color_layer("A", (20, 20, 80, 80), A, z=1)
adj = comp.adjustment_layer("inv", z=2, effects=[fx.invert(1.0)])
core.color_layer("C", (120, 20, 80, 80), C, z=3)
core.color_layer("C2", (60, 40, 30, 30), C, z=4)          # above, over A
img = rend(sc, [1], "t1")[1]
for label, (y, x), want in (("bg", (5, 5), 255 - cBG), ("A", (60, 30), 255 - cA), ("C above", (60, 150), cC),
                            ("C2 above over A", (50, 70), cC)):
    ok, d = near(img[y, x], want, tag="adjust")
    check(ok, f"1 invert adjustment: {label} {img[y, x].tolist()} vs {np.round(want, 2).tolist()} (err {d:.2f})")
check(sorted(m.name for m in adj.members) == ["A", "bg"] and isinstance(adj, core.Group),
      f"1 adjustment collects the layers below: {sorted(m.name for m in adj.members)}")

# A disabled render pass is still referenced by the adjustment compositor.
sc = core.new_scene("partial_passes", 1, 1, 513, 64)
core.color_layer("plate", (0, 0, 513, 64), BG, z=0)
unused = core.color_layer("unused", (0, 0, 40, 64), A, blend="screen", z=1)
core.show(unused, [])
comp.adjustment_layer("grade", z=2, effects=[fx.invert(1)])
core.finalize(sc)
sc.view_layers[1].use = False
sc.render.filepath = str(OUT / "partial.png")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    bpy.ops.render.render(write_still=True, scene=sc.name)
partial = core.pixels(OUT / "partial.png")
full = rend(sc, [1], "full_passes")[1]
different = np.flatnonzero(np.any(partial != full, axis=(0, 2)))
print(f"Disabled pass vs full render: {len(different)} columns differ; "
      f"first differing x={different[0] if different.size else None}", flush=True)
check(any("disabled ViewLayer" in str(w.message) and "k2d_pass_1" in str(w.message) for w in caught),
      "warn about the missing adjustment input during a direct render")
check(full.shape == (64, 513, 3) and np.allclose(full[32], 255 - cBG, atol=1),
      "core.show on the source plus core.render preserves the plate through column 512")

# opacity: mix with the unadjusted picture, and keyed opacity
sc = core.new_scene("adj_op", 1, 3, W, H)
core.color_layer("bg", (0, 0, W, H), BG, z=0)
core.color_layer("A", (20, 20, 80, 80), A, z=1)
adj = comp.adjustment_layer("inv", z=2, effects=[fx.invert(1.0)], opacity=0.25)
core.color_layer("C", (120, 20, 80, 80), C, z=3)
comp.key_adjustment_opacity(adj, 0.25, 1)                # keys override the static value on every frame
comp.key_adjustment_opacity(adj, 0.0, 2)
comp.key_adjustment_opacity(adj, 1.0, 3)
imgs = rend(sc, [1, 2, 3], "t1b")
for f, o in ((1, 0.25), (2, 0.0), (3, 1.0)):
    for label, (y, x), c in (("bg", (5, 5), cBG), ("A", (60, 30), cA)):
        want = c * (1 - o) + (255 - c) * o
        ok, d = near(imgs[f][y, x], want, tag="adjust")
        check(ok, f"1 adjustment opacity {o} (frame {f}): {label} {imgs[f][y, x].tolist()} vs {np.round(want, 2).tolist()}")
    ok, d = near(imgs[f][60, 150], cC, tag="adjust")
    check(ok, f"1 adjustment opacity frame {f}: layer above unchanged {imgs[f][60, 150].tolist()}")
check([h.id for h in fx.of(adj)] == ["adjustment_in", "invert", "adjustment_mix"], f"1 stack {[h.id for h in fx.of(adj)]}")

# blur: Gaussian edge on the layers below, layer above stays sharp
SIG = 3.0
sc = core.new_scene("adj_blur", 1, 1, W, H)
core.color_layer("bg", (0, 0, W, H), BG, z=0)
core.color_layer("A", (20, 0, 80, H), A, z=1)
comp.adjustment_layer("soft", z=2, blur=SIG)
core.color_layer("C", (120, 0, 80, H), C, z=3)
img = rend(sc, [1], "t1c")[1]
row = img[60]
errs = []
for x in range(12, 29):
    t = 0.5 * (1 + math.erf((x + 0.5 - 20) / (SIG * math.sqrt(2))))
    errs.append(np.abs(row[x] - (cBG + (cA - cBG) * t)).max())
note_err("adjust blur edge", max(errs))
check(max(errs) <= 2.0, f"1 adjustment blur sigma {SIG}: edge vs Gaussian formula, max err {max(errs):.2f} (tol 2)")
check(np.abs(row[120] - cC).max() <= 1 and np.abs(row[119] - cBG).max() <= 1,
      f"1 adjustment blur: layer above sharp {row[119].tolist()} | {row[120].tolist()}")

# inside a group: only that group's members below z; a top-level layer below the group is untouched
sc = core.new_scene("adj_grp", 1, 2, W, H)
core.color_layer("bg", (0, 0, W, H), BG, z=0)
m1 = core.color_layer("m1", (20, 20, 80, 80), A, z=1)
m2 = core.color_layer("m2", (120, 20, 80, 80), C, z=3)
G = core.group("G", [m1, m2], z=1)
ga = comp.adjustment_layer("gray", z=2, effects=[fx.grayscale(1.0)], parent=G)
img = rend(sc, [1], "t1d")[1]
lum = lambda c: np.full(3, 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])
for label, (y, x), want in (("member below", (60, 30), lum(cA)), ("member above", (60, 150), cC), ("top-level bg", (5, 5), cBG)):
    ok, d = near(img[y, x], want, tag="adjust")
    check(ok, f"1 adjustment in group: {label} {img[y, x].tolist()} vs {np.round(want, 2).tolist()}")
check(ga.obj.get("k2d_group") == "G" and m1.obj.get("k2d_group") == "gray" and m2.obj.get("k2d_group") == "G",
      "1 adjustment in group: nested under G, member below moved into it")
# update_adjustment: a layer added later below z
core.color_layer("late", (200, 90, 30, 20), A, z=0.5)          # top level, below the group -> not ours (parent is G)
late_in = core.color_layer("late_in", (205, 25, 20, 20), A, z=0.5)
core.group("tmp", [late_in])                                     # wrong parent on purpose: must not be pulled
added = comp.update_adjustment(ga)
check(added == [], f"1 update_adjustment ignores other parents: {added}")
sc2 = core.new_scene("adj_upd", 1, 1, W, H)
core.color_layer("bg", (0, 0, W, H), BG, z=0)
ad = comp.adjustment_layer("inv", z=2, effects=[fx.invert(1.0)])
core.color_layer("late", (20, 20, 80, 80), A, z=1)
core.color_layer("top", (120, 20, 80, 80), C, z=3)
added = comp.update_adjustment(ad)
img = rend(sc2, [1], "t1e")[1]
ok1, _ = near(img[60, 30], 255 - cA, tag="adjust")
ok2, _ = near(img[60, 150], cC, tag="adjust")
check(added == ["late"] and ok1 and ok2, f"1 update_adjustment pulls the later layer: {added}, {img[60, 30].tolist()}, above {img[60, 150].tolist()}")

# ================================================================== 2. clip to below
TRI = [(30, 100), (110, 15), (190, 100)]
RED, GRN = "#ff2020", "#20ff40"
cRED, cGRN, cWHITE = code(RED), code(GRN), np.full(3, 255.0)


def clip_scene(with_clip):
    s = core.new_scene("clip", 1, 1, W, H)
    core.color_layer("bg", (0, 0, W, H), "#000000", z=0)
    base = core.poly_layer("base", TRI, "#ffffff", z=1, aa=True)
    if with_clip:
        r = core.color_layer("red", (0, 0, 120, H), RED, z=2, opacity=0.5)
        g = core.color_layer("green", (120, 40, 120, 30), GRN, z=3)
        b1 = comp.clip_to_below(r)
        b2 = comp.clip_to_below(g)
        return s, base, (b1, b2)
    return s, base, None


sc, base, _ = clip_scene(False)
cov = rend(sc, [1], "t2a")[1][..., 0] / 255.0                    # base coverage (white over black)
sc, base, (b1, b2) = clip_scene(True)
img = rend(sc, [1], "t2b")[1]
check(b1.name == "base" and b2.name == "base", f"2 clip bases: red -> {b1.name}, green (over a clipped layer) -> {b2.name}")
al = cov[..., None]
want = cWHITE * al                                               # base over black
red_on = np.zeros((H, W, 1)); red_on[:, :120] = 0.5
want = want * (1 - red_on * al) + cRED * red_on * al             # red (opacity 0.5) times base alpha
grn_on = np.zeros((H, W, 1)); grn_on[40:70, 120:] = 1.0
want = want * (1 - grn_on * al) + cGRN * grn_on * al
d = np.abs(img - want)
note_err("clip", d.max())
check(d.max() <= 1.5, f"2 clip_to_below over an anti-aliased triangle: max err {d.max():.2f} vs coverage formula (tol 1.5), "
      f"{int((cov > 0).sum())} covered px")
outside = (cov == 0)
check(np.abs(img[outside]).max() == 0, "2 nothing of the clipped layers outside the base")
check(comp.layer_below(bpy.data.objects["green"]).name == "red" and comp.layer_below(bpy.data.objects["bg"]) is None,
      "2 layer_below")

# ================================================================== 3. precomp timing
PW, PH = 200, 100
SUB = (1, 6)


def mover(s):
    """a 10 x 10 white square at x = 10 * (p - 1) on precomp frame p (hard cuts)."""
    L = core.color_layer("sq", (0, 0, 10, 10), "#ffffff", z=1)
    for p in range(SUB[0], SUB[1] + 1):
        core.key_position(L, 10 * (p - 1), 0, p)


def hand(case, f):
    lo, hi = SUB
    if case == "P1":                                  # start 3, hold last
        if f < 3:
            return None
        p = lo + (f - 3)
        return min(p, hi)
    if case == "P2":                                  # start 1, offset 2, speed 0.5, loop
        p = lo + (f - 1) // 2 + 2
        return lo + (p - lo) % (hi - lo + 1)
    if case == "P3":                                  # start 2, speed 2, pingpong
        if f < 2:
            return None
        p = lo + (f - 2) * 2
        if p > hi:
            r = (p - lo) % 10
            p = lo + (r if r <= 5 else 10 - r)
        return p
    if case == "P4":                                  # start 4, duration 3
        return lo + (f - 4) if 4 <= f < 7 else None


seqdir = OUT / "seqsrc"
for n in range(1, 4):
    a = np.zeros((10, 10, 4))
    a[..., :3] = core.rgba(["#ff0000", "#00ff00", "#0000ff"][n - 1])[:3]
    a[..., 3] = 1.0
    core.write_png(seqdir / f"s{n:03d}.png", a)

CASES = {"P1": dict(start=3), "P2": dict(start=1, offset=2, speed=0.5, loop=True), "P3": dict(start=2, speed=2, hold="pingpong"),
         "P4": dict(start=4, duration=3)}
FR = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 17, 20]


def half(s):
    core.color_layer("h", (0, 0, 40, 20), A, z=1, opacity=0.5)


def outer(s):
    core.color_layer("obg", (0, 0, 40, 20), "#204080", z=0)
    comp.precomp("inner", lambda s2: core.color_layer("ic", (0, 0, 20, 20), "#ff8000", z=1), (0, 0, 20, 20), frames=1, z=1)
    comp.adjustment_layer("oinv", z=5, effects=[fx.invert(1.0)])


def outer_moving(s):
    """outer precomp (frames 1..6) holding an inner precomp of the mover at double speed."""
    comp.precomp("inner_mv", mover, (0, 0, 70, 10), frames=SUB, speed=2, z=1)


def hand_nest(f):                                     # outer start 3, hold hide; inner speed 2, hold last
    if not 3 <= f <= 8:
        return None
    u = f - 2
    return min(1 + (u - 1) * 2, 6)


def square_at(img, y):
    rowpx = img[y, :70]
    xs = [x for x in range(70) if rowpx[x].min() > 250]
    if not xs:
        return None
    if len(xs) != 10 or xs[0] % 10:
        return ("bad", xs[0], len(xs))
    return xs[0] // 10 + 1


BY_MODE = {}
for MODE in ("native", "render"):
    M = f"3 [{MODE}]"
    sc = core.new_scene("pc", 1, 20, PW, PH)
    core.color_layer("bg", (0, 0, PW, PH), "#101010", z=0)
    core.color_layer("half_direct", (100, 80, 40, 20), A, z=1, opacity=0.5)
    pre = rend(sc, [1], f"t3_pre_{MODE}")[1]                     # finalize the parent once BEFORE the precomps
    n_obj0, n_scn0 = len(bpy.data.objects), len(bpy.data.scenes)
    LAY = {}
    for i, (case, kw) in enumerate(CASES.items()):
        LAY[case] = comp.precomp(case, mover, (0, 20 * i, 70, 10), frames=SUB, z=2, mode=MODE, **kw)
    LAY["half"] = comp.precomp("half_pc", half, (140, 80, 40, 20), frames=1, z=1, mode=MODE)
    LAY["nest"] = comp.precomp("nest", outer, (150, 0, 40, 20), frames=2, z=1, mode=MODE)
    LAY["nest2"] = comp.precomp("nest2", outer_moving, (0, 80, 70, 10), frames=SUB, start=3, hold="hide", z=2, mode=MODE)
    check(len(bpy.data.scenes) == n_scn0 and not [s for s in bpy.data.scenes if s.name.startswith("k2d_precomp")]
          and len(bpy.data.cameras) == 1 and sc.camera.name == "Cam2D",
          f"{M} private scenes removed ({[s.name for s in bpy.data.scenes]}), one camera")
    if MODE == "render":
        check(len(bpy.data.objects) == n_obj0 + len(LAY), f"{M} only the precomp layers were added ({len(bpy.data.objects) - n_obj0} objects)")
    else:
        sqo = next(m for m in LAY["P2"].members if m.name.startswith("sq"))
        ad = sqo.animation_data
        strips = [st for tr in ad.nla_tracks for st in tr.strips]
        check(ad.action is None and len(strips) == 2 and strips[1].repeat > 1 and abs(strips[0].scale - 2.0) < 1e-6,
              f"{M} keys moved to NLA strips: {len(strips)} strips (offset part + repeat {strips[1].repeat:g}), scale {strips[0].scale:g}")
        p3 = next(m for m in LAY["P3"].members if m.name.startswith("sq"))
        rev = [st.use_reverse for tr in p3.animation_data.nla_tracks for st in tr.strips]
        check(rev[:4] == [False, True, False, True], f"{M} pingpong = alternating reversed strips {rev[:4]}")
        check(LAY["P1"].obj.get("k2d_kind") == "group" and LAY["P1"].frame is not None
              and LAY["P1"].obj.get("k2d_matte") == LAY["P1"].frame.name,
              f"{M} precomp is a group with a track-matte frame ({LAY['P1'].obj.get('k2d_matte')})")
    imgs = rend(sc, FR, f"t3_{MODE}")
    BY_MODE[MODE] = imgs
    ok_all, bad = True, []
    for i, case in enumerate(CASES):
        kw = {k: v for k, v in CASES[case].items() if k != "loop"}
        tl = comp.precomp_timeline(SUB, (1, 20), **kw, **({"hold": "loop"} if CASES[case].get("loop") else {}))
        for f in FR:
            got, want = square_at(imgs[f], 20 * i + 5), hand(case, f)
            if got != want or tl[f] != want:
                ok_all = False
                bad.append((case, f, got, want, tl[f]))
    check(ok_all, f"{M} timing (start / offset 2 + speed 0.5 + loop / speed 2 pingpong / duration) at {len(FR)} frames x 4: "
          + ("all frames right" if ok_all else f"wrong {bad}"))
    got = [square_at(imgs[f], 85) for f in FR]
    want = [hand_nest(f) for f in FR]
    check(got == want, f"{M} nested animated precomp (outer start 3 hide, inner speed 2): {got}" + ("" if got == want else f" want {want}"))
    ok, d = near(imgs[1][90, 160], imgs[1][90, 120], tag=f"precomp half alpha {MODE}")
    check(ok, f"{M} half-transparent layer inside == drawn directly: {imgs[1][90, 160].tolist()} vs {imgs[1][90, 120].tolist()} (err {d:.2f})")
    ok1, _ = near(imgs[1][10, 155], 255 - cA, tag=f"precomp nested {MODE}")
    ok2, _ = near(imgs[1][10, 185], 255 - code("#204080"), tag=f"precomp nested {MODE}")
    check(ok1 and ok2, f"{M} nested precomp + adjustment inside: inner {imgs[1][10, 155].tolist()}, outer bg {imgs[1][10, 185].tolist()}")
    check(np.abs(imgs[1][90, 120] - pre[90, 120]).max() == 0 and np.abs(imgs[1][50, 150] - pre[50, 150]).max() == 0,
          f"{M} parent layers rendered before the precomp calls are unchanged")
    try:
        comp.precomp("bad", lambda s: core.new_scene("x", 1, 2), (0, 0, 10, 10), frames=2, mode=MODE)
        check(False, f"{M} new_scene inside build: no error")
    except RuntimeError as e:
        check("must not call core.new_scene" in str(e) and len(bpy.data.scenes) == n_scn0 and "bg" in bpy.data.objects,
              f"{M} new_scene inside build refused, file intact: {str(e)[:60]!r}")
    seq_build = lambda s: sequence.sequence_layer("sq_in", str(seqdir / "s%03d.png"), (0, 0, 10, 10), z=1)
    if MODE == "native":
        n_obj1 = len(bpy.data.objects)
        try:
            comp.precomp("seqpc", seq_build, (180, 60, 10, 10), frames=3)
            check(False, f"{M} numbered sequence inside: no error")
        except NotImplementedError as e:
            check("mode='render'" in str(e) and len(bpy.data.objects) == n_obj1,
                  f"{M} numbered sequence inside is refused (use render), nothing left over: {str(e)[:70]!r}")
    else:
        sp = comp.precomp("seqpc", seq_build, (180, 60, 10, 10), frames=3, mode=MODE)
        im = rend(sc, [2], "t3_seq")[2]
        check(im[65, 185].tolist() == [0, 255, 0], f"{M} numbered sequence inside a render-mode precomp: frame 2 {im[65, 185].tolist()}")
        bpy.data.objects.remove(sp.obj)
        again = comp.precomp("P1b", mover, (0, 0, 70, 10), frames=SUB, z=2, start=3, mode=MODE)
        check(again.bake["rendered"] == 0 and again.bake["cached"] == 6, f"{M} identical rebuild renders nothing: {again.bake['rendered']}")
        bpy.data.objects.remove(again.obj)
        fresh = comp.precomp("P1c", mover, (0, 0, 70, 10), frames=SUB, z=2, start=3, cache=False, mode=MODE)
        check(fresh.bake["rendered"] == 6, f"{M} cache=False re-renders: {fresh.bake['rendered']}")
        bpy.data.objects.remove(fresh.obj)
dmax = max(float(np.abs(BY_MODE["native"][f] - BY_MODE["render"][f]).max()) for f in FR)
note_err("native vs render", dmax)
check(dmax <= 1.0, f"3 native and render precomps give the same frames: max diff {dmax} over {len(FR)} frames")
# native: size != rect scales the group, the frame matte clips what lies outside the precomp's own frame
sc = core.new_scene("pc_clip", 1, 1, PW, PH)
core.color_layer("bg", (0, 0, PW, PH), "#000000", z=0)
wide = lambda s: core.color_layer("wide", (-10, 5, 40, 10), "#ffffff", z=1)       # sticks out of the 20 x 20 frame
comp.precomp("clipped", wide, (50, 20, 40, 40), size=(20, 20), frames=1)
comp.precomp("unclipped", wide, (50, 60, 40, 40), size=(20, 20), frames=1, clip=False)
im = rend(sc, [1], "t3_clip")[1]
white = im[..., 0] > 128
ys, xs = np.nonzero(white[:60])
box1 = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
ys, xs = np.nonzero(white[60:])
box2 = (int(xs.min()), int(ys.min()) + 60, int(xs.max()) + 1, int(ys.max()) + 61)
check(box1 == (50, 30, 90, 50) and box2 == (30, 70, 110, 90),
      f"3 [native] size (20, 20) scaled x2 into the rect; clipped to the frame {box1} (want (50, 30, 90, 50)), clip=False {box2} (want (30, 70, 110, 90))")
seq = {c: [hand(c, f) for f in FR] for c in CASES}
print("   shown precomp frame per parent frame", FR, json.dumps(seq))

# ================================================================== 4. series
sc = core.new_scene("series", 1, 16, 100, 20)
core.color_layer("bg", (0, 0, 100, 20), "#000000", z=0)
sq = lambda col: (lambda s: core.color_layer("c", (0, 0, 10, 10), col, z=1))
placed = comp.series([
    {"name": "s1", "build": sq("#ffffff"), "rect": (0, 0, 10, 10), "frames": 3},                     # 1..3
    {"name": "s2", "build": sq("#ffff00"), "rect": (20, 0, 10, 10), "frames": 4, "speed": 2, "gap": 2},  # 6..7
    {"name": "s3", "sequence": str(seqdir / "s%03d.png"), "rect": (40, 0, 10, 10), "gap": -1, "z": 2},   # 7..9
    {"name": "s4", "build": sq("#ff00ff"), "rect": (60, 0, 10, 10), "frames": 2, "duration": 5},        # 10..14
])
slots = [(l.name, s, d) for l, s, d in placed]
check(slots == [("s1", 1, 3), ("s2", 6, 2), ("s3", 7, 3), ("s4", 10, 5)], f"4 series slots {slots}")
FR4 = list(range(1, 17))
imgs = rend(sc, FR4, "t4")
want_vis = {"s1": (0, range(1, 4)), "s2": (20, range(6, 8)), "s3": (40, range(7, 10)), "s4": (60, range(10, 15))}
bad = []
for nm, (x, rng) in want_vis.items():
    for f in FR4:
        vis = imgs[f][5, x + 5].max() > 128
        if vis != (f in rng):
            bad.append((nm, f, vis))
s3cols = [imgs[f][5, 45].tolist() for f in (7, 8, 9)]
check(not bad, f"4 series: each item visible only in its slot" + ("" if not bad else f" wrong {bad}"))
check(s3cols == [[255, 0, 0], [0, 255, 0], [0, 0, 255]], f"4 series sequence item plays its files 1, 2, 3: {s3cols}")

# ================================================================== 5. readback, save + reopen
sc = core.new_scene("reo", 1, 8, W, H)
core.color_layer("bg", (0, 0, W, H), BG, z=0)
core.color_layer("A", (20, 20, 80, 80), A, z=1)
ad = comp.adjustment_layer("inv", z=2, effects=[fx.invert(1.0)], opacity=0.25)
comp.key_adjustment_opacity(ad, 1.0, 5)
core.color_layer("C", (120, 20, 80, 80), C, z=3)
core.color_layer("T", (100, 0, 60, H), RED, z=4)
comp.clip_to_below("T")
comp.precomp("mv", mover, (0, 100, 70, 10), frames=SUB, z=5, start=2, speed=0.5, loop=True)
comp.precomp("mvr", mover, (100, 100, 70, 10), frames=SUB, z=5, start=2, speed=2, hold="pingpong", mode="render")
rows = readback.describe(sc)
r_inv = next(r for r in rows if r["name"] == "inv")
r_t = next(r for r in rows if r["name"] == "T")
r_mv = next(r for r in rows if r["name"] == "mv")
check(r_inv["kind"] == "group" and r_inv.get("source", {}).get("role") == "adjustment"
      and [e["id"] for e in r_inv["effects"]] == ["adjustment_in", "invert", "adjustment_mix"]
      and sorted(m["name"] for m in r_inv["members"]) == ["A", "bg"],
      f"5 readback adjustment: kind {r_inv['kind']}, source {r_inv.get('source')}, effects {[e['id'] for e in r_inv['effects']]}")
check(r_t.get("matte") == {"source": "C", "mode": "alpha", "show_source": True}, f"5 readback clip: {r_t.get('matte')}")
src = r_mv.get("source", {})
check(r_mv["kind"] == "group" and src.get("role") == "precomp" and src.get("mode") == "native" and src.get("frames") == [1, 6]
      and src.get("speed") == 0.5 and src.get("hold") == "loop" and src.get("start") == 2 and src.get("size") == [70, 10]
      and src.get("layers") == ["sq"] and sorted(m["name"] for m in r_mv["members"]) == ["mv.frame", "sq"]
      and r_mv.get("matte", {}).get("source") == "mv.frame",
      f"5 readback native precomp: kind {r_mv['kind']}, members {[m['name'] for m in r_mv.get('members', [])]}, source {src}")
r_mvr = next(r for r in rows if r["name"] == "mvr")
src = r_mvr.get("source", {})
check(r_mvr["kind"] == "precomp" and src.get("mode") == "render" and src.get("speed") == 2.0 and src.get("hold") == "pingpong"
      and src.get("layers") == ["sq.001"],                          # the private scene's names get a suffix when the parent has them
      f"5 readback render precomp: kind {r_mvr['kind']}, source { {k: v for k, v in src.items() if k not in ('cache', 'hash')} }")
check(json.loads(json.dumps(rows)) == rows, "5 rows JSON round trip")
FR5 = [1, 3, 5, 8]
pre = rend(sc, FR5, "t5")
core.save(OUT / "comp.blend")
RE = OUT / "reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(OUT / "comp.blend"), str(HERE / "reopen.py"),
       "--", str(RE)] + [str(f) for f in FR5]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"5 fresh Blender reopen + render exit {r.returncode}" + ("" if r.returncode == 0 else "\n" + r.stdout[-900:] + r.stderr[-500:]))
if r.returncode == 0:
    for f in FR5:
        d = np.abs(core.pixels(RE / f"F{f:04d}.png") - pre[f]).max()
        check(d == 0, f"5 reopened frame {f} identical (max diff {d})")
    check(json.loads((RE / "rows.json").read_text()) == json.loads(json.dumps(rows)), "5 readback rows identical after reopen")


# ================================================================== 6. errors
def expect_error(label, fn, exc=ValueError, contains=None):
    try:
        fn()
    except exc as e:
        check(contains is None or contains in str(e), f"6 {label}: {str(e)[:90]!r}")
        return
    except Exception as e:                    # noqa: BLE001
        check(False, f"6 {label}: wrong exception {type(e).__name__}: {e}")
        return
    check(False, f"6 {label}: no error")


sc = core.new_scene("err", 1, 5, 100, 50)
lone = core.color_layer("lone", (0, 0, 10, 10), "#fff", z=3)
expect_error("adjustment with nothing below", lambda: comp.adjustment_layer("a", z=1, effects=[fx.invert()]), contains="nothing below")
expect_error("clip with nothing below", lambda: comp.clip_to_below(lone), contains="nothing below")
expect_error("speed 0", lambda: comp.precomp_timeline((1, 5), (1, 5), speed=0), contains="speed")
expect_error("loop + hold conflict", lambda: comp.precomp("x", mover, frames=3, loop=True, hold="last"), contains="conflicts")
expect_error("precomp after the scene end", lambda: comp.precomp("x", mover, frames=3, start=50), contains="no frame")
expect_error("key opacity without mix", lambda: comp.key_adjustment_opacity(comp.adjustment_layer("a2", z=5, effects=[fx.invert()]), 0.5, 1),
             contains="opacity")

print("max errors (8-bit levels):", json.dumps({k: round(v, 2) for k, v in MAXERR.items()}))
print(f"{'FAIL' if FAIL else 'PASS'}: comp, {len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
