"""blender2dkits groups / track matte / animated blur test.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/groups/run.py
Every case renders a small scene and compares against numpy on the 8-bit code values (tolerance 1 level), or measures
an edge's sigma. Prints numbers, exits non-zero on failure.
"""
import os
import shutil
import sys
import time
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import numpy as np
from blender2dkits import blur, core

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
T0 = time.time()


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def px(c):
    """colour tuple (0..1 code values) -> float array of 8-bit levels."""
    return np.array(c[:3], float) * 255


def rend(sc, frames, name):
    paths = core.render(sc, frames, OUT / name)
    return [core._pixels(p) for p in paths]


class Canvas:
    """numpy mirror of premultiplied layers on a W x H canvas (code values 0..1)."""

    def __init__(self, w, h, bg):
        self.w, self.h = w, h
        self.rgb = np.zeros((h, w, 3))
        self.rgb[:] = bg[:3]

    def over(self, rect, color, alpha=1.0):
        x, y, w, h = rect
        self.rgb[y:y + h, x:x + w] = self.rgb[y:y + h, x:x + w] * (1 - alpha) + np.array(color[:3]) * alpha
        return self

    def levels(self):
        return np.rint(self.rgb * 255)


def layer_img(w, h, rects):
    """premultiplied rgb + alpha of normal layers [(rect, colour, alpha)] stacked in order on transparent."""
    rgb, a = np.zeros((h, w, 3)), np.zeros((h, w))
    for (x, y, rw, rh), c, al in rects:
        s = np.s_[y:y + rh, x:x + rw]
        rgb[s] = np.array(c[:3]) * al + rgb[s] * (1 - al)
        a[s] = al + a[s] * (1 - al)
    return rgb, a


def maxdiff(a, b):
    return float(np.abs(a - b).max())


# ================================================================== 1. group opacity
W, H = 400, 100
BG = (0.20, 0.60, 0.90)
RA, RB = ((50, 10, 200, 80), (1.0, 0.2, 0.2)), ((150, 10, 200, 80), (0.2, 1.0, 0.3))


def opacity_scene(grouped):
    sc = core.new_scene("g_opacity", 1, 2, W, H)
    core.color_layer("bg", (0, 0, W, H), BG, z=1)
    a = core.color_layer("A", RA[0], RA[1], z=2, opacity=1.0 if grouped else 0.5)
    b = core.color_layer("B", RB[0], RB[1], z=3, opacity=1.0 if grouped else 0.5)
    g = None
    if grouped:
        g = core.group("grp", [a, b], z=2, opacity=0.5)
        core.key_opacity(g, 0.5, 1)
        core.key_opacity(g, 0.2, 2)
    return sc, g


sc, g = opacity_scene(True)
f1, f2 = rend(sc, [1, 2], "opacity_group")
cv = Canvas(W, H, BG)
grp = Canvas(W, H, (0, 0, 0))
rgb, al = layer_img(W, H, [(RA[0], RA[1], 1), (RB[0], RB[1], 1)])
want = {}
for f, op in ((1, 0.5), (2, 0.2)):
    out = np.array(BG) * (1 - al[..., None] * op) + rgb * op
    want[f] = np.rint(out * 255)
d1, d2 = maxdiff(f1, want[1]), maxdiff(f2, want[2])
check(d1 <= 1, f"group opacity 0.5: max |render - numpy(group composited, then 50%)| = {d1:.0f} level(s)")
check(d2 <= 1, f"group opacity keyed 0.5 -> 0.2 (constant key at frame 2): max diff {d2:.0f} level(s)")
# the overlap region must show only the top member, not the lower one through it
ov = f1[50, 200]
want_ov = np.rint((np.array(BG) * 0.5 + np.array(RB[1]) * 0.5) * 255)
check(maxdiff(ov, want_ov) <= 1, f"overlap pixel {ov.astype(int).tolist()} == 0.5*B + 0.5*bg {want_ov.astype(int).tolist()}")
sc, _ = opacity_scene(False)
(p1, _p2) = rend(sc, [1, 2], "opacity_layers")
per_layer_ov = p1[50, 200]
diff_ov = maxdiff(per_layer_ov, f1[50, 200])
check(diff_ov > 10, f"per-layer 50% differs from group 50% in the overlap by {diff_ov:.0f} levels "
      f"(per-layer {per_layer_ov.astype(int).tolist()} vs group {f1[50, 200].astype(int).tolist()})")
check(maxdiff(p1[50, 100], f1[50, 100]) <= 1, "outside the overlap both give the same value")

# ================================================================== 2. group blur sigma on an edge
SW, SH = 1024, 64
sc = core.new_scene("g_blur", 1, 1, SW, SH)
core.color_layer("black", (0, 0, SW, SH), "#000000", z=1)
m1 = core.color_layer("w1", (512, 0, 300, SH), "#ffffff", z=2)
m2 = core.color_layer("w2", (800, 0, 224, SH), "#ffffff", z=3)
core.group("blurred", [m1, m2], z=2, blur=3)
(fb,) = rend(sc, [1], "group_blur")
sig = blur.step_sigma(fb[32, 512 - 60:512 + 60, 0])
check(abs(sig - 3.0) <= 0.06, f"group blur sigma 3 on an edge: measured {sig:.3f} px (target 3 +- 0.06)")
# the seam between the two members (x = 800, both white) is not an edge: no blur artefact
seam = float(np.abs(fb[32, 780:820, 0] - 255).max())
check(seam <= 1, f"members' seam inside the group: max deviation {seam:.0f} level(s) (blurred once as one shape)")
nodes = [n for n in core.comp_tree(sc).nodes if n.bl_idname == "CompositorNodeBlur"]
check(len(nodes) == 1, f"one Blur node for the group ({len(nodes)})")

# ================================================================== 3. group blend multiply
sc = core.new_scene("g_mul", 1, 1, W, H)
core.color_layer("bg1", (0, 0, 200, H), (0.8, 0.6, 0.4), z=1)
core.color_layer("bg2", (200, 0, 200, H), (0.3, 0.9, 0.7), z=1)
MA, MB = ((40, 10, 200, 80), (1.0, 0.5, 0.25)), ((140, 20, 220, 60), (0.5, 0.9, 0.7))
a = core.color_layer("MA", MA[0], MA[1], z=2)
b = core.color_layer("MB", MB[0], MB[1], z=3)
core.group("mgrp", [a, b], z=2, blend="multiply")
(fm,) = rend(sc, [1], "group_multiply")
bg = np.zeros((H, W, 3))
bg[:, :200], bg[:, 200:] = (0.8, 0.6, 0.4), (0.3, 0.9, 0.7)
rgb, al = layer_img(W, H, [(MA[0], MA[1], 1), (MB[0], MB[1], 1)])
src = rgb  # opaque where covered
want = np.rint((bg * (1 - al[..., None]) + bg * src * al[..., None]) * 255)
d = maxdiff(fm, want)
check(d <= 1, f"group blend multiply vs numpy: max diff {d:.0f} level(s), mean {np.abs(fm - want).mean():.4f}")
# overlapping members multiply once (as the combined opaque shape), not twice
ov = fm[50, 200]
check(maxdiff(ov, want[50, 200]) <= 1, f"overlap pixel {ov.astype(int).tolist()} multiplied once")

# ================================================================== 4. keyed group position
sc = core.new_scene("g_move", 1, 3, W, H)
core.color_layer("bg", (0, 0, W, H), "#102030", z=1)
a = core.color_layer("PA", (30, 20, 60, 30), (1.0, 0.0, 0.0), z=2)
b = core.color_layer("PB", (90, 40, 50, 30), (0.0, 1.0, 0.0), z=3)
g = core.group("mover", [a, b], z=2)
core.key_position(g, 0, 0, 1)
core.key_position(g, 100, 25, 2)
core.key_position(g, 100, 25, 3)
fr = rend(sc, [1, 2, 3], "group_move")


def bbox(img, colour):
    m = np.abs(img - px(colour)).max(axis=2) < 1
    ys, xs = np.where(m)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


for nm, col, r0 in (("PA", (1.0, 0.0, 0.0), (30, 20, 60, 30)), ("PB", (0.0, 1.0, 0.0), (90, 40, 50, 30))):
    b1, b2 = bbox(fr[0], col), bbox(fr[1], col)
    want1 = (r0[0], r0[1], r0[0] + r0[2], r0[1] + r0[3])
    want2 = (want1[0] + 100, want1[1] + 25, want1[2] + 100, want1[3] + 25)
    check(b1 == want1 and b2 == want2, f"member {nm}: bbox frame 1 {b1}, frame 2 {b2} (want {want1} -> {want2})")
shifted = np.zeros_like(fr[0])
shifted[:] = fr[0][0, 0]
shifted[25:, 100:] = fr[0][:-25, :-100]
check(maxdiff(shifted, fr[1]) == 0, "frame 2 == frame 1 shifted by (100, 25) px, pixel exact (whole frame)")
check(maxdiff(fr[1], fr[2]) == 0, "frame 3 holds frame 2 (constant keys)")

# ================================================================== 5. track mattes
MW, MH = 400, 100
MBG = (0.10, 0.20, 0.30)
TGT_RECT, TGT = (0, 0, 300, MH), (1.0, 0.5, 0.0)


def matte_scene(src_rects, mode, show=False, src_z=1.5):
    """target (z 2) matted by one or more source layers grouped (z src_z); returns the rendered frame."""
    sc = core.new_scene("g_matte", 1, 1, MW, MH)
    core.color_layer("bg", (0, 0, MW, MH), MBG, z=1)
    tgt = core.color_layer("target", TGT_RECT, TGT, z=2)
    layers = [core.color_layer(f"s{i}", r, c[:3] + (al,), z=1 + i * .01) for i, (r, c, al) in enumerate(src_rects)]
    src = layers[0] if len(layers) == 1 else core.group("src", layers, z=src_z)
    if len(layers) == 1:
        layers[0].obj["k2d_z"] = src_z
    core.matte(tgt, src, mode, show_source=show)
    return sc


def expect_matte(m, show_src=None):
    """target over bg with factor m (H x W) inside the target rect; optional visible source rgb/alpha on top."""
    out = np.zeros((MH, MW, 3))
    out[:] = MBG
    x, y, w, h = TGT_RECT
    s = np.s_[y:y + h, x:x + w]
    out[s] = out[s] * (1 - m[s][..., None]) + np.array(TGT) * m[s][..., None]
    if show_src is not None:
        rgb, a = show_src
        out = out * (1 - a[..., None]) + rgb
    return np.rint(out * 255)


SRC_A = [((50, 20, 250, 60), (0.2, 0.9, 0.4), 0.6)]            # x 50..300 inside, but source goes beyond the target
SRC_A[0] = ((50, 20, 300, 60), (0.2, 0.9, 0.4), 0.6)           # x 50..350: 300..350 lies outside the target
_, a_alpha = layer_img(MW, MH, SRC_A)
(fa,) = rend(matte_scene(SRC_A, "alpha"), [1], "matte_alpha")
d = maxdiff(fa, expect_matte(a_alpha))
check(d <= 1, f"matte alpha: max diff {d:.0f} level(s) (alpha 0.6 source, target orange, hidden source)")
outside = maxdiff(fa[:, 300:], np.rint(np.array(MBG) * 255) * np.ones((MH, 100, 3)))
check(outside <= 1, f"hidden matte source draws nothing outside the target (x 300..400 is the bare background, diff {outside:.0f})")
(fi,) = rend(matte_scene(SRC_A, "alpha_inverted"), [1], "matte_alpha_inv")
d = maxdiff(fi, expect_matte(1 - a_alpha))
check(d <= 1, f"matte alpha_inverted: max diff {d:.0f} level(s)")

SRC_L = [((20, 10, 70, 80), (1.0, 1.0, 1.0), 1.0),              # white: luma 1
         ((100, 10, 70, 80), (0.5, 0.5, 0.5), 1.0),             # grey: 0.5
         ((180, 10, 70, 80), (1.0, 0.5, 0.0), 0.5)]             # semi-transparent orange: luma of premultiplied colour
rgb_s, a_s = layer_img(MW, MH, SRC_L)
luma = rgb_s @ np.array([0.2126, 0.7152, 0.0722])
print(f"  luma values used: white {luma[50, 50]:.4f}, grey {luma[50, 130]:.4f}, half orange {luma[50, 200]:.4f}")
(fl,) = rend(matte_scene(SRC_L, "luma"), [1], "matte_luma")
d = maxdiff(fl, expect_matte(luma))
check(d <= 1, f"matte luma: max diff {d:.0f} level(s)")
(fli,) = rend(matte_scene(SRC_L, "luma_inverted"), [1], "matte_luma_inv")
d = maxdiff(fli, expect_matte(1 - luma))
check(d <= 1, f"matte luma_inverted: max diff {d:.0f} level(s)")
(fs,) = rend(matte_scene(SRC_A, "alpha", show=True, src_z=3), [1], "matte_shown")
rgb_a, a_a = layer_img(MW, MH, SRC_A)
d = maxdiff(fs, expect_matte(a_alpha, show_src=(rgb_a, a_a)))
check(d <= 1, f"matte alpha with show_source=True (source above target): max diff {d:.0f} level(s)")

# ================================================================== 6. animated blur
S1, S4 = 4.78, 7.40
SIG = {f: S1 + (S4 - S1) * (f - 1) / 3 for f in (1, 2, 3, 4)}


def blur_scene(kind, interp):
    sc = core.new_scene("g_animblur", 1, 4, SW, SH)
    core.color_layer("black", (0, 0, SW, SH), "#000000", z=1)
    w = core.color_layer("edge", (512, 0, 512, SH), "#ffffff", z=2)
    tgt = w
    if kind == "group":
        tgt = core.group("edgegrp", [w], z=2)
    core.key_blur(tgt, S1, 1, interp)
    core.key_blur(tgt, S4, 4, interp)
    return sc, tgt


def edge_sigma(img):
    return blur.step_sigma(img[32, 512 - 80:512 + 80, 0])


for kind in ("layer", "group"):
    sc, tgt = blur_scene(kind, "LINEAR")
    frames = rend(sc, [1, 2, 3, 4], f"animblur_{kind}_linear")
    ms = {f: edge_sigma(im) for f, im in zip((1, 2, 3, 4), frames)}
    row = ", ".join(f"f{f} {ms[f]:.3f}/{SIG[f]:.3f}" for f in ms)
    ok = all(abs(ms[f] - SIG[f]) <= 0.02 * SIG[f] for f in ms)
    errs = " ".join(f"{abs(ms[f] - SIG[f]) / SIG[f] * 100:.2f}%" for f in ms)
    check(ok, f"{kind} blur keyed {S1} -> {S4} linear, measured/expected: {row}  (errors {errs}, limit 2%)")
    o = core._obj(tgt)
    has_fc = any(fc.data_path == '["k2d_blur_sigma"]' for fc in core._fcurves(o.animation_data.action))
    drivers = [fc.data_path for fc in core.comp_tree(sc).animation_data.drivers]
    check(has_fc and len(drivers) == 1, f"{kind}: keys are an fcurve on the object property (UI editable), 1 driver on the compositor ({drivers})")
    if kind == "layer":
        lin_frames = frames
    sc, tgt = blur_scene(kind, "CONSTANT")
    frames = rend(sc, [1, 2, 3, 4], f"animblur_{kind}_const")
    ms = {f: edge_sigma(im) for f, im in zip((1, 2, 3, 4), frames)}
    want = {1: S1, 2: S1, 3: S1, 4: S4}
    row = ", ".join(f"f{f} {ms[f]:.3f}/{want[f]:.2f}" for f in ms)
    ok = all(abs(ms[f] - want[f]) <= 0.02 * want[f] for f in ms)
    check(ok, f"{kind} blur constant keys, measured/expected: {row}")
    check(maxdiff(frames[0], frames[1]) == 0 and maxdiff(frames[1], frames[2]) == 0, f"{kind}: constant keys hold frames 1..3 pixel-identical")

# a keyed frame renders like the static blur of the same sigma
sc = core.new_scene("g_static", 1, 1, SW, SH)
core.color_layer("black", (0, 0, SW, SH), "#000000", z=1)
core.color_layer("edge", (512, 0, 512, SH), "#ffffff", z=2, blur=SIG[2])
(st,) = rend(sc, [1], "animblur_static")
d = maxdiff(st, lin_frames[1])
check(d <= 1, f"keyed frame 2 (sigma {SIG[2]:.3f}) vs static blur={SIG[2]:.3f}: max diff {d:.0f} level(s)")
# clear_key_blur returns to static blur
sc, tgt = blur_scene("layer", "LINEAR")
core.set_blur(tgt, blur=2)
core.clear_key_blur(tgt)
(cl,) = rend(sc, [1], "animblur_cleared")
check(abs(edge_sigma(cl) - 2.0) <= 0.1 and 'k2d_blur_sigma' not in core._obj(tgt),
      f"clear_key_blur: static blur=2 applies again (measured {edge_sigma(cl):.3f})")

# ================================================================== 7. nesting, save
sc = core.new_scene("g_nest", 1, 1, W, H)
core.color_layer("bg", (0, 0, W, H), BG, z=1)
a = core.color_layer("NA", RA[0], RA[1], z=2)
b = core.color_layer("NB", RB[0], RB[1], z=3)
inner = core.group("inner", [a, b], z=2, opacity=0.5)
c = core.color_layer("NC", (300, 10, 80, 80), (1, 1, 0), z=3)
outer = core.group("outer", [inner, c], z=2, opacity=0.5)
(fn,) = rend(sc, [1], "nested")
rgb, al = layer_img(W, H, [(RA[0], RA[1], 1), (RB[0], RB[1], 1)])
rgb, al = rgb * 0.5, al * 0.5                      # inner group at 50%
rc, ac = layer_img(W, H, [((300, 10, 80, 80), (1, 1, 0), 1)])
rgb2 = rc + rgb * (1 - ac[..., None])
al2 = ac + al * (1 - ac)
out = np.array(BG) * (1 - 0.5 * al2[..., None]) + 0.5 * rgb2
d = maxdiff(fn, np.rint(out * 255))
check(d <= 1, f"nested groups (inner 50% in outer 50%): max diff {d:.0f} level(s)")
core.save(OUT / "groups.blend")
print(f"total {time.time() - T0:.1f}s; failures: {len(FAIL)}")
sys.exit(1 if FAIL else 0)
