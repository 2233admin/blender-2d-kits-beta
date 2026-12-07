"""blender2dkits.mask test: every mask kind rendered over a known background vs a numpy model.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/mask/run.py
960x720 scene, frames 1..4, a 4x4 grid of 240x180 cells: solid foreground layer (#f0c030) over a solid background
(#204060), each cell masked differently. Expected = bg + (fg - bg) * alpha_model, alpha_model computed in numpy at pixel
centres from the documented signed-distance rule. Hard edges: within 1 level; feathered / smooth / baked: within 2.
Also prints (informational) how far the 1 px SDF anti-aliasing is from true area coverage.
"""
import os, shutil, sys, time
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import anim, core, mask

OUT = Path(__file__).resolve().parent / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
W, H, CW, CH = 960, 720, 240, 180
BG, FG = np.array([0x20, 0x40, 0x60], float), np.array([0xf0, 0xc0, 0x30], float)
FAIL = []
X, Y = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


# ------------------------------------------------------------------ numpy model
def ramp(d, feather, smooth=0.0):
    t = np.clip(.5 - d / max(feather, 1.0), 0, 1)
    return t + (t * t * (3 - 2 * t) - t) * smooth


def sd_rect(x, y, w, h, r, ox=0, oy=0):
    px, py = X - ox - (x + w / 2), Y - oy - (y + h / 2)
    qx, qy = np.abs(px) - (w / 2 - r), np.abs(py) - (h / 2 - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def sd_ellipse(x, y, w, h):
    rx, ry = w / 2, h / 2
    px, py = X - (x + rx) + 1e-3, Y - (y + ry) + 1e-3
    k0 = np.hypot(px / rx, py / ry)
    k1 = np.hypot(px / rx ** 2, py / ry ** 2)
    return k0 * (k0 - 1) / k1


def sd_poly(pts, ox=0, oy=0):
    px, py = X - ox, Y - oy
    best = np.full(X.shape, 1e9)
    inside = np.zeros(X.shape, bool)
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        ex, ey = x2 - x1, y2 - y1
        t = np.clip(((px - x1) * ex + (py - y1) * ey) / (ex * ex + ey * ey), 0, 1)
        best = np.minimum(best, np.hypot(px - x1 - t * ex, py - y1 - t * ey))
        if y1 != y2:
            inside ^= ((y1 > py) != (y2 > py)) & (px < x1 + (py - y1) * ex / (y2 - y1))
    return np.where(inside, -best, best)


def grad(p1, p2, smooth=0.0):
    ex, ey = p2[0] - p1[0], p2[1] - p1[1]
    t = np.clip(1 - ((X - p1[0]) * ex + (Y - p1[1]) * ey) / (ex * ex + ey * ey), 0, 1)
    return t + (t * t * (3 - 2 * t) - t) * smooth


def inv(a, invert=True, opacity=1.0):
    a = 1 - a if invert else a
    return 1 - opacity * (1 - a)


def gauss(a, sigma):
    r = int(np.ceil(3 * sigma))
    k = np.exp(-.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(a, r)
    p = np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), 1, p)
    return np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), 0, p)


def place(img, x, y):
    """full-frame array with `img` (top row first) at integer px (x, y), zeros elsewhere."""
    out = np.zeros((H, W))
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


def bilinear_stretch(img, x, y, w, h):
    """full-frame value of a Linear-sampled image stretched over (x, y, w, h), zero outside (CLIP)."""
    ih, iw = img.shape
    u = (X - x) / w * iw - .5
    v = (Y - y) / h * ih - .5
    inb = (X >= x) & (X < x + w) & (Y >= y) & (Y < y + h)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - u0, v - v0

    def at(vv, uu):
        ok = (vv >= 0) & (vv < ih) & (uu >= 0) & (uu < iw)
        return np.where(ok, img[np.clip(vv, 0, ih - 1), np.clip(uu, 0, iw - 1)], 0.0)
    val = (at(v0, u0) * (1 - fu) * (1 - fv) + at(v0, u0 + 1) * fu * (1 - fv) + at(v0 + 1, u0) * (1 - fu) * fv
           + at(v0 + 1, u0 + 1) * fu * fv)
    return np.where(inb, val, 0.0)


def write_png(path, rgba8):
    h, w = rgba8.shape[:2]
    img = bpy.data.images.new("tmp_png", w, h, alpha=True)
    img.colorspace_settings.name = "Non-Color"
    img.alpha_mode = "CHANNEL_PACKED"
    img.pixels.foreach_set((rgba8[::-1].astype(np.float32) / 255).ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


# ------------------------------------------------------------------ scene
sc = core.new_scene("mask_test", 1, 4, W, H)
core.color_layer("bg", (0, 0, W, H), "#204060", z=1)
cells = {}
cases = {}      # name -> (alpha_model(frame), tol)
STAR = [(120, 12), (143, 62), (198, 66), (156, 100), (170, 152), (120, 124), (70, 152), (84, 100), (42, 66), (97, 62)]


def layer(i, name):
    cx, cy = (i % 4) * CW, (i // 4) * CH
    cells[name] = (cx, cy)
    return core.color_layer(name, (cx, cy, CW, CH), "#f0c030", z=2 + i), cx, cy


def shifted(pts, cx, cy):
    return [(x + cx, y + cy) for x, y in pts]


# 0 rect hard, fractional edges
L, cx, cy = layer(0, "rect_hard")
r0 = (cx + 30.5, cy + 30.25, 120.5, 80)
mask.add_mask(L, "rect", rect=r0)
cases["rect_hard"] = (lambda f, r0=r0: ramp(sd_rect(*r0, 0), 0), 1)
# 1 rect feather + radius
L, cx, cy = layer(1, "rect_feather_radius")
r1 = (cx + 30, cy + 30, 160, 100)
mask.add_mask(L, "rect", rect=r1, radius=25, feather=20)
cases["rect_feather_radius"] = (lambda f, r1=r1: ramp(sd_rect(*r1, 25), 20), 2)
# 2 rect inverted + feather + smooth
L, cx, cy = layer(2, "rect_inv_smooth")
r2 = (cx + 40, cy + 40, 150, 90)
mask.add_mask(L, "rect", rect=r2, feather=10, invert=True, smooth=1.0)
cases["rect_inv_smooth"] = (lambda f, r2=r2: inv(ramp(sd_rect(*r2, 0), 10, 1.0)), 2)
# 3 circle hard
L, cx, cy = layer(3, "circle_hard")
e3 = (cx + 40.0, cy + 20.0, 140, 140)
mask.add_mask(L, "ellipse", rect=e3)
cases["circle_hard"] = (lambda f, e3=e3: ramp(sd_ellipse(*e3), 0), 1)
# 4 ellipse feather
L, cx, cy = layer(4, "ellipse_feather")
e4 = (cx + 20, cy + 30, 200, 110)
mask.add_mask(L, "ellipse", rect=e4, feather=16)
cases["ellipse_feather"] = (lambda f, e4=e4: ramp(sd_ellipse(*e4), 16), 2)
# 5 gradient
L, cx, cy = layer(5, "gradient")
g5 = ((cx + 30, cy + 20), (cx + 200, cy + 150))
mask.add_mask(L, "gradient", p1=g5)
cases["gradient"] = (lambda f, g5=g5: grad(*g5), 2)
# 6 gradient inverted smooth
L, cx, cy = layer(6, "gradient_inv_smooth")
g6 = ((cx + 20, cy + 90), (cx + 220, cy + 90))
mask.add_mask(L, "gradient", p1=(*g6[0], *g6[1]), invert=True, smooth=1.0)
cases["gradient_inv_smooth"] = (lambda f, g6=g6: inv(grad(*g6, 1.0)), 2)
# 7 polygon star hard
L, cx, cy = layer(7, "polygon_hard")
p7 = shifted(STAR, cx, cy)
mask.add_mask(L, "polygon", points=p7)
cases["polygon_hard"] = (lambda f, p7=p7: ramp(sd_poly(p7), 0), 1)
# 8 polygon feather inverted
L, cx, cy = layer(8, "polygon_feather_inv")
p8 = shifted(STAR, cx, cy)
mask.add_mask(L, "polygon", points=p8, feather=12, invert=True)
cases["polygon_feather_inv"] = (lambda f, p8=p8: inv(ramp(sd_poly(p8), 12)), 2)
# 9 image alpha from PNG, 1:1
rng = np.random.default_rng(3)
yy, xx = np.mgrid[0:80, 0:120]
alpha_img = np.clip(255 * (1 - np.hypot((xx - 60) / 55, (yy - 40) / 36)), 0, 255).astype(np.uint8)
rgba = np.zeros((80, 120, 4), np.uint8)
rgba[..., :3] = rng.integers(0, 255, (80, 120, 3))
rgba[..., 3] = alpha_img
write_png(OUT / "alpha_mask.png", rgba)
L, cx, cy = layer(9, "image_alpha")
mask.add_mask(L, "image", path=OUT / "alpha_mask.png", rect=(cx + 60, cy + 50, 120, 80))
cases["image_alpha"] = (lambda f, cx=cx, cy=cy: place(alpha_img / 255.0, cx + 60, cy + 50), 1)
# 10 image luma inverted, stretched 2x
lum = np.zeros((40, 60, 4), np.uint8)
ly, lx = np.mgrid[0:40, 0:60]
lum[..., 0] = np.clip(lx * 4, 0, 255)
lum[..., 1] = np.clip(255 - ly * 6, 0, 255)
lum[..., 2] = 120
lum[:3] = 0
lum[-3:] = 0
lum[:, :3] = 0
lum[:, -3:] = 0
lum[..., 3] = 255
write_png(OUT / "luma_mask.png", lum)
luma = (lum[..., 0] * .2126 + lum[..., 1] * .7152 + lum[..., 2] * .0722) / 255.0
L, cx, cy = layer(10, "image_luma_inv_2x")
mask.add_mask(L, "image", path=OUT / "luma_mask.png", rect=(cx + 60, cy + 50, 120, 80), channel="luma", invert=True)
cases["image_luma_inv_2x"] = (lambda f, cx=cx, cy=cy: inv(bilinear_stretch(luma, cx + 60, cy + 50, 120, 80)), 2)
# 11 image from array, feather 8 (static baked blur)
blob = np.zeros((90, 130), np.float32)
blob[25:65, 30:100] = 1.0
L, cx, cy = layer(11, "image_array_feather")
mask.add_mask(L, "image", array=blob, rect=(cx + 55, cy + 45, 130, 90), feather=8)
fb = gauss(np.pad(blob, 12), 4.0)
cases["image_array_feather"] = (lambda f, cx=cx, cy=cy: place(fb, cx + 55 - 12, cy + 45 - 12), 2)
# 12 keyed rect offset (linear, 20 px / frame)
L, cx, cy = layer(12, "key_rect_offset")
r12 = (cx + 20, cy + 40, 80, 80)
m12 = mask.add_mask(L, "rect", rect=r12)
for f in (1, 4):
    m12.key_offset(20 * (f - 1), 10 * (f - 1), f, "LINEAR")
cases["key_rect_offset"] = (lambda f, r12=r12: ramp(sd_rect(*r12, 0, 20 * (f - 1), 10 * (f - 1)), 0), 1)
# 13 keyed polygon offset (integer steps)
L, cx, cy = layer(13, "key_polygon_offset")
p13 = shifted(STAR, cx - 40, cy)
m13 = mask.add_mask(L, "polygon", points=p13)
for f in (1, 4):
    m13.key_offset(20 * (f - 1), 5 * (f - 1), f, "LINEAR")
cases["key_polygon_offset"] = (lambda f, p13=p13: ramp(sd_poly(p13, 20 * (f - 1), 5 * (f - 1)), 0), 1)
# 14 keyed feather with ease-in-out
L, cx, cy = layer(14, "key_feather_eased")
e14 = (cx + 30, cy + 20, 180, 140)
m14 = mask.add_mask(L, "ellipse", rect=e14)
m14.key("Feather", 0, 1, curve="ease-in-out")
m14.key("Feather", 30, 4, curve="linear")
cases["key_feather_eased"] = (
    lambda f, e14=e14: ramp(sd_ellipse(*e14), 30 * anim.cubic_bezier_value("ease-in-out", (f - 1) / 3)), 2)
# 15 keyed mask strength
L, cx, cy = layer(15, "key_opacity")
r15 = (cx + 30, cy + 30, 150, 100)
m15 = mask.add_mask(L, "rect", rect=r15, feather=6)
m15.key_opacity(1.0, 1, "LINEAR")
m15.key_opacity(0.2, 4, "LINEAR")
cases["key_opacity"] = (lambda f, r15=r15: inv(ramp(sd_rect(*r15, 0), 6), False, 1 - 0.8 * (f - 1) / 3), 2)

# ------------------------------------------------------------------ render and compare
t0 = time.time()
paths = core.render(sc, [1, 2, 3, 4], OUT / "r")
print(f"rendered 4 frames {W}x{H} in {time.time() - t0:.1f}s")
frames = {f: core._pixels(p) for f, p in zip((1, 2, 3, 4), paths)}
worst = {}
for f in (1, 2, 3, 4):
    exp_all = np.broadcast_to(BG, (H, W, 3)).copy()
    for name, (fn, tol) in cases.items():
        cx, cy = cells[name]
        cm = np.zeros((H, W), bool)
        cm[cy:cy + CH, cx:cx + CW] = True
        a = np.where(cm, fn(f), 0)[..., None]
        exp_all = exp_all + (FG - exp_all) * a
        err = np.abs(frames[f][cy:cy + CH, cx:cx + CW] - exp_all[cy:cy + CH, cx:cx + CW]).max()
        worst.setdefault(name, []).append(err)
for name, (fn, tol) in cases.items():
    w = worst[name]
    check(max(w) <= tol + 1e-9, f"{name}: max |render - model| per frame {['%.0f' % e for e in w]} (tol {tol})")


def coverage(sd_fn, ss=4):
    global X, Y
    X0, Y0 = X.copy(), Y.copy()
    acc = 0
    for i in range(ss):
        for j in range(ss):
            X, Y = X0 + (i + .5) / ss - .5, Y0 + (j + .5) / ss - .5
            acc = acc + (sd_fn() <= 0)
    X, Y = X0, Y0
    return acc / ss ** 2


for name, sd_fn in (("circle_hard", lambda: sd_ellipse(*e3)), ("polygon_hard", lambda: sd_poly(p7))):
    cx, cy = cells[name]
    cm = np.zeros((H, W), bool)
    cm[cy:cy + CH, cx:cx + CW] = True
    diff = np.abs(coverage(sd_fn) - ramp(sd_fn(), 0))[cm].max()
    print(f"info: {name}: SDF 1px ramp vs 4x4 supersampled area coverage, max alpha diff {255 * diff:.1f} levels")

for gname in ("blender2dkits.mask_rect", "blender2dkits.mask_ellipse", "blender2dkits.mask_gradient"):
    g = bpy.data.node_groups.get(gname)
    names = {s.name for s in g.interface.items_tree} if g else set()
    check({"Alpha", "Feather", "Invert", "Opacity", "Offset X", "Offset Y"} <= names, f"group {gname} with exposed inputs")
check(any(n.startswith("blender2dkits.mask_polygon.") for n in bpy.data.node_groups.keys()), "polygon group present")
check(any(n.startswith("blender2dkits.mask_image.") for n in bpy.data.node_groups.keys()), "image group present")
blend = OUT / "mask.blend"
core.save(blend)
print("saved", blend, f"{blend.stat().st_size / 1e6:.2f} MB")
print("FAILED:" if FAIL else "ALL PASSED", FAIL if FAIL else "")
sys.exit(1 if FAIL else 0)
