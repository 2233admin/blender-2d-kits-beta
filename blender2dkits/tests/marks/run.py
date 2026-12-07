"""blender2dkits marks test: ring / line strokes, batch dots and bars, keyed reveal, aa=True, key_table, show, collections.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/marks/run.py
960x540 scene, frames 1..12 (frames 1..4 rendered), NO background layer (white marks on the empty canvas, which must come
out black: that is the documented backdrop). Everything is compared to numpy models / fits computed independently from
the rendered PNGs. Exits non-zero on any failure.
"""
import math
import os
import shutil
import sys
import time
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import core, mask

OUT = Path(__file__).resolve().parent / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
W, H = 960, 540
FAIL = []
WHITE = "#ffffff"


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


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


def ov(lo_pix, lo, hi):
    """1-D overlap of the pixel [i, i+1] (i = lo_pix array) with [lo, hi]."""
    return np.clip(np.minimum(lo_pix + 1, hi) - np.maximum(lo_pix, lo), 0, 1)


# ------------------------------------------------------------------ build
sc = core.new_scene("marks_test", 1, 12, W, H)
YY, XX = np.mgrid[0:H, 0:W]
PX, PY = XX + .5, YY + .5

# A: ring, keyed (centre, r, width)
RA = {1: (150.3, 140.7, 60.37, 4.2), 2: (151.1, 141.9, 52.6, 1.3), 3: (149.6, 140.2, 40.25, 0.5),
      4: (150.3, 140.7, 60.37, 9.0)}
ringA = core.ring_layer("ringA", *RA[1], WHITE, z=2)
for f, (cx, cy, r, w) in RA.items():
    core.key_ring(ringA, f, cx=cx, cy=cy, r=r, width=w)

# B: dashed ring, dash keyed at frame 2
ringB = core.ring_layer("ringB", 480.4, 140.2, 100.0, 6.0, WHITE, dash=dict(count=24, duty=0.5, phase=7.5), z=3)
core.key_ring(ringB, 1, dash_count=24, dash_duty=0.5, dash_phase=7.5)
core.key_ring(ringB, 2, dash_count=36, dash_duty=0.3, dash_phase=0.0)

# C, D, E: lines
LC = ((620.3, 60.45), (880.2, 60.45), 3.4)
LD = ((620.5, 120.5), (840.7, 235.3), 2.5)
core.line_layer("lineC", LC[0], LC[1], LC[2], WHITE, z=4)
core.line_layer("lineD", LD[0], LD[1], LD[2], WHITE, z=5)
LE = ((40.5, 330.5), (280.5, 330.5), 4.0, dict(pitch=20.0, duty=0.5, phase=5.0))
core.line_layer("lineE", LE[0], LE[1], LE[2], WHITE, dash=LE[3], z=6)

# F: dots (radius), G: dots (sigma), H: tick bars, I: bars with keyed reveal sweep
PF = [(34.37 + 23.13 * i + 0.4 * (j % 3), 398.61 + 24.07 * j) for i in range(12) for j in range(6)]
RF = 2.3
mask_F = core.color_layer("dotsF", (0, 360, 320, 180), WHITE, z=7)
mask.add_mask(mask_F, "points", points=PF, radius=RF)
PG = [(340.5 + 27.9 * i, 401.25 + 26.3 * j) for i in range(10) for j in range(5)]
SG = 1.6
dotsG = mask.points_layer("dotsG", PG, WHITE, sigma=SG, z=8)
BH = [(620.3 + 9.7 * k, 276.2, 2.6, 30.4 + 7.3 * (k % 3)) for k in range(33)]
barsH = mask.bars_layer("barsH", BH, WHITE, z=9)
BI = [(622.0 + 11.35 * k, 405.0 + 3.1 * (k % 4), 4.4, 96.0 - 3.1 * (k % 4)) for k in range(23)]
barsI = mask.bars_layer("barsI", BI, WHITE, z=10, window=(800.0, 1e5))
SWEEP = {1: 800.0, 2: 740.5, 3: 700.25, 4: 622.0}
for f, x0 in SWEEP.items():
    barsI.marks.key_window(f, x0=x0, x1=1e5)

# K: anti-aliased plain layers
KR = [("thinV", (330.3, 280.6, 0.45, 40.0)), ("thinH", (350.1, 290.25, 80.7, 0.38)),
      ("box", (450.25, 280.5, 40.5, 20.25)), ("tiny", (500.4, 330.4, 0.6, 0.6))]
for i, (nm, r) in enumerate(KR):
    core.color_layer("aa_" + nm, r, WHITE, z=11 + i, aa=True)
core.color_layer("hard_box", (420.3, 340.6, 30, 10), WHITE, z=16)           # aa default False
IMG = OUT / "white.png"
write_png(IMG, np.full((16, 16, 4), 255, np.uint8))
RI = (540.6, 330.3, 30.4, 20.7)
core.image_layer("aa_img", IMG, RI, z=17, aa=True)
PQ = [(330.2, 340.3), (380.6, 340.3), (380.6, 360.5), (330.2, 360.5)]
core.poly_layer("aa_poly", PQ, WHITE, z=18, aa=True)

# T: key_table / show / collection / mask default
Lt = core.color_layer("tab_opacity", (900, 480, 40, 40), WHITE, z=20)
core.key_table(Lt, "opacity", {4: 1.0, 1: 0.2, 2: 0.5})
Ls = core.color_layer("show_a", (900, 20, 40, 40), WHITE, z=21)
core.show(Ls, [(2, 3)])
Lh = core.color_layer("show_b", (900, 70, 40, 40), WHITE, z=22)
core.show(Lh, [(2, 3), 7, 9, range(11, 13)])
Lh2 = core.color_layer("show_c", (900, 120, 40, 40), WHITE, z=23)
core.show(Lh2, 5)
Lh3 = core.color_layer("show_d", (900, 170, 40, 40), WHITE, z=24)
core.visible(Lh3, 3, 9)
core.show(Lh3, [1, 2, 12])                       # replaces the earlier visible() keys
Lm1 = core.color_layer("show_member", (900, 220, 40, 40), WHITE, z=25)
Lm2 = core.color_layer("show_member2", (900, 270, 40, 40), WHITE, z=26)
grp = core.group("show_group", [Lm1, Lm2])
core.show(grp, [(3, 4)])
Lc1 = core.color_layer("col_by_name", (850, 520, 10, 10), WHITE, z=27, collection="ByName")
col_obj = bpy.data.collections.new("ByObject")
sc.collection.children.link(col_obj)
Lc2 = core.color_layer("col_by_obj", (870, 520, 10, 10), WHITE, z=28, collection=col_obj)
COL_BY_NAME = Lc1.obj.users_collection[0].name
COL_BY_OBJ = Lc2.obj.users_collection[0]
Lk = core.color_layer("keyed_mask", (850, 330, 40, 40), WHITE, z=29)
mk = mask.add_mask(Lk, "rect", rect=(850, 330, 40, 40))
mk.key_offset(0, 0, 1)
mk.key_offset(50, 0, 3)
mk2 = mask.add_mask(Lk, "rect", rect=(0, 0, 960, 540))
mk2.key_opacity(0.0, 1, "LINEAR")
mk2.key_opacity(1.0, 5, "LINEAR")
Ltab = core.ring_layer("tab_ring", 670, 360, 10, 2, "#808080", z=30, bounds=(620, 335, 100, 50))
core.key_table(Ltab, "r", {1: 10, 3: 20})
core.key_table(Ltab, "width", {1: 2, 4: 6})
core.key_table(Ltab.stroke.inputs["CX"], Ltab.stroke.inputs["CX"], {2: 701.0})

t0 = time.time()
paths = core.render(sc, [1, 2, 3, 4], OUT / "r")
print(f"rendered 4 frames {W}x{H} in {time.time() - t0:.1f}s")
img = {f: core._pixels(p)[..., 0] / 255.0 for f, p in zip((1, 2, 3, 4), paths)}
raw = {f: core._pixels(p) for f, p in zip((1, 2, 3, 4), paths)}


def lv(a, b):
    return float(np.abs(a - b).max() * 255)


# ------------------------------------------------------------------ backdrop
check(all(raw[f][530, 930].tolist() == [0, 0, 0] and raw[f][5, 5].tolist() == [0, 0, 0] for f in raw),
      "no background layer: empty canvas renders black (0,0,0)")


# ------------------------------------------------------------------ A ring fits
def fit_ring(cov, box):
    x0, y0, x1, y1 = box
    c = cov[y0:y1, x0:x1].astype(np.float64)
    px, py = PX[y0:y1, x0:x1], PY[y0:y1, x0:x1]
    A = c.sum()
    cx, cy = (c * px).sum() / A, (c * py).sum() / A
    rho = np.hypot(px - cx, py - cy)
    M = (c * rho).sum()
    r = 50.0
    for _ in range(60):
        w = A / (2 * math.pi * r)
        r = (M - math.pi * w ** 3 / 6) / A
    return cx, cy, r, A / (2 * math.pi * r)


worst = {"c": 0, "r": 0, "w": 0}
for f in (1, 2, 3, 4):
    cx, cy, r, w = fit_ring(img[f], (0, 0, 330, 300))
    e = RA[f]
    ec, er, ew = max(abs(cx - e[0]), abs(cy - e[1])), abs(r - e[2]), abs(w - e[3])
    worst["c"], worst["r"], worst["w"] = max(worst["c"], ec), max(worst["r"], er), max(worst["w"], ew)
    print(f"  ring frame {f}: fit centre ({cx:.3f}, {cy:.3f}) r {r:.3f} w {w:.3f}  target {e}  err c {ec:.3f} r {er:.3f} w {ew:.3f}")
check(max(worst.values()) <= 0.1, f"ring centre / radius / width fits within 0.1 px (worst centre {worst['c']:.3f}, "
      f"radius {worst['r']:.3f}, width {worst['w']:.3f})")


# ------------------------------------------------------------------ B dashed ring
def bilinear(cov, x, y):
    fx, fy = x - .5, y - .5
    i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = fx - i0, fy - j0
    g = lambda j, i: cov[j, i]
    return (g(j0, i0) * (1 - tx) * (1 - ty) + g(j0, i0 + 1) * tx * (1 - ty) + g(j0 + 1, i0) * (1 - tx) * ty
            + g(j0 + 1, i0 + 1) * tx * ty)


def dash_stats(cov, cx, cy, r, count, phase):
    th = math.radians(phase + 180.0 / count) + np.linspace(0, 2 * math.pi, 7200, endpoint=False)    # start in a gap
    prof = bilinear(cov, cx + r * np.cos(th), cy + r * np.sin(th))
    on = prof >= 0.5
    edges = np.flatnonzero(on & ~np.roll(on, 1))
    n = len(edges)
    duty = on.mean()
    # run centres (circular), compared to phase + k pitch
    deg = np.degrees(th)
    cen = []
    labels = np.cumsum(on & ~np.roll(on, 1))
    for k in range(1, n + 1):
        sel = np.flatnonzero(on & (labels == k))
        a = th[sel] if len(sel) else None
        if a is not None:
            cen.append(math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())) % 360)
    pitch = 360.0 / count
    err = max(abs(((c - phase + pitch / 2) % pitch) - pitch / 2) for c in cen)
    return n, duty, err


for f, (cnt, duty, ph) in ((1, (24, 0.5, 7.5)), (2, (36, 0.3, 0.0))):
    n, d, perr = dash_stats(img[f], 480.4, 140.2, 100.0, cnt, ph)
    print(f"  dashed ring frame {f}: dashes {n}, duty {d:.4f}, max dash-centre phase error {perr:.3f} deg")
    check(n == cnt and abs(d - duty) < 0.01 and perr < 0.3,
          f"dashed ring frame {f}: count {cnt}, duty {duty} (+-0.01), phase (+-0.3 deg)")


# ------------------------------------------------------------------ C / D lines
def moments(cov, box):
    x0, y0, x1, y1 = box
    c = cov[y0:y1, x0:x1].astype(np.float64)
    px, py = PX[y0:y1, x0:x1], PY[y0:y1, x0:x1]
    A = c.sum()
    cx, cy = (c * px).sum() / A, (c * py).sum() / A
    sxx, syy, sxy = (c * (px - cx) ** 2).sum() / A, (c * (py - cy) ** 2).sum() / A, (c * (px - cx) * (py - cy)).sum() / A
    ev, evec = np.linalg.eigh(np.array([[sxx, sxy], [sxy, syy]]))
    u = evec[:, 1]
    if u[0] < 0:
        u = -u
    return A, cx, cy, u, ev


p1, p2, wd = LC[0], LC[1], LC[2]
A, cx, cy, u, ev = moments(img[1], (600, 30, 895, 90))
Lc = A / wd
q1, q2 = (cx - Lc / 2, cy), (cx + Lc / 2, cy)
rows = img[1][59:62, 600:895].sum(axis=1)       # fully covered rows: row sum = length
e1 = max(abs(q1[0] - p1[0]), abs(q1[1] - p1[1]), abs(q2[0] - p2[0]), abs(q2[1] - p2[1]))
print(f"  line C: ends ({q1[0]:.3f},{q1[1]:.3f}) ({q2[0]:.3f},{q2[1]:.3f}) target {p1} {p2}; row-sum length {rows.mean():.3f} "
      f"(target {p2[0] - p1[0]:.3f}); max err {e1:.3f}")
check(e1 <= 0.2 and abs(rows.mean() - (p2[0] - p1[0])) <= 0.2, "horizontal line endpoints within 0.2 px")

p1, p2, wd = LD
A, cx, cy, u, ev = moments(img[1], (600, 100, 895, 260))
Ld = A / wd
q1 = (cx - u[0] * Ld / 2, cy - u[1] * Ld / 2)
q2 = (cx + u[0] * Ld / 2, cy + u[1] * Ld / 2)
e2 = max(abs(q1[0] - p1[0]), abs(q1[1] - p1[1]), abs(q2[0] - p2[0]), abs(q2[1] - p2[1]))
print(f"  line D (diagonal): ends ({q1[0]:.3f},{q1[1]:.3f}) ({q2[0]:.3f},{q2[1]:.3f}) target {p1} {p2}; max err {e2:.3f}")
check(e2 <= 0.2, "diagonal line endpoints within 0.2 px")

# E dashed line vs analytic model
(x1_, y_), (x2_, _), wE, dE = LE
xs = np.arange(0, W)
cov_x = np.zeros(W)
k = np.arange(-2, int((x2_ - x1_) / dE["pitch"]) + 3)
for c in x1_ + dE["phase"] + k * dE["pitch"]:
    a, b = max(c - dE["pitch"] * dE["duty"] / 2, x1_), min(c + dE["pitch"] * dE["duty"] / 2, x2_)
    if b > a:
        cov_x += ov(xs.astype(float), a, b)
cov_y = ov(np.arange(H).astype(float), y_ - wE / 2, y_ + wE / 2)
modelE = np.outer(cov_y, np.clip(cov_x, 0, 1))
errE = lv(img[1][315:346, 30:290], modelE[315:346, 30:290])
runs = int(((cov_x[30:290] > .5) & ~(np.roll(cov_x[30:290], 1) > .5)).sum())
print(f"  dashed line E: max |render - model| {errE:.1f} levels, {runs} dashes in model")
check(errE <= 2, "dashed line within 2 levels of the analytic box-coverage model (count, duty, phase)")


# ------------------------------------------------------------------ points / bars vs numpy
def ref_disc(pts, r, box, n=2048):
    x0, y0, x1, y1 = box
    out = np.zeros((y1 - y0, x1 - x0))
    for px, py in pts:
        i0, i1, j0, j1 = max(int(px - r) - 1, x0), min(int(px + r) + 2, x1), max(int(py - r) - 1, y0), min(int(py + r) + 2, y1)
        xs = np.arange(i0, i1)
        sx = xs[:, None] + (np.arange(n) + .5) / n
        h = np.sqrt(np.maximum(r * r - (sx - px) ** 2, 0))
        for j in range(j0, j1):
            ln = np.clip(np.minimum(j + 1, py + h) - np.maximum(j, py - h), 0, 1).mean(axis=1)
            out[j - y0, i0 - x0:i1 - x0] = np.maximum(out[j - y0, i0 - x0:i1 - x0], ln)
    return out


boxF = (0, 360, 320, 540)
refF = ref_disc(PF, RF, boxF)
eF = lv(img[1][360:540, 0:320], refF)
print(f"  dots F ({len(PF)} dots r {RF}): max |render - numpy| {eF:.1f} levels")
check(eF <= 1.0001, "points(radius): within 1 level of the numpy area-coverage reference")

xs_, ys_ = np.arange(320, 610) + .5, np.arange(362, 540) + .5
refG = np.zeros((178, 290))
for gx, gy in PG:
    refG = np.maximum(refG, np.exp(-((xs_[None, :] - gx) ** 2 + (ys_[:, None] - gy) ** 2) / (2 * SG ** 2)))
eG = lv(img[1][362:540, 320:610], refG)
print(f"  dots G sigma {SG} ({len(PG)} dots): max |render - numpy| {eG:.1f} levels")
check(eG <= 2.0001, "points(sigma): within 2 levels of the numpy gaussian reference (soft edges)")


def ref_bars(rects, x0, y0, x1, y1):
    out = np.zeros((y1 - y0, x1 - x0))
    cx_ = np.arange(x0, x1).astype(float)
    cy_ = np.arange(y0, y1).astype(float)
    for x, y, w, h in rects:
        out = np.maximum(out, np.outer(ov(cy_, y, y + h), ov(cx_, x, x + w)))
    return out


refH = ref_bars(BH, 600, 260, 960, 330)
eH = lv(img[1][260:330, 600:960], refH)
print(f"  bars H ({len(BH)} ticks): max |render - numpy| {eH:.1f} levels")
check(eH <= 1.0001, "bars: within 1 level of the numpy exact box coverage")

worst_sweep = []
for f, x0 in SWEEP.items():
    ref = ref_bars(BI, 600, 400, 895, 510) * ov(np.arange(600, 895).astype(float), x0, 1e5)[None, :]
    worst_sweep.append(lv(img[f][400:510, 600:895], ref))
print("  keyed sweep (right to left) max level error per frame:", ["%.2f" % e for e in worst_sweep],
      "; visible columns:", [int((img[f][400:510, 600:895].max(axis=0) > 0).sum()) for f in SWEEP])
check(max(worst_sweep) <= 1.0001, "keyed reveal window sweep exact per frame (<= 1 level incl. 8-bit rounding)")
check(img[4][400:510, 600:895].max() > 0.5 and img[1][400:510, 600:800].max() == 0,
      "sweep: nothing left of x=800 at frame 1, whole set revealed at frame 4")

# ------------------------------------------------------------------ aa=True
worst_aa = 0
for nm, (x, y, w, h) in KR:
    box = (int(x) - 4, int(y) - 4, int(x + w) + 5, int(y + h) + 5)
    model = np.outer(ov(np.arange(box[1], box[3]).astype(float), y, y + h), ov(np.arange(box[0], box[2]).astype(float), x, x + w))
    e = lv(img[1][box[1]:box[3], box[0]:box[2]], model)
    worst_aa = max(worst_aa, e)
    print(f"  aa=True {nm} {(x, y, w, h)}: max |render - analytic| {e:.1f} levels (peak coverage {model.max():.3f})")
x, y, w, h = RI
box = (int(x) - 4, int(y) - 4, int(x + w) + 5, int(y + h) + 5)
model = np.outer(ov(np.arange(box[1], box[3]).astype(float), y, y + h), ov(np.arange(box[0], box[2]).astype(float), x, x + w))
e_img = lv(img[1][box[1]:box[3], box[0]:box[2]], model)
print(f"  aa=True image_layer {RI}: max error {e_img:.1f} levels")
x0p, y0p, x1p, y1p = 330.2, 340.3, 380.6, 360.5
box = (320, 330, 392, 372)
model = np.outer(ov(np.arange(box[1], box[3]).astype(float), y0p, y1p), ov(np.arange(box[0], box[2]).astype(float), x0p, x1p))
dd = np.abs(img[1][box[1]:box[3], box[0]:box[2]] - model) * 255
corner = np.zeros_like(dd, bool)
for cxp, cyp in ((x0p, y0p), (x1p, y0p), (x1p, y1p), (x0p, y1p)):
    corner[max(int(cyp) - box[1] - 2, 0):int(cyp) - box[1] + 3, max(int(cxp) - box[0] - 2, 0):int(cxp) - box[0] + 3] = True
e_poly = dd[~corner].max()
print(f"  aa=True poly_layer: edges (corners excluded) max error {e_poly:.1f} levels, corner pixels {dd[corner].max():.1f}")
hard = img[1][336:356, 416:456]
check(worst_aa <= 2.0001 and e_img <= 2.0001, "aa=True rect / thin line / sub-pixel dot / image edges within 2 levels of analytic coverage")
check(e_poly <= 2.0001, "aa=True poly_layer straight edges within 2 levels")
check(set(np.unique(np.rint(hard * 255)).tolist()) <= {0, 255}, "aa default (False) keeps hard 0/255 edges")

# ------------------------------------------------------------------ key_table, show, collections, mask default
vals = [img[f][490, 920] * 255 for f in (1, 2, 3, 4)]
print("  key_table opacity {1: .2, 2: .5, 4: 1} pixel values per frame:", ["%.1f" % v for v in vals])
check(all(abs(v - t) <= 1 for v, t in zip(vals, (51, 127.5, 127.5, 255))), "key_table opacity: exact, constant between keys")


def evalf(f, fn):
    sc.frame_set(f)
    return fn()


def kval(sock, frame):
    """Value of a keyed node socket at `frame`, from its fcurve."""
    idb = sock.id_data
    path = sock.path_from_id("default_value")
    for fc in core._fcurves(idb.animation_data.action):
        if fc.data_path == path:
            return fc.evaluate(frame)
    return sock.default_value


r_vals = [kval(Ltab.stroke.inputs["R"], f) for f in (1, 2, 3, 4)]
w_vals = [kval(Ltab.stroke.inputs["Width"], f) for f in (1, 2, 3, 4)]
cx_vals = [kval(Ltab.stroke.inputs["CX"], f) for f in (1, 2, 3, 4)]
print("  key_table alias 'r':", r_vals, " 'width':", w_vals, " socket CX:", cx_vals)
check(r_vals == [10, 10, 20, 20] and w_vals == [2, 2, 2, 6], "key_table by stroke alias exact")
check(cx_vals[1] == 701.0 and cx_vals[2] == 701.0, "key_table by node socket exact")
Lq = core.color_layer("pos", (700, 520, 10, 10), WHITE, z=40)
core.key_table(Lq, "position", {3: (730, 525), 1: (700, 520)})
pos = [evalf(f, lambda: (Lq.obj.location.x / core.S, -Lq.obj.location.y / core.S)) for f in (1, 2, 3)]
check(all(abs(a - b) < 1e-4 for p, q in zip(pos, [(705, 525), (705, 525), (735, 530)]) for a, b in zip(p, q)),
      "key_table 'position' (rect origin offset) exact")


def hidden_at(o, frame):
    """hide_render of object `o` at `frame`, from its fcurve (objects of excluded pass collections are not flushed)."""
    for fc in core._fcurves(o.animation_data.action):
        if fc.data_path == "hide_render":
            return fc.evaluate(frame) > 0.5
    return o.hide_render


def vis(layer, frames):
    o = layer.obj if hasattr(layer, "obj") else layer
    return [f for f in frames if not hidden_at(o, f)]


F12 = range(1, 13)
exp = {"show_a [(2,3)]": (Ls, [2, 3]), "show_b [(2,3),7,9,range(11,13)]": (Lh, [2, 3, 7, 9, 11, 12]),
       "show_c 5": (Lh2, [5]), "show_d visible(3,9) then show([1,2,12])": (Lh3, [1, 2, 12]),
       "group member 1 [(3,4)]": (Lm1, [3, 4]), "group member 2 [(3,4)]": (Lm2, [3, 4])}
for k, (L, want) in exp.items():
    got = vis(L, F12)
    check(got == want, f"show {k}: visible frames {got}")
for f, state in zip((1, 2, 3, 4), ((0, 0), (1, 1), (1, 1), (0, 0))):
    px_a = raw[f][40, 920, 0]
    check((px_a > 128) == bool(state[0]), f"show_a rendered at frame {f}: pixel {px_a:.0f}")
check(COL_BY_NAME == "ByName" and "ByName" in bpy.data.collections, "collection given by name (found / created)")
check(COL_BY_OBJ is col_obj, "collection given as a bpy collection")

off = [kval(mk.socket("Offset X"), f) for f in (1, 2, 3)]
op = [round(kval(mk2.socket("Opacity"), f), 4) for f in (1, 3, 5)]
print("  Mask.key_offset default between keys 1 and 3:", off, "; explicit LINEAR opacity 0->1 over 1..5 at 1,3,5:", op)
check(off == [0.0, 0.0, 50.0] and op == [0.0, 0.5, 1.0], "mask keys default to CONSTANT; LINEAR still available")

blend = OUT / "marks.blend"
core.save(blend)
print("saved", blend, f"{blend.stat().st_size / 1e6:.2f} MB")
print("FAILED:" if FAIL else "ALL PASSED", FAIL if FAIL else "")
sys.exit(1 if FAIL else 0)
