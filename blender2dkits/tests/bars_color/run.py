"""blender2dkits per-mark colour test: `mask.bars_layer` / `mask.points_layer` with one colour per bar / dot.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/bars_color/run.py
1920x816 scene, frames 1..4, NO background layer (the empty canvas is the black backdrop).
 frame 1  1200 coloured 1 px bars (the measured ink-bar scale): exact against a numpy paint-in-order model, build + render time
 frames 2/3  the same 300 bars with ONE colour given as a plain colour and as a list of identical colours: pixel-identical
 frame 4  per-mark colour together with amp, opacity (static + keyed), per-bar alpha, a dot layer (sigma), an invert effect,
          a keyed reveal window, blur, a group, and the readback row
Exits non-zero on any failure.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import core, fx, mask, readback

OUT = Path(__file__).resolve().parent / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
W, H = 1920, 816
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def hexrgb(c):
    return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def paint(bars, shape, amp=1.0):
    """numpy model, whole-px bars (x, y, w, h, colour[, alpha]): later bars win. -> (rgb, alpha) (H, W, 3) / (H, W)."""
    P = np.zeros(shape + (3,))
    A = np.zeros(shape)
    for b in bars:
        x, y, w, h, c = b[:5]
        a = b[5] if len(b) > 5 else 1.0
        P[y:y + h, x:x + w] = hexrgb(c) if isinstance(c, str) else np.array(c[:3], float)
        A[y:y + h, x:x + w] = a * amp
    return P, A


rng = np.random.default_rng(7)
sc = core.new_scene("bars_color", 1, 4, W, H)

# ---- frame 1: 1200 bars
N = 1200
big = []
for i in range(N):
    big.append((int(rng.integers(0, W - 400)), int(rng.integers(0, H)), int(rng.integers(1, 400)), 1,
                "#%02x%02x%02x" % tuple(int(v) for v in rng.integers(0, 256, 3))))
t0 = time.perf_counter()
L1 = mask.bars_layer("ink", [b[:4] for b in big], [b[4] for b in big], z=1)
build = time.perf_counter() - t0
core.show(L1, 1)
print(f"built {N} coloured bars in {build:.2f}s")

# ---- frames 2 / 3: one colour as plain colour vs a list of identical colours
same = [(int(rng.integers(0, 1500)), int(rng.integers(0, H)), int(rng.integers(1, 400)), 1) for _ in range(300)]
La = mask.bars_layer("single", same, "#ff8040", z=2)
Lb = mask.bars_layer("listed", same, ["#ff8040"] * 300, z=2)
Lc = mask.bars_layer("tuple1", same, (1.0, 128 / 255, 64 / 255), z=2)       # a single (r, g, b) tuple stays ONE colour
core.show(La, 2)
core.show(Lb, 3)
core.show(Lc, 2)
# Lc shares frame 2 with La: identical geometry and colour, so frame 2 must still equal frame 3 (same pixels over each other)

# ---- frame 4: feature layers in their own boxes (x0, y0, 300 x 180 cells)
cell = lambda i: (40 + 320 * (i % 5), 40 + 220 * (i // 5))

def bars_in(i, n, y_step=4, w=60):
    ox, oy = cell(i)
    return [(ox + (k * 7) % 200, oy + y_step * k, w + k, 2, "#%02x%02x%02x" % (40 + 5 * k, 255 - 6 * k, 90 + 3 * k))
            for k in range(n)]

F = {}
# 0: amp 0.5, layer opacity keyed 1 -> 0.6 (CONSTANT keys: frame 4 holds 0.6)
F[0] = bars_in(0, 30)
Lf0 = mask.bars_layer("f0", [b[:4] for b in F[0]], [b[4] for b in F[0]], amp=0.5, z=3)
core.key_opacity(Lf0, 1.0, 1)
core.key_opacity(Lf0, 0.6, 4)
core.show(Lf0, 4)
# 1: per-bar alpha
F[1] = [b + (0.25 + 0.025 * k,) for k, b in enumerate(bars_in(1, 25))]
Lf1 = mask.bars_layer("f1", [b[:4] for b in F[1]], [(hexrgb(b[4]).tolist() + [b[5]]) for b in F[1]], z=3)
core.show(Lf1, 4)
# 2: invert effect after the per-bar colour
F[2] = bars_in(2, 25)
Lf2 = mask.bars_layer("f2", [b[:4] for b in F[2]], [b[4] for b in F[2]], z=3, effects=[fx.invert(1.0)])
core.show(Lf2, 4)
# 3: reveal window (whole px edges), shown from x0 .. x1
F[3] = bars_in(3, 30)
ox3, oy3 = cell(3)
WIN = (ox3 + 80, ox3 + 150)
Lf3 = mask.bars_layer("f3", [b[:4] for b in F[3]], [b[4] for b in F[3]], z=3, window=(WIN[0], 1e5))
Lf3.marks.key_window(4, x0=WIN[0], x1=WIN[1])
core.show(Lf3, 4)
# 4: dots, sigma, one colour each
ox4, oy4 = cell(4)
PTS = [(ox4 + 30.5 + 40 * (k % 6), oy4 + 30.5 + 40 * (k // 6)) for k in range(18)]
PCOL = ["#%02x%02x%02x" % (255 - 12 * k, 20 + 13 * k, 128 + 5 * k) for k in range(18)]
Lf4 = mask.points_layer("f4", PTS, PCOL, sigma=3.0, amp=0.9, z=3)
core.show(Lf4, 4)
# 5: blur
F[5] = bars_in(5, 20, y_step=8, w=40)
Lf5 = mask.bars_layer("f5", [b[:4] for b in F[5]], [b[4] for b in F[5]], z=3, blur=1.5)
core.show(Lf5, 4)
# 6: inside a group, group opacity 0.5
F[6] = bars_in(6, 20)
Lf6 = mask.bars_layer("f6", [b[:4] for b in F[6]], [b[4] for b in F[6]], z=3)
G6 = core.group("g6", [Lf6], z=3, opacity=0.5)
core.show(G6, 4)

# ---------------------------------------------------------------- render
t0 = time.perf_counter()
paths = core.render(sc, [1, 2, 3, 4], OUT / "r")
rt = time.perf_counter() - t0
print(f"rendered 4 frames {W}x{H} in {rt:.1f}s")
img = {f: core._pixels(p)[..., :3].astype(float) / 255 for f, p in zip((1, 2, 3, 4), paths)}


def lv(a, b):
    return float(np.abs(a - b).max() * 255)


# frame 1
P, A = paint(big, (H, W))
exp = P * A[..., None]
e1 = lv(img[1], exp)
covered = int((A > 0).sum())
check(e1 <= 1.0, f"{N} coloured bars: whole frame within {e1:.2f} level of the paint-in-order numpy model ({covered} px covered, "
      f"{len(set(b[4] for b in big))} distinct colours)")
check(float(img[1][A == 0].max() if (A == 0).any() else 0) == 0.0, "pixels outside every bar stay black")

# frames 2 / 3
check(np.array_equal(img[2], img[3]), "one colour: list of identical colours renders pixel-identical to the plain colour (frame 2 vs 3)")
Ps, As = paint([s + ("#ff8040",) for s in same], (H, W))
e2 = lv(img[3], Ps * As[..., None])
check(e2 <= 1.0, f"single-colour bars within {e2:.2f} level of numpy")

# frame 4 cells
def cell_slice(i):
    ox, oy = cell(i)
    return slice(oy - 10, oy + 200), slice(ox - 10, ox + 310)


def model_cell(i, bars, amp=1.0, opa=1.0, inv=False):
    shape = (H, W)
    P, A = paint(bars, shape, amp)
    c = (1 - P) if inv else P
    return c * (A * opa)[..., None]


for i, label, kw in ((0, "amp 0.5 + keyed opacity 0.6", dict(amp=0.5, opa=0.6)), (1, "per-bar alpha", {}),
                      (2, "invert effect after the per-bar colour", dict(inv=True))):
    m_ = model_cell(i, F[i], **kw)
    if i == 2:                                 # invert applies to the colour only, where the bar is
        P_, A_ = paint(F[i], (H, W))
        m_ = (1 - P_) * A_[..., None]
    sl = cell_slice(i)
    e = lv(img[4][sl], m_[sl])
    check(e <= 1.0, f"frame 4 cell {i} ({label}): within {e:.2f} level")

# window cell: bars clipped to WIN in x (whole px edges)
P_, A_ = paint(F[3], (H, W))
keep = np.zeros(W, bool)
keep[WIN[0]:WIN[1]] = True
m3 = P_ * (A_ * keep[None, :])[..., None]
sl = cell_slice(3)
e = lv(img[4][sl], m3[sl])
check(e <= 1.0 and m3[sl].sum() > 0, f"frame 4 cell 3 (keyed reveal window {WIN}): within {e:.2f} level")

# dots, sigma: per-pixel Gaussian at pixel centres, max over overlap (dots 40 px apart do not overlap)
sl = cell_slice(4)
yy, xx = np.mgrid[sl]
mdl = np.zeros(yy.shape + (3,))
for (px, py), c in zip(PTS, PCOL):
    cov = 0.9 * np.exp(-((xx + .5 - px) ** 2 + (yy + .5 - py) ** 2) / (2 * 3.0 ** 2))
    cov = np.where(np.hypot(xx + .5 - px, yy + .5 - py) < 40, cov, 0)
    mdl = np.maximum(mdl, hexrgb(c)[None, None, :] * cov[..., None])      # no overlap, so max == sum
e = lv(img[4][sl], mdl)
check(e <= 2.0, f"frame 4 cell 4 (18 dots sigma 3, one colour each): within {e:.2f} level")

# blur: energy kept, spread beyond the bars
P_, A_ = paint(F[5], (H, W))
sl = cell_slice(5)
src_e = (P_ * A_[..., None])[sl].sum(axis=(0, 1))
got_e = img[4][sl].sum(axis=(0, 1))
check(np.all(np.abs(got_e / np.maximum(src_e, 1e-9) - 1) < 0.03) and (img[4][sl].max(axis=2) > 0).sum() > (A_[sl] > 0).sum(),
      f"frame 4 cell 5 (blur 1.5): channel energy within 3% ({got_e / src_e}), picture spread")

# group opacity
m6 = model_cell(6, F[6], opa=0.5)
sl = cell_slice(6)
e = lv(img[4][sl], m6[sl])
check(e <= 1.5, f"frame 4 cell 6 (inside a group, opacity 0.5): within {e:.2f} level")

# ---------------------------------------------------------------- errors, readback, save
try:
    mask.bars_layer("bad", [(0, 0, 4, 1)] * 5, ["#ffffff"] * 3)
    check(False, "wrong colour count raises")
except ValueError as e:
    check("5 marks" in str(e), f"wrong colour count raises ValueError ({e})")

rows = readback.describe(sc)
row = next(r for r in rows if r["name"] == "ink")
json.dumps(rows)
check(row["kind"] == "marks" and row["masks"][0]["kind"] == "marks", f"readback: kind {row['kind']}, mask {row['masks'][0]['kind']}")
check(row["rect"][2] <= W and row["rect"][3] <= H and "show" in row, f"readback: rect {row['rect']}, show {row.get('show')}")
txt = readback.describe_text(sc)
check("| ink | marks |" in txt, "describe_text lists the coloured bar layer")

blend = OUT / "bars_color.blend"
core.save(blend)
print("saved", blend, f"{blend.stat().st_size / 1e6:.1f} MB")
print(f"TIMES build {N} bars {build:.2f}s, render 4 frames {rt:.1f}s")
print("FAILED:" if FAIL else "ALL PASSED", FAIL if FAIL else "")
sys.exit(1 if FAIL else 0)
