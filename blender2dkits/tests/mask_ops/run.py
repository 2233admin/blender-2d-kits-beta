"""blender2dkits.mask compositing modes test: add / subtract / intersect / exclude vs a numpy reference of the formulas.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/mask_ops/run.py
960x720 scene, frames 1..4, a 4x4 grid of 240x180 cells: solid foreground layer (#f0c030) over a solid background
(#204060), each cell masked with 2-3 overlapping masks in different modes. Expected = bg + (fg - bg) * m, m folded in numpy
at pixel centres: with m = masks so far and k = the new mask (0..1 after invert / feather),
  intersect m*k   add k + m(1-k)   subtract m(1-k)   exclude m(1-k) + k(1-m)
(opacity o scales the operation: k -> o*k for add / subtract / exclude, 1 - o(1-k) for intersect). First mask: itself
(add / intersect / exclude), 1-k (subtract). Hard edges: within 1 level; feathered / opacity / baked: within 2.
"""
import os, shutil, sys, time
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import core, mask

OUT = Path(__file__).resolve().parent / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
W, H, CW, CH = 960, 720, 240, 180
BG, FG = np.array([0x20, 0x40, 0x60], float), np.array([0xf0, 0xc0, 0x30], float)
FAIL = []
NPASS = [0]
X, Y = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if ok:
        NPASS[0] += 1
    else:
        FAIL.append(msg)


# ------------------------------------------------------------------ numpy model
def ramp(d, feather):
    return np.clip(.5 - d / max(feather, 1.0), 0, 1)


def sd_rect(x, y, w, h, r=0, ox=0, oy=0, px=None, py=None):
    px = X - ox - (x + w / 2) if px is None else px
    py = Y - oy - (y + h / 2) if py is None else py
    qx, qy = np.abs(px) - (w / 2 - r), np.abs(py) - (h / 2 - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def sd_ellipse(x, y, w, h, dx=0):
    rx, ry = w / 2, h / 2
    px, py = X - dx - (x + rx) + 1e-3, Y - (y + ry) + 1e-3
    k0 = np.hypot(px / rx, py / ry)
    k1 = np.hypot(px / rx ** 2, py / ry ** 2)
    return k0 * (k0 - 1) / k1


def sd_poly(pts):
    best = np.full(X.shape, 1e9)
    inside = np.zeros(X.shape, bool)
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        ex, ey = x2 - x1, y2 - y1
        t = np.clip(((X - x1) * ex + (Y - y1) * ey) / (ex * ex + ey * ey), 0, 1)
        best = np.minimum(best, np.hypot(X - x1 - t * ex, Y - y1 - t * ey))
        if y1 != y2:
            inside ^= ((y1 > Y) != (y2 > Y)) & (X < x1 + (Y - y1) * ex / (y2 - y1))
    return np.where(inside, -best, best)


def grad(p1, p2):
    ex, ey = p2[0] - p1[0], p2[1] - p1[1]
    return np.clip(1 - ((X - p1[0]) * ex + (Y - p1[1]) * ey) / (ex * ex + ey * ey), 0, 1)


def fold(masks):
    """masks = [(mode, k, opacity)] in order; returns the combined mask."""
    m = None
    for mode, k, o in masks:
        if mode == "intersect":
            c = 1 - o * (1 - k)
            m = c if m is None else m * c
            continue
        k = o * k
        if m is None:
            m = 1 - k if mode == "subtract" else k
        elif mode == "add":
            m = k + m * (1 - k)
        elif mode == "subtract":
            m = m * (1 - k)
        else:
            m = m * (1 - k) + k * (1 - m)
    return m


# ------------------------------------------------------------------ scene
sc = core.new_scene("mask_ops_test", 1, 4, W, H)
core.color_layer("bg", (0, 0, W, H), "#204060", z=1)
cells = {}
cases = {}      # name -> (fn(frame) -> mask array, tolerance)
LAYERS = {}


def layer(i, name):
    cx, cy = (i % 4) * CW, (i // 4) * CH
    cells[name] = (cx, cy)
    L = core.color_layer(name, (cx, cy, CW, CH), "#f0c030", z=2 + i)
    LAYERS[name] = L
    return L, cx, cy


def R(cx, cy, x, y, w, h, **kw):
    """(kind, params, model k fn) for a rect mask given in cell coordinates."""
    r = (cx + x, cy + y, w, h)
    f = kw.get("feather", 0.0)
    inv = kw.get("invert", False)
    return ("rect", dict(rect=r, **kw), (lambda r=r, f=f, inv=inv: (1 - ramp(sd_rect(*r), f)) if inv else ramp(sd_rect(*r), f)))


def E(cx, cy, x, y, w, h, **kw):
    r = (cx + x, cy + y, w, h)
    f = kw.get("feather", 0.0)
    return ("ellipse", dict(rect=r, **kw), (lambda r=r, f=f: ramp(sd_ellipse(*r), f)))


def build(name, i, specs, tol, mask_kw=None):
    """specs = [(mode, factory(cx, cy))]; adds the masks and registers the numpy fold."""
    L, cx, cy = layer(i, name)
    items = []
    handles = []
    for mode, fac, extra in specs:
        kind, params, kfn = fac(cx, cy)
        kw = dict(params)
        if mode is not None:
            kw["mode"] = mode
        kw.update(extra)
        handles.append(mask.add_mask(L, kind, **kw))
        items.append((mode or "intersect", kfn, extra.get("opacity", 1.0)))
    cases[name] = (lambda f, items=items: fold([(m, k(), o) for m, k, o in items]), tol)
    return L, handles


A = lambda cx, cy, **kw: R(cx, cy, 20, 20, 130, 100, **kw)
B = lambda cx, cy, **kw: R(cx, cy, 80, 50, 140, 110, **kw)
C = lambda cx, cy, **kw: E(cx, cy, 50, 30, 150, 130, **kw)
N = {}

# 0..7: each mode, hard and feathered, three overlapping masks (A first, then B and C in the mode)
i = 0
for mode in ("add", "subtract", "intersect", "exclude"):
    for feather in (0, 14):
        specs = [(None, lambda cx, cy, ft=feather: A(cx, cy, feather=ft), {}),
                 (mode, lambda cx, cy, ft=feather: B(cx, cy, feather=ft), {}),
                 (mode, lambda cx, cy, ft=feather: C(cx, cy, feather=ft), {})]
        build(f"{mode}_{'feather' if feather else 'hard'}", i, specs, 2 if feather else 1)
        i += 1
# 8 / 9: order dependence. A, add B, subtract C   versus   A, subtract C, add B
specs = [(None, lambda cx, cy: A(cx, cy, feather=8), {}), ("add", lambda cx, cy: B(cx, cy, feather=8), {}),
         ("subtract", lambda cx, cy: C(cx, cy, feather=8), {})]
build("order_add_then_subtract", 8, specs, 2)
specs = [(None, lambda cx, cy: A(cx, cy, feather=8), {}), ("subtract", lambda cx, cy: C(cx, cy, feather=8), {}),
         ("add", lambda cx, cy: B(cx, cy, feather=8), {})]
build("order_subtract_then_add", 9, specs, 2)
# 10: first mask is a subtract (1-k), then an add on top
specs = [("subtract", lambda cx, cy: A(cx, cy, feather=10), {}), ("add", lambda cx, cy: C(cx, cy, feather=10), {})]
build("first_subtract_then_add", 10, specs, 2)
# 11: plain intersect AFTER a combine, then exclude after that
specs = [(None, lambda cx, cy: A(cx, cy), {}), ("add", lambda cx, cy: B(cx, cy), {}),
         (None, lambda cx, cy: C(cx, cy, feather=6), {}), ("exclude", lambda cx, cy: R(cx, cy, 100, 10, 110, 70), {})]
build("intersect_after_add_then_exclude", 11, specs, 2)
# 12: alias 'difference' and reduced strength
specs = [(None, lambda cx, cy: A(cx, cy), {}), ("difference", lambda cx, cy: B(cx, cy, feather=6), {"opacity": 0.5}),
         ("subtract", lambda cx, cy: C(cx, cy), {"opacity": 0.3})]
L12, h12 = build("difference_opacity", 12, specs, 2)
# 13: gradient subtract + polygon add + inverted rect intersect
STAR = [(120, 12), (143, 62), (198, 66), (156, 100), (170, 152), (120, 124), (70, 152), (84, 100), (42, 66), (97, 62)]


def G(cx, cy, **kw):
    p = ((cx + 20, cy + 20), (cx + 220, cy + 150))
    return ("gradient", dict(p1=p[0], p2=p[1], **kw), lambda p=p: grad(*p))


def P(cx, cy, **kw):
    pts = [(x + cx, y + cy) for x, y in STAR]
    return ("polygon", dict(points=pts, **kw), lambda pts=pts: ramp(sd_poly(pts), kw.get("feather", 0.0)))


specs = [(None, lambda cx, cy: G(cx, cy), {}), ("subtract", lambda cx, cy: P(cx, cy, feather=10), {}),
         ("add", lambda cx, cy: R(cx, cy, 160, 110, 70, 60), {})]
build("gradient_polygon_rect", 13, specs, 2)
# 14: keyed offset of the second (subtract) mask, and keyed feather of the first
L14, cx14, cy14 = layer(14, "keyed")
r_a = (cx14 + 20, cy14 + 20, 160, 130)
r_b = (cx14 + 60, cy14 + 40, 70, 70)
mask.add_mask(L14, "rect", rect=r_a, feather=4)
m_b = mask.add_mask(L14, "rect", rect=r_b, mode="subtract")
m_b.key_offset(0, 0, 1, "LINEAR")
m_b.key_offset(60, 30, 4, "LINEAR")
m_c = mask.add_mask(L14, "ellipse", rect=(cx14 + 120, cy14 + 60, 100, 100), mode="add", opacity=0.0)
m_c.key_opacity(0.0, 1, "LINEAR")
m_c.key_opacity(1.0, 4, "LINEAR")


def keyed(f):
    t = (f - 1) / 3
    a = ramp(sd_rect(*r_a), 4)
    b = ramp(sd_rect(*r_b, ox=60 * t, oy=30 * t), 0)
    c = t * ramp(sd_ellipse(cx14 + 120, cy14 + 60, 100, 100), 0)
    return fold([("intersect", a, 1.0), ("subtract", b, 1.0), ("add", c, 1.0)])


cases["keyed"] = (keyed, 2)
# 15: follow=True masks on a layer that moves right by 10 px / frame (masks ride along)
L15, cx15, cy15 = layer(15, "follow")
ra = (cx15 + 20, cy15 + 20, 130, 110)
rb = (cx15 + 60, cy15 + 50, 100, 100)
mask.add_mask(L15, "rect", rect=ra, follow=True)
mask.add_mask(L15, "rect", rect=rb, follow=True, mode="subtract", feather=8)
for f in (1, 4):
    core.key_position(L15, cx15 + 10 * (f - 1), cy15, f, "LINEAR")


def follow(f):
    d = 10 * (f - 1)
    k1 = ramp(sd_rect(*ra, ox=d), 0)
    k2 = ramp(sd_rect(*rb, ox=d), 8)
    lay = ((X >= cx15 + d) & (X < cx15 + d + CW) & (Y >= cy15) & (Y < cy15 + CH)).astype(float)
    return lay * fold([("intersect", k1, 1.0), ("subtract", k2, 1.0)])


cases["follow"] = (follow, 2)

# ------------------------------------------------------------------ structure / metadata checks
check(h12[1].mode == "exclude" and h12[1].node["k2d_mask_mode"] == "exclude", "alias 'difference' stored as mode 'exclude'")
check(h12[2].mode == "subtract" and h12[0].mode == "intersect", "mode stored on the nodes (k2d_mask_mode), default 'intersect'")
nodes = LAYERS["intersect_hard"].material.mat.node_tree.nodes
check(not any(n.get("k2d_mask_combine") for n in nodes), "intersect-only layer keeps the old alpha chain (no combine node)")
nodes = LAYERS["add_hard"].material.mat.node_tree.nodes
check(sum(1 for n in nodes if n.get("k2d_mask_combine")) == 1, "one combine node per layer (old one replaced)")
try:
    mask.add_mask(LAYERS["add_hard"], "rect", rect=(0, 0, 10, 10), mode="nope")
    check(False, "unknown mode raises")
except ValueError:
    check(True, "unknown mode raises")

# ------------------------------------------------------------------ render and compare
t0 = time.time()
paths = core.render(sc, [1, 2, 3, 4], OUT / "r")
print(f"rendered 4 frames {W}x{H} in {time.time() - t0:.1f}s")
frames = {f: core._pixels(p) for f, p in zip((1, 2, 3, 4), paths)}
worst = {}
for f in (1, 2, 3, 4):
    for name, (fn, tol) in cases.items():
        cx, cy = cells[name]
        a = fn(f)
        exp = BG + (FG - BG) * a[..., None]
        sl = (slice(cy, cy + CH), slice(cx, cx + CW))
        got = frames[f][sl]
        worst.setdefault(name, []).append(np.abs(got - exp[sl]).max())
for name, (fn, tol) in cases.items():
    w = worst[name]
    check(max(w) <= tol + 1e-9, f"{name}: max |render - model| per frame {['%.0f' % e for e in w]} (tol {tol})")

# the modes must actually differ from each other (guards against a model/render that both ignore the mode)
def cell(name, f=1):
    cx, cy = cells[name]
    return frames[f][cy:cy + CH, cx:cx + CW]


check(np.abs(cell("order_add_then_subtract") - cell("order_subtract_then_add")).max() > 40,
      "add-then-subtract differs from subtract-then-add (order matters)")
check(len({cell(f"{m}_hard").tobytes() for m in ("add", "subtract", "intersect", "exclude")}) == 4, "four modes render four different pictures")

blend = OUT / "mask_ops.blend"
core.save(blend)
print("saved", blend, f"{blend.stat().st_size / 1e6:.2f} MB")
print(f"PASS {NPASS[0]}  FAIL {len(FAIL)}")
print("FAILED:" if FAIL else "ALL PASSED", FAIL if FAIL else "")
sys.exit(1 if FAIL else 0)
