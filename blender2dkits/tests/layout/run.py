"""blender2dkits.layout tests: Grid math, procedural grids/frames/brackets/rulers/barcodes/callouts, key_reveal, save/reopen.

Run: python blender2dkits/tools/run.py blender2dkits/tests/layout/run.py
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
HERE = Path(__file__).resolve().parent

import bpy
import numpy as np
from blender2dkits import bake, core, layout, readback

try:
    from blender2dkits.tools.run import python_exe
    PY = python_exe()
except Exception:                                           # noqa: BLE001
    PY = shutil.which("python") or shutil.which("python3") or "python"

OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
bake.set_cache_dir(OUT / "cache")

W, H, FPS = 240, 180, 30
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def render_one(tag, build_fn, width=W, height=H, frames=(1,)):
    sc = core.new_scene(tag, min(frames), max(frames), width=width, height=height, fps=FPS)
    core.color_layer("bg", (0, 0, width, height), "#000000", z=0)
    build_fn(sc)
    paths = core.render(sc, list(frames), OUT / tag)
    return sc, {f: core.pixels(p)[..., 0].astype(float) for f, p in zip(frames, paths)}


# ---------------------------------------------------------------- 1. Grid math
print("== Grid")
g = layout.Grid((20, 10, 220, 170), cols=4, rows=3, gutter=(12, 10), margin=(10, 5, 10, 5))
# inner: (30, 15, 200, 160); cell_w = (200 - 36)/4 = 41.0; cell_h = (160 - 20)/3 = 140/3
check(abs(g.cell_w - 41.0) < 1e-9 and abs(g.cell_h - 140.0 / 3.0) < 1e-9,
      f"Grid cell size with gutter+margin: {g.cell_w} x {g.cell_h:.4f}")
c0 = g.cell(0, 0)
c12 = g.cell(1, 0, colspan=2)
check(abs(c0[0] - 30.0) < 1e-9 and abs(c0[1] - 15.0) < 1e-9 and abs(c0[2] - 41.0) < 1e-9, f"cell(0,0): {c0}")
check(abs(c12[0] - 83.0) < 1e-9 and abs(c12[2] - 94.0) < 1e-9, f"colspan=2 width includes 1 gutter (got {c12})")
check(g.point(4, 3) == (230.0, 175.0), f"outer bottom-right point(cols, rows): {g.point(4, 3)}")
ctr = g.point(2, 1, "center")
c21 = g.cell(2, 1)
check(abs(ctr[0] - (c21[0] + c21[2] * 0.5)) < 1e-9 and abs(ctr[1] - (c21[1] + c21[3] * 0.5)) < 1e-9,
      f"cell center anchor: {ctr}")
sg = g.subgrid(1, 1, colspan=2, rows=2, cols=3, gutter=2.0)
check(abs(sg.rect[0] - g.cell(1, 1, colspan=2)[0]) < 1e-9 and abs(sg.rect[2] - 94.0) < 1e-9 and sg.cols == 3,
      f"subgrid spans parent cell cleanly: {sg.rect}")

bad_grid = False
try:
    g.cell(3, 0, colspan=2)
except IndexError:
    bad_grid = True
check(bad_grid, "Grid.cell rejects out-of-range colspan with IndexError")


# ---------------------------------------------------------------- 2. grid_layer
print("== grid_layer")
_, px_gl = render_one("grid_lines", lambda sc: layout.grid_layer(
    "gl", (20, 20, 200, 120), cols=4, rows=3, style="lines", color="#ffffff", line_width=2.0, border=False, z=2))
img = px_gl[1]
# Interior vertical lines at x = 20 + 50, 120, 170 -> x = 70, 120, 170; horizontal at y = 20 + 40, 100 -> 60, 100
check(img[80, 70] > 240 and img[80, 120] > 240 and img[80, 170] > 240
      and img[60, 95] > 240 and img[100, 95] > 240,
      f"grid_lines interior cols/rows lit ({img[80, 70]:.0f}, {img[60, 95]:.0f})")
check(img[80, 95] == 0 and img[80, 20] == 0 and img[80, 220] == 0 and img[20, 95] == 0,
      f"grid_lines cell center & border=False outer edges empty ({img[80, 95]:.0f}, {img[80, 20]:.0f})")

_, px_gb = render_one("grid_border", lambda sc: layout.grid_layer(
    "gb", (20, 20, 200, 120), cols=4, rows=3, style="lines", color="#ffffff", line_width=2.0, border=True, z=2))
img_b = px_gb[1]
check(img_b[80, 20] > 240 and img_b[80, 220] > 240 and img_b[20, 95] > 240 and img_b[140, 95] > 240,
      f"grid_lines border=True draws all 4 outer edges ({img_b[80, 20]:.0f}, {img_b[140, 95]:.0f})")

_, px_ch = render_one("grid_cross", lambda sc: layout.grid_layer(
    "gc", (20, 20, 180, 120), cols=3, rows=2, style="crosshairs", color="#ffffff", line_width=2.0, cross_size=12.0, z=2))
img_c = px_ch[1]
# 3x2 lattice centers inside (20, 20, 180, 120): cell_w=60, cell_h=60 -> x in {50, 110, 170}, y in {50, 110}
cross_ok = all(img_c[cy, cx] > 240 and img_c[cy, cx + 4] > 240 and img_c[cy + 4, cx] > 240 and img_c[cy + 15, cx + 15] == 0
               for cx in (50, 110, 170) for cy in (50, 110))
check(cross_ok, "grid crosshairs builds 3x2 lattice at exact cell centers with 12px cross spans")

_, px_dot = render_one("grid_dots", lambda sc: layout.grid_layer(
    "gd", (20, 20, 180, 120), cols=3, rows=2, style="dots", color="#ffffff", dot_radius=4.0,
    fade_x=(0.2, 1.0), fade_y=(1.0, 0.5), z=2))
img_d = px_dot[1]
# Center at (50, 50): x/w = 30/180 -> fade_x ~ 0.2 + 0.8*(30/180)=0.333, y/h = 30/120 -> fade_y ~ 1 - 0.5*0.25 = 0.875
# Center at (170, 50): x/w = 150/180 -> fade_x ~ 0.867, same y -> brighter than (50, 50); (50, 110) dimmer than (50, 50)
check(10 < img_d[50, 50] < img_d[50, 170] and img_d[110, 50] < img_d[50, 50] and img_d[50, 80] == 0,
      f"grid dots + fade_x/fade_y attenuate across columns and rows ({img_d[50, 50]:.0f}, {img_d[50, 170]:.0f}, {img_d[110, 50]:.0f})")


# ---------------------------------------------------------------- 3. frame_layer
print("== frame_layer")
_, px_f1 = render_one("frame_fill_trim", lambda sc: (
    layout.frame_layer("f_quarter", (20, 20, 80, 80), stroke="#ffffff", line_width=4.0, fill=None, trim=0.25, z=2),
    layout.frame_layer("f_round", (120, 20, 80, 80), stroke="#ffffff", line_width=2.0, fill="#404040", corner_radius=14.0, trim=1.0, z=2),
))
f1 = px_f1[1]
# Quarter trim of 80x80 at (20,20): top edge (y=20, x=30..90) lit; right edge middle (y=60, x=100), bottom, left middle = 0
check(f1[20, 60] > 240 and f1[60, 100] == 0 and f1[100, 60] == 0 and f1[60, 20] == 0,
      f"frame trim=0.25 draws only top edge ({f1[20, 60]:.0f}, right={f1[60, 100]:.0f})")
# Rounded frame at (120,20,80,80) r=14: interior filled ~0x40 (64), outer sharp corner (121, 21) cropped by radius = 0, edge lit
check(58 <= f1[60, 160] <= 70 and f1[21, 121] == 0 and f1[20, 160] > 240,
      f"frame corner_radius=14 + fill draws rounded corners and fill ({f1[60, 160]:.0f}, corner={f1[21, 121]:.0f}, edge={f1[20, 160]:.0f})")

_, px_f0 = render_one("frame_zero", lambda sc: layout.frame_layer("f0", (20, 20, 80, 80), stroke="#ffffff", trim=0.0, z=2))
check(px_f0[1].max() == 0, f"frame trim=0.0 produces zero pixels (max {px_f0[1].max():.0f})")


# ---------------------------------------------------------------- 4. bracket_layer
print("== bracket_layer")
_, px_br = render_one("brackets", lambda sc: (
    layout.bracket_layer("br_full", (20, 20, 80, 80), color="#ffffff", line_width=2.0, arm_len=16.0, trim=1.0, z=2),
    layout.bracket_layer("br_half", (120, 20, 80, 80), color="#ffffff", line_width=2.0, arm_len=20.0, trim=0.5, z=2),
))
br = px_br[1]
check(br[20, 20] > 240 and br[20, 32] > 240 and br[32, 20] > 240 and br[20, 60] == 0 and br[60, 60] == 0,
      f"bracket_layer draws 4 corners with arm_len=16, leaves edge middles empty ({br[20, 32]:.0f}, mid={br[20, 60]:.0f})")
check(br[20, 125] > 240 and br[20, 136] == 0,
      f"bracket trim=0.5 reaches <= 10px from corner ({br[20, 125]:.0f}, 16px={br[20, 136]:.0f})")


# ---------------------------------------------------------------- 5. ruler_layer
print("== ruler_layer")
_, px_ru = render_one("rulers", lambda sc: (
    layout.ruler_layer("r_horiz", (20, 40), (220, 40), major_step=50.0, minor_div=5, major_len=16.0, minor_len=8.0,
                       side=1, color="#ffffff", line_width=2.0, z=2),
    layout.ruler_layer("r_up", (20, 100), (220, 100), major_step=50.0, minor_div=5, major_len=14.0, minor_len=6.0,
                       side=-1, color="#ffffff", line_width=2.0, z=2),
    layout.ruler_layer("r_diag", (30, 120), (200, 165), major_step=40.0, minor_div=4, major_len=12.0, minor_len=6.0,
                       side=1, color="#ffffff", line_width=2.0, reveal=0.6, z=2),
))
ru = px_ru[1]
# Horizontal side=1 at y=40: major ticks at x=20, 70, 120, 170, 220 down to y=56; minor ticks at x=30, 40, ... down to y=48
check(ru[40, 95] > 240 and ru[53, 70] > 240 and ru[53, 80] == 0 and ru[45, 80] > 240 and ru[45, 75] == 0,
      f"ruler major/minor ticks exact (major@53={ru[53, 70]:.0f}, minor@53={ru[53, 80]:.0f}, minor@45={ru[45, 80]:.0f})")
# side=-1 at y=100 flips ticks upward to y=86..100
check(ru[90, 70] > 240 and ru[106, 70] == 0, f"ruler side=-1 flips ticks upward ({ru[90, 70]:.0f}, below={ru[106, 70]:.0f})")
# Diagonal reveal=0.6 stops before endpoint (200, 165) while drawing start (30, 120)
check(ru[120, 32] > 200 and ru[165, 198] == 0, f"diagonal ruler reveal=0.6 drawn near start, empty at end ({ru[120, 32]:.0f}, {ru[165, 198]:.0f})")


# ---------------------------------------------------------------- 6. barcode_layer
print("== barcode_layer")
_, px_bc1 = render_one("barcode_a", lambda sc: (
    layout.barcode_layer("bh", (20, 20, 180, 40), orientation="horizontal", count=36, seed=7, color="#ffffff", z=2),
    layout.barcode_layer("bv", (20, 80, 40, 80), orientation="vertical", count=16, seed=3, color="#ffffff", reveal=0.5, z=2),
))
_, px_bc2 = render_one("barcode_b", lambda sc: (
    layout.barcode_layer("bh2", (20, 20, 180, 40), orientation="horizontal", count=36, seed=7, color="#ffffff", z=2),
    layout.barcode_layer("bv2", (20, 80, 40, 80), orientation="vertical", count=16, seed=99, color="#ffffff", reveal=0.5, z=2),
))
bc1, bc2 = px_bc1[1], px_bc2[1]
check(float(np.abs(bc1[20:60, 20:200] - bc2[20:60, 20:200]).max()) == 0, "barcode deterministic for identical seed")
check(bc1[25:55, 20:200].min() == 0 and bc1[25:55, 20:200].max() > 240, "horizontal barcode has crisp dark/light vertical bars")
check(bc1[80:115, 20:60].max() > 240 and bc1[130:160, 20:60].max() == 0, "vertical barcode reveal=0.5 covers top half only")
check(float(np.abs(bc1[80:120, 20:60] - bc2[80:120, 20:60]).max()) > 50, "different barcode seed changes pattern")


# ---------------------------------------------------------------- 7. callout_layer
print("== callout_layer")
_, px_co = render_one("callout", lambda sc: (
    layout.callout_layer("c_half", (40, 50), (90, 50), (140, 110), color="#ffffff", line_width=2.0,
                         dot_radius=4.0, ring=True, trim=0.5, z=2),
    layout.callout_layer("c_zero", (180, 50), (200, 50), (220, 90), color="#ffffff", trim=0.0, z=2),
))
co = px_co[1]
check(co[50, 40] > 240 and co[50, 48] > 200 and co[50, 65] > 200 and co[110, 140] == 0,
      f"callout trim=0.5 draws dot, outer ring, elbow start, leaves end unreached ({co[50, 40]:.0f}, {co[50, 48]:.0f}, end={co[110, 140]:.0f})")
check(co[40:100, 170:230].max() == 0, f"callout trim=0.0 produces zero pixels ({co[40:100, 170:230].max():.0f})")


# ---------------------------------------------------------------- 7b. new parameters: default ink, reveal_from, trim_from, callout options
print("== new layout parameters")


def render_rgb(tag, build_fn, width=W, height=H):
    sc = core.new_scene(tag, 1, 1, width=width, height=height, fps=FPS)
    core.color_layer("bg", (0, 0, width, height), "#000000", z=0)
    build_fn(sc)
    return core.pixels(core.render(sc, [1], OUT / tag)[0]).astype(float)


def hexrgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


INK_RGB, GRID_RGB = hexrgb(layout.DEFAULT_INK), hexrgb(layout.DEFAULT_GRID)
check(layout.DEFAULT_INK == "#1F242F" and layout.DEFAULT_GRID == "#999999", "DEFAULT_INK / DEFAULT_GRID keep the old colours")
pieces = {
    "frame": lambda sc: layout.frame_layer("d_frame", (20, 20, 100, 80), line_width=4.0, z=2),
    "bracket": lambda sc: layout.bracket_layer("d_bracket", (20, 20, 100, 80), line_width=4.0, arm_len=30, z=2),
    "ruler": lambda sc: layout.ruler_layer("d_ruler", (20, 100), (220, 100), major_step=40, line_width=4.0, z=2),
    "barcode": lambda sc: layout.barcode_layer("d_barcode", (20, 20, 200, 60), count=12, duty=0.7, z=2),
    "callout": lambda sc: layout.callout_layer("d_callout", (40, 50), (90, 50), (140, 110), line_width=4.0, dot_radius=6, z=2),
}
for nm, fn in pieces.items():
    img = render_rgb("def_" + nm, fn)
    flat = img.reshape(-1, 3)
    top = flat[np.argmax(flat.sum(axis=1))]
    check(np.abs(top - INK_RGB).max() <= 1.5, f"{nm} without color: the brightest pixel is DEFAULT_INK {INK_RGB} (got {top})")
img = render_rgb("def_grid", lambda sc: layout.grid_layer("d_grid", (20, 20, 200, 140), cols=2, rows=2, line_width=6.0, z=2))
check(np.abs(img.reshape(-1, 3).max(axis=0) - GRID_RGB).max() <= 1.5, f"grid without color: DEFAULT_GRID {GRID_RGB}")
layout.DEFAULT_INK = "#ff0000"
try:
    img = render_rgb("def_ink_changed", pieces["frame"])
finally:
    layout.DEFAULT_INK = "#1F242F"
check(np.abs(img.reshape(-1, 3).max(axis=0) - np.array([255, 0, 0])).max() <= 1.5, "assigning layout.DEFAULT_INK changes the default for pieces built after it")
img = render_rgb("def_frame_explicit", lambda sc: layout.frame_layer("e_frame", (20, 20, 100, 80), stroke="#336699", line_width=4.0, z=2))
check(np.abs(img.reshape(-1, 3).max(axis=0) - hexrgb("#336699")).max() <= 1.5, "an explicit stroke / color still wins over the default")

# grid reveal_from: the swept half is the lit one
halves = {}
for side in ("left", "right", "top", "bottom"):
    img = render_rgb(f"gr_{side}", lambda sc, side=side: layout.grid_layer("g_" + side, (0, 0, W, H), cols=4, rows=4, color="#ffffff", line_width=4.0,
                                                                    border=True, reveal=0.5, reveal_from=side, z=2))[..., 0]
    halves[side] = (img[:, :W // 2 - 6].max(), img[:, W // 2 + 6:].max(), img[:H // 2 - 6].max(), img[H // 2 + 6:].max())
check(halves["left"][0] > 200 and halves["left"][1] == 0, f"grid reveal 0.5 from the left: left lit, right empty {halves['left'][:2]}")
check(halves["right"][1] > 200 and halves["right"][0] == 0, f"grid reveal 0.5 from the right: right lit, left empty {halves['right'][:2]}")
check(halves["top"][2] > 200 and halves["top"][3] == 0, f"grid reveal 0.5 from the top: top lit, bottom empty {halves['top'][2:]}")
check(halves["bottom"][3] > 200 and halves["bottom"][2] == 0, f"grid reveal 0.5 from the bottom: bottom lit, top empty {halves['bottom'][2:]}")
try:
    layout.grid_layer("bad_dir", (0, 0, 50, 50), reveal_from="diagonal")
    check(False, "grid reveal_from='diagonal' rejected")
except ValueError:
    check(True, "grid reveal_from='diagonal' rejected")

# frame draw-on start corner and direction (rect (40, 30, 160, 120), trim 0.25 = 140 px of the 560 px perimeter)
strips = lambda im: {"top": im[28:34, 60:180].mean(), "right": im[40:140, 196:202].mean(), "bottom": im[146:152, 60:180].mean(), "left": im[40:140, 38:44].mean()}
cases = {("top-left", True): {"top"}, ("bottom-right", True): {"bottom"}, ("top-left", False): {"left"},
         ("bottom-left", True): {"left"}, ("top-right", True): {"right"}, ("top-right", False): {"top"}}
for (start, cw), lit in cases.items():
    img = render_rgb(f"fr_{start}_{cw}", lambda sc, start=start, cw=cw: layout.frame_layer(
        "f_dir", (40, 30, 160, 120), stroke="#ffffff", line_width=4.0, trim=0.25, trim_from=start, clockwise=cw, z=2))[..., 0]
    st = strips(img)
    ok = all((st[k] > 100) == (k in lit) and (k in lit or st[k] < 5) for k in st)
    check(ok, f"frame trim 0.25 from {start}, {'clockwise' if cw else 'counter-clockwise'}: lit edge(s) {sorted(lit)} (strip means {({k: round(v) for k, v in st.items()})})")
try:
    layout.frame_layer("bad_corner", (0, 0, 50, 50), trim_from="middle")
    check(False, "frame trim_from='middle' rejected")
except ValueError:
    check(True, "frame trim_from='middle' rejected")
img = render_rgb("fr_full_dir", lambda sc: layout.frame_layer("f_full", (40, 30, 160, 120), stroke="#ffffff", line_width=4.0, trim=1.0, trim_from="bottom-left", clockwise=False, z=2))
check(all(v > 100 for v in strips(img[..., 0]).values()), "frame trim=1 is the full frame whatever the start / direction")

# ruler and barcode reveal_from='end'
for nm, mk in (("ruler", lambda e: layout.ruler_layer("r_end", (20, 100), (220, 100), major_step=20, minor_div=1, color="#ffffff", line_width=3.0, reveal=0.5, reveal_from=e, z=2)),
               ("barcode", lambda e: layout.barcode_layer("b_end", (20, 40, 200, 40), count=20, duty=0.8, color="#ffffff", reveal=0.5, reveal_from=e, z=2))):
    a = render_rgb(f"{nm}_start", lambda sc: mk("start"))[..., 0]
    b = render_rgb(f"{nm}_end", lambda sc: mk("end"))[..., 0]
    check(a[:, 20:114].max() > 200 and a[:, 126:222].max() == 0 and b[:, 126:222].max() > 200 and b[:, 20:114].max() == 0,
          f"{nm} reveal 0.5: from 'start' only the left half, from 'end' only the right half")
for bad in (lambda: layout.ruler_layer("x", (0, 0), (50, 0), reveal_from="left"), lambda: layout.barcode_layer("x", (0, 0, 50, 10), reveal_from="left")):
    try:
        bad()
        check(False, "reveal_from='left' rejected on ruler / barcode")
    except ValueError:
        check(True, "reveal_from='left' rejected on ruler / barcode")


# barcode width_range
def bar_widths(wr=None):
    args = (0, 0, 400, 20), "horizontal", 40, 5, 0.5, 0.25
    return np.array([r[2] for r in (layout._barcode_rects(*args, wr) if wr else layout._barcode_rects(*args))])


wide, even = bar_widths((0.25, 1.75)), bar_widths((0.99, 1.01))
check(even.std() / even.mean() < 0.02 < wide.std() / wide.mean(), f"barcode width_range: (0.99, 1.01) gives even bars (cv {even.std() / even.mean():.3f}), the default a spread (cv {wide.std() / wide.mean():.3f})")
check(np.allclose(wide, bar_widths()), "barcode width_range default (0.25, 1.75) = the old widths")
try:
    layout.barcode_layer("bad_wr", (0, 0, 50, 10), width_range=(2, 1))
    check(False, "barcode width_range (2, 1) rejected")
except ValueError:
    check(True, "barcode width_range (2, 1) rejected")
img = render_rgb("bc_even", lambda sc: layout.barcode_layer("b_even", (20, 40, 200, 40), count=10, duty=0.5, gap=0.0, width_range=(1.0, 1.0), color="#ffffff", z=2))[..., 0]
row = (img[60, 20:220] > 128).astype(int)
edges = np.flatnonzero(np.diff(np.r_[0, row, 0]))
runs = (edges[1::2] - edges[0::2]) if edges.size else np.array([0])
check(runs.size == 10 and runs.max() - runs.min() <= 1, f"barcode width_range=(1, 1), count 10: ten bars of equal width {runs.tolist()}")


# callout options
def callout_img(tag, **kw):
    return render_rgb(tag, lambda sc: layout.callout_layer("co_" + tag, (60, 90), (100, 50), (180, 50), color="#ffffff", line_width=3.0, dot_radius=5, z=2, **kw))


img = callout_img("colors", ring=True, dot_color="#ff0000", ring_color="#00ff00", ring_radius=14)
check(img[90, 60, 0] > 200 and img[90, 60, 1] < 30, f"callout dot_color: the dot is red {img[90, 60]}")
check(img[90, 74, 1] > 150 and img[90, 74, 0] < 60, f"callout ring_color / ring_radius=14: a green ring at 14 px {img[90, 74]}")
check(img[50, 140].min() > 200, f"callout colour still paints the leader white {img[50, 140]}")
base = callout_img("colors0", ring=True)
check(base[90, 60].min() > 200 and base[90, 70].min() > 100, f"callout without the new options: dot and ring in the one colour {base[90, 60]} {base[90, 70]}")
pop = callout_img("pop", trim=0.05, dot_color="#ff0000")[93, 57, 0]
fade = callout_img("fade", trim=0.05, appear="fade", dot_color="#ff0000")[93, 57, 0]
full = callout_img("full", trim=0.05, appear="pop", dot_color="#ff0000")[93, 57, 0]
check(100 <= pop <= 150 and 5 <= fade <= 22 and abs(full - pop) <= 1, f"callout appear: 'pop' = half-bright dot at trim 0.05 ({pop:.0f}), 'fade' follows trim ({fade:.0f})")
check(callout_img("fade0", trim=0.0, appear="fade")[40:100, 40:100].max() == 0, "callout appear='fade' at trim 0 draws nothing")
caps = {}
for cap in ("butt", "round", "square"):
    im = render_rgb("cap_" + cap, lambda sc, cap=cap: layout.callout_layer("co_cap", (40, 90), (60, 90), (150, 90), color="#ffffff", line_width=16.0, dot_radius=0, ring=False, linecap=cap, z=2))[..., 0]
    caps[cap] = (im[90, 154], im[84, 156])                    # on the axis just past the end / near the cap corner
check(caps["butt"][0] < 20 and caps["round"][0] > 150 and caps["square"][1] > 150 and caps["round"][1] < 80,
      f"callout linecap: butt ends at the point {caps['butt']}, round bulges {caps['round']}, square keeps its corner {caps['square']}")
for bad in ({"linecap": "arrow"}, {"appear": "grow"}):
    try:
        layout.callout_layer("bad", (0, 0), (10, 0), (20, 0), **bad)
        check(False, f"callout {bad} rejected")
    except ValueError:
        check(True, f"callout {bad} rejected")


# ---------------------------------------------------------------- 8. key_reveal + parent + readback + save/reopen
print("== key_reveal, parent, readback, save/reopen")
sc = core.new_scene("persist", 1, 5, width=W, height=H, fps=FPS)
core.color_layer("bg", (0, 0, W, H), "#000000", z=0)
g_seed = layout.grid_layer("g_seed", (20, 20, 200, 140), cols=4, rows=2, color="#ffffff", line_width=2.0, reveal=0.0, z=1)
root_g = core.group("hud_group", [g_seed], z=1)
g_grid = layout.grid_layer("g_grid", (40, 30, 160, 120), cols=2, rows=2, style="crosshairs", color="#ffffff",
                           reveal=0.0, parent=root_g, z=1)
g_frame = layout.frame_layer("g_frame", (20, 20, 100, 60), stroke="#ffffff", line_width=2.0, trim=0.0, parent=root_g, z=2)
g_bar = layout.barcode_layer("g_bar", (20, 100, 120, 24), count=24, seed=11, color="#ffffff", reveal=0.0, parent=root_g, z=2)
g_call = layout.callout_layer("g_call", (140, 120), (170, 90), (210, 90), color="#ffffff", trim=0.0, parent=root_g, z=3)

for lay in (g_seed, g_grid, g_frame, g_bar, g_call):
    layout.key_reveal(lay, 0.0, 1, curve="linear")
    layout.key_reveal(lay, 1.0, 5)

FR = [1, 3, 5]
orig = {f: core.pixels(p)[..., 0].astype(float) for f, p in zip(FR, core.render(sc, FR, OUT / "persist"))}
check(orig[1].max() == 0 and orig[5].max() > 240 and orig[5].mean() > orig[3].mean() > orig[1].mean(),
      f"key_reveal animates smoothly from 0 -> mid -> 1 (means {[round(orig[f].mean(), 2) for f in FR]})")

desc = json.loads(json.dumps(readback.describe(sc), sort_keys=True))
hud_row = [r for r in desc if r["name"] == "hud_group"][0]
member_names = {m["name"] for m in hud_row.get("members", [])}
check({"g_grid", "g_frame", "g_bar", "g_call"}.issubset(member_names),
      f"parent=core.Group attaches layout children + callout group into readback members ({sorted(member_names)})")

blend = OUT / "persist.blend"
core.save(blend)
RE = OUT / "persist_reopen"
cmd = [PY, str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend),
       str(HERE / "reopen.py"), "--", str(RE)] + [str(f) for f in FR]
res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(res.returncode == 0, f"fresh Blender reopen exit code {res.returncode}"
      + ("" if res.returncode == 0 else "\n" + (res.stdout or "")[-900:] + (res.stderr or "")[-400:]))
if res.returncode == 0:
    diffs = [float(np.abs(core.pixels(RE / f"F{f:04d}.png")[..., 0].astype(float) - orig[f]).max()) for f in FR]
    check(max(diffs) == 0, f"reopened frames identical to original render (max diff {diffs})")
    check(json.loads((RE / "describe.json").read_text(encoding="utf-8")) == desc,
          "readback.describe identical after reopen")

print()
print(f"{len(FAIL)} FAIL" if FAIL else "ALL PASS")
sys.exit(1 if FAIL else 0)
