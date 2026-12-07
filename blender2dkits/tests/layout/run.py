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
