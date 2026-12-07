"""blender2dkits pixelate test: per-layer / per-group `pixelate=` vs a numpy reference.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/pixelate/run.py

Definition under test: the frame is cut into cx x cy px cells from its top-left corner; each cell becomes the mean of its
premultiplied RGBA (cells cut by the right / bottom frame edge average what is inside). The pixelated layer is then
alpha-composited over an opaque backdrop, so the expected pixel is  Pavg + backdrop * (1 - Aavg)  (all 0..1).
Frame 200 x 151 (not a multiple of 3, 4, 5, 7 or 16, so edge cells are partial in both axes). Tolerance 1 code value.
"""
import os
import shutil
import struct
import sys
import zlib
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import core

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
W, H = 200, 151


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def write_png_rgba(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


# ---------------------------------------------------------------- sources
rng = np.random.default_rng(7)
yy, xx = np.mgrid[0:H, 0:W]
src = np.zeros((H, W, 4), np.uint8)
src[..., 0] = (xx * 255 // (W - 1))
src[..., 1] = (yy * 255 // (H - 1))
src[..., 2] = np.clip(128 + 100 * np.sin(xx / 7.0) * np.cos(yy / 5.0) + rng.integers(-27, 28, (H, W)), 0, 255)
alpha = 255 * (0.25 + 0.75 * (xx / (W - 1)))                 # horizontal alpha ramp
alpha = np.where((xx // 20 + yy // 20) % 5 == 0, 0, alpha)   # transparent tiles
alpha = np.where((xx // 20 + yy // 20) % 5 == 1, 255, alpha)   # opaque tiles
src[..., 3] = np.clip(alpha + rng.integers(-10, 11, (H, W)), 0, 255).astype(np.uint8)
src[src[..., 3] == 0, :3] = 0
back = np.zeros((H, W, 4), np.uint8)
back[..., 0] = 40 + (yy * 150 // (H - 1))
back[..., 1] = 200 - (xx * 120 // (W - 1))
back[..., 2] = 90
back[..., 3] = 255
opaque = src.copy()
opaque[..., 3] = 255
write_png_rgba(OUT / "src.png", src)
write_png_rgba(OUT / "back.png", back)
write_png_rgba(OUT / "opaque.png", opaque)


# ---------------------------------------------------------------- numpy reference
def premult(a):
    f = a.astype(float) / 255
    return np.concatenate([f[..., :3] * f[..., 3:], f[..., 3:]], axis=-1)


def pixelate_np(p, cx, cy):
    """Mean of premultiplied RGBA per cx x cy cell, grid from the top-left, partial cells at the right / bottom."""
    out = np.empty_like(p)
    for y in range(0, p.shape[0], cy):
        for x in range(0, p.shape[1], cx):
            out[y:y + cy, x:x + cx] = p[y:y + cy, x:x + cx].mean(axis=(0, 1))
    return out


def over(p, backdrop_rgb):
    return (p[..., :3] + backdrop_rgb * (1 - p[..., 3:])) * 255


BD = back[..., :3].astype(float) / 255
STRAIGHT = src


def new(name, **kw):
    sc = core.new_scene(name, 1, 1, width=W, height=H)
    core.image_layer("back", OUT / "back.png", (0, 0, W, H), z=1, interpolation="Closest")
    return sc


def render_px(tag):
    core.render(bpy.context.scene, [1], OUT / tag)
    return core._pixels(OUT / tag / "F0001.png")


def cmp(got, exp, label, tol=1.0):
    err = np.abs(got - exp)
    w = float(err.max())
    where = ""
    if w > tol + 1e-6:
        y, x = np.unravel_index(err.max(-1).argmax(), err.shape[:2])
        where = f" at row {y} col {x}: got {got[y, x]} want {np.round(exp[y, x], 2)}"
    check(w <= tol + 1e-6, f"{label}: max err {w:.3f} (mean {float(err.mean()):.4f}){where}")
    return w


# ---------------------------------------------------------------- API
check(core._norm_pixelate(None) is None and core._norm_pixelate(1) is None and core._norm_pixelate((1, 1)) is None,
      "pixelate None / 1 / (1, 1) mean off")
check(core._norm_pixelate(4) == (4, 4) and core._norm_pixelate((7, 3)) == (7, 3) and core._norm_pixelate(4.0) == (4, 4),
      "pixelate number -> (c, c), pair kept")
for bad in (0, 0.5, 2.5, (1, 2, 3), -4, float("nan"), "x"):
    try:
        core._norm_pixelate(bad)
        check(False, f"pixelate={bad!r} is rejected")
    except (ValueError, TypeError):
        check(True, f"pixelate={bad!r} is rejected")

# ---------------------------------------------------------------- one layer, several cell sizes
worst = 0.0
for cell in (1, 4, (7, 3), (3, 7), 16, 5):
    cx, cy = (cell, cell) if isinstance(cell, int) else cell
    sc = new("px")
    L = core.image_layer("src", OUT / "src.png", (0, 0, W, H), z=2, interpolation="Closest", pixelate=cell)
    check(core.layer_pixelate(L) == (None if cell == 1 else (cx, cy)), f"layer_pixelate({cell}) = {core.layer_pixelate(L)}")
    got = render_px(f"cell_{cx}x{cy}")
    exp = over(pixelate_np(premult(STRAIGHT), cx, cy), BD)
    worst = max(worst, cmp(got, exp, f"layer pixelate {cx}x{cy}"))
    nodes = {n.bl_idname for n in core.comp_tree(sc).nodes}
    if cell == 1:
        check("CompositorNodePixelate" not in nodes and "CompositorNodeFlip" not in nodes, "cell 1 adds no nodes")
    elif cx == cy:
        check("CompositorNodePixelate" in nodes, f"square cell {cx} uses the Pixelate node")
    else:
        check("CompositorNodePixelate" not in nodes and "CompositorNodeDisplace" in nodes,
              f"cell {cx}x{cy} uses the general network")

# the general network also does square cells (checked against the same reference)
core._PIXELATE_FORCE_GENERAL = True
for cell in (4, 16, 5):
    sc = new("pxg")
    core.image_layer("src", OUT / "src.png", (0, 0, W, H), z=2, interpolation="Closest", pixelate=cell)
    got = render_px(f"general_{cell}")
    worst = max(worst, cmp(got, over(pixelate_np(premult(STRAIGHT), cell, cell), BD), f"general network, square {cell}"))
core._PIXELATE_FORCE_GENERAL = False
# a large anisotropic cell (log-doubling over several bits)
sc = new("pxbig")
core.image_layer("src", OUT / "src.png", (0, 0, W, H), z=2, interpolation="Closest", pixelate=(37, 23))
worst = max(worst, cmp(render_px("cell_37x23"), over(pixelate_np(premult(STRAIGHT), 37, 23), BD), "layer pixelate 37x23"))
# exact multiples of the cell size (33 mod 33 ...) and several bit patterns: guards the GPU Math MODULO rounding trap
for cell in ((33, 1), (1, 33), (33, 17), (13, 29), (66, 11), (2, 2)):
    sc = new("pxmul")
    core._PIXELATE_FORCE_GENERAL = True
    core.image_layer("src", OUT / "src.png", (0, 0, W, H), z=2, interpolation="Closest", pixelate=cell)
    worst = max(worst, cmp(render_px(f"mul_{cell[0]}x{cell[1]}"), over(pixelate_np(premult(STRAIGHT), *cell), BD),
                           f"general network {cell[0]}x{cell[1]}"))
    core._PIXELATE_FORCE_GENERAL = False
print(f"worst single-layer error: {worst:.3f}")

# ---------------------------------------------------------------- set_pixelate / clear
sc = new("pxset")
L = core.image_layer("src", OUT / "src.png", (0, 0, W, H), z=2, interpolation="Closest")
core.set_pixelate(L, (6, 6))
check(list(bpy.data.objects["src"]["k2d_pixelate"]) == [6, 6], "k2d_pixelate custom property stored")
cmp(render_px("set6"), over(pixelate_np(premult(STRAIGHT), 6, 6), BD), "set_pixelate(6)")
core.set_pixelate(L, None)
check("k2d_pixelate" not in bpy.data.objects["src"], "set_pixelate(None) removes the property")
cmp(render_px("clear"), over(premult(STRAIGHT), BD), "after clearing: unchanged layer")

# ---------------------------------------------------------------- group with pixelate
sc = new("pxgroup")
a = core.image_layer("src", OUT / "src.png", (0, 0, W, H), z=2, interpolation="Closest")
col = (0.9, 0.2, 0.1)
b = core.color_layer("rect", (30, 20, 120, 90), col, z=3, opacity=0.5)
core.group("G", [a, b], z=2, pixelate=(5, 9))
pg = premult(STRAIGHT)
rect = np.zeros((H, W, 4))
rect[20:110, 30:150, :3] = np.array(col) * 0.5
rect[20:110, 30:150, 3] = 0.5
comp = rect + pg * (1 - rect[..., 3:])                      # members composited on transparent, premultiplied
cmp(render_px("group"), over(pixelate_np(comp, 5, 9), BD), "group pixelate 5x9 (two members, composite then pixelate)")

# ---------------------------------------------------------------- order: blur, then pixelate
sc = new("pxorder")
core.image_layer("src", OUT / "opaque.png", (0, 0, W, H), z=2, interpolation="Closest", blur=3)
blur_only = render_px("blur_only")
sc = new("pxorder2")
core.image_layer("src", OUT / "opaque.png", (0, 0, W, H), z=2, interpolation="Closest", blur=3, pixelate=8)
got = render_px("blur_then_pix")
exp = pixelate_np(blur_only, 8, 8)           # opaque layer: the premultiplied mean = mean of the blurred picture
cmp(got, exp, "blur=3 + pixelate=8 equals pixelate(blurred picture)")
spread = 0.0
for y in range(0, H, 8):
    for x in range(0, W, 8):
        spread = max(spread, float(np.ptp(got[y:y + 8, x:x + 8].reshape(-1, 3), axis=0).max()))
check(spread <= 1.0, f"every cell is flat after blur + pixelate (max spread inside a cell {spread:.1f})")
check(float(np.abs(got - blur_only).max()) > 10, "pixelate changed the blurred picture (order is observable)")

# ---------------------------------------------------------------- interaction with blend / opacity (pixelate comes first)
sc = new("pxblend")
core.image_layer("src", OUT / "src.png", (0, 0, W, H), z=2, interpolation="Closest", pixelate=4, blend="multiply",
                 opacity=0.7)
p = pixelate_np(premult(STRAIGHT), 4, 4)
cs = np.where(p[..., 3:] > 0, p[..., :3] / np.maximum(p[..., 3:], 1e-9), 0)      # straight colour of the pixelated pass
a_eff = p[..., 3:] * 0.7
exp = (BD * (1 - a_eff) + BD * cs * a_eff) * 255
cmp(render_px("blend"), exp, "pixelate=4 then multiply at opacity 0.7 (pixelate before blend)", tol=1.5)

# ---------------------------------------------------------------- other layer kinds take pixelate=
sc = new("pxkinds")
core.color_layer("c", (10, 10, 50, 50), "#ff8000", z=2, pixelate=8)
core.gradient_layer("g", (70, 10, 50, 50), [(0, "#000000", 1), (1, "#ffffff", 1)], endpoints=(0, 0, 50, 0), z=3, pixelate=(4, 8))
core.poly_layer("p", [(10, 80), (60, 80), (35, 140)], "#00ff80", z=4, pixelate=6)
core.ring_layer("r", 150, 100, 30, 6, "#ffffff", z=5, pixelate=3)
core.line_layer("l", (100, 70), (190, 140), 4, "#ff0000", z=6, pixelate=(5, 2))
got = {o.name: core.layer_pixelate(o) for o in bpy.data.objects if "k2d_z" in o and o.name != "back"}
check(got == {"c": (8, 8), "g": (4, 8), "p": (6, 6), "r": (3, 3), "l": (5, 2)}, f"color/gradient/poly/ring/line layers: {got}")
render_px("kinds")

print(f"{len(FAIL)} FAIL")
print("FAIL" if FAIL else "PASS")
sys.exit(1 if FAIL else 0)
