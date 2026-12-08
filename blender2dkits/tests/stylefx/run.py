"""blender2dkits stylefx test: find_edges, roughen_edges, simple_choker, bevel_alpha, inner_shadow, twirl, offset, lens_blur,
tilt_shift. Light suite (1-3 defining checks per effect, one keyed-parameter check, one save + reopen check).

Run from the package folder:  python tools/run.py tests/stylefx/run.py

Frames are 256 x 160 rendered over black (the PNG has no alpha), so a white layer reads its alpha as R / 255. A COORDINATE
image (R = x, G = y code values) shows where a warp sampled. References are closed-form numpy (Gaussian = erf / a sampled
kernel, bilinear sampling).
"""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy  # noqa: F401
import numpy as np
from blender2dkits import core, fx, readback, stylefx  # noqa: F401  (importing stylefx registers the effects)
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
W, H, FPS = 256, 160, 30
STATS = {}
RECT = (64, 40, 128, 80)                      # x, y, w, h of the test rectangle
X0, Y0, X1, Y1 = 64, 40, 192, 120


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


yy, xx = np.mgrid[0:H, 0:W]
coord = np.zeros((H, W, 4), np.uint8)
coord[..., 0], coord[..., 1], coord[..., 2], coord[..., 3] = xx, yy, 100, 255
write_png_rgba(OUT / "coord.png", coord)
halves = np.zeros((H, W, 4), np.uint8)
halves[:, :128, :3] = (200, 60, 30)
halves[:, 128:, :3] = (40, 120, 220)
halves[..., 3] = 255
write_png_rgba(OUT / "halves.png", halves)
chk = ((xx // 6 + yy // 6) % 2).astype(np.uint8)
tex = np.zeros((H, W, 4), np.uint8)
tex[..., 0], tex[..., 1], tex[..., 2], tex[..., 3] = 40 + 180 * chk, 200 - 120 * chk, 90, 255
write_png_rgba(OUT / "tex.png", tex)
XC, YC = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)


def scene(effects, tag, src=None, color=(1, 1, 1, 1), frames=1, group=False):
    sc = core.new_scene(tag, 1, frames, width=W, height=H, fps=FPS)
    if src is None:
        L = core.color_layer("L", RECT, color, z=1, effects=None if group else effects)
    else:
        L = core.image_layer("L", OUT / src, (0, 0, W, H), z=1, interpolation="Closest", effects=None if group else effects)
    if group:
        core.group("G", [L], effects=effects)
    return sc, L


def render(sc, tag, frames=(1,)):
    paths = core.render(sc, list(frames), OUT / tag)
    out = {f: core.pixels(p) for f, p in zip(frames, paths)}
    return out[frames[0]] if len(frames) == 1 else out


def r1(effects, tag, **kw):
    sc, _ = scene(effects, tag, **kw)
    return render(sc, tag)


def gauss_blur(a, sigma):
    """Separable sampled Gaussian, zero outside (numpy reference)."""
    if sigma <= 0:
        return a.copy()
    rad = int(math.ceil(4 * sigma))
    k = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
    k /= k.sum()
    h, w = a.shape
    p = np.pad(a, ((0, 0), (rad, rad)))
    t = sum(k[i] * p[:, i:i + w] for i in range(2 * rad + 1))
    p = np.pad(t, ((rad, rad), (0, 0)))
    return sum(k[i] * p[i:i + h] for i in range(2 * rad + 1))


def bilinear(img, sx, sy):
    """img (H, W) sampled at screen position (sx, sy), bilinear, edge values repeated."""
    ix, iy = np.clip(sx - 0.5, 0, W - 1), np.clip(sy - 0.5, 0, H - 1)
    x0, y0 = np.minimum(np.floor(ix).astype(int), W - 2), np.minimum(np.floor(iy).astype(int), H - 2)
    fx_, fy_ = ix - x0, iy - y0
    return ((1 - fx_) * (1 - fy_) * img[y0, x0] + fx_ * (1 - fy_) * img[y0, x0 + 1]
            + (1 - fx_) * fy_ * img[y0 + 1, x0] + fx_ * fy_ * img[y0 + 1, x0 + 1])


ALPHA = np.zeros((H, W))
ALPHA[Y0:Y1, X0:X1] = 1.0
PLAIN = r1([], "plain")
check(float(np.abs(PLAIN[..., 0] - ALPHA * 255).max()) == 0, "baseline: the white test rectangle renders exactly")

# ---------------------------------------------------------------- find_edges
print("== find_edges")
src = halves[..., :3].astype(float)
r = r1([fx.find_edges()], "fe", src="halves.png")
e = 4.0 * np.abs(src[:, 128] - src[:, 127]) / 255.0              # Sobel response at columns 127 and 128 (kernel 1 2 1, centred diff)
ref = np.clip(1 - e, 0, 1) * 255
err = max(float(np.abs(r[8:-8, 127] - ref[8:-8]).max()), float(np.abs(r[8:-8, 128] - ref[8:-8]).max()))
flat = float(np.abs(r[8:-8, list(range(8, 120)) + list(range(136, 248))] - 255).max())
check(flat <= 0.5 and err <= 2.0, f"find_edges (invert 0): flat areas white (max diff {flat}), seam = 1 - 4|step| per channel "
      f"(max err {err:.2f} code values)")
r = r1([fx.find_edges(invert=True, blend=50)], "fe_inv", src="halves.png")
exp = 0.5 * np.clip(e, 0, 1) * 255 + 0.5 * src[:, 128]
err = float(np.abs(r[8:-8, 128] - exp[8:-8]).max())
flat = float(np.abs(r[8:-8, 20] - 0.5 * src[0, 20]).max())
check(err <= 2.0 and flat <= 1.0, f"find_edges invert 1, blend 50: flat = original / 2 (diff {flat:.2f}), seam = mean of edge and "
      f"original (err {err:.2f})")

# ---------------------------------------------------------------- simple_choker
print("== simple_choker")
for c in (3, -3):
    r = r1([fx.simple_choker(c)], f"ch_{c}")[..., 0]
    cols = np.nonzero(r[80] > 127)[0]
    rows = np.nonzero(r[:, 128] > 127)[0]
    got = (cols.min(), cols.max(), rows.min(), rows.max())
    want = (X0 + c, X1 - 1 - c, Y0 + c, Y1 - 1 - c)
    check(got == want and float(r[60:100, 100:156].min()) == 255, f"choke {c}: edges at {got} (want {want}), interior opaque")
r = r1([fx.simple_choker(1.5)], "ch_frac")[..., 0]
check(abs(r[80, X0 + 1] - 127.5) <= 2 and r[80, X0] == 0 and r[80, X0 + 2] == 255,
      f"choke 1.5: the edge pixel is half covered ({r[80, X0 + 1]:.0f}), one px fully removed")
col = (0.2, 0.6, 1.0, 1.0)
r = r1([fx.simple_choker(-2)], "ch_grow_col", color=col)
check(float(np.abs(r[80, X0 - 2] - np.array(col[:3]) * 255).max()) <= 1.0,
      f"choke -2 on a coloured layer: the grown rim keeps the layer colour {r[80, X0 - 2].tolist()}")

# ---------------------------------------------------------------- roughen_edges
print("== roughen_edges")
r = r1([fx.roughen_edges(8, 2, 60, 3, 20)], "rough")[..., 0]
inner = float(r[Y0 + 10:Y1 - 10, X0 + 10:X1 - 10].min())
grown = float((r * (1 - ALPHA)).max())
top = np.array([np.argmax(r[:, x] > 127) for x in range(X0 + 12, X1 - 12)]) - Y0
STATS["roughen top edge depth"] = (int(top.min()), int(top.max()), round(float(top.std()), 2))
check(inner == 255 and grown == 0, f"roughen: interior >= 10 px inside stays opaque (min {inner}), nothing outside the original "
      f"(max {grown})")
check(top.min() >= 0 and top.max() <= 9 and top.std() > 0.7, f"roughen: top edge 0..9 px inside, rough (depth "
      f"{top.min()}..{top.max()} px, std {top.std():.2f})")

# ---------------------------------------------------------------- bevel_alpha
print("== bevel_alpha")
grey = 0.5
r = r1([fx.bevel_alpha(2, -60, "white", 0.4)], "bevel", color=(grey, grey, grey, 1))[..., 0]
sig = 2.0
bl = gauss_blur(ALPHA, sig)
a = math.radians(-60)
lx, ly = math.sin(a), -math.cos(a)
s = (bilinear(bl, XC - sig * lx, YC - sig * ly) - bilinear(bl, XC + sig * lx, YC + sig * ly)) / 0.6826894921370859
hl, sh = np.clip(s * 0.4, 0, 1), np.clip(-s * 0.4, 0, 1)
c0 = grey * 255
ref = (c0 * (1 - sh) + (255 - c0 * (1 - sh)) * hl) * ALPHA
err = float(np.abs(r - ref).max())
check(err <= 4.0, f"bevel_alpha vs numpy (Gaussian alpha, gradient along the light): max err {err:.2f} code values")
check(r[Y0 + 1, 128] > c0 + 20 and r[Y1 - 2, 128] < c0 - 20 and abs(r[80, 128] - c0) <= 1,
      f"bevel: lit top edge {r[Y0 + 1, 128]:.0f} > centre {r[80, 128]:.0f} > dark bottom edge {r[Y1 - 2, 128]:.0f}")
STATS["bevel max err"] = round(err, 2)

# ---------------------------------------------------------------- inner_shadow
print("== inner_shadow")
g8 = 0.8
r = r1([fx.inner_shadow(5, 90, 0)], "inner_hard", color=(g8, g8, g8, 1))[..., 0]
want = round(204 * 0.25)
check(np.all(np.abs(r[Y0:Y0 + 5, 100:156] - want) <= 1) and np.all(r[Y0 + 5:Y1, 100:156] == 204) and r[80, X0] == 204,
      f"inner_shadow distance 5, angle 90, size 0: top 5 rows {r[Y0, 128]:.0f} (want {want}, multiply 75 %), rest 204")
r = r1([fx.inner_shadow(5, 90, 10)], "inner_soft", color=(g8, g8, g8, 1))[..., 0]
yc = np.arange(Y0, 80) + 0.5
m = 0.5 * (1 + np.vectorize(math.erf)((Y0 + 5 - yc) / (5.0 * math.sqrt(2))))   # sigma = 10 * INNER_SIGMA_PER_SIZE
ref = 204 * (1 - 0.75 * m)
err = float(np.abs(r[Y0:80, 128] - ref).max())
check(err <= 2.0, f"inner_shadow size 10 (sigma 5): column profile vs erf, max err {err:.2f}")

# ---------------------------------------------------------------- twirl (+ the module's keyed-parameter check)
print("== twirl")
cx, cy, R, ang = 128.0, 80.0, 70.0, 90.0


def twirl_ref(angle):
    dx, dy = XC - cx, YC - cy
    t = np.maximum(0, 1 - np.hypot(dx, dy) / R)
    phi = math.radians(angle) * t * t
    return cx + dx * np.cos(phi) + dy * np.sin(phi), cy - dx * np.sin(phi) + dy * np.cos(phi)


def cmp_coord(label, r, sx, sy, tol=1.0):
    ix, iy = sx - 0.5, sy - 0.5
    ok = (ix >= 1) & (ix <= W - 2) & (iy >= 1) & (iy <= H - 2)
    err = max(float(np.abs(r[..., 0] - ix)[ok].max()), float(np.abs(r[..., 1] - iy)[ok].max()))
    check(err <= tol, f"{label}: max sampling error {err:.3f} px over {int(ok.sum())} px (tol {tol})")
    return err


STATS["twirl err"] = cmp_coord("twirl 90 deg, radius 70", r1([fx.twirl(ang, R, (cx, cy))], "twirl", src="coord.png"), *twirl_ref(ang))
sc, L = scene([fx.twirl(0.0, R, (cx, cy))], "twirl_key", src="coord.png", frames=3)
h = fx.of(L)[0]
h.key("angle", 0.0, 1, curve="linear")
h.key("angle", ang, 3)
fr = render(sc, "twirl_key", (1, 2, 3))
d1 = float(np.abs(fr[1] - coord[..., :3]).max())
check(d1 == 0, f"keyed angle 0 at frame 1 = the plain layer (max diff {d1})")
cmp_coord("keyed angle at frame 2 (45 deg, linear)", fr[2], *twirl_ref(45.0))
cmp_coord("keyed angle at frame 3 (90 deg)", fr[3], *twirl_ref(90.0))

# ---------------------------------------------------------------- offset
print("== offset")
r = r1([fx.offset((40, 25))], "offset", src="coord.png")
ref = coord[(yy - 25) % H, (xx - 40) % W, :3]
d = float(np.abs(r - ref).max())
check(d == 0, f"offset (40, 25): wraps around the frame exactly (max diff {d})")
r = r1([fx.offset((10.5, 0), blend=50)], "offset_frac", src="coord.png")
exp = 0.5 * ((xx - 10.5) % W) + 0.5 * xx
d = float(np.abs(r[:, 12:-2, 0] - exp[:, 12:-2]).max())
check(d <= 1.0, f"offset 10.5 px, blend 50: bilinear shift mixed with the original (max err {d:.2f})")

# ---------------------------------------------------------------- lens_blur
print("== lens_blur")


def dots_scene(effects, tag):
    sc = core.new_scene(tag, 1, 1, width=W, height=H, fps=FPS)
    L = core.color_layer("d1", (63, 79, 2, 2), (1, 1, 1, 1), z=1)
    M = core.color_layer("d2", (191, 79, 2, 2), (1, 1, 1, 1), z=2)
    core.group("G", [L, M], effects=effects)
    return render(sc, tag)[..., 0]


bmap = np.zeros((H, W), np.float32)
bmap[:, 128:] = 1.0
r = dots_scene([fx.lens_blur(10, 6, 0, 0, map=bmap)], "lens")
ys, xs = np.nonzero(r[:, 128:] > 0.5)
wdt, hgt = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
left = r[:, :128]
check(19 <= wdt <= 24 and 19 <= hgt <= 24 and np.count_nonzero(left > 0.5) == 4,
      f"lens_blur radius 10 with a blur map (0 left, 1 right): right dot spreads to {wdt} x {hgt} px, left dot stays 2 x 2")
r3 = dots_scene([fx.lens_blur(10, 3, 0, 0)], "lens_tri")
r6 = r3[:, 128:]
ys, xs = np.nonzero(r6 > 0.5)
check(np.count_nonzero(r3[:, :128] > 0.5) > 100 and abs(r6.sum() - 4 * 255) < 0.15 * 4 * 255 and
      float(np.abs(r6.sum(axis=1)[60:100] - r6.sum(axis=1)[60:100][::-1]).max()) > 50,
      f"lens_blur without a map: both dots spread, energy kept ({r6.sum() / 1020:.2f}), 3 blades = a triangle (not symmetric top / bottom)")

# ---------------------------------------------------------------- tilt_shift
print("== tilt_shift")
r = r1([fx.tilt_shift((128, 80), 0, 40, 30, 8)], "tilt", src="tex.png")
t = tex[..., :3].astype(float)
band = float(np.abs(r[61:99] - t[61:99]).max())
std_far, std_src = float(r[2:20, 20:236, 0].std()), float(t[2:20, 20:236, 0].std())
std_mid = float(r[106:112, 20:236, 0].std())
check(band == 0, f"tilt_shift: the focus band (rows 61..98) is untouched (max diff {band})")
check(std_far < 0.3 * std_src and std_far < std_mid < std_src, f"tilt_shift: far rows blurred (checker std {std_far:.1f} vs "
      f"{std_src:.1f}), the falloff in between ({std_mid:.1f})")

# ---------------------------------------------------------------- scanlines
print("== scanlines")
g_grp = stylefx.ensure_scanlines_group()
check(g_grp.name == "blender2dkits.scanlines" and g_grp.interface.items_tree[0].name == "Image"
      and getattr(g_grp, "is_strip_modifier", True) and getattr(g_grp, "allow_usage_in_scene_compositor_effect", True),
      f"scanlines reusable compositor node group registered ({g_grp.name})")
gray_arr = np.full((H, W, 4), (200, 200, 200, 255), np.uint8)
write_png_rgba(OUT / "gray.png", gray_arr)
check(float(np.abs(r1([fx.scanlines(6.0, 0.0)], "scan_zero", src="gray.png")[..., :3] - 200).max()) == 0,
      "scanlines depth 0 = untouched input")
check(float(np.abs(r1([fx.scanlines(6.0, 0.5, mix=0.0)], "scan_mix0", src="gray.png")[..., :3] - 200).max()) == 0,
      "scanlines mix 0 = untouched input")

rs = r1([fx.scanlines(6.0, 0.25, waveform="sine")], "scan_sine", src="gray.png")[..., 0].astype(float)
row_m = rs[:, 10:-10].mean(axis=1)
period_diff = float(np.abs(row_m[6:-6] - row_m[12:]).max())
half_shift = float(np.abs(row_m[3:-3] - row_m[:-6]).mean())
check(145 <= row_m.min() <= 156 and 196 <= row_m.max() <= 201 and period_diff <= 1.0 and half_shift > 20,
      f"scanlines 6px period exact (range {row_m.min():.1f}..{row_m.max():.1f}, 6px drift {period_diff:.2f}, 3px delta {half_shift:.1f})")

rs_ph = r1([fx.scanlines(6.0, 0.25, phase=0.5, waveform="sine")], "scan_phase", src="gray.png")[..., 0].astype(float)
check(float(np.abs(rs_ph[:-3, 10:-10].mean(axis=1) - row_m[3:]).max()) <= 1.0,
      "scanlines phase 0.5 shifts pattern by 3 px")

rs_sq = r1([fx.scanlines(8.0, 0.5, waveform="square")], "scan_square", src="gray.png")[..., 0].astype(float)
sq_vals = rs_sq[:, 10:-10].mean(axis=1)
check(sq_vals.min() <= 102 and sq_vals.max() >= 198 and np.all((sq_vals < 110) | (sq_vals > 190)),
      f"scanlines square waveform switches cleanly between plateaus ({sq_vals.min():.1f}, {sq_vals.max():.1f})")

rs_90 = r1([fx.scanlines(6.0, 0.3, angle=90.0, waveform="triangle")], "scan_ang90", src="gray.png")[..., 0].astype(float)
check(rs_90[10:-10, :].mean(axis=0).std() > 15 and rs_90[:, 10:-10].mean(axis=1).std() < 1.0,
      f"scanlines angle 90 rotates to vertical stripes (col std {rs_90[10:-10].mean(axis=0).std():.1f})")

# Standalone CompositorNodeGroup invocation matches fx.scanlines
sc_g = core.new_scene("scan_grp_direct", 1, 1, width=W, height=H, fps=FPS)
core.image_layer("L", OUT / "gray.png", (0, 0, W, H), z=1, interpolation="Closest")
core.finalize(sc_g)
tree_g = core.comp_tree(sc_g)
conv = next(n for n in tree_g.nodes if n.bl_idname == "CompositorNodeConvertColorSpace")
src_sock = conv.inputs[0].links[0].from_socket
gn = tree_g.nodes.new("CompositorNodeGroup")
gn.node_tree = stylefx.ensure_scanlines_group()
gn.inputs["Period px"].default_value, gn.inputs["Depth"].default_value = 6.0, 0.25
tree_g.links.new(src_sock, gn.inputs["Image"])
tree_g.links.new(gn.outputs["Image"], conv.inputs[0])
(OUT / "scan_grp_direct").mkdir(parents=True, exist_ok=True)
sc_g.render.filepath = str(OUT / "scan_grp_direct" / "F0001.png")
sc_g.frame_set(1)
bpy.ops.render.render(write_still=True)
rs_direct = core.pixels(OUT / "scan_grp_direct" / "F0001.png")[..., 0].astype(float)
check(float(np.abs(rs_direct - rs).max()) <= 1.0,
      f"standalone CompositorNodeGroup scanlines matches fx.scanlines (max diff {float(np.abs(rs_direct - rs).max()):.2f})")

# ---------------------------------------------------------------- edge_hollow
print("== edge_hollow")
eh_grp = stylefx.ensure_edge_hollow_group()
check(eh_grp.name == "blender2dkits.edge_hollow" and eh_grp.interface.items_tree[0].name == "Image"
      and getattr(eh_grp, "is_strip_modifier", True) and getattr(eh_grp, "allow_usage_in_scene_compositor_effect", True),
      f"edge_hollow reusable compositor node group registered ({eh_grp.name})")
ink = np.full((H, W, 4), (236, 236, 233, 255), np.uint8)
ink[45:115, 78:178, :3] = (31, 36, 47)
write_png_rgba(OUT / "ink_card.png", ink)
check(float(np.abs(r1([fx.edge_hollow(mix=0.0)], "eh_mix0", src="ink_card.png") - ink[..., :3]).max()) == 0,
      "edge_hollow mix 0 = untouched input")

reh = r1([fx.edge_hollow(threshold=0.18, stroke_width=2.0, hollow=0.85, outline_mix=0.9, chroma_split=0.0)],
         "eh_main", src="ink_card.png").astype(float)
paper_diff = float(np.abs(reh[5:30, 5:40, :3] - ink[5:30, 5:40, :3]).max())
interior_lum_before = float(ink[65:95, 100:155, :3].mean())
interior_lum_after = float(reh[65:95, 100:155, :3].mean())
edge_lum = float(reh[44:47, 100:155, :3].min())
check(paper_diff <= 1.0 and interior_lum_after > interior_lum_before + 100 and edge_lum < interior_lum_after - 80,
      f"edge_hollow keeps paper (diff {paper_diff:.1f}), hollows ink ({interior_lum_before:.1f} -> {interior_lum_after:.1f}), "
      f"preserves dark outline (min edge {edge_lum:.1f})")

reh_cs = r1([fx.edge_hollow(threshold=0.18, stroke_width=2.0, hollow=0.85, outline_mix=0.9, chroma_split=4.0)],
            "eh_chroma", src="ink_card.png").astype(float)
rb_spread = float(np.abs(reh_cs[60:100, 72:84, 0] - reh_cs[60:100, 72:84, 2]).max())
rb_base = float(np.abs(reh[60:100, 72:84, 0] - reh[60:100, 72:84, 2]).max())
check(rb_spread > 150 and rb_base < 25 and rb_spread > rb_base + 120,
      f"edge_hollow chroma_split 4px introduces R/B edge fringe ({rb_spread:.1f} vs {rb_base:.1f} without split)")

# Standalone CompositorNodeGroup invocation matches fx.edge_hollow
sc_ehg = core.new_scene("eh_grp_direct", 1, 1, width=W, height=H, fps=FPS)
core.image_layer("L", OUT / "ink_card.png", (0, 0, W, H), z=1, interpolation="Closest")
core.finalize(sc_ehg)
tree_eh = core.comp_tree(sc_ehg)
conv_eh = next(n for n in tree_eh.nodes if n.bl_idname == "CompositorNodeConvertColorSpace")
src_eh = conv_eh.inputs[0].links[0].from_socket
gn_eh = tree_eh.nodes.new("CompositorNodeGroup")
gn_eh.node_tree = stylefx.ensure_edge_hollow_group()
gn_eh.inputs["Threshold"].default_value, gn_eh.inputs["Stroke Width"].default_value = 0.18, 2.0
gn_eh.inputs["Hollow"].default_value, gn_eh.inputs["Outline Mix"].default_value = 0.85, 0.9
gn_eh.inputs["Chroma Split"].default_value = 0.0
tree_eh.links.new(src_eh, gn_eh.inputs["Image"])
tree_eh.links.new(gn_eh.outputs["Image"], conv_eh.inputs[0])
(OUT / "eh_grp_direct").mkdir(parents=True, exist_ok=True)
sc_ehg.render.filepath = str(OUT / "eh_grp_direct" / "F0001.png")
sc_ehg.frame_set(1)
bpy.ops.render.render(write_still=True)
reh_direct = core.pixels(OUT / "eh_grp_direct" / "F0001.png").astype(float)
check(float(np.abs(reh_direct - reh).max()) <= 1.0,
      f"standalone CompositorNodeGroup edge_hollow matches fx.edge_hollow (max diff {float(np.abs(reh_direct - reh).max()):.2f})")

# ---------------------------------------------------------------- ionization
print("== ionization")
ion_grp = stylefx.ensure_ionization_group()
check(ion_grp.name == "blender2dkits.ionization" and ion_grp.interface.items_tree[0].name == "Image"
      and getattr(ion_grp, "is_strip_modifier", True) and getattr(ion_grp, "allow_usage_in_scene_compositor_effect", True),
      f"ionization reusable compositor node group registered ({ion_grp.name})")

# Mock editorial card: #ECECE9 paper, 2px light/mid grids, 64x64 dark nebula mass, 12px bold stroke, 4px stem, + marks
card = np.full((H, W, 4), (236, 236, 233, 255), np.uint8)
card[24:26, :, :3] = (213, 213, 211)       # horizontal 2px light grid
card[:, 36:38, :3] = (213, 213, 211)       # vertical 2px light grid
card[:, 220:222, :3] = (164, 162, 160)     # vertical 2px mid-gray grid
# Large continuous dark smoky nebula proxy (must NOT turn into white cutout!)
card[48:112, 48:112, :3] = (46, 56, 70)
card[62:98, 62:98, :3] = (72, 90, 108)
# Isolated 12px bold stroke + 4px stem surrounded by bright paper (glass hollow + prism target)
card[36:124, 158:170, :3] = (31, 36, 47)
card[44:116, 194:198, :3] = (31, 36, 47)
for cy, cx in ((40, 20), (80, 20), (120, 20), (138, 145), (138, 185)):
    card[cy - 4:cy + 5, cx, :3] = (31, 36, 47)
    card[cy, cx - 4:cx + 5, :3] = (31, 36, 47)
write_png_rgba(OUT / "ion_card.png", card)

check(float(np.abs(r1([fx.ionization(mix=0.0)], "ion_mix0", src="ion_card.png") - card[..., :3]).max()) == 0,
      "ionization mix 0 = untouched input")
check(float(np.abs(r1([fx.ionization(intensity=0.0, flash_invert=0.0)], "ion_int0", src="ion_card.png") - card[..., :3]).max()) == 0,
      "ionization intensity 0 & flash_invert 0 = untouched input")

rion = r1([fx.ionization(intensity=1.0, chroma_shift=7.0, hollow=0.92, relief=1.0, wobble=2.5, scan_shear=3.0, smear=0.45)],
          "ion_mock_hero", src="ion_card.png").astype(float)
grid_h_min = float(rion[20:30, 180:205].min())
grid_v_min = float(rion[8:20, 216:226].min())
nebula_mean = float(rion[64:96, 64:96].mean())
stroke_mean = float(rion[56:104, 161:167].mean())
left_edge = rion[52:108, 148:158]     # left edge of 12px stroke -> warm amber/orange (R > B)
right_edge = rion[52:108, 170:180]    # right edge of 12px stroke -> cool cyan/blue (B > R)
warm_delta = float((left_edge[..., 0] - left_edge[..., 2]).max())
cool_delta = float((right_edge[..., 2] - right_edge[..., 0]).max())
check(grid_h_min > 160 and grid_v_min > 135,
      f"ionization keeps thin light/mid grid lines unblackened (h_min {grid_h_min:.1f}, v_min {grid_v_min:.1f})")
check(nebula_mean < 105,
      f"ionization preserves wide dark nebula core without whitening ({nebula_mean:.1f})")
check(stroke_mean > 185, f"ionization hollows isolated 12px bold stroke toward bright glass ({stroke_mean:.1f})")
check(warm_delta > 25 and cool_delta > 25,
      f"ionization produces warm-left (R-B {warm_delta:.1f}) and cool-right (B-R {cool_delta:.1f}) prism")

r_flash = r1([fx.ionization(intensity=1.0, flash_invert=1.0)], "ion_flash", src="ion_card.png").astype(float)
check(r_flash[5:20, 5:30].mean() < 60, f"ionization flash_invert=1 inverts bright paper ({r_flash[5:20, 5:30].mean():.1f})")

sc_ig = core.new_scene("ion_grp_direct", 1, 1, width=W, height=H, fps=FPS)
core.image_layer("L", OUT / "ion_card.png", (0, 0, W, H), z=1, interpolation="Closest")
core.finalize(sc_ig)
tree_i = core.comp_tree(sc_ig)
conv_i = next(n for n in tree_i.nodes if n.bl_idname == "CompositorNodeConvertColorSpace")
src_i = conv_i.inputs[0].links[0].from_socket
gn_i = tree_i.nodes.new("CompositorNodeGroup")
gn_i.node_tree = stylefx.ensure_ionization_group()
gn_i.inputs["Wobble"].default_value, gn_i.inputs["Scan Shear"].default_value = 2.5, 3.0
tree_i.links.new(src_i, gn_i.inputs["Image"])
tree_i.links.new(gn_i.outputs["Image"], conv_i.inputs[0])
(OUT / "ion_grp_direct").mkdir(parents=True, exist_ok=True)
sc_ig.render.filepath = str(OUT / "ion_grp_direct" / "F0001.png")
sc_ig.frame_set(1)
bpy.ops.render.render(write_still=True)
rion_direct = core.pixels(OUT / "ion_grp_direct" / "F0001.png").astype(float)
check(float(np.abs(rion_direct - rion).max()) <= 1.0,
      f"standalone CompositorNodeGroup ionization matches fx.ionization (max diff {float(np.abs(rion_direct - rion).max()):.2f})")

# ---------------------------------------------------------------- photomosh
print("== photomosh")
mosh_grp = stylefx.ensure_photomosh_group()
check(mosh_grp.name == "blender2dkits.photomosh" and mosh_grp.interface.items_tree[0].name == "Image"
      and getattr(mosh_grp, "is_strip_modifier", True) and getattr(mosh_grp, "allow_usage_in_scene_compositor_effect", True),
      f"photomosh reusable compositor node group registered ({mosh_grp.name})")

check(float(np.abs(r1([fx.photomosh(mix=0.0)], "mosh_mix0", src="ion_card.png") - card[..., :3]).max()) == 0,
      "photomosh mix 0 = untouched input")
check(float(np.abs(r1([fx.photomosh(intensity=0.0)], "mosh_int0", src="ion_card.png") - card[..., :3]).max()) == 0,
      "photomosh intensity 0 = untouched input")

rmosh = r1([fx.photomosh(intensity=1.0, chroma_shift=13.0, glass_translucent=0.72, relief=1.2,
                         wobble=4.0, scan_shear=4.5, smear=0.60, ghost_mix=0.32)],
           "mosh_mock_hero", src="ion_card.png").astype(float)
mosh_grid_h = float(rmosh[19:31, 180:205].min())
mosh_grid_v = float(rmosh[8:20, 214:228].min())
mosh_nebula_core = float(rmosh[64:96, 64:96].mean())
mosh_stroke_core = float(rmosh[56:104, 161:167].mean())
mosh_left = rmosh[52:108, 140:158]     # wide warm amber/orange prism band left of 12px stroke
mosh_right = rmosh[52:108, 170:188]    # wide cool cyan/cobalt prism band right of 12px stroke
mosh_warm = float((mosh_left[..., 0] - mosh_left[..., 2]).max())
mosh_cool = float((mosh_right[..., 2] - mosh_right[..., 0]).max())
# Horizontal color smear right of the dark nebula edge
mosh_neb_smear = rmosh[58:102, 114:128]
mosh_neb_cyan = float((mosh_neb_smear[..., 2] - mosh_neb_smear[..., 0]).max())
check(mosh_grid_h > 155 and mosh_grid_v > 125,
      f"photomosh keeps thin light/mid grids unblackened (h_min {mosh_grid_h:.1f}, v_min {mosh_grid_v:.1f})")
check(mosh_nebula_core < 120,
      f"photomosh keeps wide nebula cloud smoky and un-whitened ({mosh_nebula_core:.1f})")
check(145 < mosh_stroke_core < 238,
      f"photomosh renders 12px bold stroke as translucent glass, not opaque white ({mosh_stroke_core:.1f})")
check(mosh_warm > 45 and mosh_cool > 45 and mosh_neb_cyan > 35,
      f"photomosh produces wide warm/cool prism (L {mosh_warm:.1f}, R {mosh_cool:.1f}) and nebula cyan smear ({mosh_neb_cyan:.1f})")

rmosh_noglass = r1([fx.photomosh(glass_translucent=0.0, wobble=0.0, scan_shear=0.0)],
                   "mosh_noglass", src="ion_card.png").astype(float)
check(rmosh_noglass[56:104, 161:167].mean() < mosh_stroke_core - 55,
      f"photomosh glass_translucent controls stroke glass fill ({rmosh_noglass[56:104, 161:167].mean():.1f} vs {mosh_stroke_core:.1f})")

sc_mg = core.new_scene("mosh_grp_direct", 1, 1, width=W, height=H, fps=FPS)
core.image_layer("L", OUT / "ion_card.png", (0, 0, W, H), z=1, interpolation="Closest")
core.finalize(sc_mg)
tree_m = core.comp_tree(sc_mg)
conv_m = next(n for n in tree_m.nodes if n.bl_idname == "CompositorNodeConvertColorSpace")
src_m = conv_m.inputs[0].links[0].from_socket
gn_m = tree_m.nodes.new("CompositorNodeGroup")
gn_m.node_tree = stylefx.ensure_photomosh_group()
tree_m.links.new(src_m, gn_m.inputs["Image"])
tree_m.links.new(gn_m.outputs["Image"], conv_m.inputs[0])
(OUT / "mosh_grp_direct").mkdir(parents=True, exist_ok=True)
sc_mg.render.filepath = str(OUT / "mosh_grp_direct" / "F0001.png")
sc_mg.frame_set(1)
bpy.ops.render.render(write_still=True)
rmosh_direct = core.pixels(OUT / "mosh_grp_direct" / "F0001.png").astype(float)
check(float(np.abs(rmosh_direct - rmosh).max()) <= 1.0,
      f"standalone CompositorNodeGroup photomosh matches fx.photomosh (max diff {float(np.abs(rmosh_direct - rmosh).max()):.2f})")

# ---------------------------------------------------------------- decoupling parameters (colours, modes, scale)
print("== stylefx colour / mode / scale parameters")

# find_edges: line_color / paper_color
r = r1([fx.find_edges(line_color="#0000ff", paper_color="#ffff00")], "fe_col", src="halves.png")
flat = r[8:-8, 20]
seam = max(float(np.abs(r[8:-8, 127] - [0, 0, 255]).max()), float(np.abs(r[8:-8, 128] - [0, 0, 255]).max()))
check(float(np.abs(flat - [255, 255, 0]).max()) <= 1 and seam <= 2,
      f"find_edges line_color blue / paper_color yellow: flat = paper {flat[0].tolist()}, seam = line (diff {seam:.1f})")
r = r1([fx.find_edges(line_color="#ffffff", paper_color=(0, 0, 0, 0))], "fe_transp", src="halves.png")
check(float(r[8:-8, 20].max()) <= 1 and float(r[8:-8, 127].min()) >= 253,
      f"find_edges paper alpha 0: flat areas transparent (max {float(r[8:-8, 20].max()):.0f}), seam white ({float(r[8:-8, 127].min()):.0f})")

# scanlines: mode, colour, scale
rl = r1([fx.scanlines(8.0, 1.0, waveform="square", mode="lighten")], "scan_light", src="gray.png")[..., 0].astype(float)
vals = rl[:, 10:-10].mean(axis=1)
check(vals.min() >= 199 and vals.max() >= 254 and np.all((np.abs(vals - 200) < 1.5) | (vals > 254)),
      f"scanlines mode 'lighten', depth 1: troughs go to white, peaks stay 200 ({vals.min():.0f}..{vals.max():.0f})")
rr = r1([fx.scanlines(8.0, 1.0, waveform="square", color="#ff0000")], "scan_red", src="gray.png")
row = rr[:, 20]
tr_ = row[(row[:, 0] > 250)]
check(len(tr_) >= 60 and float(tr_[:, 1:].max()) <= 2 and float(np.abs(row[row[:, 0] < 250] - 200).max()) <= 1,
      f"scanlines colour red: the troughs are pure red ({len(tr_)} of {len(row)} rows), the rest stays 200")
ra = r1([fx.scanlines(4.0, 0.5, scale=2.0)], "scan_sc2", src="gray.png")
rb_ = r1([fx.scanlines(8.0, 0.5)], "scan_sc1", src="gray.png")
check(float(np.abs(ra - rb_).max()) <= 1, f"scanlines period 4 x scale 2 = period 8 (max diff {float(np.abs(ra - rb_).max()):.1f})")
core.new_scene("auto_scale_probe", 1, 1, width=W, height=H, fps=FPS)
for e_, nm_ in ((fx.scanlines(scale="auto"), "scanlines"), (fx.edge_hollow(scale="auto"), "edge_hollow"),
                (fx.ionization(scale="auto"), "ionization"), (fx.photomosh(scale="auto"), "photomosh")):
    check(abs(e_.params["scale"] - max(W, H) / 1920.0) < 1e-9, f"fx.{nm_}(scale='auto') = max(W, H) / 1920 = {e_.params['scale']:.4f}")
check(abs(stylefx.resolve_scale("auto", 3840, 2160) - 2.0) < 1e-9 and stylefx.resolve_scale(1.5) == 1.5,
      "resolve_scale: 3840 wide -> 2.0, a number stays")

# edge_hollow: hollow_color / outline_color / dark_level / scale
reh_c = r1([fx.edge_hollow(hollow_color="#d4a373", outline_color="#1d3557")], "eh_colors", src="ink_card.png").astype(float)
mean_in = reh_c[65:95, 100:155, :3].reshape(-1, 3).mean(axis=0)
band_ = reh_c[44:47, 100:155, :3].reshape(-1, 3)
dark_px = band_[np.argmin(band_.sum(axis=1))]
check(mean_in[0] - mean_in[2] > 40 and dark_px[2] > dark_px[0] + 20,
      f"edge_hollow hollow_color #d4a373: interior mean {mean_in.round(0).tolist()} (R - B > 40); outline_color #1d3557: "
      f"darkest edge pixel {dark_px.tolist()} (B > R)")
reh_d = r1([fx.edge_hollow(dark_level=0.1)], "eh_dark", src="ink_card.png").astype(float)
check(float(reh_d[65:95, 100:155, :3].mean()) < interior_lum_before + 10,
      f"edge_hollow dark_level 0.1: the ink interior (L 0.14) is no longer 'dark', not hollowed "
      f"({float(reh_d[65:95, 100:155, :3].mean()):.1f} vs {interior_lum_before:.1f})")
e1 = r1([fx.edge_hollow(stroke_width=1.0, chroma_split=1.0, scale=3.0)], "eh_sc3", src="ink_card.png")
e2 = r1([fx.edge_hollow(stroke_width=3.0, chroma_split=3.0)], "eh_sc1", src="ink_card.png")
check(float(np.abs(e1 - e2).max()) <= 1, f"edge_hollow stroke 1 / split 1 x scale 3 = stroke 3 / split 3 (max diff {float(np.abs(e1 - e2).max()):.1f})")

# bevel_alpha: shadow_color
bv0 = r1([fx.bevel_alpha(2, -60, "white", 0.4)], "bevel_k", color=(0.5, 0.5, 0.5, 1))
bv1 = r1([fx.bevel_alpha(2, -60, "white", 0.4, shadow_color="#ff0000")], "bevel_red", color=(0.5, 0.5, 0.5, 1))
pix0, pix1 = bv0[Y1 - 2, 128], bv1[Y1 - 2, 128]
check(pix1[0] > pix0[0] + 20 and abs(pix1[1] - pix0[1]) <= 1 and abs(pix1[2] - pix0[2]) <= 1,
      f"bevel_alpha shadow_color red: the shaded edge pixel goes {pix0.tolist()} -> {pix1.tolist()} (R up, G / B unchanged)")

# ionization / photomosh: colours, levels, threshold, the _ext group, scale
for name_, make_, base_kw in (("ionization", fx.ionization, dict(wobble=2.5, scan_shear=3.0)),
                              ("photomosh", fx.photomosh, dict(wobble=0.0, scan_shear=0.0))):
    ref_ = r1([make_(**base_kw)], f"{name_}_ref", src="ion_card.png").astype(float)
    ext_ = r1([make_(scale=1.0000001, **base_kw)], f"{name_}_ext_same", src="ion_card.png").astype(float)
    dif = float(np.abs(ext_ - ref_).max())
    STATS[f"{name_} ext group at defaults vs original (max code diff)"] = round(dif, 2)
    check(dif <= 2.0, f"{name_}: the _ext group at the default values reproduces the original render (max diff {dif:.2f} code values)")
    gl = r1([make_(warm_color="#33ff33", cool_color="#ff33ff", **base_kw)], f"{name_}_col", src="ion_card.png").astype(float)
    lb, rb = gl[52:108, 140:158], gl[52:108, 170:188]
    lb0 = ref_[52:108, 140:158]
    gl_l = float((lb[..., 1] - lb[..., 0]).max())
    gl_r = float((rb[..., 0] - rb[..., 1]).max())
    check(gl_l > 25 and gl_r > 25 and float((lb0[..., 1] - lb0[..., 0]).max()) < gl_l - 15,
          f"{name_}: warm_color green gives a green left fringe (G - R {gl_l:.1f}), cool_color magenta a magenta right one (R - G {gl_r:.1f})")
    li = r1([make_(lift_level=0.4, **base_kw)], f"{name_}_lift", src="ion_card.png").astype(float)
    check(float(li[56:104, 161:167].mean()) < float(ref_[56:104, 161:167].mean()) - 25,
          f"{name_}: lift_level 0.4 darkens the glass fill ({float(ref_[56:104, 161:167].mean()):.1f} -> {float(li[56:104, 161:167].mean()):.1f})")
    it = r1([make_(ink_threshold=0.02, **base_kw)], f"{name_}_thr", src="ion_card.png").astype(float)
    wd = float((it[52:108, 140:158, 0] - it[52:108, 140:158, 2]).max())
    wd0 = float((ref_[52:108, 140:158, 0] - ref_[52:108, 140:158, 2]).max())
    chg = float(np.abs(it - ref_).max())
    check(chg > 20 and (name_ == "ionization" or wd < wd0 - 20),
          f"{name_}: ink_threshold 0.02 removes the flares gated by ink (max change {chg:.1f} code values; R - B {wd0:.1f} -> {wd:.1f})")

# scale: the same picture at 2x size with scale=2 looks like the 1x render (box-downsampled)
card2 = np.kron(card, np.ones((2, 2, 1), np.uint8))
write_png_rgba(OUT / "ion_card2.png", card2)


def render2(effects, tag, src):
    sc2 = core.new_scene(tag, 1, 1, width=2 * W, height=2 * H, fps=FPS)
    core.image_layer("L", OUT / src, (0, 0, 2 * W, 2 * H), z=1, interpolation="Closest", effects=effects)
    return core.pixels(core.render(sc2, [1], OUT / tag)[0]).astype(float)


for name_, make_, base_kw in (("ionization", fx.ionization, dict(wobble=0.0, scan_shear=0.0)),
                              ("photomosh", fx.photomosh, dict(wobble=0.0, scan_shear=0.0))):
    one = r1([make_(**base_kw)], f"{name_}_1x", src="ion_card.png").astype(float)
    big = render2([make_(scale=2.0, **base_kw)], f"{name_}_2x", "ion_card2.png")
    big_s = big.reshape(H, 2, W, 2, 3).mean(axis=(1, 3))
    naive = render2([make_(**base_kw)], f"{name_}_2x_noscale", "ion_card2.png").reshape(H, 2, W, 2, 3).mean(axis=(1, 3))
    mae_s, mae_n = float(np.abs(big_s - one).mean()), float(np.abs(naive - one).mean())
    STATS[f"{name_} scale 2 on a 2x frame vs 1x (MAE; without scale)"] = (round(mae_s, 2), round(mae_n, 2))
    check(mae_s < mae_n and mae_s < 8.0,
          f"{name_}: scale=2 on a frame twice as large matches the 1x render better than scale=1 (MAE {mae_s:.2f} vs {mae_n:.2f})")

# ---------------------------------------------------------------- save + reopen
print("== save / reopen")
sc = core.new_scene("persist", 1, 3, width=W, height=H, fps=FPS)
A = core.image_layer("A", OUT / "tex.png", (0, 0, W, H), z=1, interpolation="Closest",
                     effects=[fx.twirl(0, 60, (80, 80)), fx.offset((7, 3)), fx.find_edges(kernel="prewitt", blend=40),
                              fx.lens_blur(3, 5, 10, 20, map=bmap)])
fx.of(A)[0].key("angle", 0.0, 1, curve="ease-in-out"); fx.of(A)[0].key("angle", 120.0, 3)
B = core.color_layer("B", (150, 30, 80, 90), (0.9, 0.5, 0.2, 1), z=2,
                     effects=[fx.roughen_edges(6, 1.5, 50, 2, 0), fx.simple_choker(1.5), fx.bevel_alpha(2, -45)])
fx.of(B)[0].key("evolution", 0.0, 1, curve="linear"); fx.of(B)[0].key("evolution", 90.0, 3)
C = core.color_layer("C", (20, 100, 90, 50), (0.3, 0.8, 0.5, 1), z=3)
core.group("G", [C], effects=[fx.inner_shadow(4, 120, 6, 20), fx.tilt_shift((100, 125), 10, 10, 20, 4)])
D = core.image_layer("D", OUT / "ink_card.png", (0, 0, W, H), z=4, interpolation="Closest",
                     effects=[fx.edge_hollow(0.18, 2.0, 0.0, chroma_split=2.0), fx.scanlines(6.0, 0.0),
                              fx.ionization(0.0, flash_invert=0.0), fx.photomosh(0.0)])
fx.of(D)[0].key("hollow", 0.0, 1, curve="linear"); fx.of(D)[0].key("hollow", 0.85, 3)
fx.of(D)[1].key("depth", 0.0, 1, curve="linear"); fx.of(D)[1].key("depth", 0.35, 3)
fx.of(D)[2].key("intensity", 0.0, 1, curve="linear"); fx.of(D)[2].key("intensity", 1.2, 3)
fx.of(D)[3].key("intensity", 0.0, 1, curve="linear"); fx.of(D)[3].key("intensity", 1.1, 3)
FR = [1, 3]
orig = render(sc, "persist", FR)
desc = json.loads(json.dumps(readback.describe(sc), sort_keys=True))
effs = [r_["effects"] for r_ in desc if r_["name"] == "B"][0]
check([e["id"] for e in effs] == ["roughen_edges", "simple_choker", "bevel_alpha"] and isinstance(effs[0]["params"]["evolution"], dict),
      f"describe reports the stack with the keyed evolution: {[e['id'] for e in effs]}")
blend = OUT / "persist.blend"
core.save(blend)
RE = OUT / "persist_reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend),
       str(HERE / "reopen.py"), "--", str(RE)] + [str(f) for f in FR]
res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(res.returncode == 0, f"fresh Blender reopen + render exit code {res.returncode}"
      + ("" if res.returncode == 0 else "\n" + (res.stdout or "")[-900:] + (res.stderr or "")[-400:]))
if res.returncode == 0:
    same = [float(np.abs(core.pixels(RE / f"F{f:04d}.png") - orig[f]).max()) for f in FR]
    check(max(same) == 0 and float(np.abs(orig[1] - orig[3]).max()) > 10,
          f"reopened frames {FR} identical to the original render (max diff {same}); the keyed frames differ")
    check(json.loads((RE / "describe.json").read_text()) == desc, "readback.describe rows identical after reopen")

print("\nmeasured:", json.dumps(STATS, default=str))
print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
