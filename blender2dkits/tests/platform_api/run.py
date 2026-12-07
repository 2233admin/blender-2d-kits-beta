"""blender2dkits platform_api test: shader_layer, pixel_xy, pixels, data_image, ctx.image, Exact texture lookup, halftone filter.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/platform_api/run.py
Everything is checked on rendered PNG pixels against numpy formulas (8-bit output: a perfect render differs from a float numpy
reference by up to 0.5 code value, so exact things are checked within 1.0). Prints the measured numbers, exits non-zero on failure.
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bpy
import numpy as np
import probe_fx  # noqa: F401  (registers the test comp effect)
from blender2dkits import core, fx, halftone, mask, readback
from blender2dkits.tools.run import python_exe

OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def reopen(blend, out, frames):
    """Fresh Blender: open the .blend, render `frames`, return (info dict, images dict) or (None, None)."""
    cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend),
           str(HERE / "reopen.py"), "--", str(out)] + [str(f) for f in frames]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
    check(r.returncode == 0, f"fresh Blender reopen + render of {Path(blend).name} exit code {r.returncode}"
          + ("" if r.returncode == 0 else "\n" + (r.stdout or "")[-900:] + (r.stderr or "")[-400:]))
    if r.returncode:
        return None, None
    info = json.loads((Path(out) / "info.json").read_text())
    with np.load(Path(out) / "images.npz") as z:
        return info, {k: z[k] for k in z.files}


def frame_px(sc, frames, d):
    paths = core.render(sc, frames, OUT / d)
    return {f: core.pixels(p) for f, p in zip(frames, paths)}


def write_png_rgba(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


# =============================================================================================== pixels()
rng = np.random.default_rng(7)
rgba = rng.integers(0, 256, (5, 7, 4), dtype=np.uint8)
rgba[0, 0] = (200, 100, 50, 0)            # straight colour under zero alpha
write_png_rgba(OUT / "rgba.png", rgba)
a4 = core.pixels(OUT / "rgba.png", alpha=True)
a3 = core.pixels(OUT / "rgba.png")
check(a4.shape == (5, 7, 4) and np.array_equal(a4, rgba.astype(float)), "pixels(alpha=True): straight RGBA, exact (incl. colour under alpha 0)")
check(a3.shape == (5, 7, 3) and np.array_equal(a3, rgba[..., :3].astype(float)), "pixels(): RGB as before")
check(core._pixels is core.pixels, "core._pixels is the same function (old name kept)")

# =============================================================================================== pixel_xy
W, H = 200, 160


def coord_probe(g, px):
    x, y = px
    fx_, fy_ = g.op("FLOOR", x), g.op("FLOOR", y)
    resid = g.op("MULTIPLY", g.op("ADD", g.op("ABSOLUTE", g.op("SUBTRACT", g.op("SUBTRACT", x, fx_), 0.5)),
                                  g.op("ABSOLUTE", g.op("SUBTRACT", g.op("SUBTRACT", y, fy_), 0.5))), 10.0)
    return g.join_color(g.op("DIVIDE", fx_, 255.0), g.op("DIVIDE", fy_, 255.0), g.clamp01(resid)), 1.0


sc = core.new_scene("pxy", 1, 2, W, H)
rect = (13, 7, 150, 120)
L = core.shader_layer("probe", rect, coord_probe)
core.key_position(L, 13, 7, 1)
core.key_position(L, 22, 11, 2)
px = frame_px(sc, [1, 2], "pxy")
YY, XX = np.mgrid[0:H, 0:W]
for f, (dx, dy) in ((1, (0, 0)), (2, (9, 4))):
    x0, y0 = rect[0] + dx, rect[1] + dy
    sl = (slice(y0, y0 + rect[3]), slice(x0, x0 + rect[2]))
    got = px[f][sl]
    exp_r, exp_g = XX[sl] - dx, YY[sl] - dy
    ok = np.array_equal(got[..., 0], exp_r) and np.array_equal(got[..., 1], exp_g)
    check(ok, f"pixel_xy frame {f} (layer moved by {dx},{dy}): floor(x), floor(y) equal the REST-frame pixel index at every pixel of the rect")
    resid_max = float(got[..., 2].max())
    check(resid_max <= 1.0, f"pixel_xy frame {f}: pixel-centre residual max {resid_max:.0f} code = {resid_max / 2550:.5f} px (sum of both axes, 1 code = 0.0004 px)")
    outside = px[f].copy()
    outside[sl] = 0
    check(outside.max() == 0, f"frame {f}: nothing drawn outside the rect")
# pixel_xy with a Layer argument gives the same sockets as the rect
sc = core.new_scene("pxy2", 1, 1, W, H)
m_ = core.LayerMaterial("t")
p_rect = core.pixel_xy(m_, rect)
Lq = core.color_layer("q", rect, "#000000")
check(len(p_rect) == 2, "pixel_xy(g, rect) -> (x, y)")
p_layer = core.pixel_xy(core.Graph(Lq.material.mat.node_tree), Lq)
rest_nodes = [n for n in Lq.material.mat.node_tree.nodes if n.bl_idname == "ShaderNodeMath" and n.operation == "ADD"
              and not n.inputs[0].links and abs(n.inputs[0].default_value - (rect[0] + rect[2] / 2)) < 1e-6]
check(bool(rest_nodes), "pixel_xy(g, layer) uses the layer's plane centre (rest pose) as the offset")

# scaled layer: uniform scale 2 about the plane centre
SW, SH = 200, 160
sc = core.new_scene("pxy_scale", 1, 1, SW, SH)
rect_s = (50, 40, 60, 40)
ctr = (rect_s[0] + rect_s[2] / 2, rect_s[1] + rect_s[3] / 2)


def grad_probe(g, p):
    return g.join_color(g.op("DIVIDE", p[0], 255.0), g.op("DIVIDE", p[1], 255.0), 0.0), 1.0


Ls = core.shader_layer("scaled", rect_s, grad_probe)
Ls.obj.scale = (2, 2, 1)
px_s = frame_px(sc, [1], "pxy_scale")[1]
covered = (px_s[..., 0] > 0) | (px_s[..., 1] > 0)
ys, xs = np.nonzero(covered)
xs0, xs1, ys0, ys1 = xs.min(), xs.max(), ys.min(), ys.max()
check((xs0, xs1, ys0, ys1) == (20, 139, 20, 99), f"scaled x2 layer covers px 20..139 x 20..99 (got {xs0}..{xs1} x {ys0}..{ys1})")
sl = (slice(22, 98), slice(22, 138))
exp_x = ctr[0] + (XX[sl] + 0.5 - ctr[0]) / 2
exp_y = ctr[1] + (YY[sl] + 0.5 - ctr[1]) / 2
dxe = float(np.abs(px_s[sl][..., 0] - exp_x).max())
dye = float(np.abs(px_s[sl][..., 1] - exp_y).max())
check(dxe <= 1.0 and dye <= 1.0, f"pixel_xy under scale x2: value = rest px of the shaded point (max err {dxe:.2f} / {dye:.2f} code)")

# =============================================================================================== shader_layer
FW, FH = 480, 240
BG = np.array([51, 76, 128], float)
RECTS = {"plain": (10, 10, 140, 100), "fx": (170, 10, 140, 100), "mask": (330, 10, 140, 100),
         "group": (10, 130, 140, 100), "blend": (170, 130, 140, 100), "diff": (330, 130, 140, 100)}
YF, XF = np.mgrid[0:FH, 0:FW]
XC, YC = XF + 0.5, YF + 0.5


def ring_ref(rc):
    """(colour (FH, FW, 3) 0..1 straight, alpha) of the test ring in rect rc, zero outside the rect."""
    rx, ry, rw, rh = rc
    cx, cy = rx + rw / 2, ry + rh / 2
    d = np.hypot(XC - cx, YC - cy)
    a = np.clip(8.5 - np.abs(d - 35.0), 0, 1)
    u, v = (XC - rx) / rw, (YC - ry) / rh
    c = np.stack([u, 1 - v, 0.25 + 0.5 * u * v], -1)
    inside = (XF >= rx) & (XF < rx + rw) & (YF >= ry) & (YF < ry + rh)
    return np.where(inside[..., None], c, 0), np.where(inside, a, 0), inside


def ring_builder(rc):
    rx, ry, rw, rh = rc
    cx, cy = rx + rw / 2, ry + rh / 2

    def ring(g, px):
        x, y = px
        d = g.op("SQRT", g.op("ADD", g.sqr(g.op("SUBTRACT", x, cx)), g.sqr(g.op("SUBTRACT", y, cy))))
        a = g.clamp01(g.op("SUBTRACT", 8.5, g.op("ABSOLUTE", g.op("SUBTRACT", d, 35.0))))
        u = g.op("DIVIDE", g.op("SUBTRACT", x, rx), float(rw))
        v = g.op("DIVIDE", g.op("SUBTRACT", y, ry), float(rh))
        return g.join_color(u, g.op("SUBTRACT", 1.0, v), g.op("ADD", 0.25, g.op("MULTIPLY", 0.5, g.op("MULTIPLY", u, v)))), a
    return ring


sc = core.new_scene("shader", 1, 2, FW, FH)
core.color_layer("bg", (0, 0, FW, FH), "#334c80", z=0)
L_plain = core.shader_layer("ring plain", RECTS["plain"], ring_builder(RECTS["plain"]), z=1)
L_fx = core.shader_layer("ring fx", RECTS["fx"], ring_builder(RECTS["fx"]), z=1,
                         effects=[fx.brightness(0.8), fx.chromatic_aberration(3, 0)])
L_mask = core.shader_layer("ring mask", RECTS["mask"], ring_builder(RECTS["mask"]), z=1)
mask.add_mask(L_mask, "rect", rect=(350, 30, 100, 60))
L_group = core.shader_layer("ring group", RECTS["group"], ring_builder(RECTS["group"]), z=1)
grp = core.group("G", [L_group], opacity=0.5)
L_blend = core.shader_layer("ring blend", RECTS["blend"], ring_builder(RECTS["blend"]), z=2, blend="multiply")
core.key_opacity(L_blend, 1.0, 1)
core.key_opacity(L_blend, 0.25, 2)
L_diff = core.shader_layer("ring diff", RECTS["diff"], ring_builder(RECTS["diff"]), z=3, blend="difference",
                           kind="ringish", source={"r": 35, "hw": 8})
check(isinstance(L_plain, core.Layer) and L_plain.obj["k2d_kind"] == "shader", "shader_layer returns a Layer with k2d_kind='shader'")
px = frame_px(sc, [1, 2], "shader")


def over(bg, c, a):
    return bg * (1 - a[..., None]) + c * a[..., None]


bg = np.broadcast_to(BG / 255, (FH, FW, 3))
res = {}
c, a, ins = ring_ref(RECTS["plain"])
res["plain"] = (over(bg, c, a) * 255, ins)
c, a, ins = ring_ref(RECTS["fx"])
c = np.clip(c * 0.8, 0, 1)
pm = np.concatenate([c * a[..., None], a[..., None]], -1)             # premultiplied RGBA


def shift(ch, s):                                                   # out[x] = in[x + s]
    o = np.zeros_like(ch)
    if s > 0:
        o[:, :-s] = ch[:, s:]
    elif s < 0:
        o[:, -s:] = ch[:, :s]
    else:
        o = ch.copy()
    return o


P = np.stack([shift(pm[..., 0], 3), pm[..., 1], shift(pm[..., 2], -3)], -1)
A = np.maximum(np.maximum(shift(pm[..., 3], 3), pm[..., 3]), shift(pm[..., 3], -3))
fxbox = ins.copy()
fxbox[:, :] = (XF >= RECTS["fx"][0] - 5) & (XF < RECTS["fx"][0] + RECTS["fx"][2] + 5) & (YF >= RECTS["fx"][1]) & (YF < RECTS["fx"][1] + RECTS["fx"][3])
res["fx"] = ((P + (1 - A[..., None]) * bg) * 255, fxbox)
c, a, ins = ring_ref(RECTS["mask"])
mk = (XF >= 350) & (XF < 450) & (YF >= 30) & (YF < 90)
res["mask"] = (over(bg, c, a * mk) * 255, ins)
c, a, ins = ring_ref(RECTS["group"])
res["group"] = (over(bg, c, a * 0.5) * 255, ins)
c, a, ins = ring_ref(RECTS["diff"])
res["diff"] = (over(bg, np.abs(bg - c), a) * 255, ins)
for f, op in ((1, 1.0), (2, 0.25)):
    c, a, ins = ring_ref(RECTS["blend"])
    ae = a * op
    res_b = over(bg, bg * c, ae) * 255
    for name, (ref, box) in {**res, "blend": (res_b, ins)}.items():
        err = float(np.abs(px[f] - ref)[box].max())
        check(err <= 1.0, f"shader_layer frame {f} [{name}]: max error vs numpy {err:.2f} code (box {int(box.sum())} px)")
# the ring itself must actually be visible (not a trivially empty comparison)
check(float(np.abs(px[1] - BG)[RECTS["plain"][1]:RECTS["plain"][1] + 100, RECTS["plain"][0]:RECTS["plain"][0] + 140].max()) > 60, "the ring is drawn (non-trivial comparison)")

rows = readback.describe(sc)
byname = {r["name"]: r for r in rows}
byname.update({m["name"]: m for r in rows if r["kind"] == "group" for m in r.get("members", [])})
rp = byname["ring plain"]
check(rp["kind"] == "shader" and rp["source"] == {"builder": "ring"} and rp["rect"] == list(RECTS["plain"]) and rp["blend"] == "normal",
      f"readback.describe: kind='shader', source, rect ({rp['kind']}, {rp.get('source')}, {rp.get('rect')})")
rd = byname["ring diff"]
check(rd["kind"] == "ringish" and rd["source"] == {"r": 35, "hw": 8} and rd["blend"] == "difference",
      "readback.describe: caller's own kind + source, blend")
check([e["id"] for e in byname["ring fx"]["effects"]] == ["brightness", "chromatic_aberration"], "readback: fx stack of a shader layer")
check(byname["ring mask"]["masks"][0]["kind"] == "rect" and isinstance(byname["ring blend"]["opacity"], dict), "readback: mask and keyed opacity present")

# bad build() results
for bad, why in ((lambda g, p: 1.0, "not a pair"), (lambda g, p: ((1, 2, 3), "x"), "bad alpha"), (lambda g, p: (3.0, 1.0), "bad colour")):
    sc_bad = core.new_scene("bad", 1, 1, 32, 32)
    try:
        core.shader_layer("bad", (0, 0, 8, 8), bad)
        check(False, f"shader_layer rejects build() returning {why}")
    except ValueError:
        check(True, f"shader_layer rejects build() returning {why} (ValueError)")
# constant colour / number alpha accepted
sc_c = core.new_scene("const", 1, 1, 32, 32)
core.shader_layer("c", (0, 0, 16, 16), lambda g, p: ((1.0, 0.5, 0.0), 0.5))
pc = frame_px(sc_c, [1], "const")[1]
check(np.abs(pc[4, 4] - np.array([128, 64, 0])).max() <= 1.0, f"constant tuple colour + number alpha ({pc[4, 4]})")

# save + reopen (rebuild the main scene: the previous scenes replaced it)
sc = core.new_scene("shader", 1, 2, FW, FH)
core.color_layer("bg", (0, 0, FW, FH), "#334c80", z=0)
a_ = core.shader_layer("ring plain", RECTS["plain"], ring_builder(RECTS["plain"]), z=1)
b_ = core.shader_layer("ring fx", RECTS["fx"], ring_builder(RECTS["fx"]), z=1, effects=[fx.brightness(0.8), fx.chromatic_aberration(3, 0)])
c_ = core.shader_layer("ring mask", RECTS["mask"], ring_builder(RECTS["mask"]), z=1)
mask.add_mask(c_, "rect", rect=(350, 30, 100, 60))
d_ = core.shader_layer("ring group", RECTS["group"], ring_builder(RECTS["group"]), z=1)
core.group("G", [d_], opacity=0.5)
e_ = core.shader_layer("ring blend", RECTS["blend"], ring_builder(RECTS["blend"]), z=2, blend="multiply")
core.key_opacity(e_, 1.0, 1)
core.key_opacity(e_, 0.25, 2)
core.shader_layer("ring diff", RECTS["diff"], ring_builder(RECTS["diff"]), z=3, blend="difference", kind="ringish", source={"r": 35, "hw": 8})
orig = frame_px(sc, [1, 2], "shader_orig")
core.save(OUT / "shader.blend")
info, _ = reopen(OUT / "shader.blend", OUT / "shader_reopen", [1, 2])
if info:
    for f in (1, 2):
        again = core.pixels(OUT / "shader_reopen" / f"F{f:04d}.png")
        d = float(np.abs(again - orig[f]).max())
        check(d == 0 and orig[f].max() > 0, f"shader layers: reopened frame {f} identical to the original render (max diff {d:.0f})")
    kinds = {r["name"]: r["kind"] for r in info["rows"]}
    check(kinds.get("ring plain") == "shader" and kinds.get("ring diff") == "ringish", f"readback in the fresh Blender: kinds {kinds}")

# =============================================================================================== data_image
vals = rng.uniform(-2, 4, (12, 16)).astype(np.float32)
vals[0, 0], vals[0, 1], vals[0, 2], vals[0, 3] = -2.0, 4.0, 1.0 + 2 ** -12, 0.0
big = rng.normal(0, 3, (6, 8)).astype(np.float32)
big[0, :4] = (1 + 2 ** -12, 5000.123, -7.77, 65504.0)
k2 = np.arange(256, dtype=np.float32).reshape(16, 16)
prec = (1.0 + k2 * 2.0 ** -12).astype(np.float32)             # 1 + k * 2^-12: half precision would round k to a multiple of 4

sc = core.new_scene("data", 1, 1, 128, 64)
i_vals = core.data_image("k2dtest_vals", vals)
i_big = core.data_image("k2dtest_big", big)
i_prec = core.data_image("k2dtest_prec", prec)
i_2c = core.data_image("k2dtest_2c", np.stack([big, -big], -1))
i_4c = core.data_image("k2dtest_4c", np.stack([big, big * 2, big * 3, np.full_like(big, 0.5)], -1))
check(all(i.is_float and i.colorspace_settings.is_data and i.colorspace_settings.name == "Non-Color" and i.packed_file
          for i in (i_vals, i_big, i_prec)), "data_image: float, is_data, Non-Color, packed")
check(np.array_equal(core.data_array(i_vals)[..., 0], vals) and np.array_equal(core.data_array(i_vals)[..., 1], vals)
      and np.array_equal(core.data_array(i_vals)[..., 3], np.ones_like(vals)), "data_image (H, W): R = G = B = values, A = 1, row 0 at the top")
d2 = core.data_array(i_2c)
check(np.array_equal(d2[..., 0], big) and np.array_equal(d2[..., 1], -big) and (d2[..., 2] == 0).all() and (d2[..., 3] == 1).all(), "data_image (H, W, 2): R, G, B = 0, A = 1")
check(np.array_equal(core.data_array(i_4c)[..., :4], np.stack([big, big * 2, big * 3, np.full_like(big, 0.5)], -1)), "data_image (H, W, 4): RGBA as given")
check(np.array_equal(core.data_array(i_big)[..., 0], big), "data_image: negatives, > 1, 5000.123, 65504 and 1 + 2^-12 stored exactly (in session)")
again = core.data_image("k2dtest_big", big * 2)
check(again is i_big and np.array_equal(core.data_array(i_big)[..., 0], big * 2), "data_image of an existing name and size refills in place")
core.data_image("k2dtest_big", big)
for bad, why in ((np.array([[np.nan]]), "NaN"), (np.zeros((2, 2, 5)), "5 channels"), (np.zeros(4), "1-D")):
    try:
        core.data_image("k2dtest_bad", bad)
        check(False, f"data_image rejects {why}")
    except ValueError:
        check(True, f"data_image rejects {why} (ValueError)")


def tex_texel(g, px):
    x, y = px
    i, j = g.op("FLOOR", g.op("DIVIDE", x, 4.0)), g.op("FLOOR", g.op("DIVIDE", y, 4.0))
    c, _ = g.texel(i_vals, i, j)
    v = g.split_color(c)[0]
    t = g.clamp01(g.op("DIVIDE", g.op("ADD", v, 2.0), 6.0))
    return g.join_color(t, t, t), 1.0


def tex_prec(g, px):
    x, y = px
    i = g.op("FLOOR", g.op("DIVIDE", g.op("SUBTRACT", x, 64.0), 4.0))
    j = g.op("FLOOR", g.op("DIVIDE", y, 4.0))
    c, _ = g.texel(i_prec, i, j)
    t = g.clamp01(g.op("MULTIPLY", g.op("SUBTRACT", g.split_color(c)[0], 1.0), 4096.0 / 255.0))
    return g.join_color(t, t, t), 1.0


core.shader_layer("texel", (0, 0, 64, 48), tex_texel, z=1)
core.shader_layer("prec", (64, 0, 64, 64), tex_prec, z=2)
core.save(OUT / "data.blend")
px = frame_px(sc, [1], "data")[1]
exp = np.rint(np.clip((np.kron(vals, np.ones((4, 4))) + 2) / 6, 0, 1) * 255)
err = float(np.abs(px[:48, :64, 0] - exp).max())
check(err <= 1.0 and np.array_equal(px[:48, :64, 0], px[:48, :64, 2]), f"texel (i, j) lookup at texel centres: max error {err:.2f} code (values -2..4, row 0 at the top)")
codes = px[:64, 64:128, 0][::4, ::4].ravel()
exact_n = int((codes == np.arange(256)).sum())
print(f"INFO GPU float sampling probe (1 + k*2^-12): {exact_n}/256 texels read back exactly; mean abs code error {np.abs(codes - np.arange(256)).mean():.3f}", flush=True)
prec_err = float(np.abs(codes - np.arange(256)).max())
check(prec_err <= 2.0, f"GPU (Eevee) texture reads of a float32 image are half-float precision: 1 + k*2^-12 comes back within {prec_err:.0f} code of k ({exact_n}/256 exact; 11-bit mantissa)")
info, imgs = reopen(OUT / "data.blend", OUT / "data_reopen", [1])
if info:
    for nm, ref in (("k2dtest_vals", vals), ("k2dtest_big", big), ("k2dtest_prec", prec)):
        got = imgs[nm][..., 0]
        check(np.array_equal(got, ref), f"{nm}: bit-exact after save + reopen (max diff {float(np.abs(got - ref).max()):.1e})")
    check(np.array_equal(imgs["k2dtest_2c"][..., 1], -big) and np.array_equal(imgs["k2dtest_4c"][..., 2], big * 3), "multi-channel data images exact after reopen")
    check(all(v["is_float"] and v["is_data"] and v["packed"] for k, v in info.items() if k.startswith("k2dtest_")), "reopened: float, is_data, packed")
    again = core.pixels(OUT / "data_reopen" / "F0001.png")
    check(np.array_equal(again, px), "reopened texel / precision render identical to the original")

# comp stage effect reading a data image through ctx.image
cmp_arr = rng.uniform(-2, 4, (48, 64, 3)).astype(np.float32)
sc = core.new_scene("ctx", 1, 1, 64, 48)
core.data_image("k2dtest_cmp", cmp_arr)
core.color_layer("white", (0, 0, 64, 48), "#ffffff", z=1, effects=[fx.Effect("k2dtest_probe", {"stretch": 0})])
px = frame_px(sc, [1], "ctx")[1]
ref = np.rint(np.clip((cmp_arr + 2) / 6, 0, 1) * 255)
err = float(np.abs(px - ref).max())
check(err <= 1.0, f"ctx.image in a comp-stage effect: values and orientation match numpy (max error {err:.2f} code)")
core.save(OUT / "ctx.blend")
info, imgs = reopen(OUT / "ctx.blend", OUT / "ctx_reopen", [1])
if info:
    check(np.array_equal(core.pixels(OUT / "ctx_reopen" / "F0001.png"), px) and np.array_equal(imgs["k2dtest_cmp"][..., :3], cmp_arr),
          "ctx.image effect: identical render and bit-exact image after save + reopen")
small = rng.uniform(-2, 4, (12, 16, 3)).astype(np.float32)
sc = core.new_scene("ctx2", 1, 1, 64, 48)
core.data_image("k2dtest_cmp", small)
core.color_layer("white", (0, 0, 64, 48), "#ffffff", z=1, effects=[fx.Effect("k2dtest_probe", {"stretch": 1})])
px = frame_px(sc, [1], "ctx2")[1]
ref = np.rint(np.clip((np.kron(small, np.ones((4, 4, 1))) + 2) / 6, 0, 1) * 255)
err = float(np.abs(px - ref).max())
check(err <= 1.0, f"ctx.image(frame=True) stretches a 16x12 image to the 64x48 frame, nearest (max error {err:.2f} code)")
sc = core.new_scene("ctx4", 1, 1, 64, 64)
core.data_image("k2dtest_cmp", np.repeat(prec[..., None], 3, -1))
core.color_layer("white", (0, 0, 64, 64), "#ffffff", z=1, effects=[fx.Effect("k2dtest_probe", {"stretch": 1, "mode": 1})])
pc = frame_px(sc, [1], "ctx4")[1][..., 0]
codes_c = pc[::4, ::4].ravel()
exact_c = int((codes_c == np.arange(256)).sum())
print(f"INFO compositor (ctx.image) float probe 1 + k*2^-12: {exact_c}/256 codes exact, max abs error {np.abs(codes_c - np.arange(256)).max():.0f}", flush=True)
check(exact_c == 256, f"ctx.image keeps float32 precision in the compositor: {exact_c}/256 codes exact")
try:
    sc = core.new_scene("ctx3", 1, 1, 8, 8)
    core.color_layer("w", (0, 0, 8, 8), "#ffffff", z=1, effects=[fx.Effect("k2dtest_probe", {"stretch": 0})])
    core.finalize(sc)
    check(False, "ctx.image of a missing image raises")
except ValueError as e:
    check("k2dtest_cmp" in str(e), f"ctx.image of a missing image raises ValueError naming it")

# =============================================================================================== exact bilinear lookup
TW, TH, CELLS = 192, 144, 12
tone = rng.uniform(0, 1, (TH, TW)).astype(np.float32)


def bilinear(arr, u, v, mode="extend"):
    """numpy bilinear of a (h, w) array at UV (u, v) (v up, row 0 at the top), texel centres at (i + .5) / w."""
    h, w = arr.shape
    x, y = u * w - 0.5, (1 - v) * h - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx_, fy_ = x - x0, y - y0

    def at(ix, iy):
        if mode == "extend":
            return arr[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)]
        if mode == "repeat":
            return arr[iy % h, ix % w]
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        return np.where(ok, arr[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)], 0.0)
    top = at(x0, y0) * (1 - fx_) + at(x0 + 1, y0) * fx_
    bot = at(x0, y0 + 1) * (1 - fx_) + at(x0 + 1, y0 + 1) * fx_
    return top * (1 - fy_) + bot * fy_


sc = core.new_scene("exact", 1, 1, 400, 200)
img_t = core.data_image("k2dtest_tone", tone)


def cell_builder(rc, cell, interp):
    rx, ry = rc[0], rc[1]

    def build(g, px):
        cx = g.op("FLOOR", g.op("DIVIDE", g.op("SUBTRACT", px[0], rx), float(cell)))
        cy = g.op("FLOOR", g.op("DIVIDE", g.op("SUBTRACT", px[1], ry), float(cell)))
        u = g.op("DIVIDE", g.op("ADD", cx, 0.37), float(CELLS))
        v = g.op("SUBTRACT", 1.0, g.op("DIVIDE", g.op("ADD", cy, 0.61), float(CELLS)))
        col, _ = g.tex(img_t, g._xyz(u, v), "EXTEND", interp)
        t = g.split_color(col)[0]
        return g.join_color(t, t, t), 1.0
    return build


def cell_ref(rc, cell):
    rx, ry, rw, rh = rc
    cx = np.floor((XC4 - rx) / cell)
    cy = np.floor((YC4 - ry) / cell)
    u, v = (cx + 0.37) / CELLS, 1 - (cy + 0.61) / CELLS
    return np.rint(bilinear(tone.astype(np.float64), u, v) * 255)


YF4, XF4 = np.mgrid[0:200, 0:400]
XC4, YC4 = XF4 + 0.5, YF4 + 0.5
LAY = {"lin7": ((0, 0, 84, 84), 7, "Linear"), "exa7": ((90, 0, 84, 84), 7, "Exact"),
       "lin8": ((180, 0, 96, 96), 8, "Linear"), "exa8": ((280, 0, 96, 96), 8, "Exact")}
for nm, (rc, cell, interp) in LAY.items():
    core.shader_layer(nm, rc, cell_builder(rc, cell, interp), z=1)
# REPEAT and CLIP with a UV that leaves 0..1
UVS = (1.6, -0.3)


def edge_builder(rc, extend):
    rx, ry, rw, rh = rc

    def build(g, px):
        u = g.op("ADD", g.op("MULTIPLY", g.op("DIVIDE", g.op("SUBTRACT", px[0], rx), float(rw)), UVS[0]), UVS[1])
        v = g.op("SUBTRACT", 1.0, g.op("ADD", g.op("MULTIPLY", g.op("DIVIDE", g.op("SUBTRACT", px[1], ry), float(rh)), UVS[0]), UVS[1]))
        col, a = g.tex(img_t, g._xyz(u, v), extend, "Exact")
        t = g.split_color(col)[0]
        return g.join_color(t, t, t), a
    return build


R_REP, R_CLIP = (0, 100, 96, 96), (100, 100, 96, 96)
core.shader_layer("repeat", R_REP, edge_builder(R_REP, "REPEAT"), z=1)
core.shader_layer("clip", R_CLIP, edge_builder(R_CLIP, "CLIP"), z=1)
px = frame_px(sc, [1], "exact")[1][..., 0]
stats = {}
for nm, (rc, cell, interp) in LAY.items():
    ref = cell_ref(rc, cell)
    rx, ry, rw, rh = rc
    box = (XF4 >= rx) & (XF4 < rx + rw) & (YF4 >= ry) & (YF4 < ry + rh)
    err = np.abs(px - ref)
    # pixels whose 2 x 2 derivative quad contains a cell border
    lx, ly = XF4 - rx, YF4 - ry
    qx, qy = lx // 2 * 2, ly // 2 * 2
    jumpx = ((qx + 1) // cell) != (qx // cell)
    jumpy = ((qy + 1) // cell) != (qy // cell)
    border = box & (jumpx | jumpy)
    interior = box & ~(jumpx | jumpy)
    stats[nm] = dict(all=float(err[box].max()), mean=float(err[box].mean()), border=float(err[border].max()) if border.any() else 0.0,
                     interior=float(err[interior].max()), n_bad=int((err[box] > 1.0).sum()), n_border=int(border.sum()), n=int(box.sum()),
                     bad_border=int((err[border] > 1.0).sum()) if border.any() else 0)
    s = stats[nm]
    print(f"INFO {nm:5s} cell {cell}: max err {s['all']:.1f} code, mean {s['mean']:.3f}, interior max {s['interior']:.1f}, "
          f"quad-with-jump pixels {s['n_border']} (max {s['border']:.1f}, {s['bad_border']} above 1 code), all >1 code: {s['n_bad']}/{s['n']}", flush=True)
for nm in ("exa7", "exa8"):
    check(stats[nm]["all"] <= 1.0, f"Graph.tex interp='Exact' [{nm}] matches numpy bilinear: max error {stats[nm]['all']:.2f} code over {stats[nm]['n']} px")
check(stats["lin7"]["interior"] <= 1.0, f"Linear lookup is right away from cell jumps (interior max {stats['lin7']['interior']:.2f} code)")
check(stats["lin7"]["n_border"] > 0, f"Linear, cell 7 (odd: borders inside 2x2 quads): mip artefact measured, {stats['lin7']['bad_border']}/{stats['lin7']['n_border']} jump pixels "
      f"off by more than 1 code, max {stats['lin7']['border']:.1f}, mean error {stats['lin7']['mean']:.3f} vs Exact {stats['exa7']['mean']:.3f}")
rep_ref = np.rint(bilinear(tone.astype(np.float64), (((XC4 - R_REP[0]) / 96) * UVS[0] + UVS[1]), 1 - (((YC4 - R_REP[1]) / 96) * UVS[0] + UVS[1]), "repeat") * 255)
box = (XF4 >= R_REP[0]) & (XF4 < R_REP[0] + 96) & (YF4 >= R_REP[1]) & (YF4 < R_REP[1] + 96)
e = float(np.abs(px - rep_ref)[box].max())
check(e <= 1.0, f"Exact + REPEAT with UV outside 0..1: max error {e:.2f} code")
uu, vv = ((XC4 - R_CLIP[0]) / 96) * UVS[0] + UVS[1], 1 - (((YC4 - R_CLIP[1]) / 96) * UVS[0] + UVS[1])
col_ref = bilinear(tone.astype(np.float64), uu, vv, "clip")
alp_ref = bilinear(np.ones((TH, TW)), uu, vv, "clip")
clip_ref = np.rint(col_ref * alp_ref * 255)
box = (XF4 >= R_CLIP[0]) & (XF4 < R_CLIP[0] + 96) & (YF4 >= R_CLIP[1]) & (YF4 < R_CLIP[1] + 96)
e = float(np.abs(px - clip_ref)[box].max())
check(e <= 1.0 and (clip_ref[box] == 0).any(), f"Exact + CLIP (transparent outside, edge texels blend towards 0): max error {e:.2f} code")
try:
    core.LayerMaterial("mm").tex(img_t, None, "MIRROR", "Exact")
    check(False, "Exact + MIRROR raises")
except ValueError:
    check(True, "Exact + MIRROR raises ValueError")

# =============================================================================================== halftone filter=
HW, HH = 160, 100
CELL, ANG = 4.5, -30.0
TONES = {"coarse 32x20": rng.uniform(0.1, 1.0, (20, 32)).astype(np.float32), "picture-size 160x100": rng.uniform(0.1, 1.0, (100, 160)).astype(np.float32)}
sc = core.new_scene("ht", 1, 1, 2 * HW, 2 * HH)
imgs_h = [core.data_image(f"k2dtest_tone_{i}", t) for i, t in enumerate(TONES.values())]


def ht_builder(img, filt):
    def build(g, px):
        col = halftone.halftone(g.tree, None, tone_image=img, uv=g.uv(), size=(HW, HH), cell=CELL, angle=ANG, filter=filt)
        return col, 1.0
    return build


for row, img in enumerate(imgs_h):
    core.shader_layer(f"ht gpu {row}", (0, row * HH, HW, HH), ht_builder(img, "gpu"), z=1)
    core.shader_layer(f"ht exact {row}", (HW, row * HH, HW, HH), ht_builder(img, "exact"), z=1)
pxh = frame_px(sc, [1], "ht")[1]
Y0, X0 = np.mgrid[0:HH, 0:HW]
sx, sy = X0 + 0.5, Y0 + 0.5
a_ = np.deg2rad(ANG)
c_, s_ = np.cos(a_), np.sin(a_)


def rot(x, y, sign):
    return x * c_ + y * s_ * sign, y * c_ - x * s_ * sign


qx, qy = rot(sx, sy, 1)
qx, qy = qx / CELL, qy / CELL
cxc, cyc = np.floor(qx) + 0.5, np.floor(qy) + 0.5
pxc, pyc = rot(cxc, cyc, -1)
pxc, pyc = pxc * CELL, pyc * CELL
lx, ly = (qx - np.floor(qx)) * 2 - 1, (qy - np.floor(qy)) * 2 - 1
ink = np.array([0x6A, 0x67, 0xB6]) / 255
for row, (tname, tarr) in enumerate(TONES.items()):
    tone_c = bilinear(tarr.astype(np.float64), pxc / HW, 1 - pyc / HH)
    k = 1 - tone_c
    radius = 1.52 * k * k
    t = np.clip((radius - np.hypot(lx, ly) + 0.14) / 0.24, 0, 1)
    sm = t * t * (3 - 2 * t)
    cover = 0.9 * sm * (k > 0.02 - 1e-8)
    ht_ref = ((1 - cover[..., None]) * 1.0 + cover[..., None] * ink) * 255
    for nm, off in (("gpu", 0), ("exact", HW)):
        got = pxh[row * HH:(row + 1) * HH, off:off + HW]
        d = np.abs(got - ht_ref)
        n_bad = int((d.max(-1) > 2).sum())
        stats[f"ht_{nm}_{row}"] = dict(mae=float(d.mean()), mx=float(d.max()), n_bad=n_bad)
        print(f"INFO halftone filter={nm:5s} tone {tname:21s} vs numpy: MAE {d.mean():.4f}, max {d.max():.1f} code, "
              f"pixels off by > 2 code: {n_bad}/{HW * HH} ({100 * n_bad / (HW * HH):.2f} %)", flush=True)
    check(stats[f"ht_exact_{row}"]["mx"] <= 3.0, f"halftone(filter='exact'), {tname} tone map, matches the numpy screen: max {stats[f'ht_exact_{row}']['mx']:.1f} code, MAE {stats[f'ht_exact_{row}']['mae']:.4f}")
    check(stats[f"ht_gpu_{row}"]["mae"] > stats[f"ht_exact_{row}"]["mae"], f"halftone default ('gpu'), {tname}: MAE {stats[f'ht_gpu_{row}']['mae']:.4f} vs exact {stats[f'ht_exact_{row}']['mae']:.4f}")
try:
    halftone.halftone(core.LayerMaterial("h2").tree, None, tone_image=imgs_h[0], filter="nope")
    check(False, "halftone rejects an unknown filter")
except ValueError:
    check(True, "halftone rejects an unknown filter (ValueError)")

print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
