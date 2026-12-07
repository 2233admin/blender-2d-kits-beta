"""blender2dkits blend-mode test: all 16 CSS modes vs a numpy W3C reference.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/blend_modes/run.py

Eevee passes are half-float, so colour-dodge / colour-burn / luminosity (ill-conditioned near 1 - c = 0) may differ by more than 1
code value where the reference itself moves that much for a 5e-4 input change; see sensitivity().

Source layer: 256 colours down the rows (hue/sat/value sweep incl. 0 and 1 channels), with alpha 1 in rows 0-191, 128/255 in
rows 192-223 (the half-transparent strip) and 64/255 in rows 224-255. Backdrop: 256 colours along the columns. So every
backdrop colour meets every source colour (65536 pairs). Expected = W3C B(cb, cs) on straight colours, then
cb * (1 - a) + B * a. Tolerance 1 code value. Also: a blend mode on a group, the 'soft_light' alias (and an old-style
stored 'soft_light' property), and save + reopen in a fresh Blender keeping the mode.
"""
import os
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import core
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
N = 256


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


# ---------------------------------------------------------------- palettes (8-bit code values)
def palette(seed):
    rng = np.random.default_rng(seed)
    cols = []
    for r in (0, 255):                                  # all corners (0 and 1 channels)
        for g in (0, 255):
            for b in (0, 255):
                cols.append((r, g, b))
    for v in range(0, 256, 51):                         # greys
        cols.append((v, v, v))
    levels = np.array([0, 64, 128, 192, 255])
    while len(cols) < 96:                               # coarse random hue/sat/value combos incl. extremes
        cols.append(tuple(int(x) for x in rng.choice(levels, 3)))
    while len(cols) < N:                                # fully random
        cols.append(tuple(int(x) for x in rng.integers(0, 256, 3)))
    cols = np.array(cols[:N], dtype=np.uint8)
    return cols[rng.permutation(N)] if seed else cols


BACK = palette(1)
SRC = palette(2)
ALPHA = np.full(N, 255, np.uint8)
ALPHA[192:224] = 128
ALPHA[224:] = 64
back_img = np.zeros((N, N, 4), np.uint8)
back_img[:, :, :3] = BACK[None, :, :]
back_img[:, :, 3] = 255
src_img = np.zeros((N, N, 4), np.uint8)
src_img[:, :, :3] = SRC[:, None, :]
src_img[:, :, 3] = ALPHA[:, None]
write_png_rgba(OUT / "back.png", back_img)
write_png_rgba(OUT / "src.png", src_img)

CB = np.broadcast_to(BACK[None, :, :].astype(float) / 255, (N, N, 3))
CS = np.broadcast_to(SRC[:, None, :].astype(float) / 255, (N, N, 3))
A = (ALPHA.astype(float) / 255)[:, None, None]


# ---------------------------------------------------------------- numpy W3C reference
def lum(c):
    return .3 * c[..., 0] + .59 * c[..., 1] + .11 * c[..., 2]


def clip_color(c):
    l = lum(c)[..., None]
    n, x = c.min(-1, keepdims=True), c.max(-1, keepdims=True)
    with np.errstate(all="ignore"):
        c = np.where(n < 0, l + (c - l) * l / (l - n), c)
        c = np.where(x > 1, l + (c - l) * (1 - l) / (x - l), c)
    return c


def set_lum(c, l):
    return clip_color(c + (l - lum(c))[..., None])


def sat(c):
    return c.max(-1) - c.min(-1)


def set_sat(c, s):
    """W3C: max -> s, min -> 0, mid scaled; all zero when max == min (branch-based, not the node simplification)."""
    out = np.zeros_like(c)
    idx = np.argsort(c, axis=-1)
    lo, mid, hi = (np.take_along_axis(c, idx[..., i:i + 1], -1)[..., 0] for i in range(3))
    with np.errstate(all="ignore"):
        m2 = np.where(hi > lo, (mid - lo) * s / (hi - lo), 0.0)
    hs = np.where(hi > lo, s, 0.0)
    for k, v in ((0, np.zeros_like(lo)), (1, m2), (2, hs)):
        np.put_along_axis(out, idx[..., k:k + 1], v[..., None], -1)
    return out


def blend_fn(mode, b, s):
    with np.errstate(all="ignore"):
        if mode == "normal":
            return s
        if mode == "multiply":
            return b * s
        if mode == "screen":
            return b + s - b * s
        if mode == "hard-light":
            return np.where(s <= .5, b * 2 * s, b + (2 * s - 1) - b * (2 * s - 1))
        if mode == "overlay":
            return blend_fn("hard-light", s, b)
        if mode == "darken":
            return np.minimum(b, s)
        if mode == "lighten":
            return np.maximum(b, s)
        if mode == "color-dodge":
            return np.where(b == 0, 0.0, np.where(s >= 1, 1.0, np.minimum(1.0, b / (1 - s))))
        if mode == "color-burn":
            return np.where(b >= 1, 1.0, np.where(s <= 0, 0.0, 1 - np.minimum(1.0, (1 - b) / s)))
        if mode == "soft-light":
            d = np.where(b <= .25, ((16 * b - 12) * b + 4) * b, np.sqrt(b))
            return np.where(s <= .5, b - (1 - 2 * s) * b * (1 - b), b + (2 * s - 1) * (d - b))
        if mode == "add":
            return np.minimum(1.0, b + s)
        if mode == "difference":
            return np.abs(b - s)
        if mode == "exclusion":
            return b + s - 2 * b * s
        if mode == "hue":
            return set_lum(set_sat(s, sat(b)), lum(b))
        if mode == "saturation":
            return set_lum(set_sat(b, sat(s)), lum(b))
        if mode == "color":
            return set_lum(s, lum(b))
        if mode == "luminosity":
            return set_lum(b, lum(s))
    raise KeyError(mode)


def expected(mode):
    return (CB * (1 - A) + blend_fn(mode, CB, CS) * A) * 255


def build(mode, grouped=False, name="bm"):
    sc = core.new_scene(name, 1, 1, width=N, height=N)
    core.image_layer("back", OUT / "back.png", (0, 0, N, N), z=1, interpolation="Closest")
    src = core.image_layer("src", OUT / "src.png", (0, 0, N, N), z=2, interpolation="Closest",
                           blend="normal" if grouped else mode)
    if grouped:
        core.group("G", [src], z=2, blend=mode)
    return sc


def render_px(sc, tag):
    core.render(sc, [1], OUT / tag)
    return core._pixels(OUT / tag / "F0001.png")


DELTA = 5e-4     # one half-float step just below 1: Eevee's render pass carries about this much error on code values


def sensitivity(mode):
    """How many code values the reference can move when each of the six input channels moves by DELTA (summed). Large only
    where the formula is ill-conditioned (colour-dodge / colour-burn near 1 - c = 0, ClipColor with x close to l)."""
    base = blend_fn(mode, CB, CS)
    tot = np.zeros(base.shape)
    for k in range(3):
        for which in (0, 1):
            step = np.zeros(base.shape)
            for sign in (1, -1):
                cb, cs = CB.copy(), CS.copy()
                tgt = cb if which == 0 else cs
                d = DELTA if which == 0 else DELTA / A[..., 0]      # the source is un-premultiplied: its noise is /alpha
                tgt[..., k] = np.clip(tgt[..., k] + sign * d, 0, 1)
                step = np.maximum(step, np.nan_to_num(np.abs(blend_fn(mode, cb, cs) - base)))
            tot += step
    return tot * A * 255


def compare(mode, got, label):
    exp = expected(mode)
    err = np.abs(got - exp)
    sens = sensitivity(mode)
    good = sens <= 0.25                                 # well-conditioned pixels: the 1 code value requirement applies as is
    worst_good = float(err[good].max())
    over = err - sens
    ok = worst_good <= 1.0 + 1e-6 and float(over.max()) <= 1.0 + 1e-6
    where = ""
    if not ok:
        y, x = np.unravel_index(over.reshape(N, N, 3).max(-1).argmax(), (N, N))
        where = f" at row {y} col {x}: cb {BACK[x]} cs {SRC[y]} a {ALPHA[y]} got {got[y, x]} want {np.round(exp[y, x], 2)}"
    check(ok, f"{label}: max err {float(err.max()):.3f}; on {100 * good.mean():.1f}% well-conditioned px {worst_good:.3f}, "
              f"alpha<1 rows {float(err[192:][good[192:]].max()):.3f}, worst err beyond input-noise allowance "
              f"{float(over.max()):.3f}{where}")
    return worst_good


# ---------------------------------------------------------------- every mode, source layer blend
check(set(core.BLENDS) == {"normal", "multiply", "screen", "overlay", "darken", "lighten", "color-dodge", "color-burn",
                           "hard-light", "soft-light", "difference", "exclusion", "hue", "saturation", "color",
                           "luminosity", "add"} and len(core.BLENDS) == 17, "BLENDS has the 16 CSS names + add")
check(core.norm_blend("linear_dodge") == core.norm_blend("plus-lighter") == "add", "aliases linear-dodge / plus-lighter -> add")
worst_all = 0.0
for mode in core.BLENDS:
    sc = build(mode)
    worst_all = max(worst_all, compare(mode, render_px(sc, mode), f"layer blend {mode}"))
    if mode in ("color-burn", "soft-light", "hue", "saturation", "color", "luminosity"):
        gname = "blender2dkits.blend_" + mode.replace("-", "_")
        check(gname in bpy.data.node_groups, f"node group {gname} exists")
print(f"worst error on well-conditioned pixels over 16 modes: {worst_all:.3f}")

# ---------------------------------------------------------------- group blend
for mode in ("multiply", "hard-light", "color-burn", "luminosity", "difference"):
    sc = build(mode, grouped=True)
    compare(mode, render_px(sc, f"group_{mode}"), f"group blend {mode}")

# ---------------------------------------------------------------- alias / old spelling / validation
sc = build("soft_light")
check(bpy.data.objects["src"]["k2d_blend"] == "soft-light", "'soft_light' is stored as 'soft-light'")
compare("soft-light", render_px(sc, "alias"), "alias 'soft_light'")
bpy.data.objects["src"]["k2d_blend"] = "soft_light"          # a layer from an old .blend file
compare("soft-light", render_px(sc, "old_prop"), "old stored k2d_blend='soft_light'")
for bad in ("plus-darker", "", "soft light"):
    try:
        core.color_layer("bad", (0, 0, 4, 4), "#fff", blend=bad)
        check(False, f"blend={bad!r} is rejected")
    except ValueError:
        check(True, f"blend={bad!r} is rejected")
check(core.norm_blend("Color_Dodge") == "color-dodge", "norm_blend is case/underscore tolerant")

# ---------------------------------------------------------------- text layer / mask layer accept the names
try:
    from blender2dkits import mask
    sc = core.new_scene("m", 1, 1, width=64, height=64)
    mask.points_layer("pts", [(10, 10), (30, 30)], "#ff0000", radius=4, blend="color-burn")
    mask.bars_layer("bars", [(0, 40, 64, 4)], "#00ff00", blend="hue")
    check(bpy.data.objects["pts"]["k2d_blend"] == "color-burn" and bpy.data.objects["bars"]["k2d_blend"] == "hue",
          "mask.points_layer / bars_layer take the new blend names")
except Exception as e:                                       # noqa: BLE001
    check(False, f"mask layers with new blend names: {e!r}")

# ---------------------------------------------------------------- save + reopen keeps the mode
sc = build("hue", name="reopen")
want = render_px(sc, "before_save")
blend_path = OUT / "bm.blend"
core.save(blend_path)
RE = OUT / "reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend_path),
       str(HERE / "reopen.py"), "--", str(RE)]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"fresh Blender reopen+render exit code {r.returncode}"
      + ("" if r.returncode == 0 else "\n" + (r.stdout or "")[-800:] + (r.stderr or "")[-600:]))
if r.returncode == 0:
    got = core._pixels(RE / "F0001.png")
    d = float(np.abs(got - want).max())
    check(d == 0, f"reopened file renders identically (hue, max diff {d})")
    check("MODE hue" in r.stdout, "reopened layer still has k2d_blend='hue'")

print(f"{len(FAIL)} FAIL")
print("FAIL" if FAIL else "PASS")
sys.exit(1 if FAIL else 0)
