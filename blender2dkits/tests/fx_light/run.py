"""blender2dkits fx_light test: drop_shadow, glow, chromatic_aberration vs numpy references on rendered PNG pixels.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/fx_light/run.py

Layers are drawn 1:1 on an empty (black) frame, so a PNG value is premultiplied: out = premult RGBA composite * 255.
Exact parts (integer / half-pixel shifts, interiors, glow == drop_shadow(0,0)) must agree within 1 code value; Gaussian parts
within TOL_G (the calibrated Blur node is a truncated, approximate Gaussian; the measured worst case is printed).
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
import bpy
import numpy as np
from blender2dkits import core, fx, readback
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
W, H = 200, 160
TOL = 1.0
TOL_G = 3.0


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


# source: an opaque orange rect and a half-transparent green rect, away from the frame border
src = np.zeros((H, W, 4), np.uint8)
src[50:90, 60:100] = (230, 120, 30, 255)
src[60:80, 130:150] = (40, 200, 90, 128)
write_png_rgba(OUT / "src.png", src)
C0 = src[..., :3].astype(float) / 255
A0 = src[..., 3].astype(float) / 255
P0 = C0 * A0[..., None]                                  # premultiplied RGB
P4 = np.concatenate([P0, A0[..., None]], -1)             # premultiplied RGBA


# ---------------------------------------------------------------- numpy references
def shift(arr, sx, sy):
    """Content moved by (sx right, sy down) px, bilinear, zero fill (arr: H x W [x C])."""
    out = np.zeros_like(arr, dtype=float)
    fx_, fy_ = int(np.floor(sx)), int(np.floor(sy))
    tx, ty = sx - fx_, sy - fy_
    for ix, wx in ((fx_, 1 - tx), (fx_ + 1, tx)):
        for iy, wy in ((fy_, 1 - ty), (fy_ + 1, ty)):
            if wx * wy == 0:
                continue
            t = np.zeros_like(arr, dtype=float)
            t[max(0, iy):H + min(0, iy), max(0, ix):W + min(0, ix)] = arr[max(0, -iy):H + min(0, -iy), max(0, -ix):W + min(0, -ix)]
            out += wx * wy * t
    return out


def gauss(a, sigma):
    """Separable true Gaussian (radius 4 sigma), zero outside the frame."""
    if sigma <= 0:
        return a
    r = int(np.ceil(4 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(a, ((r, r), (r, r)))
    t = sum(k[i] * p[:, i:i + W] for i in range(2 * r + 1))        # blurred along x, still padded in y
    return sum(k[i] * t[i:i + H] for i in range(2 * r + 1))


def shadow_ref(P, dx, dy, blur, color, gain=1.0):
    """P: premultiplied RGBA (H, W, 4); returns the premultiplied composite * 255 (layer OVER shadow)."""
    A = P[..., 3]
    m = gauss(shift(A, dx, dy), blur)
    cr, cg, cb, ca = color
    al = np.clip(m * gain * ca, 0, 1)
    sh = np.stack([al * cr, al * cg, al * cb], -1)
    return (P[..., :3] + (1 - A)[..., None] * sh) * 255


def build(effects, frames=1, name="t"):
    sc = core.new_scene(name, 1, frames, width=W, height=H)
    L = core.image_layer("src", OUT / "src.png", (0, 0, W, H), z=1, interpolation="Closest", effects=effects)
    return sc, L


def px(sc, tag, frames=(1,)):
    paths = core.render(sc, list(frames), OUT / tag)
    out = {f: core._pixels(p) for f, p in zip(frames, paths)}
    return out[frames[0]] if len(frames) == 1 else out


def cmp(label, got, exp, tol=TOL):
    err = float(np.abs(got - exp).max())
    check(err <= tol + 1e-6, f"{label}: max err {err:.3f} (tol {tol})")
    return err


def render1(effects, tag):
    sc, _ = build(effects, name=tag)
    return px(sc, tag)


# ---------------------------------------------------------------- registry / colour parameter
print("== registry and colour parameter")
cat = {r["id"]: r for r in fx.catalog()}
for k in ("drop_shadow", "glow", "chromatic_aberration"):
    check(k in cat and cat[k]["stage"] == "comp", f"{k} registered, comp stage")
col = next(p for p in cat["drop_shadow"]["params"] if p["name"] == "color")
check(col["type"] == "color" and not col["keyable"] and col["default"] == [0.0, 0.0, 0.0, 1.0], f"catalog colour row {col}")
check(fx.drop_shadow(1, 2, 3, "#ff000080").params["color"] == (1.0, 0.0, 0.0, 128 / 255), "#rrggbbaa parses")
check(fx.drop_shadow(color="rgba(255, 0, 0, 0.5)").params["color"] == (1.0, 0.0, 0.0, 0.5), "rgba() parses")
check(fx.drop_shadow(color=(0.1, 0.2, 0.3)).params["color"] == (0.1, 0.2, 0.3, 1.0), "tuple parses, alpha 1")
check(fx.drop_shadow(color="red").params["color"] == (1.0, 0.0, 0.0, 1.0), "CSS colour names parse (core.rgba syntax)")
for bad in ("nosuchcolour", "#12", (2, 0, 0), (0, 0)):
    try:
        fx.drop_shadow(color=bad)
        check(False, f"bad colour {bad!r} rejected")
    except ValueError:
        check(True, f"bad colour {bad!r} rejected")
sc, L = build([fx.drop_shadow(2, 2, 0, "#000000")], name="keycol")
try:
    fx.of(L)[0].key("color", 0.5, 1)
    check(False, "keying a colour raises")
except ValueError:
    check(True, "keying a colour raises")
try:
    fx.drop_shadow(blur=-1)
    check(False, "negative blur rejected")
except ValueError:
    check(True, "negative blur rejected")

# ---------------------------------------------------------------- drop_shadow
print("== drop_shadow")
BLUE = (0.0, 0.0, 1.0, 1.0)
r = render1([fx.drop_shadow(5, -3, 0, "#0000ff")], "ds_int")
cmp("integer offset (5, -3), blur 0 (CSS +y down: shadow moves up)", r, shadow_ref(P4, 5, -3, 0, BLUE))
r = render1([fx.drop_shadow(2.5, 1.5, 0, "#0000ff")], "ds_frac")
cmp("fractional offset (2.5, 1.5), blur 0 (bilinear)", r, shadow_ref(P4, 2.5, 1.5, 0, BLUE))
r = render1([fx.drop_shadow(0, 0, 0, "#0000ff")], "ds_zero")
cmp("offset 0 blur 0: shadow exactly under the layer (matters where alpha < 1)", r, shadow_ref(P4, 0, 0, 0, BLUE))
SH = (0.0, 0.0, 0.0, 0.6)
r = render1([fx.drop_shadow(6, 4, 4, "rgba(0,0,0,0.6)")], "ds_blur")
exp = shadow_ref(P4, 6, 4, 4, SH)
cmp("blur 4, offset (6, 4), colour alpha 0.6 (whole image)", r, exp, TOL_G)
inner = np.zeros((H, W, 1), bool)
inner[50:90, 60:100] = True
cmp("opaque interior exact", np.where(inner, r, 0), np.where(inner, exp, 0))
# the shadow-only part of the white shadow: x centroid of the left rect's halo = rect centroid shift
r2 = render1([fx.drop_shadow(6, 4, 4, "#ffffff")], "ds_cent")
sh_only = np.where(A0[..., None] > 0, 0, r2)[..., 2][:, :105]
xs = np.arange(W)[None, :105]
cx = (sh_only * xs).sum() / sh_only.sum()
al = gauss(shift(A0, 6, 4), 4)
al[A0 > 0] = 0
al = al[:, :105]
rx = (al * xs).sum() / al.sum()
check(abs(cx - rx) < 0.15, f"shadow-only centroid x {cx:.2f} vs numpy {rx:.2f}")

# ---------------------------------------------------------------- glow
print("== glow")
a = render1([fx.glow(5, "#ffcc00", 1.0)], "glow1")
b = render1([fx.drop_shadow(0, 0, 5, "#ffcc00")], "glow_ds")
d = float(np.abs(a - b).max())
check(d == 0, f"glow(strength 1) is pixel-identical to drop_shadow(0, 0, same blur) (max diff {d})")
cmp("glow strength 1 vs numpy", a, shadow_ref(P4, 0, 0, 5, (1.0, 0.8, 0.0, 1.0)), TOL_G)
a = render1([fx.glow(5, "#ffcc00", 2.5)], "glow25")
cmp("glow strength 2.5 (alpha clipped at 1) vs numpy", a, shadow_ref(P4, 0, 0, 5, (1.0, 0.8, 0.0, 1.0), 2.5), TOL_G)
a = render1([fx.glow(5, "#ffcc0080", 1.0)], "glowa")
cmp("glow colour alpha 0.5 vs numpy", a, shadow_ref(P4, 0, 0, 5, (1.0, 0.8, 0.0, 128 / 255), 1.0), TOL_G)

# ---------------------------------------------------------------- chromatic aberration
print("== chromatic_aberration")


def ca_ref(amount, angle, P=P4):
    t = np.radians(angle)
    ox, oy = amount * np.cos(t), amount * np.sin(t)
    R = shift(P, -ox, -oy)
    B = shift(P, ox, oy)
    return np.stack([R[..., 0], P[..., 1], B[..., 2]], -1) * 255


for amt, ang, tag in ((3, 0, "integer x"), (2, 90, "integer y"), (1.5, 0, "half-pixel x"),
                      (4, 30, "oblique, fractional on both axes"), (-2, 0, "negative amount")):
    r = render1([fx.chromatic_aberration(amt, ang)], f"ca_{amt}_{ang}")
    cmp(f"amount {amt} angle {ang} ({tag})", r, ca_ref(amt, ang))
r = render1([fx.chromatic_aberration(3, 0)], "ca_dir")
row = 70
rc = np.nonzero(r[row, :120, 0] > 100)[0]
gc = np.nonzero(r[row, :120, 1] > 60)[0]
bc = np.nonzero(r[row, :120, 2] > 5)[0]
check((rc.min(), rc.max()) == (57, 96) and (gc.min(), gc.max()) == (60, 99) and (bc.min(), bc.max()) == (63, 102),
      f"direction: red x {rc.min()}..{rc.max()} (left 3), green {gc.min()}..{gc.max()} (fixed), blue {bc.min()}..{bc.max()} (right 3)")
cmp("amount 0 = plain layer", render1([fx.chromatic_aberration(0, 45)], "ca_zero"), P0 * 255)

# ---------------------------------------------------------------- new parameters: glow mode / only, drop_shadow only, chromatic channels
print("== glow mode / only, drop_shadow only, chromatic channels")
GCOL = (0.2, 0.4, 0.6, 1.0)                                   # '#336699'
GB = 4.0
Mg = np.clip(gauss(A0, GB), 0, 1)                             # the glow's alpha (strength 1)
Gp = np.stack([Mg * c for c in GCOL[:3]], -1)                 # premultiplied glow colour
exp_modes = {
    "under": (P0 + (1 - A0)[..., None] * Gp) * 255,
    "over": (Gp + (1 - Mg)[..., None] * P0) * 255,
    "add": np.minimum(P0 + Gp, np.maximum(A0, Mg)[..., None]) * 255,
    "screen": (P0 + Gp - P0 * Gp) * 255,
}
inner = np.zeros((H, W), bool)
inner[58:82, 68:92] = True                                    # deep inside the orange rect, where the glow alpha is 1
for mode, ref in exp_modes.items():
    got = render1([fx.glow(GB, "#336699", 1.0, mode=mode)], f"glow_mode_{mode}")
    e = float(np.abs(got - ref)[inner].max())
    check(e <= TOL_G, f"glow mode='{mode}': inside the layer, {got[70, 80].round(0)} vs expected {ref[70, 80].round(0)} (max err {e:.2f}, tol {TOL_G})")
under = render1([fx.glow(GB, "#336699", 1.0)], "glow_mode_default")
check(float(np.abs(under - render1([fx.glow(GB, "#336699", 1.0, mode="under")], "glow_mode_under2")).max()) == 0,
      "glow: no mode = mode='under' (the existing behaviour, frame identical)")
check(float(np.abs(render1([fx.glow(GB, "#336699", 1.0, mode="add")], "glow_add")[inner] - under[inner]).max()) > 20,
      "glow mode='add' differs from 'under' on the layer itself (the glow now lights it)")
for mode in ("under", "add"):
    got = render1([fx.glow(GB, "#336699", 1.0, mode=mode, only=True)], f"glow_only_{mode}")
    check(float(np.abs(got[inner] - Gp[inner] * 255).max()) <= TOL_G and float(np.abs(got[:20, :20]).max()) == 0,
          f"glow only=True (mode {mode}): the glow alone, the layer itself is gone ({got[70, 80].round(0)} vs {(Gp[70, 80] * 255).round(0)})")
try:
    fx.glow(GB, "#336699", 1.0, mode="burn")
    check(False, "glow mode='burn' rejected")
except ValueError:
    check(True, "glow mode='burn' rejected")
# drop_shadow only: the shifted shadow alone
SC = (0.2, 0.4, 0.6, 1.0)
m_sh = shift(A0, 30, 0)
exp_only = np.stack([m_sh * c for c in SC[:3]], -1) * 255
got = render1([fx.drop_shadow(30, 0, 0, "#336699", only=True)], "ds_only")
cmp("drop_shadow only=True: the shadow alone (shifted copy of the alpha, the layer is not drawn)", got, exp_only)
normal = render1([fx.drop_shadow(30, 0, 0, "#336699")], "ds_normal")
check(float(np.abs(normal[70, 95] - np.array([230, 120, 30])).max()) <= 1.0 and float(np.abs(got[70, 95] - np.array([51, 102, 153])).max()) <= 1.0,
      f"drop_shadow at (95, 70), inside the layer and the shadow: default {normal[70, 95].round(0)} (the layer), only=True {got[70, 95].round(0)} (the shadow)")
# chromatic_aberration channels: the named pair splits, the third channel stays
none_ca = render1([fx.chromatic_aberration(0, 0)], "ca_none")
for pair, still in (("rb", 1), ("rg", 2), ("gb", 0), ("br", 1)):
    got = render1([fx.chromatic_aberration(4, 0, channels=pair)], f"ca_ch_{pair}")
    moved = [c for c in range(3) if c != still]
    check(float(np.abs(got[..., still] - none_ca[..., still]).max()) <= 1.0
          and all(float(np.abs(got[..., c] - none_ca[..., c]).max()) > 20 for c in moved),
          f"chromatic_aberration channels='{pair}': {'RGB'[still]} stays, {'RGB'[moved[0]]} and {'RGB'[moved[1]]} split")
a = render1([fx.chromatic_aberration(4, 0)], "ca_ch_default")
check(float(np.abs(a - render1([fx.chromatic_aberration(4, 0, channels="rb")], "ca_ch_rb2")).max()) == 0, "chromatic_aberration: no channels = 'rb' (frame identical)")
rb = render1([fx.chromatic_aberration(4, 0, channels="rb")], "ca_ch_rb3")
br = render1([fx.chromatic_aberration(4, 0, channels="br")], "ca_ch_br3")
e_rb = max(float(np.abs(rb[..., 0] - shift(P0[..., 0], -4, 0) * 255).max()), float(np.abs(rb[..., 2] - shift(P0[..., 2], 4, 0) * 255).max()))
e_br = max(float(np.abs(br[..., 0] - shift(P0[..., 0], 4, 0) * 255).max()), float(np.abs(br[..., 2] - shift(P0[..., 2], -4, 0) * 255).max()))
check(e_rb <= TOL and e_br <= TOL, f"chromatic_aberration: 'rb' moves R left / B right by 4 px, 'br' the opposite (max err {e_rb:.2f} / {e_br:.2f})")

# ---------------------------------------------------------------- keyed parameters
print("== keys")
sc, L = build([fx.drop_shadow(0, 0, 0, "#0000ff")], 3, "k1")
h = fx.of(L)[0]
h.key("dx", 0.0, 1)
h.key("dx", 6.0, 3)
h.key("dy", 4.0, 1)
fr = px(sc, "key_ds", (1, 2, 3))
cmp("keyed dx at frame 1 (0)", fr[1], shadow_ref(P4, 0, 4, 0, BLUE))
cmp("keyed dx at frame 3 (6)", fr[3], shadow_ref(P4, 6, 4, 0, BLUE))
sc, L = build([fx.glow(0.0, "#ffcc00", 1.0)], 3, "k2")
h = fx.of(L)[0]
h.key("blur", 2.0, 1)
h.key("blur", 6.0, 3)
fr = px(sc, "key_glow", (1, 3))
for f, s in ((1, 2.0), (3, 6.0)):
    st = render1([fx.glow(s, "#ffcc00", 1.0)], f"key_glow_static{f}")
    cmp(f"keyed glow blur at frame {f} vs the static blur {s} render", fr[f], st, TOL)
    cmp(f"keyed glow blur at frame {f} vs numpy", fr[f], shadow_ref(P4, 0, 0, s, (1.0, 0.8, 0.0, 1.0)), TOL_G)
sc, L = build([fx.chromatic_aberration(0.0, 0.0)], 3, "k3")
h = fx.of(L)[0]
h.key("amount", 0.0, 1)
h.key("amount", 3.0, 2)
h.key("angle", 0.0, 1)
h.key("angle", 90.0, 3)
fr = px(sc, "key_ca", (1, 2, 3))
cmp("keyed amount frame 1 (0)", fr[1], P0 * 255)
cmp("keyed amount 3 / angle 0 at frame 2", fr[2], ca_ref(3, 0))
cmp("keyed angle 90 at frame 3", fr[3], ca_ref(3, 90))
sc, L = build([fx.glow(4.0, "#ffcc00", 0.0)], 3, "k4")
h = fx.of(L)[0]
h.key("strength", 0.0, 1)
h.key("strength", 2.0, 2)
fr = px(sc, "key_glow_strength", (1, 2))
cmp("keyed glow strength 0 = plain layer", fr[1], P0 * 255)
cmp("keyed glow strength 2 vs numpy", fr[2], shadow_ref(P4, 0, 0, 4, (1.0, 0.8, 0.0, 1.0), 2.0), TOL_G)

# ---------------------------------------------------------------- order
print("== order")
RED = (1.0, 0.0, 0.0, 1.0)


def gray(c):
    lum = c @ np.array([.2126, .7152, .0722])
    return np.stack([lum, lum, lum], -1)


# [drop_shadow, grayscale]: the shadow is grayed too
base = shadow_ref(P4, 6, 4, 0, RED) / 255
Aout = np.clip(A0 + (1 - A0) * shift(A0, 6, 4), 0, 1)
straight = np.where(Aout[..., None] > 0, base / np.maximum(Aout[..., None], 1e-9), 0)
exp1 = gray(straight) * Aout[..., None] * 255
r1 = render1([fx.drop_shadow(6, 4, 0, "#ff0000"), fx.grayscale(1.0)], "ord1")
cmp("[drop_shadow(red), grayscale]: the shadow is gray", r1, exp1)
# [grayscale, drop_shadow]: layer gray, shadow stays red
Pg = np.concatenate([gray(C0) * A0[..., None], A0[..., None]], -1)
r2 = render1([fx.grayscale(1.0), fx.drop_shadow(6, 4, 0, "#ff0000")], "ord2")
cmp("[grayscale, drop_shadow(red)]: the shadow stays red", r2, shadow_ref(Pg, 6, 4, 0, RED))
check(float(np.abs(r1 - r2).max()) > 50 and r2[..., 0].max() > r2[..., 1].max() + 100 and float(np.abs(r1[..., 0] - r1[..., 1]).max()) <= 1.5,
      "the two orders differ; red survives only when the shadow comes after the filter")

# ---------------------------------------------------------------- group
print("== group")
sc = core.new_scene("grp", 1, 2, width=W, height=H)
ga = core.color_layer("ga", (40, 40, 30, 30), (0.9, 0.5, 0.1, 1), z=1)
gb = core.color_layer("gb", (120, 70, 30, 30), (0.1, 0.5, 0.9, 1), z=2)
core.group("G", [ga, gb], effects=[fx.drop_shadow(5, 4, 0, "#00ff00"), fx.chromatic_aberration(2, 0)])
r = px(sc, "group")
Pg4 = np.zeros((H, W, 4))
Pg4[40:70, 40:70] = (0.9, 0.5, 0.1, 1)
Pg4[70:100, 120:150] = (0.1, 0.5, 0.9, 1)
sh = shadow_ref(Pg4, 5, 4, 0, (0.0, 1.0, 0.0, 1.0)) / 255
full = np.concatenate([sh, (Pg4[..., 3] + (1 - Pg4[..., 3]) * shift(Pg4[..., 3], 5, 4))[..., None]], -1)
cmp("group [drop_shadow, chromatic_aberration] on the member union", r, ca_ref(2, 0, full))

# ---------------------------------------------------------------- save + reopen
print("== save / reopen")
sc = core.new_scene("persist", 1, 4, width=W, height=H)
L = core.image_layer("A", OUT / "src.png", (0, 0, W, H), z=1, interpolation="Closest",
                     effects=[fx.drop_shadow(6, 4, 3, "rgba(10, 20, 30, 0.7)"), fx.glow(3, "#ffcc00", 1.5),
                              fx.chromatic_aberration(2, 20)])
fx.of(L)[0].key("dx", 0.0, 1)
fx.of(L)[0].key("dx", 6.0, 3, curve="ease-out")
fx.of(L)[1].key("blur", 2.0, 1)
fx.of(L)[1].key("blur", 3.0, 4)
fx.of(L)[2].key("amount", 0.0, 1)
fx.of(L)[2].key("amount", 2.0, 4)
c1 = core.color_layer("C", (150, 110, 30, 30), (0.2, 0.8, 0.5, 1), z=2)
core.group("G", [c1], effects=[fx.glow(4, "#ff00ff", 1.0)])
FR = [1, 3, 4]
orig = px(sc, "persist", FR)
desc = json.loads(json.dumps(readback.describe(sc), sort_keys=True))
effs = [r_["effects"] for r_ in desc if r_["name"] == "A"][0]
check([e["id"] for e in effs] == ["drop_shadow", "glow", "chromatic_aberration"]
      and effs[0]["params"]["color"] == [0.0392, 0.0784, 0.1176, 0.7] and isinstance(effs[0]["params"]["dx"], dict),
      f"describe reports the stack, colour as [r,g,b,a], keyed dx as keys: {effs[0]['params']}")
blend = OUT / "persist.blend"
core.save(blend)
RE = OUT / "persist_reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend),
       str(HERE / "reopen.py"), "--", str(RE)] + [str(f) for f in FR]
res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(res.returncode == 0, f"fresh Blender reopen+render exit code {res.returncode}"
      + ("" if res.returncode == 0 else "\n" + (res.stdout or "")[-900:] + (res.stderr or "")[-400:]))
if res.returncode == 0:
    for f in FR:
        again = core._pixels(RE / f"F{f:04d}.png")
        d = float(np.abs(again - orig[f]).max())
        check(d == 0 and orig[f].max() > 0, f"reopened frame {f} identical to the original render (max diff {d:.0f})")
    d2 = json.loads((RE / "describe.json").read_text())
    check(d2 == desc, "readback.describe rows identical after reopen")

print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
