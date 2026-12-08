"""blender2dkits lookfx test: ae_glow, hue_saturation, curves, film_grain, fractal_noise_layer on rendered PNG pixels.

Run from the folder that contains the blender2dkits package:  python local_env.py run tests/lookfx/run.py
(or from the folder that contains blender2dkits/: python blender2dkits/tools/run.py blender2dkits/tests/lookfx/run.py)

Layers are drawn 1:1 on an empty (black) frame, so a PNG value is the premultiplied composite * 255. Closed-form parts
(colour formulas, curve points, glow vs a true Gaussian, contrast / brightness / invert / rotation of the noise) are compared
with numpy references; look-alike parts (grain statistics, noise smoothness) are checked by their defining properties.
"""
import colorsys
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
from blender2dkits import check as kcheck
from blender2dkits import core, fx, lookfx, readback
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
MAXERR = {}
TOL = 1.0
TOL_G = 3.0


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def cmp(label, got, exp, tol=TOL, group=None):
    err = float(np.abs(np.asarray(got, float) - np.asarray(exp, float)).max())
    check(err <= tol + 1e-6, f"{label}: max err {err:.3f} (tol {tol})")
    if group:
        MAXERR[group] = max(MAXERR.get(group, 0.0), err)
    return err


def write_png_rgba(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def render(tag, make, frames=(1,), size=None):
    w, h = size
    sc = core.new_scene(tag, 1, max(frames), width=w, height=h)
    make()
    paths = core.render(sc, list(frames), OUT / tag)
    out = [core.pixels(p) for p in paths]
    return out[0] if len(frames) == 1 else out


def img_layer(png, size, effects, z=1):
    return core.image_layer("src", png, (0, 0, size[0], size[1]), z=z, interpolation="Closest", effects=effects)


LUMA = np.array([.2126, .7152, .0722])


def gauss(a, sigma_x, sigma_y=None):
    """Separable true Gaussian (radius 4 sigma), zero outside the frame; a: (H, W[, C])."""
    sigma_y = sigma_x if sigma_y is None else sigma_y
    H, W = a.shape[:2]
    out = a.astype(float)
    for axis, s in ((1, sigma_x), (0, sigma_y)):
        if s <= 0:
            continue
        r = int(np.ceil(4 * s))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
        k /= k.sum()
        pad = [(0, 0)] * out.ndim
        pad[axis] = (r, r)
        p = np.pad(out, pad)
        n = out.shape[axis]
        out = sum(k[i] * np.take(p, np.arange(i, i + n), axis=axis) for i in range(2 * r + 1))
    return out


# ================================================================================ registry / validation
print("== registry and validation")
cat = {r["id"]: r for r in fx.catalog()}
for k in lookfx.IDS:
    check(k in cat and cat[k]["stage"] == "comp", f"{k} registered, comp stage")
for eid, names in (("ae_glow", ("threshold", "radius", "intensity", "softness")),
                   ("hue_saturation", ("hue", "saturation", "lightness", "colorize_hue", "colorize_saturation", "colorize_lightness")),
                   ("curves", ("mix",)),
                   ("film_grain", ("intensity", "size", "softness", "saturation", "shadows", "midtones", "highlights"))):
    rows = {p["name"]: p for p in cat[eid]["params"]}
    check(all(rows[n]["keyable"] for n in names), f"{eid}: every numeric parameter keyable {names}")
check(fx.ae_glow(composite="On Top").params["composite"] == "on_top", "ae_glow composite 'On Top' normalises to 'on_top'")
for bad in (dict(composite="over"), dict(operation="multiply"), dict(dimensions="diagonal"), dict(threshold=1.5)):
    try:
        fx.ae_glow(**bad)
        check(False, f"ae_glow({bad}) rejected")
    except ValueError:
        check(True, f"ae_glow({bad}) rejected")
for bad in (dict(rgb=[(0, 0)]), dict(rgb=[(0, 0), (0, 1)]), dict(r=[(0, 0), (255, 255)]), dict(rgb="x")):
    try:
        fx.curves(**bad)
        check(False, f"curves({bad}) rejected")
    except ValueError:
        check(True, f"curves({bad}) rejected")
check(fx.curves(r=[(1, 1), (0, 0.1)]).params["points"][1] == ((0.0, 0.1), (1.0, 1.0)), "curve points are sorted by x")

# ================================================================================ ae_glow
print("== ae_glow")
GW, GH = (200, 160)
src = np.zeros((GH, GW, 4), np.uint8)
src[30:50, 30:50] = (255, 255, 255, 255)        # luma 1
src[30:50, 120:140] = (230, 153, 77, 255)       # orange, luma ~0.64
src[100:120, 30:50] = (77, 77, 77, 255)         # dark grey, luma 0.3
src[100:120, 120:140] = (255, 255, 255, 128)    # half-transparent white
GPNG = OUT / "glow_src.png"
write_png_rgba(GPNG, src)
C0 = src[..., :3] / 255.0
A0 = src[..., 3] / 255.0
P4 = np.concatenate([C0 * A0[..., None], A0[..., None]], -1)


def glow_ref(t=0.6, radius=10.0, intensity=1.0, softness=0.05, composite="behind", operation="add", colors="original",
             ca=(1, 1, 1), cb=(0, 0, 0), dims="both"):
    L = C0 @ LUMA
    m = np.clip((L - t) / max(softness, 1e-6), 0, 1) if t > 0 else np.ones_like(L)
    s = radius * lookfx.GLOW_SIGMA_PER_RADIUS
    bl = gauss(P4 * m[..., None], 0 if dims == "vertical" else s, 0 if dims == "horizontal" else s)
    if colors == "ab":
        e = np.clip((bl[..., :3] @ LUMA) * intensity, 0, 1)
        col = np.asarray(cb) + e[..., None] * (np.asarray(ca) - np.asarray(cb))
        G = np.concatenate([col * e[..., None], e[..., None]], -1)
    else:
        G = np.clip(bl * intensity, 0, 1)
    o, a, ga = P4, P4[..., 3:], G[..., 3:]
    if composite == "none":
        out = G
    elif composite == "on_top":
        out = o + (1 - a) * G
    elif operation == "add":
        out = np.clip(o + G, 0, 1)
    elif operation == "screen":
        out = o + G - o * G
    else:
        out = np.concatenate([np.maximum(o[..., :3] * ga, G[..., :3] * a) + o[..., :3] * (1 - ga) + G[..., :3] * (1 - a),
                              a + ga - a * ga], -1)
    return out[..., :3] * 255


def glow(tag, frames=(1,), keys=None, **kw):
    def make():
        L = img_layer(GPNG, (GW, GH), [fx.ae_glow(**kw)])
        for (param, value, frame, curve) in (keys or ()):
            fx.of(L)[0].key(param, value, frame, curve=curve)
    return render(tag, make, frames, (GW, GH))


g_none = glow("glow_none", threshold=0.5, composite="none")
cmp("ae_glow composite none (glow alone) vs true Gaussian of the thresholded picture", g_none,
    glow_ref(0.5, composite="none"), TOL_G, "ae_glow")
ring = np.zeros((GH, GW), bool)
ring[85:135, 15:65] = True
check(float(g_none[ring].max()) == 0.0, f"pixels below the threshold (dark grey square, luma 0.3 < 0.5) give no glow "
      f"(max {g_none[ring].max():.0f} around it)")
check(float(g_none[38:42, 10:28].max()) > 0, "the white square glows outside its edge")
prof = g_none[40, 50:75, 0]
expp = glow_ref(0.5, composite="none")[40, 50:75, 0]
check(np.all(np.diff(prof[prof > 2]) <= 1), f"glow falls off monotonically from the edge: {prof[:12].astype(int).tolist()}")
cmp("glow falloff row vs Gaussian formula", prof, expp, TOL_G, "ae_glow")
sim = kcheck.similarity(glow_ref(0.5, composite="none"), g_none)
check(sim["score"] >= 97, f"check.similarity vs numpy reference: {sim['score']}%")
g_half = glow("glow_half", threshold=0.5, composite="none", intensity=0.5)
lin = g_none < 250
err_lin = float(np.abs(g_none[lin] - 2 * g_half[lin]).max())
check(err_lin <= 2.0, f"intensity is linear: glow(I=1) = 2 x glow(I=0.5) within 2 (max err {err_lin:.2f})")
for comp_, op in (("behind", "add"), ("behind", "screen"), ("behind", "lighten"), ("on_top", "add")):
    r = glow(f"glow_{comp_}_{op}", threshold=0.5, intensity=1.5, composite=comp_, operation=op)
    cmp(f"composite {comp_}, operation {op} vs formula", r, glow_ref(0.5, intensity=1.5, composite=comp_, operation=op), TOL_G, "ae_glow")
    if comp_ == "on_top":
        cmp("on_top: the original stays untouched inside the opaque squares", r[30:50, 120:140], C0[30:50, 120:140] * 255, TOL)
    if op == "add" and comp_ == "behind":
        check(float((r[32:48, 122:138] - C0[32:48, 122:138] * 255).min()) > 5, "behind/add brightens the orange square itself")
r = glow("glow_ab", threshold=0.5, composite="none", colors="ab", color_a="#ffe080", color_b="#2040ff", intensity=2.0)
cmp("colors 'ab': lerp(color_b, color_a, e) * e", r, glow_ref(0.5, intensity=2.0, composite="none", colors="ab",
                                                             ca=(1, 224 / 255, 128 / 255), cb=(32 / 255, 64 / 255, 1)), TOL_G, "ae_glow")
r = glow("glow_h", threshold=0.5, composite="none", dimensions="horizontal")
check(float(r[10:28, 32:48].max()) == 0 and float(r[40, 52, 0]) > 20, "dimensions horizontal: no glow above the square, glow beside it")
cmp("dimensions horizontal vs 1-D Gaussian", r, glow_ref(0.5, composite="none", dims="horizontal"), TOL_G, "ae_glow")
r = glow("glow_t0", threshold=0.0, composite="none", radius=6)
cmp("threshold 0: every pixel glows (dark grey too)", r, glow_ref(0.0, radius=6, composite="none"), TOL_G, "ae_glow")
k = glow("glow_keyI", (1, 2, 3), keys=[("intensity", 0.0, 1, "linear"), ("intensity", 2.0, 3, None)], threshold=0.5)
ref1 = glow("glow_I1", threshold=0.5, intensity=1.0)
cmp("keyed intensity 0 -> 2 (linear): frame 2 == static intensity 1", k[1], ref1, TOL)
cmp("keyed intensity: frame 1 == the original", k[0], P4[..., :3] * 255, TOL)
k = glow("glow_keyR", (1, 2, 3), keys=[("radius", 6.0, 1, "linear"), ("radius", 14.0, 3, None)], threshold=0.5, composite="none")
cmp("keyed radius 6 -> 14: frame 2 vs the Gaussian of radius 10", k[1], glow_ref(0.5, radius=10, composite="none"), TOL_G, "ae_glow")

# ================================================================================ hue_saturation
print("== hue_saturation")
COLS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (230, 153, 77), (128, 51, 179), (128, 128, 128),
        (255, 204, 217), (26, 77, 77), (255, 255, 255), (0, 0, 0), (200, 40, 90)]
HW, HH = 120, 80
hs_src = np.zeros((HH, HW, 4), np.uint8)
for i, c in enumerate(COLS):
    y, x = divmod(i, 6)
    hs_src[y * 20:(y + 1) * 20, x * 20:(x + 1) * 20] = (*c, 255)
hs_src[40:60, 0:20] = (230, 153, 77, 128)          # half-transparent orange
hs_src[40:60, 20:40] = (60, 180, 140, 255)
HPNG = OUT / "hs_src.png"
write_png_rgba(HPNG, hs_src)
HC = hs_src[..., :3] / 255.0
HA = hs_src[..., 3:] / 255.0


def hs_ref(hue=0.0, sat=0.0, light=0.0, colorize=0, ch=0.0, cs=25.0, cl=0.0):
    out = np.zeros_like(HC)
    s = sat / 100.0
    f = (1 + min(s, 0)) / max(1 - max(s, 0), 1e-4)
    for y in range(HH):
        for x in range(HW):
            r, g, b = HC[y, x]
            if colorize:
                L = float(np.clip(HC[y, x] @ LUMA, 0, 1))
                c = colorsys.hls_to_rgb((ch / 360.0) % 1.0, L, min(1.0, cs / 100.0))
                lt = cl
            else:
                h, l_, s_ = colorsys.rgb_to_hls(r, g, b)
                c = colorsys.hls_to_rgb((h + hue / 360.0) % 1.0, l_, min(1.0, max(0.0, s_ * f)))
                lt = light
            ln = lt / 100.0
            out[y, x] = np.clip(np.asarray(c) * (1 - abs(ln)) + max(ln, 0), 0, 1)
    return out * HA * 255


def hs(tag, frames=(1,), keys=None, **kw):
    def make():
        L = img_layer(HPNG, (HW, HH), [fx.hue_saturation(**kw)])
        for (param, value, frame, curve) in (keys or ()):
            fx.of(L)[0].key(param, value, frame, curve=curve)
    return render(tag, make, frames, (HW, HH))


r = hs("hs_h120", hue=120)
check(np.abs(r[10, 10] - (0, 255, 0)).max() <= 1, f"hue 120: pure red -> pure green {r[10, 10].tolist()}")
cmp("hue 120 on all patches vs HSL rotation", r, hs_ref(hue=120), 1.5, "hue_saturation")
cmp("hue -75 vs HSL rotation", hs("hs_hm75", hue=-75), hs_ref(hue=-75), 1.5, "hue_saturation")
r = hs("hs_s100", saturation=-100)
check(np.abs(r[10, 10] - 128).max() <= 1 and float(np.abs(r[..., 0] - r[..., 1]).max()) <= 1,
      f"saturation -100: grey of HSL lightness (red -> {r[10, 10].tolist()}, Photoshop / AE), every patch grey")
cmp("saturation -100 vs formula", r, hs_ref(sat=-100), 1.5, "hue_saturation")
cmp("saturation -40 vs formula", hs("hs_sm40", saturation=-40), hs_ref(sat=-40), 1.5, "hue_saturation")
cmp("saturation +50 vs formula (S / (1 - s), clamped)", hs("hs_s50", saturation=50), hs_ref(sat=50), 1.5, "hue_saturation")
r = hs("hs_l100", lightness=100)
check(float(np.abs(r[0:40] - 255).max()) <= 1, "lightness +100 -> white")
r = hs("hs_lm100", lightness=-100)
check(float(r.max()) <= 1, "lightness -100 -> black")
cmp("lightness +40 vs mix to white", hs("hs_l40", lightness=40), hs_ref(light=40), 1.5, "hue_saturation")
cmp("lightness -30 vs mix to black", hs("hs_lm30", lightness=-30), hs_ref(light=-30), 1.5, "hue_saturation")
cmp("hue 30 + saturation 30 + lightness -20 combined", hs("hs_all", hue=30, saturation=30, lightness=-20),
    hs_ref(30, 30, -20), 1.5, "hue_saturation")
cmp("colorize hue 200, saturation 60, lightness 10", hs("hs_col", colorize=1, colorize_hue=200, colorize_saturation=60,
                                                         colorize_lightness=10), hs_ref(colorize=1, ch=200, cs=60, cl=10), 1.5,
    "hue_saturation")
k = hs("hs_key", (1, 2, 3), keys=[("hue", 0.0, 1, "linear"), ("hue", 120.0, 3, None)])
cmp("keyed hue 0 -> 120: frame 2 == hue 60", k[1], hs_ref(hue=60), 1.5, "hue_saturation")
cmp("keyed hue: frame 1 unchanged", k[0], HC * HA * 255, 1.0)

# ================================================================================ curves
print("== curves")
CW, CH = 256, 40
ramp = np.zeros((CH, CW, 4), np.uint8)
ramp[..., :3] = np.arange(256, dtype=np.uint8)[None, :, None]
ramp[..., 3] = 255
ramp[20:, :, 3] = 128                                  # bottom half: half transparent
CPNG = OUT / "ramp.png"
write_png_rgba(CPNG, ramp)
X = np.arange(256) / 255.0


def curves(tag, frames=(1,), keys=None, **kw):
    def make():
        L = img_layer(CPNG, (CW, CH), [fx.curves(**kw)])
        for (param, value, frame, curve) in (keys or ()):
            fx.of(L)[0].key(param, value, frame, curve=curve)
    return render(tag, make, frames, (CW, CH))


r = curves("cv_ident", rgb=[(0, 0), (0.5, 0.5), (1, 1)])
cmp("identity 3-point curve = identity", r[5], np.repeat(X[:, None] * 255, 3, 1), 1.0, "curves")
P3 = [(0, 0), (0.4, 0.6), (1, 1)]
r = curves("cv_3pt", rgb=P3)
for x, y in P3:
    i = int(round(x * 255))
    cmp(f"3-point curve hits ({x}, {y})", r[5, i, 0], y * 255, 1.0, "curves")
check(np.all(np.diff(r[5, :, 0]) >= 0), "3-point curve is monotonic")
cmp("half-transparent row: curve on the straight colour (premultiplied output = curve(x) * alpha)",
    r[30, :, 0], r[5, :, 0] * 128 / 255, 1.0, "curves")
PS = [(0, 0), (0.25, 0.15), (0.75, 0.85), (1, 1)]
rs = curves("cv_s", rgb=PS)
for x, y in PS:
    cmp(f"S-curve hits ({x}, {y})", rs[5, int(round(x * 255)), 0], y * 255, 1.0, "curves")


def natural_spline(pts, xs):
    """Natural cubic spline through pts (the textbook spline AE-style curve tools approximate)."""
    px, py = np.array(pts, float).T
    n = len(px) - 1
    h = np.diff(px)
    A = np.zeros((n + 1, n + 1))
    rhs = np.zeros(n + 1)
    A[0, 0] = A[n, n] = 1
    for i in range(1, n):
        A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        rhs[i] = 3 * ((py[i + 1] - py[i]) / h[i] - (py[i] - py[i - 1]) / h[i - 1])
    c = np.linalg.solve(A, rhs)
    b = (py[1:] - py[:-1]) / h - h * (2 * c[:-1] + c[1:]) / 3
    d = (c[1:] - c[:-1]) / (3 * h)
    j = np.clip(np.searchsorted(px, xs, side="right") - 1, 0, n - 1)
    t = xs - px[j]
    return np.clip(py[j] + b[j] * t + c[j] * t ** 2 + d[j] * t ** 3, 0, 1)


d3 = float(np.abs(r[5, :, 0] - natural_spline(P3, X) * 255).max())
ds = float(np.abs(rs[5, :, 0] - natural_spline(PS, X) * 255).max())
print(f"     Blender Auto-handle curve vs natural cubic spline: 3-point max {d3:.1f}, S-curve max {ds:.1f} code values")
check(d3 <= 12 and ds <= 12, f"Blender's curve stays close to a natural cubic spline between the points ({d3:.1f}, {ds:.1f} <= 12)")
r = curves("cv_lin", rgb=P3, interpolation="linear")
cmp("interpolation 'linear' = piecewise linear", r[5, :, 0], np.interp(X, *np.array(P3).T) * 255, 1.0, "curves")
r = curves("cv_order", rgb=[(0, 0), (1, 0.5)], r=[(0, 0), (0.5, 0.5), (1, 0)], interpolation="linear")
i = 204
check(abs(r[5, i, 0] - 0.4 * 255) <= 1 and abs(r[5, i, 1] - 0.4 * 255) <= 1,
      f"order: master (rgb) curve first, then the channel curve (x 0.8 -> {r[5, i, 0] / 255:.3f}, expect 0.4)")
r = curves("cv_r", r=[(0, 0.2), (1, 0.8)], interpolation="linear")
cmp("red-only curve: red = 0.2 + 0.6 x", r[5, :, 0], (0.2 + 0.6 * X) * 255, 1.0, "curves")
cmp("red-only curve: green / blue untouched", r[5, :, 1:], np.repeat(X[:, None] * 255, 2, 1), 1.0, "curves")
k = curves("cv_key", (1, 2, 3), keys=[("mix", 0.0, 1, "linear"), ("mix", 1.0, 3, None)], rgb=P3, interpolation="linear")
cmp("keyed mix 0 -> 1: frame 2 = halfway between identity and the curve", k[1][5, :, 0],
    (0.5 * X + 0.5 * np.interp(X, *np.array(P3).T)) * 255, 1.0, "curves")

# ================================================================================ fractal noise layer
print("== fractal_noise_layer")
NW = NH = 160


def noise(tag, frames=(1,), keys=None, **kw):
    def make():
        L = lookfx.fractal_noise_layer("noise", (0, 0, NW, NH), **kw)
        for kk in (keys or ()):
            lookfx.key_fractal_noise(L, **kk)
    return render(tag, make, frames, (NW, NH))


base = dict(scale=40, complexity=5)
n0 = noise("fn_base", **base)
n0b = noise("fn_base2", **base)
check(float(np.abs(n0 - n0b).max()) == 0, "same parameters -> identical image")
check(float(np.abs(n0[..., 0] - n0[..., 1]).max()) == 0, "grey noise: R = G = B")
print(f"     basic: mean {n0[..., 0].mean() / 255:.3f}, stdev {n0[..., 0].std() / 255:.3f}")
check(0.4 < n0[..., 0].mean() / 255 < 0.6 and 0.09 < n0[..., 0].std() / 255 < 0.25, "basic noise: mean ~0.5, stdev ~0.15")
c50 = noise("fn_c50", contrast=50, **base)
inside = (n0 > 0) & (n0 < 255)                           # pixels the Clip did not touch
cmp("contrast 50 = (v - 0.5) * 0.5 + 0.5 (unclipped pixels)", c50[inside], ((n0 - 127.5) * 0.5 + 127.5)[inside], 1.0, "fractal")
c200 = noise("fn_c200", contrast=200, **base)
uncl = (n0 > 70) & (n0 < 185)
cmp("contrast 200 = (v - 0.5) * 2 + 0.5 (unclipped pixels)", c200[uncl], ((n0 - 127.5) * 2 + 127.5)[uncl], 2.0, "fractal")
check(abs(c200[..., 0].std() / n0[..., 0].std() - 2) < 0.25, f"contrast 200 doubles the stdev ({c200[..., 0].std() / n0[..., 0].std():.2f})")
b20 = noise("fn_b20", brightness=20, **base)
m = (n0 < 200) & (n0 > 0)
cmp("brightness 20 adds 0.2 (51 code values)", b20[m], n0[m] + 51, 1.0, "fractal")
check(abs((b20[..., 0].mean() - n0[..., 0].mean()) - 51) < 3, "brightness moves the mean by brightness / 100")
inv = noise("fn_inv", invert=True, **base)
cmp("invert: v + inverted = 1", inv + n0, np.full_like(n0, 255.0), 1.0, "fractal")
rot = noise("fn_rot", rotation=90, **base)
cmp("rotation 90 = the pattern turned clockwise about the offset point", rot, np.rot90(n0, k=-1), 1.0, "fractal")
off = noise("fn_off", offset=(NW / 2 + 10, NH / 2), **base)
cmp("offset turbulence +10 px moves the pattern 10 px right", off[:, 10:], n0[:, :-10], 1.0, "fractal")
half = noise("fn_s20", scale=20, complexity=5)
gr = lambda a: np.abs(np.diff(a[..., 0], axis=1)).mean()
ratio = gr(half) / gr(n0)
check(1.5 < ratio < 2.5, f"scale 20 vs 40: the pattern is twice as fine (gradient ratio {ratio:.2f})")
tb = noise("fn_turb", fractal_type="turbulent", **base)
print(f"     turbulent: mean {tb[..., 0].mean() / 255:.3f}, stdev {tb[..., 0].std() / 255:.3f}")
check(float(np.abs(tb - n0).mean()) > 20 and 0.25 < tb[..., 0].mean() / 255 < 0.6, "turbulent type differs (creased), mean 0.25..0.6")
cx = noise("fn_cx2", complexity=1, scale=40)
check(gr(cx) < gr(n0) * 0.8, f"complexity 1 is smoother than 5 (gradient {gr(cx):.2f} vs {gr(n0):.2f})")
col = noise("fn_col", colors=("#200040", "#ffc020"), **base)
v = n0[..., :1] / 255
expc = (np.array([32, 0, 64]) + v * (np.array([255, 192, 32]) - np.array([32, 0, 64])))
cmp("colors (dark, light): lerp(dark, light, v) (v read back from 8 bit)", col, expc, 1.5, "fractal")
sd = noise("fn_seed", seed=3, **base)
check(float(np.abs(sd - n0).mean()) > 15, "seed changes the pattern")
FR = list(range(1, 10))
ev = noise("fn_evo", FR, keys=[dict(evolution=0, frame=1, curve="linear"), dict(evolution=80, frame=9)], **base)
steps = [float(np.abs(ev[i + 1] - ev[i]).mean()) for i in range(8)]
total = float(np.abs(ev[8] - ev[0]).mean())
print(f"     evolution 10 deg / frame: per-frame mean change {[round(s, 2) for s in steps]}, frame 1 -> 9: {total:.2f}")
check(max(steps) < 1.6 * min(steps) and max(steps) < total * 0.5 and min(steps) > 0.2,
      "keyed evolution changes the frames smoothly (even small steps, growing difference)")
e10 = noise("fn_e10", evolution=10, **base)
cmp("keyed evolution frame 2 == static evolution 10", ev[1], e10, 1.0, "fractal")
cmp("keyed evolution frame 1 == static evolution 0", ev[0], n0, 1.0, "fractal")
sc = core.new_scene("fn_rb", 1, 1, width=NW, height=NH)
L = lookfx.fractal_noise_layer("noise", (0, 0, NW, NH), scale=33, complexity=4, fractal_type="turbulent")
row = [r_ for r_ in readback.describe(sc) if r_["name"] == "noise"][0]
check(row.get("kind") == "fractal_noise" and row.get("source", {}).get("scale") == 33.0
      and row["source"]["fractal_type"] == "turbulent", f"readback: kind fractal_noise, source params ({row.get('kind')}, {row.get('source')})")

# ================================================================================ film grain
print("== film_grain")
FW = FH = 200
GREY = (0.5, 0.5, 0.5, 1.0)


def grain(tag, frames=(1,), keys=None, color=GREY, **kw):
    def make():
        L = core.color_layer("c", (0, 0, FW, FH), color, effects=[fx.film_grain(**kw)])
        for (param, value, frame, curve) in (keys or ()):
            fx.of(L)[0].key(param, value, frame, curve=curve)
    return render(tag, make, frames, (FW, FH))


plain = render("gr_plain", lambda: core.color_layer("c", (0, 0, FW, FH), GREY), size=(FW, FH))
g1 = grain("gr_1", (1, 2))
sd1 = g1[0][..., 0].std()
check(abs(g1[0].mean() - plain.mean()) <= 1.0, f"mean preserved within 1 ({g1[0].mean():.2f} vs {plain.mean():.2f})")
target = lookfx.GRAIN_STDEV * 255
check(abs(sd1 / target - 1) < 0.1, f"intensity 1: stdev {sd1:.2f} ~ GRAIN_STDEV * 255 = {target:.2f} (within 10 %)")
MAXERR["film_grain stdev error %"] = abs(sd1 / target - 1) * 100
gh = grain("gr_half", intensity=0.5)
check(abs(gh[..., 0].std() / sd1 - 0.5) < 0.05, f"stdev proportional to intensity (0.5 -> ratio {gh[..., 0].std() / sd1:.3f})")
g2 = grain("gr_2", intensity=2.0)
check(abs(g2[..., 0].std() / sd1 - 2) < 0.15, f"intensity 2 -> ratio {g2[..., 0].std() / sd1:.3f}")
check(float(np.abs(g1[0] - g1[1]).mean()) > 5, f"animated: frames 1 and 2 differ (mean |diff| {np.abs(g1[0] - g1[1]).mean():.2f})")
cc = np.corrcoef(g1[0][..., 0].ravel(), g1[1][..., 0].ravel())[0, 1]
check(abs(cc) < 0.1, f"consecutive frames are uncorrelated (r = {cc:.3f})")
gs = grain("gr_static", (1, 2, 5), animated=0)
check(float(np.abs(gs[0] - gs[1]).max()) == 0 and float(np.abs(gs[0] - gs[2]).max()) == 0, "animated=0: identical grain on every frame")
gseed = grain("gr_seed", seed=7)
check(float(np.abs(gseed - g1[0]).mean()) > 5, "seed changes the pattern")
check(float(np.abs(g1[0][..., 0] - g1[0][..., 1]).max()) == 0, "saturation 0: monochrome grain (R = G = B)")
gc = grain("gr_col", saturation=1.0)
check(float(np.abs(gc[..., 0] - gc[..., 1]).mean()) > 5 and abs(gc[..., 1].std() / sd1 - 1) < 0.15,
      "saturation 1: independent R / G / B grain of the same strength")
g4 = grain("gr_size4", size=4.0)
nb = lambda a: np.corrcoef(a[:, :-1, 0].ravel(), a[:, 1:, 0].ravel())[0, 1]
check(nb(g4) > nb(g1[0]) + 0.3, f"size 4: neighbouring pixels correlated (r {nb(g4):.2f} vs {nb(g1[0]):.2f} at size 1)")
gsoft = grain("gr_soft", size=4.0, softness=1.0)
check(gsoft[..., 0].std() < 0.8 * g4[..., 0].std() and nb(gsoft) > nb(g4) + 0.05,
      f"softness 1 at size 4: softer and weaker grain (stdev {gsoft[..., 0].std():.2f} vs {g4[..., 0].std():.2f}, neighbour r {nb(gsoft):.2f})")
check(abs(g4[..., 0].std() / sd1 - 1) < 0.1, f"size does not change the strength (size 4 stdev ratio {g4[..., 0].std() / sd1:.3f})")
ghl = grain("gr_hi", shadows=0, midtones=0, highlights=1)
check(abs(ghl[..., 0].std() / sd1 - 0.25) < 0.04, f"tonal weights: highlights only on luma 0.5 -> w = 0.25 (ratio {ghl[..., 0].std() / sd1:.3f})")
gdark = grain("gr_dark", color=(0.1, 0.1, 0.1, 1), shadows=0, midtones=0, highlights=1)
check(gdark[..., 0].std() < 0.1 * sd1 + 0.6, f"highlights-only grain nearly vanishes on a dark grey (stdev {gdark[..., 0].std():.2f})")
BLK, WHT = (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0, 1.0)
gadd_b = grain("gr_add_black", color=BLK, intensity=3.0)
gov_b = grain("gr_ov_black", color=BLK, intensity=3.0, blend="overlay")
gsl_b = grain("gr_sl_black", color=BLK, intensity=3.0, blend="soft_light")
check(gadd_b.mean() > 3 and float(gov_b.max()) == 0 and float(gsl_b.max()) == 0,
      f"film_grain blend: 'add' lifts pure black (mean {gadd_b.mean():.1f}); 'overlay' and 'soft_light' leave it at exactly 0")
gov_w = grain("gr_ov_white", color=WHT, intensity=3.0, blend="overlay")
check(float(gov_w.min()) == 255, "film_grain blend 'overlay': pure white stays 255")
gov = grain("gr_ov", blend="overlay")
gsl = grain("gr_sl", blend="soft_light")
check(abs(gov[..., 0].std() / sd1 - 1) < 0.1 and abs(gsl[..., 0].std() / sd1 - 0.5) < 0.07 and abs(gov.mean() - 127.5) <= 1.5,
      f"mid grey: overlay keeps the strength (stdev ratio {gov[..., 0].std() / sd1:.2f}), soft_light halves it "
      f"({gsl[..., 0].std() / sd1:.2f}), the mean stays {gov.mean():.1f}")
gov_d = grain("gr_ov_dark", color=(0.1, 0.1, 0.1, 1), blend="overlay")
check(gov_d[..., 0].std() < 0.45 * sd1, f"overlay on a dark grey (0.1): grain weighted down to 2 c = 0.2 ({gov_d[..., 0].std() / sd1:.2f} of the mid-grey strength)")
k = grain("gr_key", (1, 2, 3), keys=[("intensity", 0.0, 1, "linear"), ("intensity", 2.0, 3, None)])
cmp("keyed intensity 0 -> 2: frame 2 == static intensity 1 (same frame)", k[1], g1[1], 1.0, "film_grain")
cmp("keyed intensity: frame 1 has no grain", k[0], plain, 0.0, "film_grain")

# ================================================================================ save + reopen
print("== save / reopen")
sc = core.new_scene("persist", 1, 3, width=GW, height=GH)
L = img_layer(GPNG, (GW, GH), [fx.ae_glow(0.5, 8, 1.2, composite="behind", operation="screen"), fx.hue_saturation(20, 10, 0),
                                fx.curves(rgb=[(0, 0), (0.5, 0.6), (1, 1)], g=[(0, 0.05), (1, 0.95)]),
                                fx.film_grain(0.8, 1.5, 0.5, saturation=0.3)], z=2)
hs_ = fx.of(L)
hs_[0].key("intensity", 0.5, 1, curve="ease-out")
hs_[0].key("intensity", 1.5, 3)
hs_[1].key("hue", 0.0, 1, curve="linear")
hs_[1].key("hue", 90.0, 3)
hs_[2].key("mix", 1.0, 1, curve="linear")
hs_[2].key("mix", 0.2, 3)
N = lookfx.fractal_noise_layer("noise", (0, 0, GW, GH), scale=30, complexity=4, z=1, colors=("#102030", "#80a0ff"))
lookfx.key_fractal_noise(N, evolution=0, frame=1, curve="linear")
lookfx.key_fractal_noise(N, evolution=90, contrast=150, frame=3)
FRS = [1, 2, 3]
orig = [core.pixels(p) for p in core.render(sc, FRS, OUT / "persist")]
desc = json.loads(json.dumps(readback.describe(sc), sort_keys=True))
effs = [r_["effects"] for r_ in desc if r_["name"] == "src"][0]
check([e["id"] for e in effs] == ["ae_glow", "hue_saturation", "curves", "film_grain"] and isinstance(effs[0]["params"]["intensity"], dict),
      f"describe reports the stack and keyed params: {[e['id'] for e in effs]}")
check(float(np.abs(orig[0] - orig[2]).mean()) > 3, "the persisted scene animates")
blend = OUT / "persist.blend"
core.save(blend)
RE = OUT / "persist_reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend),
       str(HERE / "reopen.py"), "--", str(RE)] + [str(f) for f in FRS]
res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(res.returncode == 0, f"fresh Blender reopen+render exit code {res.returncode}"
      + ("" if res.returncode == 0 else "\n" + (res.stdout or "")[-900:] + (res.stderr or "")[-400:]))
if res.returncode == 0:
    for i, f in enumerate(FRS):
        again = core.pixels(RE / f"F{f:04d}.png")
        d = float(np.abs(again - orig[i]).max())
        check(d == 0 and orig[i].max() > 0, f"reopened frame {f} identical to the original render (max diff {d:.0f})")
    d2 = json.loads((RE / "describe.json").read_text())
    check(d2 == desc, "readback.describe rows identical after reopen")

print("\nmax errors (code values): " + ", ".join(f"{k} {v:.2f}" for k, v in MAXERR.items()))
print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
