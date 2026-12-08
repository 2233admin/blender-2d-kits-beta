"""blender2dkits fx_more test: levels, gradient_map, duotone, threshold, posterize, vignette, displace, color_matrix,
component_transfer, glow(threshold) and fx.parse_color vs numpy references on rendered PNG pixels.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/fx_more/run.py

Source: a 256 x 256 image (8-bit code values: R = x, G = y, B = a mix of both) with alpha 255 / 255 / 255 / 128 / 64 / 0 by row, drawn
1:1 over black, so the PNG value of a pixel is premultiplied: out = f(straight colour, alpha) * alpha * 255. Shader effects are
checked as a leading material effect, behind a no-op comp effect (`fx.blur(0)`, so they run in the compositor) and on a group of two
half-height layers. A step function (threshold, posterize bin edges, glow threshold) flips on half-float noise right at its edge,
so pixels within a stated margin of an edge are left out of that comparison (as tests/fx does).
"""
import hashlib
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
from blender2dkits import core, fx
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
GOLD = HERE / "golden"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
N = 256
TOL = 1.0


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def raises(fn, *what):
    try:
        fn()
    except ValueError as e:
        return all(w in str(e) for w in what)
    except Exception as e:                                     # noqa: BLE001
        print("  unexpected", type(e).__name__, e)
    return False


def write_png_rgba(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def sweep(w, h):
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.zeros((h, w, 4), np.uint8)
    a[..., 0] = (xx * 255 // max(w - 1, 1))
    a[..., 1] = (yy * 255 // max(h - 1, 1))
    a[..., 2] = (xx * 3 + yy * 5) % 256
    a[:6, :6, :3] = 0
    a[:6, -6:, :3] = 255
    a[-6:, :6, :3] = (255, 0, 0)
    a[-6:, -6:, :3] = (0, 255, 255)
    a[..., 3] = np.array([255, 255, 255, 128, 64, 0], np.uint8)[yy % 6]
    return a


img = sweep(N, N)
write_png_rgba(OUT / "src.png", img)
write_png_rgba(OUT / "top.png", img[:N // 2])
write_png_rgba(OUT / "bottom.png", img[N // 2:])
C0 = img[..., :3].astype(float) / 255
A0 = img[..., 3].astype(float) / 255
LUMA = np.array([.2126, .7152, .0722])
L0 = C0 @ LUMA


def clamp(x):
    return np.clip(x, 0.0, 1.0)


def build(effects, frames=1, name="fm", w=N, h=N, src="src.png", size=None):
    sc = core.new_scene(name, 1, frames, width=w, height=h)
    L = core.image_layer("src", OUT / src, (0, 0, w, h), z=1, interpolation="Closest", effects=effects)
    return sc, L


def px(sc, tag, frames=(1,)):
    paths = core.render(sc, list(frames), OUT / tag)
    out = {f: core._pixels(p) for f, p in zip(frames, paths)}
    return out[frames[0]] if len(frames) == 1 else out


def premult(c, a):
    return c * a[..., None] * 255


def cmp(label, got, exp, tol=TOL, ignore=None):
    err = np.abs(got - exp)
    if ignore is not None:
        err = np.where(ignore[..., None], 0, err)
    e = float(err.max())
    check(e <= tol + 1e-6, f"{label}: max err {e:.3f} (tol {tol})")
    return e


def run_modes(label, mk, ref, tol=TOL, ignore=None, comp_only=False, c=None, a=None):
    """Render effect list `mk()` in the material, in the compositor and on a group; compare each with ref(C0, A0)."""
    c = C0 if c is None else c
    a = A0 if a is None else a
    cc, aa = ref(c, a)
    # the compositor pass is premultiplied: the colour under alpha 0 is gone (0), which matters to an effect that raises alpha
    cz, az = ref(np.where(a[..., None] > 0, c, 0.0), a)
    exp, exp_z = premult(cc, aa), premult(cz, az)
    worst = {}
    for mode in (("comp", "group") if comp_only else ("mat", "comp", "group")):
        if mode == "group":
            sc = core.new_scene("grp", 1, 1, width=N, height=N)
            A = core.image_layer("top", OUT / "top.png", (0, 0, N, N // 2), z=1, interpolation="Closest")
            B = core.image_layer("bottom", OUT / "bottom.png", (0, N // 2, N, N // 2), z=2, interpolation="Closest")
            core.group("G", [A, B], effects=mk())
        elif mode == "comp":
            sc, L = build([fx.blur(0)] + mk())
            check(fx.has_comp(L), f"{label}: runs in the compositor")
        else:
            sc, L = build(mk())
            check(not fx.has_comp(L), f"{label}: leading shader effect (material)")
        worst[mode] = cmp(f"{label} [{mode}]", px(sc, f"{label.replace(' ', '_')}_{mode}"), exp if mode == "mat" else exp_z, tol, ignore)
    return worst


# ---------------------------------------------------------------- references on straight colour c (H, W, 3) and alpha a (H, W)
def ref_levels(ib=0.0, iw=1.0, gam=1.0, ob=0.0, ow=1.0, w=(1.0, 1.0, 1.0)):
    def f(c, a):
        x = clamp((c - ib) / max(iw - ib, 1e-6))
        lv = clamp(ob + x ** (1.0 / gam) * (ow - ob))
        return clamp(c + np.array(w) * (lv - c)), a
    return f


def stops_ref(stops):
    pos = np.array([s[0] for s in stops])
    cols = np.array([s[1] for s in stops], float)

    def f(c, a):
        t = c @ LUMA
        out = np.stack([np.interp(t, pos, cols[:, k]) for k in range(4)], -1)
        return out[..., :3], a * out[..., 3]
    return f


def ref_threshold(level, soft):
    def f(c, a):
        v = clamp(((c @ LUMA) - level) / max(soft, 1e-6) + 0.5)
        return np.stack([v, v, v], -1), a
    return f


def ref_posterize(n):
    return lambda c, a: (clamp(np.floor(c * n) / (n - 1)), a)


def ref_matrix(M):
    M = np.array(M, float).reshape(4, 5)

    def f(c, a):
        s = np.concatenate([c, a[..., None], np.ones_like(a)[..., None]], -1)
        o = clamp(s @ M.T)
        return o[..., :3], o[..., 3]
    return f


def tf(kind, v, x):
    if kind == "identity":
        return x
    if kind == "linear":
        return clamp(v[0] * x + v[1])
    if kind == "gamma":
        return clamp(v[0] * x ** v[1] + v[2])
    vals = np.array(v, float)
    if kind == "table":
        n = len(vals) - 1
        k = np.minimum(np.floor(x * n), n - 1).astype(int)
        return clamp(vals[k] + (x - k / n) * n * (vals[k + 1] - vals[k]))
    n = len(vals)
    return clamp(vals[np.minimum(np.floor(x * n), n - 1).astype(int)])


def ref_ct(r=("identity",), g=("identity",), b=("identity",), a=("identity",)):
    def one(fn, x):
        return tf(fn[0], fn[1:] if fn[0] in ("linear", "gamma") else (fn[1] if len(fn) > 1 else None), x)

    def f(c, al):
        return np.stack([one(fn, c[..., i]) for i, fn in enumerate((r, g, b))], -1), one(a, al)
    return f


def edge_margin(x, step, margin):
    """True where x is within `margin` of a multiple of `step`."""
    k = np.abs(x / step - np.round(x / step))
    return k * step < margin


# ---------------------------------------------------------------- registry, parse_color, validation
print("== registry / parse_color / validation")
cat = {r["id"]: r for r in fx.catalog()}
NEW = {"levels": "shader", "gradient_map": "shader", "duotone": "shader", "threshold": "shader", "posterize": "shader",
       "color_matrix": "shader", "component_transfer": "shader", "vignette": "comp", "displace": "comp"}
for k, st in NEW.items():
    check(k in cat and cat[k]["stage"] == st and cat[k]["doc"], f"{k} registered, stage {st}, documented")
check([p["name"] for p in cat["glow"]["params"]] == ["blur", "color", "strength", "threshold", "knee", "mode", "only"], "glow: threshold and knee, then mode and only, appended")
check(fx.glow(5, "#ffcc00", 1.0).params["threshold"] == 0.0 and fx.glow(5, "#ffcc00", 1.0, None).params["threshold"] == 0.0,
      "glow threshold default / None = 0 (off)")
rb = fx.parse_color
check(rb("rebeccapurple") == (0.4, 0.2, 0.6, 1.0), "colour name")
check(rb("RED") == (1.0, 0.0, 0.0, 1.0) and rb("transparent") == (0.0, 0.0, 0.0, 0.0), "name is case-insensitive; transparent")
check(all(abs(a - b) < 1e-6 for a, b in zip(rb("hsl(120, 100%, 25%)"), (0.0, 0.5, 0.0, 1.0))), "hsl()")
check(all(abs(a - b) < 1e-6 for a, b in zip(rb("hsla(0 100% 50% / 50%)"), (1.0, 0.0, 0.0, 0.5))), "hsla space syntax with percent alpha")
check(rb("rgb(100%, 0%, 50%)") == (1.0, 0.0, 0.5, 1.0), "rgb() with percentages")
check(rb("#f008") == (1.0, 0.0, 0.0, 136 / 255), "#rgba")
check(rb("#ff000080") == (1.0, 0.0, 0.0, 128 / 255) and rb("rgba(255, 0, 0, 0.5)") == (1.0, 0.0, 0.0, 0.5), "old spellings still parse")
check(rb((0.1, 0.2, 0.3)) == (0.1, 0.2, 0.3, 1.0), "tuple")
check(fx.drop_shadow(color="gold").params["color"] == (1.0, 215 / 255, 0.0, 1.0), "an effect colour takes a CSS name")
for bad in ("nosuchcolour", "#12", (2, 0, 0), (0, 0), "rgb(1, 2)"):
    check(raises(lambda: rb(bad), "colour"), f"bad colour {bad!r} rejected")
check(raises(lambda: fx.levels(in_black=2), "in_black"), "levels in_black out of range")
check(raises(lambda: fx.levels(gamma=0), "gamma"), "levels gamma 0 rejected")
check(raises(lambda: fx.posterize(1), "levels") and raises(lambda: fx.posterize(2.5), "whole"), "posterize levels: 2.. whole numbers")
check(raises(lambda: fx.gradient_map([]), "stops") and raises(lambda: fx.gradient_map([(0, "red")]) and fx.gradient_map([(1, "red"), (0, "blue")]), "decrease"),
      "gradient_map: empty / decreasing stops rejected")
check(raises(lambda: fx.gradient_map([(0, "nope"), (1, "red")]), "colour") and raises(lambda: fx.gradient_map([(0,)]), "stop is"),
      "gradient_map: bad colour / bad stop rejected")
check(raises(lambda: fx.color_matrix([1] * 19), "20") and raises(lambda: fx.color_matrix(m00="x"), "m00"), "color_matrix: 19 numbers / bad entry rejected")
check(raises(lambda: fx.component_transfer(r=("spline", 1)), "unknown") and raises(lambda: fx.component_transfer(a=("table", 3)), "list")
      and raises(lambda: fx.component_transfer(a=("linear", "x")), "slope"), "component_transfer: bad functions rejected")
check(raises(lambda: fx.displace(), "map") and raises(lambda: fx.displace(map=3.5), "map"), "displace: map required, wrong type rejected")
check(fx.component_transfer(a=("linear", 0.5)).params["a"] == ("linear", 0.5, 0.0)
      and fx.component_transfer(g={"type": "gamma", "exponent": 2.2}).params["g"] == ("gamma", 1.0, 2.2, 0.0)
      and fx.component_transfer(r={"type": "table", "tableValues": [0, 1]}).params["r"] == ("table", (0.0, 1.0))
      and fx.component_transfer().params["a"] == ("identity",), "component_transfer: spellings normalise (tuple, SVG-style dict, None)")
check(fx.gradient_map([(0, "red"), (1, "#00f", 0.5)]).params["stops"] == ((0.0, (1.0, 0.0, 0.0, 1.0)), (1.0, (0.0, 0.0, 1.0, 0.5))),
      "gradient_map stops normalise: CSS colour + separate alpha")
dm = fx.displace(map=np.zeros((4, 4, 2), np.float32), scale_x=3, channel_y="B")
check(dm.params["map"].startswith("k2d_fxmap_") and dm.params["scale_y"] == 3 and dm.params["channel_y"] == 2
      and bpy.data.images.get(dm.params["map"]) is not None, "displace(map=ndarray): data image made, scale_y defaults to scale_x, channel letters")
sc0, L0_ = build([fx.posterize(4), fx.component_transfer(a=("linear", 0.5))], name="statics")
for hnd, prm in ((fx.of(L0_)[0], "levels"), (fx.of(L0_)[1], "a")):
    check(raises(lambda: hnd.key(prm, 3, 1), "static"), f"keying the static parameter {prm} raises")

# ---------------------------------------------------------------- levels
print("== levels")
check(float(np.abs(px(build([fx.levels()])[0], "lv_id") - premult(C0, A0)).max()) <= TOL, "default levels = identity")
for kw, tag in (({"in_black": 0.2, "in_white": 0.8}, "input range"), ({"gamma": 2.2}, "gamma 2.2"), ({"gamma": 0.5}, "gamma 0.5"),
                ({"out_black": 0.1, "out_white": 0.7}, "output range"),
                ({"in_black": 0.1, "in_white": 0.9, "gamma": 1.6, "out_black": 0.05, "out_white": 0.95}, "all five"),
                ({"in_black": 0.5, "in_white": 0.5, "gamma": 1.0}, "in_white = in_black (hard step)"),
                ({"gamma": 1.8, "r": 0.0, "g": 1.0, "b": 0.5}, "per-channel shares r 0, g 1, b 0.5")):
    f = ref_levels(kw.get("in_black", 0.0), kw.get("in_white", 1.0), kw.get("gamma", 1.0), kw.get("out_black", 0.0), kw.get("out_white", 1.0),
                   (kw.get("r", 1.0), kw.get("g", 1.0), kw.get("b", 1.0)))
    ign = None
    if "hard step" in tag:
        ign = (np.abs(C0 - 0.5) < 0.012).any(-1)
    run_modes(f"levels {tag}", lambda kw=kw: [fx.levels(**kw)], f, TOL, ign)

# ---------------------------------------------------------------- gradient_map, duotone
print("== gradient_map / duotone")
ST = [(0.0, (0.05, 0.0, 0.3, 1.0)), (0.35, (0.8, 0.1, 0.2, 1.0)), (0.7, (1.0, 0.7, 0.1, 1.0)), (1.0, (1.0, 1.0, 0.9, 1.0))]
run_modes("gradient_map 4 stops", lambda: [fx.gradient_map([(p, c[:3]) for p, c in ST])], stops_ref(ST))
ST2 = [(0.2, (0.0, 0.0, 0.0, 1.0)), (0.8, (1.0, 0.5, 0.0, 0.4))]
run_modes("gradient_map stop alpha, held ends", lambda: [fx.gradient_map([(0.2, "#000"), (0.8, "#ff8000", 0.4)])], stops_ref(ST2))
run_modes("gradient_map one stop", lambda: [fx.gradient_map([(0.5, "teal")])], lambda c, a: (np.ones_like(c) * np.array([0, 128 / 255, 128 / 255]), a))
STEP = [(0.0, (0, 0, 0, 1)), (0.5, (0, 0, 0, 1)), (0.5, (1, 1, 1, 1)), (1.0, (1, 1, 1, 1))]
run_modes("gradient_map hard step at 0.5", lambda: [fx.gradient_map([(p, c[:3]) for p, c in STEP])],
          lambda c, a: (np.repeat((c @ LUMA > 0.5).astype(float)[..., None], 3, -1), a), TOL, np.abs(L0 - 0.5) < 0.012)
DUO = [(0.0, (0.1, 0.0, 0.3, 1.0)), (1.0, (1.0, 0.8, 0.2, 1.0))]
run_modes("duotone", lambda: [fx.duotone("#1a004d", "#ffcc33")], stops_ref([(0.0, (26 / 255, 0, 77 / 255, 1)), (1.0, (1, 0.8, 0.2, 1))]))
run_modes("duotone colour alphas", lambda: [fx.duotone("rgba(0, 0, 0, 0.5)", "white")],
          stops_ref([(0.0, (0, 0, 0, 0.5)), (1.0, (1, 1, 1, 1))]))
d1 = px(build([fx.duotone("#1a004d", "#ffcc33")])[0], "duo_a")
d2 = px(build([fx.gradient_map([(0, "#1a004d"), (1, "#ffcc33")])])[0], "duo_b")
check(float(np.abs(d1 - d2).max()) <= TOL, f"duotone == gradient_map with the two stops (max diff {float(np.abs(d1 - d2).max()):.2f})")

# ---------------------------------------------------------------- threshold, posterize
print("== threshold / posterize")
for lvl, soft in ((0.5, 0.0), (0.3, 0.0), (0.45, 0.3), (0.6, 1.0)):
    ign = np.abs(L0 - lvl) < 0.012 if soft == 0 else None
    run_modes(f"threshold {lvl} soft {soft}", lambda l=lvl, s=soft: [fx.threshold(l, s)], ref_threshold(lvl, soft), TOL, ign)
for n in (2, 4, 5, 16):
    ign = edge_margin(C0 * n, 1.0, 0.012 * n).any(-1)
    run_modes(f"posterize {n}", lambda n=n: [fx.posterize(n)], ref_posterize(n), TOL, ign)

# ---------------------------------------------------------------- color_matrix, component_transfer
print("== color_matrix / component_transfer")
check(float(np.abs(px(build([fx.color_matrix([1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0])])[0], "cm_id") - premult(C0, A0)).max()) <= TOL,
      "identity matrix = plain layer")
M1 = [[0.393, 0.769, 0.189, 0, 0], [0.349, 0.686, 0.168, 0, 0], [0.272, 0.534, 0.131, 0, 0], [0, 0, 0, 1, 0]]       # the sepia matrix
run_modes("color_matrix sepia", lambda: [fx.color_matrix(M1)], ref_matrix(M1))
rng = np.random.default_rng(7)
M2 = rng.uniform(-0.6, 1.0, (4, 5))
M2[:, 4] = rng.uniform(-0.2, 0.2, 4)
M2[3] = [0.1, -0.05, 0.2, 0.9, 0.05]
run_modes("color_matrix random 4x5 with offsets and an alpha row", lambda: [fx.color_matrix(M2.tolist())], ref_matrix(M2), 1.5)
M3 = [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0.5, 0.1]                                                   # alpha slope, flat list
run_modes("color_matrix alpha = 0.5 a + 0.1 (flat list)", lambda: [fx.color_matrix(M3)], ref_matrix(M3))
run_modes("color_matrix constant row (all weights 0)", lambda: [fx.color_matrix(m00=0.0, m04=0.25)], ref_matrix([[0, 0, 0, 0, 0.25], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]]))
FUNCS = {
    "linear r, gamma g, table b, discrete a": dict(r=("linear", 1.4, -0.2), g=("gamma", 1.0, 2.2, 0.0), b=("table", [0, 0.9, 0.2, 1]),
                                                   a=("discrete", [0.0, 0.5, 1.0])),
    "table 2 values (identity-like) + gamma amplitude/offset": dict(r=("table", [0.2, 0.8]), g=("gamma", 0.8, 0.6, 0.1)),
    "alpha slope 0.5 (paper-grain feFuncA)": dict(a=("linear", 0.5)),
    "discrete 4 values on RGB": dict(r=("discrete", [0.1, 0.4, 0.7, 1.0]), g=("discrete", [1, 0]), b=("discrete", [0.3])),
    "single-value table": dict(r=("table", [0.6])),
}
for tag, kw in FUNCS.items():
    norm = {k: fx._norm_func(v) for k, v in kw.items()}
    ign = None
    if "discrete" in tag:      # a bin edge flips on half-float noise
        ign = np.zeros(C0.shape[:2], bool)
        for k, ch in (("r", 0), ("g", 1), ("b", 2)):
            if k in kw and kw[k][0] == "discrete":
                ign |= edge_margin(C0[..., ch] * len(kw[k][1]), 1.0, 0.012 * len(kw[k][1]))
        if "a" in kw:
            ign |= edge_margin(A0 * len(kw["a"][1]), 1.0, 0.012 * len(kw["a"][1]))
    ref = ref_ct(**{k: (v if v[0] != "table" or len(v[1]) > 1 else ("discrete", v[1])) for k, v in norm.items()})
    run_modes(f"component_transfer {tag}", lambda kw=kw: [fx.component_transfer(**kw)], ref, 1.5, ign)

# ---------------------------------------------------------------- glow threshold
print("== glow threshold")
GS = np.zeros((160, 200, 4), np.uint8)
GS[50:90, 60:100] = (230, 120, 30, 255)
GS[60:80, 130:150] = (40, 200, 90, 128)
write_png_rgba(OUT / "gsrc.png", GS)
GW, GH = 200, 160


def pxg(made, tag):
    return px(made[0], tag)


def grender(effects, tag, frames=1):
    sc = core.new_scene(tag, 1, frames, width=GW, height=GH)
    L = core.image_layer("g", OUT / "gsrc.png", (0, 0, GW, GH), z=1, interpolation="Closest", effects=effects)
    return sc, L


gold_ok = {}
for fxe, gold in ((fx.glow(5, "#ffcc00", 1.0), "glow_5_ffcc00_1.png"), (fx.glow(5, "#ffcc00", 1.0, None), "glow_5_ffcc00_1.png"),
                  (fx.glow(5, "#ffcc00", 1.0, threshold=0.0, knee=0.5), "glow_5_ffcc00_1.png"),
                  (fx.glow(5, "#ffcc00", 2.5), "glow_5_ffcc00_2.5.png"), (fx.glow(5, "#ffcc0080", 1.0), "glow_5_ffcc0080_1.png")):
    got = pxg(grender([fxe], "gold"), "gold")
    want = core._pixels(GOLD / gold)
    d = float(np.abs(got - want).max())
    check(d == 0, f"glow {fxe.params['blur'], fxe.params['strength'], fxe.params['color'][3], fxe.params['threshold'], fxe.params['knee']} "
                  f"is pixel-identical to the render made before thresholds existed ({gold}), max diff {d}")
GP = GS.astype(float) / 255
GA = GP[..., 3]
GC = GP[..., :3]
GL = GC @ LUMA


def gauss(a, sigma):
    r = int(np.ceil(4 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(a, ((r, r), (r, r)))
    t = sum(k[i] * p[:, i:i + GW] for i in range(2 * r + 1))
    return sum(k[i] * t[i:i + GH] for i in range(2 * r + 1))


def glow_ref(thr, knee, blur=5, color=(1.0, 0.8, 0.0, 1.0), strength=1.0):
    s = clamp(1 + (GL - thr) / max(knee, 1e-6)) if thr > 0 else np.ones_like(GL)
    m = gauss(GA * s, blur)
    al = clamp(m * strength * color[3])
    sh = np.stack([al * color[0], al * color[1], al * color[2]], -1)
    return (GC * GA[..., None] + (1 - GA)[..., None] * sh) * 255


TOL_G = 3.0
for thr, knee, tag in ((0.58, 0.0, "hard, only the green rect (luma .62) glows"), (0.7, 0.3, "soft knee .3 below .7 (orange .46, green .73)"),
                       (0.95, 0.0, "nothing passes: no glow"), (0.5, 0.0, "both pass: = plain glow")):
    got = pxg(grender([fx.glow(5, "#ffcc00", 1.0, thr, knee)], f"gt_{thr}"), f"gt_{thr}")
    cmp(f"glow threshold {thr} knee {knee} ({tag})", got, glow_ref(thr, knee), TOL_G)
h_only = pxg(grender([fx.glow(5, "#ffcc00", 1.0, 0.58)], "gt_a"), "gt_a")
plain = pxg(grender([fx.glow(5, "#ffcc00", 1.0)], "gt_b"), "gt_b")
left = (slice(40, 100), slice(40, 110))                 # around the orange rect only
check(float(np.abs(h_only[left][..., :3] - premult(GC, GA)[left]).max()) < 1.5 and float(np.abs(plain[left] - premult(GC, GA)[left]).max()) > 20,
      "threshold .58 leaves no halo around the orange rect (luma .54), the plain glow has one")
# keyed threshold, two frames (hard cut): static renders at the same values are the reference
sc, Lg = grender([fx.glow(5, "#ffcc00", 1.0, 0.0, 0.0)], "gt_key", 3)
h = fx.of(Lg)[0]
h.key("threshold", 0.0, 1)
h.key("threshold", 0.58, 3)
fr = px(sc, "gt_key", (1, 3))
check(float(np.abs(fr[1] - glow_ref(0.0, 0.0)).max()) <= TOL_G, "keyed glow threshold, frame 1 (0): the plain glow")
cmp("keyed glow threshold, frame 3 (0.58) vs numpy", fr[3], glow_ref(0.58, 0.0), TOL_G)
sc, Lg = grender([fx.glow(5, "#ffcc00", 1.0, 0.58), fx.grayscale(1.0)], "gt_ord")
got = px(sc, "gt_ord")
base = glow_ref(0.58, 0.0) / 255
Aout = clamp(GA + (1 - GA) * clamp(gauss(GA * (clamp(1 + (GL - 0.58) / 1e-6)), 5)))
straight = np.where(Aout[..., None] > 1e-6, base / np.maximum(Aout[..., None], 1e-9), 0)
gry = (straight @ LUMA)[..., None] * np.ones(3)
cmp("[glow(threshold), grayscale]: the halo is grayed too", got, gry * Aout[..., None] * 255, TOL_G + 1)

# ---------------------------------------------------------------- vignette
print("== vignette")
VW, VH = 320, 180
vimg = sweep(VW, VH)
write_png_rgba(OUT / "vsrc.png", vimg)
VC = vimg[..., :3].astype(float) / 255
VA = vimg[..., 3].astype(float) / 255


def vig_ref(amount, radius, soft, color=(0, 0, 0, 1), center=(0.5, 0.5), c=VC, a=VA, W=VW, H=VH):
    ii, jj = np.meshgrid(np.arange(W), np.arange(H))
    u = (ii + 0.5 - center[0] * W) * 2 / W
    v = (jj + 0.5 - center[1] * H) * 2 / H
    d = np.sqrt(u * u + v * v)
    t = clamp((d - radius) / max(soft, 1e-6))
    w = clamp(amount * color[3] * t * t * (3 - 2 * t))
    return (c + w[..., None] * (np.array(color[:3]) - c)) * a[..., None] * 255


def vrender(effects, tag, frames=1):
    sc = core.new_scene(tag, 1, frames, width=VW, height=VH)
    L = core.image_layer("v", OUT / "vsrc.png", (0, 0, VW, VH), z=1, interpolation="Closest", effects=effects)
    return sc, L


TOL_V = 1.5
check(float(np.abs(pxg(vrender([fx.vignette()], "v0"), "v0") - premult(VC, VA)).max()) <= TOL, "default vignette (amount 0) = plain layer")
for args, tag in (((1.0, 0.4, 0.6), "black, radius .4 softness .6 (320x180: elliptical)"),
                  ((0.6, 0.8, 0.3, "#3366ff"), "colour #3366ff, amount .6"),
                  ((1.0, 0.0, 1.0, "rgba(255, 255, 255, 0.5)"), "colour alpha .5 scales the amount"),
                  ((1.0, 0.5, 0.5, "black", (0.25, 0.7)), "off-centre (0.25, 0.7)"),
                  ((2.0, 0.6, 0.4), "amount 2 clamps"), ((1.0, 0.7, 0.0), "softness 0: a hard disc")):
    col = fx.parse_color(args[3]) if len(args) > 3 else (0, 0, 0, 1)
    ctr = args[4] if len(args) > 4 else (0.5, 0.5)
    fe = fx.vignette(*args[:4], center=ctr) if len(args) > 3 else fx.vignette(*args[:3])
    got = pxg(vrender([fe], "v1"), "v1")
    exp = vig_ref(args[0], args[1], args[2], col, ctr)
    ign = None
    if args[2] == 0.0:
        ii, jj = np.meshgrid(np.arange(VW), np.arange(VH))
        dd = np.sqrt(((ii + 0.5 - ctr[0] * VW) * 2 / VW) ** 2 + ((jj + 0.5 - ctr[1] * VH) * 2 / VH) ** 2)
        ign = np.abs(dd - args[1]) < 0.01
    cmp(f"vignette {tag}", got, exp, TOL_V, ign)
# elliptical: the unit-distance contour touches the edge midpoints, and the corner distance is sqrt(2)
got = pxg(vrender([fx.vignette(1.0, 1.0, 0.01)], "v2"), "v2")
check(np.abs(got[VH // 2, VW - 3]).max() > 1 and np.abs(got[VH // 2, VW // 2]).max() > 1 and float(got[2, 2].max()) < 1.0 and float(got[VH - 3, VW - 3].max()) < 1.0,
      "radius 1 softness ~0: edge midpoints (d ~ 1) untouched, corners (d 1.41) black")
# stack order and group
cmp("[saturate, vignette] = vignette of the saturated picture (order)",
    pxg(vrender([fx.saturate(2.0), fx.vignette(1.0, 0.4, 0.6)], "v3"), "v3"),
    vig_ref(1.0, 0.4, 0.6, c=clamp(VC @ np.array([[.213 + .787 * 2, .213 - .213 * 2, .213 - .213 * 2], [.715 - .715 * 2, .715 + .285 * 2, .715 - .715 * 2],
                                                   [.072 - .072 * 2, .072 - .072 * 2, .072 + .928 * 2]])) ), TOL_V + 0.5)
vv = vig_ref(1.0, 0.4, 0.6) / 255
inv_ref = (1 - np.where(VA[..., None] > 0, vv / np.maximum(VA, 1e-9)[..., None], 0)) * VA[..., None] * 255
cmp("[vignette, invert] = the vignetted picture inverted", pxg(vrender([fx.vignette(1.0, 0.4, 0.6), fx.invert(1.0)], "v4"), "v4"), inv_ref, TOL_V + 0.5)
sc = core.new_scene("vg", 1, 1, width=VW, height=VH)
ta = core.image_layer("ta", OUT / "vsrc.png", (0, 0, VW, VH), z=1, interpolation="Closest")
core.group("G", [ta], effects=[fx.vignette(1.0, 0.4, 0.6)])
cmp("vignette on a group (frame coordinates)", px(sc, "vgrp"), vig_ref(1.0, 0.4, 0.6), TOL_V)
# keys
sc, Lv = vrender([fx.vignette(0.0, 0.4, 0.6)], "vk", 3)
hk = fx.of(Lv)[0]
hk.key("amount", 0.0, 1)
hk.key("amount", 1.0, 3)
hk.key("center_x", 0.5, 1)
hk.key("center_x", 0.2, 3)
fr = px(sc, "vk", (1, 3))
cmp("keyed amount frame 1 (0) = plain layer", fr[1], premult(VC, VA), TOL)
cmp("keyed amount 1 / centre_x 0.2 at frame 3", fr[3], vig_ref(1.0, 0.4, 0.6, center=(0.2, 0.5)), TOL_V)

# ---------------------------------------------------------------- displace
print("== displace")
yy, xx = np.mgrid[0:N, 0:N]
MAP = np.zeros((N, N, 4), np.float32)
MAP[..., 0] = 0.5 + 0.45 * np.sin(xx / 13.0 + yy / 29.0)
MAP[..., 1] = 0.5 + 0.45 * np.cos(yy / 11.0 - xx / 37.0)
MAP[..., 2] = (xx % 32) / 31.0
MAP[..., 3] = 0.25 + 0.5 * (yy / (N - 1))
P4 = np.concatenate([C0 * A0[..., None], A0[..., None]], -1)


def disp_ref(P, sx, sy, mx, my):
    """P'(x, y) = P(x + sx (mx - .5), y + sy (my - .5)), bilinear at pixel centres, transparent black outside the frame."""
    H, W = P.shape[:2]
    gx, gy = np.meshgrid(np.arange(W), np.arange(H))
    u = gx + sx * (mx - 0.5)
    v = gy + sy * (my - 0.5)
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    tx, ty = (u - x0)[..., None], (v - y0)[..., None]
    out = np.zeros_like(P)
    for ix, wx in ((x0, 1 - tx), (x0 + 1, tx)):
        for iy, wy in ((y0, 1 - ty), (y0 + 1, ty)):
            ok = ((ix >= 0) & (ix < W) & (iy >= 0) & (iy < H))[..., None]
            out += np.where(ok, P[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)], 0) * wx * wy
    return out


def prem_png(P):
    return P[..., :3] * 255


inner = np.zeros((N, N), bool)
inner[10:-10, 10:-10] = True
for (sx, sy, cx_, cy_), tag in (((8, 8, 0, 1), "scale 8, R / G"), ((-10, 6, 0, 1), "scale (-10, 6), R / G"),
                                ((12, -12, 2, 3), "scale 12 / -12, B / A channels"), ((7.5, 0, 0, 1), "x only, fractional scale")):
    mapping = fx.displace(map=MAP, scale_x=sx, scale_y=sy, channel_x=cx_, channel_y=cy_)
    exp = prem_png(disp_ref(P4, sx, sy, MAP[..., cx_], MAP[..., cy_]))
    for mode in ("comp", "group"):
        if mode == "comp":
            sc, L = build([mapping], name="disp")
            check(fx.has_comp(L), "displace is a comp effect")
        else:
            sc = core.new_scene("dgrp", 1, 1, width=N, height=N)
            A_ = core.image_layer("top", OUT / "top.png", (0, 0, N, N // 2), z=1, interpolation="Closest")
            B_ = core.image_layer("bottom", OUT / "bottom.png", (0, N // 2, N, N // 2), z=2, interpolation="Closest")
            core.group("G", [A_, B_], effects=[mapping])
        got = px(sc, f"disp_{mode}")
        cmp(f"displace {tag} [{mode}] (whole frame, outside = transparent)", got, exp, 2.0)
# the same map as a PNG path and as a named data image
write_png_rgba(OUT / "map8.png", np.concatenate([(MAP[..., :3] * 255).round().astype(np.uint8), np.full((N, N, 1), 255, np.uint8)], -1))
map8 = np.concatenate([(MAP[..., :3] * 255).round().astype(np.uint8), np.full((N, N, 1), 255, np.uint8)], -1).astype(float) / 255
got = px(build([fx.displace(map=str(OUT / "map8.png"), scale_x=9, scale_y=9)], name="dpng")[0], "disp_png")
cmp("displace map = PNG path (raw code values)", got, prem_png(disp_ref(P4, 9, 9, map8[..., 0], map8[..., 1])), 2.0)
sc = core.new_scene("dname", 1, 1, width=N, height=N)
core.data_image("my_map", MAP[..., :2])
core.image_layer("src", OUT / "src.png", (0, 0, N, N), z=1, interpolation="Closest", effects=[fx.displace(map="my_map", scale_x=9, scale_y=9)])
got = px(sc, "disp_name")
cmp("displace map = image name (core.data_image)", got, prem_png(disp_ref(P4, 9, 9, MAP[..., 0], MAP[..., 1])), 2.0)
# a smaller map is stretched to the frame
small = MAP[::4, ::4, :2]
got = px(build([fx.displace(map=small, scale_x=8, scale_y=8)], name="dsmall")[0], "disp_small")
mx_, my_ = np.repeat(np.repeat(small[..., 0], 4, 0), 4, 1), np.repeat(np.repeat(small[..., 1], 4, 0), 4, 1)
cmp("displace with a map a quarter of the frame size (nearest stretch)", got, prem_png(disp_ref(P4, 8, 8, mx_, my_)), 2.0)
# direction and edge handling: map value 1 on R means the sampling point moves +scale/2 -> content moves LEFT by scale / 2
ONE = np.zeros((N, N, 2), np.float32)
ONE[..., 0] = 1.0
ONE[..., 1] = 0.5
sq = np.zeros((N, N, 4), np.uint8)
sq[100:140, 100:140] = (255, 255, 255, 255)
write_png_rgba(OUT / "sq.png", sq)
sc = core.new_scene("dir", 1, 1, width=N, height=N)
core.image_layer("sq", OUT / "sq.png", (0, 0, N, N), z=1, interpolation="Closest", effects=[fx.displace(map=ONE, scale_x=20, scale_y=20)])
r = px(sc, "disp_dir")
cols = np.nonzero(r[120, :, 0] > 127)[0]
check((cols.min(), cols.max()) == (90, 129), f"map R = 1, scale 20: content moves 10 px left (x {cols.min()}..{cols.max()}, want 90..129)")
ONE[..., 0] = 0.5
ONE[..., 1] = 1.0
sc = core.new_scene("dir2", 1, 1, width=N, height=N)
core.data_image("one_y", ONE)
core.image_layer("sq", OUT / "sq.png", (0, 0, N, N), z=1, interpolation="Closest", effects=[fx.displace(map="one_y", scale_x=20, scale_y=20)])
r = px(sc, "disp_dir2")
rows = np.nonzero(r[:, 120, 0] > 127)[0]
check((rows.min(), rows.max()) == (90, 129), f"map G = 1, scale 20: content moves 10 px UP in the image (CSS y down: rows {rows.min()}..{rows.max()}, want 90..129)")
ONE[..., 0] = 1.0
ONE[..., 1] = 0.5
sc = core.new_scene("out", 1, 1, width=N, height=N)
core.data_image("push_out", ONE)
core.image_layer("full", OUT / "src.png", (0, 0, N, N), z=1, interpolation="Closest", effects=[fx.displace(map="push_out", scale_x=60, scale_y=0)])
r = px(sc, "disp_out")
check(float(np.abs(r[:, N - 30:]).max()) == 0 and float(np.abs(r[:, :N - 33]).max()) > 0, "sampling outside the frame is transparent black (right 30 columns empty)")
# stack order and keys
sc, L = build([fx.saturate(0.0), fx.displace(map=MAP, scale_x=8, scale_y=8)], name="dord")
gray = np.repeat((C0 @ LUMA)[..., None], 3, -1)
exp = prem_png(disp_ref(np.concatenate([gray * A0[..., None], A0[..., None]], -1), 8, 8, MAP[..., 0], MAP[..., 1]))
cmp("[grayscale-ish saturate(0), displace]: the displaced picture is gray", px(sc, "dord"), exp, 2.0)
sc, L = build([fx.displace(map=MAP, scale_x=0, scale_y=0)], 3, "dkey")
h = fx.of(L)[0]
h.key("scale_x", 0.0, 1)
h.key("scale_x", 8.0, 3)
h.key("scale_y", 0.0, 1)
h.key("scale_y", -8.0, 3)
fr = px(sc, "dkey", (1, 3))
cmp("keyed scale frame 1 (0) = plain layer", fr[1], premult(C0, A0), TOL)
cmp("keyed scale (8, -8) frame 3", fr[3], prem_png(disp_ref(P4, 8, -8, MAP[..., 0], MAP[..., 1])), 2.0)

# ---------------------------------------------------------------- keys on the shader effects, both stages
print("== keyed parameters (material and compositor)")


def keyed(label, mk, param, v1, v2, ref_of, tol=TOL, ign=None):
    for mode in ("mat", "comp"):
        sc, L = build(([fx.blur(0)] if mode == "comp" else []) + [mk()], 3, f"k_{label}")
        h = fx.of(L)[-1]
        h.key(param, v1, 1)
        h.key(param, v2, 3)
        fr = px(sc, f"k_{label}_{mode}", (1, 3))
        for f, v in ((1, v1), (3, v2)):
            cc, aa = ref_of(v)(C0, A0)
            cmp(f"keyed {label}.{param} frame {f} ({v}) [{mode}]", fr[f], premult(cc, aa), tol, ign)


keyed("levels", lambda: fx.levels(), "gamma", 1.0, 2.0, lambda v: ref_levels(gam=v))
keyed("levels_ib", lambda: fx.levels(), "in_black", 0.0, 0.3, lambda v: ref_levels(ib=v))
keyed("threshold", lambda: fx.threshold(0.5, 0.2), "level", 0.3, 0.7, lambda v: ref_threshold(v, 0.2), 1.5)
keyed("matrix", lambda: fx.color_matrix(), "m33", 1.0, 0.4, lambda v: ref_matrix([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, v, 0]]))
keyed("matrix_off", lambda: fx.color_matrix(), "m04", 0.0, 0.2, lambda v: ref_matrix([[1, 0, 0, 0, v], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]]))
# an eased key between two frames: mid value
sc, L = build([fx.levels()], 5, "k_ease")
h = fx.of(L)[0]
h.key("gamma", 1.0, 1, curve="linear")
h.key("gamma", 3.0, 5)
fr = px(sc, "k_ease", (3,))
cmp("levels gamma keyed 1 -> 3 linear, frame 3 = 2.0", fr, premult(*ref_levels(gam=2.0)(C0, A0)), TOL)

# ---------------------------------------------------------------- stack order with an existing effect
print("== stack order")


def sat(c, s):
    m_ = np.array([[.213 + .787 * s, .715 - .715 * s, .072 - .072 * s], [.213 - .213 * s, .715 + .285 * s, .072 - .072 * s],
                   [.213 - .213 * s, .715 - .715 * s, .072 + .928 * s]])
    return clamp(c @ m_.T)


CASES = [("levels", lambda: fx.levels(0.2, 0.8, 1.7, 0.1, 0.9), ref_levels(0.2, 0.8, 1.7, 0.1, 0.9), None),
         ("gradient_map", lambda: fx.gradient_map([(p, c[:3]) for p, c in ST]), stops_ref(ST), None),
         ("duotone", lambda: fx.duotone("#1a004d", "#ffcc33"), stops_ref([(0.0, (26 / 255, 0, 77 / 255, 1)), (1.0, (1, 0.8, 0.2, 1))]), None),
         ("color_matrix", lambda: fx.color_matrix(M2.tolist()), ref_matrix(M2), None),
         ("component_transfer", lambda: fx.component_transfer(r=("gamma", 1.0, 2.0, 0.0), a=("linear", 0.6, 0.1)),
          ref_ct(r=("gamma", 1.0, 2.0, 0.0), a=("linear", 0.6, 0.1)), None)]
for name, mk, ref, ign in CASES:
    for mode in ("mat", "comp"):
        pre = [fx.blur(0)] if mode == "comp" else []
        # [saturate(1.6), E]: E acts on the saturated colour
        sc, L = build([fx.saturate(1.6), *pre, mk()], name="ord1")
        Cin = C0 if mode == "mat" else np.where(A0[..., None] > 0, C0, 0.0)      # compositor: no colour under alpha 0
        c1, a1 = ref(sat(Cin, 1.6), A0)
        cmp(f"[saturate(1.6){', blur(0)' if pre else ''}, {name}] ({mode})", px(sc, f"ord_{name}_{mode}1"), premult(c1, a1), 2.0)
        # [E, saturate(1.6)]: saturate acts on E's colour (and the straight colour is what the next effect sees)
        sc, L = build([*pre, mk(), fx.saturate(1.6)], name="ord2")
        c2, a2 = ref(Cin, A0)
        cmp(f"[{'blur(0), ' if pre else ''}{name}, saturate(1.6)] ({mode})", px(sc, f"ord_{name}_{mode}2"), premult(sat(c2, 1.6), a2), 2.0)

# ---------------------------------------------------------------- displace edge
print("== displace edge")
ramp = np.zeros((N, N, 4), np.uint8)
ramp[..., 0] = np.arange(N)[None, :]
ramp[..., 1] = 40
ramp[..., 2] = 90
ramp[..., 3] = 255
write_png_rgba(OUT / "ramp.png", ramp)
PUSH = np.zeros((N, N, 2), np.float32)
PUSH[..., 0] = 1.0                                           # R = 1, scale 60: the content moves 30 px LEFT, the right edge samples past the frame
PUSH[..., 1] = 0.5
res_edge = {}
for e in ("clip", "extend", "repeat"):
    sc = core.new_scene(f"edge_{e}", 1, 1, width=N, height=N)
    core.data_image("edge_push", PUSH)
    core.image_layer("ramp", OUT / "ramp.png", (0, 0, N, N), z=1, interpolation="Closest",
                     effects=[fx.displace(map="edge_push", scale_x=60, scale_y=0, edge=e)])
    res_edge[e] = px(sc, f"disp_edge_{e}")
col_in, col_out = 100, 245                                   # col_out samples source x = 275 (outside), col_in samples x = 130
check(all(abs(res_edge[e][128, col_in, 0] - 130) <= 1.5 for e in res_edge), "displace: inside the frame the three edge modes agree (source x 130)")
check(res_edge["clip"][128, col_out, 2] < 5, f"displace edge='clip' (default): past the source's edge is transparent ({res_edge['clip'][128, col_out]})")
check(abs(res_edge["extend"][128, col_out, 0] - 255) <= 1.5 and abs(res_edge["extend"][128, col_out, 2] - 90) <= 1.5,
      f"displace edge='extend': past the edge repeats the last column ({res_edge['extend'][128, col_out].round(1)}, expect R 255, B 90)")
check(abs(res_edge["repeat"][128, col_out, 0] - ((275 + 0) % 256)) <= 1.5 and abs(res_edge["repeat"][128, col_out, 2] - 90) <= 1.5,
      f"displace edge='repeat': past the edge wraps round (R {res_edge['repeat'][128, col_out, 0]:.1f}, expect {275 % 256})")

# ---------------------------------------------------------------- save + reopen
print("== save / reopen")
sc = core.new_scene("persist", 1, 4, width=N, height=N)
P1 = core.image_layer("P1", OUT / "src.png", (0, 0, N, N), z=1, interpolation="Closest",
                      effects=[fx.levels(0.1, 0.9, 1.4), fx.gradient_map([(0.0, "#101040"), (0.5, "tomato"), (1.0, "#ffffe0", 0.8)]),
                               fx.posterize(6), fx.component_transfer(g=("table", [0, 0.8, 0.3, 1]), a=("linear", 0.9, 0.0)),
                               fx.color_matrix(m00=0.9, m04=0.02)])
fx.of(P1)[0].key("gamma", 1.0, 1)
fx.of(P1)[0].key("gamma", 2.0, 3, curve="ease-out")
fx.of(P1)[4].key("m04", 0.0, 1)
fx.of(P1)[4].key("m04", 0.1, 4)
P2 = core.image_layer("P2", OUT / "vsrc.png", (0, 0, 128, 72), z=2, interpolation="Closest",
                      effects=[fx.threshold(0.4, 0.1), fx.duotone("navy", "hsl(40, 100%, 70%)"), fx.vignette(0.8, 0.3, 0.5, "#220033", center=(0.2, 0.3)),
                               fx.displace(map=MAP[:72, :128, :2].copy(), scale_x=6, scale_y=-4, channel_y="G")])
fx.of(P2)[2].key("amount", 0.0, 1)
fx.of(P2)[2].key("amount", 0.8, 4)
fx.of(P2)[3].key("scale_x", 2.0, 1)
fx.of(P2)[3].key("scale_x", 6.0, 4)
P3a = core.image_layer("P3a", OUT / "top.png", (128, 0, 128, 64), z=3, interpolation="Closest")
G = core.group("G", [P3a], effects=[fx.glow(3, "#ffcc00", 1.0, 0.3, 0.2), fx.vignette(0.5, 0.5, 0.5), fx.posterize(3)])
FR = [1, 3, 4]
orig = px(sc, "persist", FR)
check(orig.get(1) is not None and all(orig[f].max() > 0 for f in FR), "persist scene renders something")
names = ["P1", "P2", "G"]
stacks = {n: json.loads(json.dumps(fx.stack(bpy.data.objects[n]), sort_keys=True)) for n in names}
(OUT / "stacks.json").write_text(json.dumps(stacks, sort_keys=True))
blend = OUT / "persist.blend"
core.save(blend)
RE = OUT / "persist_reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend),
       str(HERE / "reopen.py"), "--", str(RE)] + [str(f) for f in FR]
rr = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(rr.returncode == 0, f"fresh Blender reopen+render exit code {rr.returncode}"
      + ("" if rr.returncode == 0 else "\n" + (rr.stdout or "")[-900:] + (rr.stderr or "")[-400:]))
if rr.returncode == 0:
    for f in FR:
        again = core._pixels(RE / f"F{f:04d}.png")
        d = float(np.abs(again - orig[f]).max())
        check(d == 0, f"reopened frame {f} identical to the original render (max diff {d:.0f})")
    got = json.loads((RE / "stacks.json").read_text())
    check(got == stacks, "effect stacks (data parameters, colours, keyed values at frame 1) identical after reopen")

# readback.describe on data parameters: reported, not a failure of this suite (readback.py is owned elsewhere)
try:
    from blender2dkits import readback
    readback.describe(sc)
    print("INFO readback.describe handles data parameters (stops / functions / map)")
except Exception as e:                                            # noqa: BLE001
    print(f"INFO readback.describe does not handle data-type parameters yet: {type(e).__name__}: {e}")

print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
