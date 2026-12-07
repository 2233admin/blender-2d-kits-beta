"""blender2dkits.fx test: the effect stack and the CSS colour filters vs numpy references (W3C Filter Effects Level 1).

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/fx/run.py

Source: a 256 x 256 image (8-bit code values: R = x, G = y, B = a mix of both) with alpha 255 / 128 / 64 / 0 by row, drawn
1:1 over black, so the PNG value of a pixel is premultiplied: out = f(straight colour) * alpha. Every filter is checked
(a) as a leading shader effect (built in the material) and (b) behind a no-op comp effect `fx.blur(0)` (so it runs in the
compositor, un-premultiply -> filter -> premultiply). Tolerance 1 code value.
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
from blender2dkits import anim, core, fx, mask, sequence, text
from blender2dkits.tools.run import python_exe

TEXT_FONT = text.any_font("IBM Plex Mono")   # raster text needs a font plus Node + sharp; text sections are skipped without
HAVE_TEXT = TEXT_FONT is not None and not text.missing_requirements()

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
text.set_raster_dir(OUT / "raster")
FAIL = []
N = 256
TOL = 1.0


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


yy, xx = np.mgrid[0:N, 0:N]
img = np.zeros((N, N, 4), np.uint8)
img[..., 0] = xx
img[..., 1] = yy
img[..., 2] = (xx * 3 + yy * 5) % 256
img[:6, :6, :3] = 0                                      # a few exact extreme colours
img[:6, 250:, :3] = 255
img[250:, :6, :3] = (255, 0, 0)
img[250:, 250:, :3] = (0, 255, 255)
img[..., 3] = np.array([255, 255, 255, 128, 64, 0], np.uint8)[yy % 6]
write_png_rgba(OUT / "src.png", img)
C0 = img[..., :3].astype(float) / 255
A0 = img[..., 3].astype(float) / 255


# ---------------------------------------------------------------- numpy references (spec matrices, literal)
def clamp(x):
    return np.clip(x, 0.0, 1.0)


def mat(c, m):
    return clamp(c @ np.array(m).T)


def sat_m(s):
    return [[.213 + .787 * s, .715 - .715 * s, .072 - .072 * s], [.213 - .213 * s, .715 + .285 * s, .072 - .072 * s],
            [.213 - .213 * s, .715 - .715 * s, .072 + .928 * s]]


def hue_m(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return [[.213 + .787 * c - .213 * s, .715 - .715 * c - .715 * s, .072 - .072 * c + .928 * s],
            [.213 - .213 * c + .143 * s, .715 + .285 * c + .140 * s, .072 - .072 * c - .283 * s],
            [.213 - .213 * c - .787 * s, .715 - .715 * c + .715 * s, .072 + .928 * c + .072 * s]]


def gray_m(a):
    a = min(max(a, 0), 1)
    k = 1 - a
    return [[.2126 + .7874 * k, .7152 - .7152 * k, .0722 - .0722 * k], [.2126 - .2126 * k, .7152 + .2848 * k, .0722 - .0722 * k],
            [.2126 - .2126 * k, .7152 - .7152 * k, .0722 + .9278 * k]]


def sepia_m(a):
    a = min(max(a, 0), 1)
    k = 1 - a
    return [[.393 + .607 * k, .769 - .769 * k, .189 - .189 * k], [.349 - .349 * k, .686 + .314 * k, .168 - .168 * k],
            [.272 - .272 * k, .534 - .534 * k, .131 + .869 * k]]


REF = {
    "brightness": lambda c, a, v: (clamp(c * v), a),
    "contrast": lambda c, a, v: (clamp((c - .5) * v + .5), a),
    "saturate": lambda c, a, v: (mat(c, sat_m(v)), a),
    "hue_rotate": lambda c, a, v: (mat(c, hue_m(v)), a),
    "grayscale": lambda c, a, v: (mat(c, gray_m(v)), a),
    "sepia": lambda c, a, v: (mat(c, sepia_m(v)), a),
    "invert": lambda c, a, v: (clamp(c * (1 - min(v, 1)) + (1 - c) * min(v, 1)), a),
    "opacity": lambda c, a, v: (c, a * min(max(v, 0), 1)),
}


def chain_ref(chain, c=None, a=None):
    c = C0 if c is None else c
    a = A0 if a is None else a
    for name, v in chain:
        c, a = REF[name](c, a, v)
    return c * a[..., None] * 255


def build(effects, frames=1, name="fx", **kw):
    sc = core.new_scene(name, 1, frames, width=N, height=N)
    L = core.image_layer("src", OUT / "src.png", (0, 0, N, N), z=1, interpolation="Closest", effects=effects, **kw)
    return sc, L


def px(sc, tag, frames=(1,)):
    paths = core.render(sc, list(frames), OUT / tag)
    out = {f: core._pixels(p) for f, p in zip(frames, paths)}
    return out[frames[0]] if len(frames) == 1 else out


def cmp(label, got, exp, tol=TOL):
    err = np.abs(got - exp)
    check(float(err.max()) <= tol + 1e-6, f"{label}: max err {float(err.max()):.3f}")
    return float(err.max())


# ---------------------------------------------------------------- 1. every filter, material and compositor
print("== filters (material / compositor)")
CASES = [("brightness", .6), ("brightness", 1.7), ("contrast", .5), ("contrast", 1.6), ("saturate", 0.0), ("saturate", .4),
         ("saturate", 2.2), ("hue_rotate", 0.0), ("hue_rotate", 37), ("hue_rotate", 200), ("hue_rotate", -90),
         ("grayscale", .3), ("grayscale", 1.0), ("sepia", .4), ("sepia", 1.0), ("invert", .25), ("invert", 1.0),
         ("opacity", .5), ("opacity", 0.0)]
worst = {"material": 0.0, "compositor": 0.0}
for name, v in CASES:
    e = getattr(fx, name)(v)
    sc, L = build([e])
    check(not fx.has_comp(L), f"{name}({v}) is a leading shader effect (no comp pass)")
    worst["material"] = max(worst["material"], cmp(f"{name}({v}) in the material", px(sc, f"m_{name}_{v}"), chain_ref([(name, v)])))
    sc, L = build([fx.blur(0), e])
    check(fx.has_comp(L), f"blur(0) + {name}({v}) runs in the compositor")
    worst["compositor"] = max(worst["compositor"], cmp(f"{name}({v}) in the compositor", px(sc, f"c_{name}_{v}"), chain_ref([(name, v)])))
print(f"worst error: material {worst['material']:.3f}, compositor {worst['compositor']:.3f}")

# drivers: Single Property only (no Python expressions), and shader-only stacks keep sharing the Eevee pass
sc, L = build([fx.saturate(1.2), fx.contrast(1.1)])
core.finalize(sc)
drv = L.obj.data.materials[0].node_tree.animation_data.drivers
check(len(drv) == 2 and all(d.driver.type == "SUM" and d.driver.variables[0].type == "SINGLE_PROP" for d in drv),
      f"material parameters are fed by {len(drv)} Single Property drivers (no scripts)")
sc = core.new_scene("passes", 1, 1, width=32, height=32)
for i, e in enumerate(([fx.sepia(.5)], [fx.invert(1.0)], [fx.blur(1)])):
    core.color_layer(f"p{i}", (0, 0, 32, 32), "#336699", z=i + 1, effects=e)
core.finalize(sc)
check(len(sc.view_layers) == 2, f"shader-only layers share a pass, a comp-effect layer gets its own ({len(sc.view_layers)} view layers)")

# ---------------------------------------------------------------- 2. chains, order matters
print("== chains")
CH1 = [("saturate", 1.5), ("hue_rotate", 60), ("contrast", 1.3), ("invert", .35)]
CH2 = [CH1[2], CH1[0], CH1[3], CH1[1]]
efx = lambda ch: [getattr(fx, n)(v) for n, v in ch]
r1 = px(build(efx(CH1))[0], "chain1")
cmp("4-filter chain", r1, chain_ref(CH1))
r2 = px(build(efx(CH2))[0], "chain2")
cmp("same filters, other order", r2, chain_ref(CH2))
d = float(np.abs(r1 - r2).max())
check(d > 20, f"the two orders render differently (max diff {d:.0f})")
mix = [fx.saturate(1.5), fx.hue_rotate(60), fx.blur(0), fx.contrast(1.3), fx.invert(.35)]    # 2 in the material, 2 in the compositor
cmp("chain split across material and compositor", px(build(mix)[0], "chain_split"), chain_ref(CH1))
check([h.stage for h in fx.of(build(mix)[1])] == ["shader", "shader", "comp", "shader", "shader"], "stages in order")

# a real blur in the middle: flat interior sees only the colour maths, and the order matters at the edge
sc = core.new_scene("edge", 1, 1, width=N, height=N)
core.color_layer("box", (64, 64, 128, 128), (0.8, 0.4, 0.2, 1.0), z=1, effects=[fx.blur(4), fx.contrast(1.5)])
a = px(sc, "edge_a")
sc = core.new_scene("edge", 1, 1, width=N, height=N)
core.color_layer("box", (64, 64, 128, 128), (0.8, 0.4, 0.2, 1.0), z=1, effects=[fx.contrast(1.5), fx.blur(4)])
b = px(sc, "edge_b")
o1 = px(build([fx.blur(2), fx.contrast(2.0)])[0], "order_a")
o2 = px(build([fx.contrast(2.0), fx.blur(2)])[0], "order_b")
want = np.clip((np.array([.8, .4, .2]) - .5) * 1.5 + .5, 0, 1) * 255
check(np.abs(a[128, 128] - want).max() <= TOL, f"blur then contrast: flat interior = contrast(colour) {a[128, 128]} vs {want.round(2)}")
check(np.abs(b[128, 128] - want).max() <= TOL, "contrast then blur: same flat interior")
de = float(np.abs(o1 - o2).max())
check(de > 10, f"[blur, contrast] and [contrast, blur] differ where the colour varies (max diff {de:.1f})")

# ---------------------------------------------------------------- 3. fx.blur == blur=, legacy tuple, shorthand order
print("== legacy compatibility")
sc, L = build([fx.contrast(1.4), fx.blur(3)])
a = px(sc, "fxblur")
sc, L = build([fx.contrast(1.4)], blur=3)
b = px(sc, "legblur")
check(float(np.abs(a - b).max()) == 0, f"fx.blur(3) is pixel-identical to blur=3 after the stack (max diff {float(np.abs(a - b).max()):.0f})")
sc, L = build([fx.blur((6, 2))])
a = px(sc, "fxblur2")
sc, L = build([], blur=(6, 2))
b = px(sc, "legblur2")
check(float(np.abs(a - b).max()) == 0, "fx.blur((6, 2)) == blur=(6, 2)")
sc, L = build([fx.pixelate((7, 3))])
a = px(sc, "fxpix")
sc, L = build([], pixelate=(7, 3))
b = px(sc, "legpix")
check(float(np.abs(a - b).max()) == 0, "fx.pixelate((7, 3)) == pixelate=(7, 3)")
sc, L = build([fx.soft(4, .5)])
a = px(sc, "fxsoft")
sc, L = build([], soft=(4, .5))
b = px(sc, "legsoft")
check(float(np.abs(a - b).max()) == 0, "fx.soft(4, .5) == soft=(4, .5)")


def invert_fn(tree, color):                                  # a legacy effect: fn(tree, colour socket, **params)
    g = core.Graph(tree)
    return g.mix(color, (1, 1, 1, 1), 1.0, "DIFFERENCE")


sc, L = build([(invert_fn, {})])
cmp("legacy (fn, params) tuple", px(sc, "legacy"), chain_ref([("invert", 1.0)]))
sc, L = build([(invert_fn, {}), fx.saturate(.5)])
cmp("legacy tuple then fx", px(sc, "legacy_fx"), chain_ref([("invert", 1.0), ("saturate", .5)]))
try:
    build([fx.saturate(.5), (invert_fn, {})])
    check(False, "legacy tuple after an fx effect is rejected")
except ValueError:
    check(True, "legacy tuple after an fx effect is rejected")

# ---------------------------------------------------------------- 4. groups
print("== group effects")
sc = core.new_scene("grp", 1, 1, width=N, height=N)
A = core.image_layer("A", OUT / "src.png", (0, 0, N, N), z=1, interpolation="Closest")
Bc = (0.9, 0.3, 0.1, 0.5)
B = core.color_layer("B", (40, 40, 176, 176), Bc, z=2)
G = core.group("G", [A, B], effects=[fx.saturate(1.4), fx.opacity(.6)])
got = px(sc, "group")
aB = np.zeros((N, N))
aB[40:216, 40:216] = Bc[3]
cB = np.zeros((N, N, 3))
cB[40:216, 40:216] = Bc[:3]
pm = cB * aB[..., None] + (C0 * A0[..., None]) * (1 - aB[..., None])
al = aB + A0 * (1 - aB)
with np.errstate(all="ignore"):
    straight = np.where(al[..., None] > 0, pm / np.maximum(al[..., None], 1e-9), 0)
exp = chain_ref([("saturate", 1.4), ("opacity", .6)], straight, al)
cmp("group [saturate, opacity] on the composite", got, exp)
check(fx.has_comp(G), "a group stack always runs in the compositor")
# the member stack and the group stack together
sc = core.new_scene("grp2", 1, 1, width=N, height=N)
A = core.image_layer("A", OUT / "src.png", (0, 0, N, N), z=1, interpolation="Closest", effects=[fx.invert(1.0)])
G = core.group("G", [A], effects=[fx.grayscale(1.0)])
cmp("member invert + group grayscale", px(sc, "group2"), chain_ref([("invert", 1.0), ("grayscale", 1.0)]))

# ---------------------------------------------------------------- 5. keys
print("== keyed amount")
sc, L = build([fx.saturate(1.0)], frames=6)
h = fx.of(L)[0]
h.key("amount", 0.0, 1)
h.key("amount", 2.0, 4)                                    # hard cut: 0 on frames 1-3, 2 from frame 4
got = px(sc, "key_hard", range(1, 7))
for f in (1, 3, 4, 6):
    cmp(f"hard-cut key, frame {f}", got[f], chain_ref([("saturate", 0.0 if f < 4 else 2.0)]))
sc, L = build([fx.saturate(1.0)], frames=6)
h = fx.of(L)[0]
h.key("amount", 0.2, 1, curve="ease-out")                   # eased: the curve of the segment that starts at frame 1
h.key("amount", 1.8, 5)
got = px(sc, "key_ease", range(1, 7))
for f in (1, 2, 3, 4, 5, 6):
    t = min(max((f - 1) / 4, 0), 1)
    v = 0.2 + 1.6 * anim.cubic_bezier_value("ease-out", t)
    cmp(f"eased key, frame {f} (amount {v:.3f})", got[f], chain_ref([("saturate", v)]))
rec = json.loads(L.obj["k2d_anim_curves"])
check(rec['["k2d_fx_0_amount"]']["1"] == [0.0, 0.0, 0.58, 1.0], f"curve stored on the segment start {rec}")
# compositor path, keyed
sc, L = build([fx.blur(0), fx.grayscale(1.0)], frames=4)
h = fx.of(L)[1]
h.key("amount", 0.0, 1, curve="linear")
h.key("amount", 1.0, 3)
got = px(sc, "key_comp", range(1, 5))
for f, v in ((1, 0.0), (2, 0.5), (3, 1.0), (4, 1.0)):
    cmp(f"keyed grayscale in the compositor, frame {f}", got[f], chain_ref([("grayscale", v)]))
# insert a key in the middle: the part after it keeps the old curve
sc, L = build([fx.saturate(1.0)], frames=9)
h = fx.of(L)[0]
h.key("amount", 0.0, 1, curve="linear")
h.key("amount", 2.0, 9)
h.key("amount", 0.5, 3)
rec = json.loads(L.obj["k2d_anim_curves"])['["k2d_fx_0_amount"]']
check(rec == {"1": "linear", "3": "step", "9": "step"}, f"middle insert: 1->3 keeps its curve, 3->9 is a hard cut {rec}")
got = px(sc, "key_mid", [2, 3, 6, 9])
for f, v in ((2, 0.25), (3, 0.5), (6, 0.5), (9, 2.0)):
    cmp(f"key inserted in the middle, frame {f}", got[f], chain_ref([("saturate", v)]))
# keyed fx.blur vs the static blur at the same frame
sc, L = build([fx.blur(2)], frames=3)
h = fx.of(L)[0]
h.key("sigma_x", 2.0, 1)
h.key("sigma_x", 5.0, 3)
h.key("sigma_y", 2.0, 1)
h.key("sigma_y", 5.0, 3)
got = px(sc, "key_blur", [1, 3])
for f, s in ((1, 2), (3, 5)):
    sc2, _ = build([], blur=s)
    ref = px(sc2, f"static_blur_{s}")
    check(float(np.abs(got[f] - ref).max()) <= 1.0, f"keyed fx.blur frame {f} ~ static blur={s} (max diff {float(np.abs(got[f] - ref).max()):.2f})")
try:
    fx.of(build([fx.pixelate(4)])[1])[0].key("cx", 4, 1)
    check(False, "static parameter cannot be keyed")
except ValueError:
    check(True, "static parameter cannot be keyed")

# ---------------------------------------------------------------- 6. API: add / set / of / catalog / validation
print("== API")
sc, L = build([fx.saturate(1.2)])
fx.add(L, fx.contrast(1.3))
check([(h.id, h.stage) for h in fx.of(L)] == [("saturate", "shader"), ("contrast", "shader")], "fx.add appends, fx.of lists in order")
check(fx.of(L)[0].params == {"amount": 1.2} and fx.of(L)[1].params == {"amount": 1.3}, f"handle params {fx.of(L)[1].params}")
cmp("after fx.add", px(sc, "api_add"), chain_ref([("saturate", 1.2), ("contrast", 1.3)]))
fx.set(L, [fx.sepia(.5)])
check([h.id for h in fx.of(L)] == ["sepia"], "fx.set replaces the stack")
check("k2d_fx_1_amount" not in L.obj, "old parameter properties are gone")
cmp("after fx.set", px(sc, "api_set"), chain_ref([("sepia", .5)]))
fx.set(L, [])
check(fx.of(L) == [] and "k2d_fx" not in L.obj, "fx.set([]) clears")
mat0 = L.obj.data.materials[0]
check(not any("k2d_fx_role" in n for n in mat0.node_tree.nodes), "the material is back to its plain nodes")
cmp("after clearing", px(sc, "api_clear"), chain_ref([]))
fx.set(L, [fx.invert(1.0)])
fx.set(L, [fx.brightness(.5), fx.invert(1.0)])
cmp("set twice", px(sc, "api_set2"), chain_ref([("brightness", .5), ("invert", 1.0)]))
# also on a layer without fx= at creation, and a poly layer
sc = core.new_scene("poly", 1, 1, width=N, height=N)
pl = core.poly_layer("tri", [(20, 20), (200, 40), (100, 220)], (0.9, 0.5, 0.2, 1), z=1)
fx.add(pl, [fx.hue_rotate(90), fx.saturate(1.5)])
r = px(sc, "poly")
want = chain_ref([("hue_rotate", 90), ("saturate", 1.5)], np.array([[[.9, .5, .2]]]), np.array([[1.0]]))[0, 0]
check(np.abs(r[100, 100] - want).max() <= TOL, f"poly layer fx.add {r[100, 100]} vs {want.round(2)}")

cat = fx.catalog()
ids = [r["id"] for r in cat]
check(ids[:8] == ["brightness", "contrast", "saturate", "hue_rotate", "grayscale", "sepia", "invert", "opacity"]
      and [x for x in ids if x in ("blur", "soft", "pixelate")] == ["blur", "soft", "pixelate"], f"catalog ids {ids}")
check(all({"id", "stage", "params", "doc"} <= set(r) and r["doc"] for r in cat), "catalog rows have id, stage, params, doc")
row = next(r for r in cat if r["id"] == "hue_rotate")
check(row["stage"] == "shader" and row["params"][0]["name"] == "angle" and row["params"][0]["unit"] == "deg", "catalog hue_rotate row")
json.dumps(cat)
for bad, label in ((lambda: fx.brightness(-1), "negative brightness"), (lambda: fx.saturate("x"), "non-number"),
                   (lambda: fx.saturate(1, 2), "too many arguments"), (lambda: fx.saturate(foo=1), "unknown parameter"),
                   (lambda: fx.soft(3, 1.5), "soft mix > 1"), (lambda: fx.pixelate(2.5), "fractional pixelate cell"),
                   (lambda: fx.blur(float("nan")), "nan sigma"), (lambda: fx.set(L, [("x", {})]), "not an Effect")):
    try:
        bad()
        check(False, f"{label} is rejected")
    except ValueError:
        check(True, f"{label} is rejected")
try:
    fx.register("baked", "bake")(lambda *a: None)
    check(fx.spec("baked").stage == "bake" and fx.baked().id == "baked", "registering a bake effect works (the bake stage, see tests/bake)")
finally:
    fx._REG.pop("baked", None)
    fx.__dict__.pop("baked", None)
    if "baked" in fx.__all__:
        fx.__all__.remove("baked")

# a user-registered effect (this is what docs/fx.md describes)
@fx.register("luma_step", "shader", [fx.Param("level", 0.5, "", (0.0, 1.0), "luma level")], "Black / white around a level.")
def _luma_step(m, px_, p):
    r, g_, b, a = px_
    lum = m("MULTIPLY_ADD", r, .2126, m("MULTIPLY_ADD", g_, .7152, m("MULTIPLY", b, .0722)))
    t = m("GREATER_THAN", lum, p["level"])
    return (t, t, t, a)


sc, L = build([fx.saturate(1.0), fx.luma_step(.4)])
lum = C0 @ np.array([.2126, .7152, .0722])
want = (lum > .4).astype(float)[..., None] * np.ones(3) * A0[..., None] * 255
far = (np.abs(lum - .4) > .01)[..., None]          # a step function flips on half-float noise right at the level
cmp("user-registered effect (material)", np.where(far, px(sc, "custom"), 0), np.where(far, want, 0))
sc, L = build([fx.blur(0), fx.luma_step(.4)])
cmp("user-registered effect (compositor)", np.where(far, px(sc, "custom_c"), 0), np.where(far, want, 0))
check("luma_step" in [r["id"] for r in fx.catalog()], "registered effect shows in the catalog")

# ---------------------------------------------------------------- 6b. effects= on text / sequence / marks layers
print("== effects= on other layer kinds")
(OUT / "seq").mkdir(exist_ok=True)
for i in (1, 2, 3):
    write_png_rgba(OUT / "seq" / f"band{i:03d}.png", img)
pat = str(OUT / "seq" / "band%03d.png")
sc = core.new_scene("seqfx", 1, 2, width=N, height=N)
sequence.sequence_layer("seq", pat, (0, 0, N, N), z=1, interpolation="Closest", effects=[fx.saturate(.5), fx.contrast(1.4)])
cmp("sequence_layer effects=[saturate, contrast]", px(sc, "seq_fx"), chain_ref([("saturate", .5), ("contrast", 1.4)]))
sc = core.new_scene("seqfx2", 1, 2, width=N, height=N)
sequence.sequence_layer("seq", pat, (0, 0, N, N), z=1, interpolation="Closest", effects=[(invert_fn, {}), fx.sepia(.5), fx.blur(0)])
cmp("sequence_layer legacy tuple + fx + comp", px(sc, "seq_fx2"), chain_ref([("invert", 1.0), ("sepia", .5)]))
sc = core.new_scene("seqfx3", 1, 2, width=N, height=N)
sequence.sequence_alpha_layer("sa", pat, (0, 0, N, N), (0.8, 0.3, 0.1), z=1, channel="alpha", interpolation="Closest",
                              effects=[fx.invert(1.0)])
want = np.array([.2, .7, .9])[None, None, :] * A0[..., None] * 255
cmp("sequence_alpha_layer effects=[invert]", px(sc, "seq_fx3"), want)
sc = core.new_scene("marksfx", 1, 1, width=64, height=64)
mask.points_layer("dots", [(32, 32)], (0.9, 0.2, 0.1), radius=10, z=1, effects=[fx.invert(1.0), fx.hue_rotate(90)])
r = px(sc, "marks_fx")
want = chain_ref([("invert", 1.0), ("hue_rotate", 90)], np.array([[[.9, .2, .1]]]), np.array([[1.0]]))[0, 0]
check(np.abs(r[32, 32] - want).max() <= TOL, f"points_layer effects= {r[32, 32]} vs {want.round(2)}")
sc = core.new_scene("barsfx", 1, 1, width=64, height=64)
mask.bars_layer("bars", [(10, 10, 30, 20)], (0.9, 0.2, 0.1), z=1, effects=[fx.blur(0), fx.grayscale(1.0)])
r = px(sc, "bars_fx")
want = chain_ref([("grayscale", 1.0)], np.array([[[.9, .2, .1]]]), np.array([[1.0]]))[0, 0]
check(np.abs(r[20, 25] - want).max() <= TOL, f"bars_layer effects= (compositor) {r[20, 25]} vs {want.round(2)}")
if HAVE_TEXT:
    sc = core.new_scene("txtfx", 1, 1, width=400, height=160)
    core.color_layer("bg", (0, 0, 400, 160), "#000000", z=1)
    text.text_layer("t", "FX", TEXT_FONT, 90, x=20, y=110, color="#ffcc00", z=5, effects=[fx.invert(1.0)])
    t1 = px(sc, "text_fx")
    check(t1[..., 0].max() <= 1 and t1[..., 2].max() > 240 and t1[..., 1].max() <= 52, f"text_layer effects=[invert]: (0, 51, 255) text "
          f"(max R {t1[..., 0].max():.0f} G {t1[..., 1].max():.0f} B {t1[..., 2].max():.0f})")
else:
    print('SKIP text_layer effects= check: no usable font or Node+sharp')

# ---------------------------------------------------------------- 7. text layer keeps the stack
if HAVE_TEXT:
    print("== text layer")
    sc = core.new_scene("txt", 1, 4, width=400, height=160)
    core.color_layer("bg", (0, 0, 400, 160), "#000000", z=1)
    T = text.text_layer("t", "FX", TEXT_FONT, 90, x=20, y=110, color="#ffcc00", z=5)
    fx.add(T, fx.invert(1.0))
    fx.of(T)[0].key("amount", 0.0, 1)
    fx.of(T)[0].key("amount", 1.0, 3)
    fx.add(T, fx.brightness(1.0))
    paths = core.render(sc, [1, 3], OUT / "text_a")
    a1, a3 = (core._pixels(p) for p in paths)
    check(a1[..., 0].max() > 200 and a3[..., 0].max() <= 1 and a3[..., 2].max() > 240, f"raster text: frame 1 plain, frame 3 inverted "
          f"(R max {a1[..., 0].max():.0f} / {a3[..., 0].max():.0f}, B max {a3[..., 2].max():.0f})")
    T["k2d_text_text"] = "FX2"
    T = text.refresh_text(T)                                   # same engine: same object
    check(len(fx.of(T)) == 2, "stack survives a raster refresh")
    T["k2d_text_engine"] = "native"
    T2 = text.refresh_text(T)                                  # engine switch: new object and material
    check(T2 is not T and len(fx.of(T2)) == 2 and [h.id for h in fx.of(T2)] == ["invert", "brightness"],
          f"stack survives the engine switch {fx.of(T2)}")
    paths = core.render(sc, [1, 3], OUT / "text_b")
    b1, b3 = (core._pixels(p) for p in paths)
    check(b1[..., 0].max() > 200 and b3[..., 0].max() <= 1 and b3[..., 2].max() > 240,
          f"native text: keys and shader segment survive (R max {b1[..., 0].max():.0f} / {b3[..., 0].max():.0f}, B max {b3[..., 2].max():.0f})")
    T2["k2d_text_color"] = "#00ffcc"
    T2 = text.refresh_text(T2)
    paths = core.render(sc, [1], OUT / "text_c")
    c1 = core._pixels(paths[0])
    check(c1[..., 0].max() <= 1 and c1[..., 1].max() > 240, f"native text colour change goes through the fx segment (G max {c1[..., 1].max():.0f})")
    T2["k2d_text_engine"] = "raster"
    T3 = text.refresh_text(T2)
    paths = core.render(sc, [3], OUT / "text_d")
    d3 = core._pixels(paths[0])
    check(len(fx.of(T3)) == 2 and d3[..., 1].max() <= 1 and d3[..., 0].max() > 240, "and back to raster")
else:
    print('SKIP text layer stack section: no usable font or Node+sharp')

# ---------------------------------------------------------------- 8. save + reopen
print("== save / reopen")
sc = core.new_scene("persist", 1, 6, width=N, height=N)
A = core.image_layer("A", OUT / "src.png", (0, 0, N, N), z=1, interpolation="Closest", effects=[fx.saturate(1.0), fx.hue_rotate(30)])
fx.of(A)[0].key("amount", 0.0, 1, curve="ease-in-out")
fx.of(A)[0].key("amount", 2.0, 5)
Bl = core.color_layer("B", (60, 60, 100, 100), (0.2, 0.7, 0.9, 1), z=2, effects=[fx.blur(2), fx.invert(0.0), fx.contrast(1.5)])
fx.of(Bl)[1].key("amount", 0.0, 1)
fx.of(Bl)[1].key("amount", 1.0, 4)
C = core.color_layer("C", (150, 150, 80, 80), (0.9, 0.2, 0.2, 1), z=3)
Gp = core.group("G", [C], effects=[fx.sepia(0.0)])
fx.of(Gp)[0].key("amount", 0.0, 1, curve="ease")
fx.of(Gp)[0].key("amount", 1.0, 3)
FR = [1, 3, 5]
orig = px(sc, "persist", FR)
blend = OUT / "persist.blend"
core.save(blend)
RE = OUT / "persist_reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend),
       str(HERE / "reopen.py"), "--", str(RE)] + [str(f) for f in FR]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"fresh Blender reopen+render exit code {r.returncode}"
      + ("" if r.returncode == 0 else "\n" + (r.stdout or "")[-900:] + (r.stderr or "")[-400:]))
if r.returncode == 0:
    for f in FR:
        again = core._pixels(RE / f"F{f:04d}.png")
        d = float(np.abs(again - orig[f]).max())
        check(d == 0 and orig[f].max() > 0, f"reopened frame {f} identical to the original render (max diff {d:.0f})")
    info = json.loads((RE / "info.json").read_text())
    check(info == {"A": ["saturate", "hue_rotate"], "B": ["blur", "invert", "contrast"], "G": ["sepia"], "keys": 3},
          f"stacks and keys read back in the fresh Blender {info}")

print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
