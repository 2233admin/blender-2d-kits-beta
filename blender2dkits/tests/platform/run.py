"""blender2dkits platform test: core + blur + text wired together, one 1920x1080 scene, frames 1..3.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/platform/run.py
Scene: gradient bg, PNG image layer, multiply layer, raster CN text with blur=2 (keyed opacity), raster EN Barlow text
without blur, raster multiply text with soft=(3, .5), a native text layer, a blur probe (colour layer, blur=2) and an
opacity cut keyed at the frame 1 | 2 boundary. Prints numbers, exits non-zero on failure.
"""
import os
import shutil
import sys
import time
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import blur, core, text

_MISS = text.missing_requirements(["Barlow", "YaHei"])
if _MISS:
    print("RESULT: SKIPPED (missing: " + ", ".join(_MISS) + "; fonts are not bundled, see docs/install.md)")
    sys.exit(0)

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
text.set_raster_dir(OUT / "raster")
NEKO = OUT / "picture.png"      # a generated test picture (a smooth ramp with a few hard edges)
_yy, _xx = np.mgrid[0:402, 0:720]
_px = np.zeros((402, 720, 4), np.float32)
_px[..., 0], _px[..., 1], _px[..., 2], _px[..., 3] = _xx / 720.0, _yy / 402.0, 0.5, 1.0
_px[100:200, 200:400, :3] = (1.0, 0.8, 0.1)
_px[:, 600:, 3] = 0.6
_img = bpy.data.images.new("platform_picture", 720, 402, alpha=True)
_img.pixels.foreach_set(_px[::-1].ravel())
_img.filepath_raw, _img.file_format = str(NEKO), "PNG"
_img.save()
bpy.data.images.remove(_img)
W, H = 1920, 1080
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def hexrgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def plane_rect(obj, pad=0):
    xs = [obj.location.x + v.co.x for v in obj.data.vertices]
    ys = [-(obj.location.y + v.co.y) for v in obj.data.vertices]
    return (int(round(min(xs) / .01)) - pad, int(round(min(ys) / .01)) - pad,
            int(round(max(xs) / .01)) + pad, int(round(max(ys) / .01)) + pad)


def mask_of(rects):
    m = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in rects:
        m[max(0, y0):y1, max(0, x0):x1] = True
    return m


def keys_of(target):
    """[(data_path, [(frame, value)])] of every fcurve on the object's material node tree and on the object."""
    out = []
    for idb in (target, target.active_material.node_tree):
        ad = idb.animation_data
        if ad and ad.action:
            for fc in core._fcurves(ad.action):
                out.append((fc.data_path, [(round(k.co[0], 3), round(k.co[1], 4)) for k in fc.keyframe_points]))
    return sorted(out)


def layer_state(obj):
    return {"z": obj["k2d_z"], "blend": obj["k2d_blend"], "blur": core.layer_blur(obj), "keys": keys_of(obj),
            "collection": [c.name.split("_pass_")[0] for c in obj.users_collection]}


t0 = time.time()
sc = core.new_scene("platform", 1, 3)
core.gradient_layer("bg", (0, 0, W, H), [(0, "#1b1040", 1), (1, "#0f2a4a", 1)], (0, 0, W, H), z=1)
core.image_layer("neko", NEKO, (100, 100, 720, 402), z=2)
core.color_layer("tint", (60, 60, 900, 500), (0.9, 0.55, 0.75), z=3, opacity=0.85, blend="multiply")
core.color_layer("panel", (980, 640, 900, 340), "#e8e0ff", z=4)
core.color_layer("probe back", (1450, 100, 420, 420), "#000000", z=4)
core.color_layer("probe", (1520, 150, 280, 320), "#ffffff", z=6, blur=2)
cn = text.text_layer("cn", "喵喵喵，喵喵喵", "YaHei", 150, 120, 760, "#ffd166", z=7, blur=2)
core.key_opacity(cn, 1.0, 1)
core.key_opacity(cn, 0.5, 3)
en = text.text_layer("en", "Barlow Sample", "Barlow", 130, 120, 950, "#7be0ff", z=8)
mul = text.text_layer("mul", "MULTIPLY", "Barlow", 120, 1000, 900, "#ff9fd0", z=9, blend="multiply", soft=(3, 0.5))
nat = text.text_layer("nat", "Native", "Barlow", 150, 980, 600, "#ff7a90", z=10, engine="native")
cut = core.color_layer("cut", (1000, 60, 300, 200), "#00ff88", z=11)
core.key_opacity(cut, 1.0, 1)
core.key_opacity(cut, 0.0, 2)
print(f"built scene in {time.time() - t0:.1f}s; layers: {len([o for o in sc.objects if 'k2d_z' in o])}")

# ------------------------------------------------------------------ render
t1 = time.time()
paths = core.render(sc, [1, 2, 3], OUT / "a")
print(f"rendered 3 frames in {time.time() - t1:.1f}s")
fr = {f: core._pixels(p) for f, p in zip((1, 2, 3), paths)}
check(fr[1].shape == (H, W, 3), f"frame size {W}x{H}")
blur_nodes = [n for n in core.comp_tree(sc).nodes if n.bl_idname == "CompositorNodeBlur"]
check(len(blur_nodes) == 3, f"compositor has {len(blur_nodes)} Blur nodes (probe, cn, mul's gaussian)")

# ------------------------------------------------------------------ 1. unblurred raster text colour == CSS value
img = text._tex_node(en.data.materials[0]).image
a = np.empty(img.size[0] * img.size[1] * 4, np.float32)
img.pixels.foreach_get(a)
a = np.rint(a.reshape(img.size[1], img.size[0], 4)[::-1] * 255)        # top row first
x0, y0, x1, y1 = plane_rect(en)
solid = a[..., 3] == 255
want = hexrgb("#7be0ff")
for f in (1, 2, 3):
    reg = fr[f][y0:y1, x0:x1][solid]
    err = np.abs(reg - want).max()
    check(err <= 1 and solid.sum() > 3000, f"EN text frame {f}: {int(solid.sum())} solid glyph px, max |render - CSS #7be0ff| = {err:.0f} level(s)")
frac = (a[..., 3] > 0) & ~solid
reg = fr[1][y0:y1, x0:x1]
check(frac.sum() > 500, f"EN text has {int(frac.sum())} anti-aliased edge px")

# native text colour under core's pipeline
nx0, ny0 = 980 - 5, int(600 - 150 * 0.8)
reg = fr[1][ny0:600 + 5, nx0:nx0 + 600].reshape(-1, 3)
cnt = int((np.abs(reg - hexrgb("#ff7a90")).max(axis=1) <= 1).sum())
check(cnt > 1500, f"native text: {cnt} px within 1 level of CSS #ff7a90")
print("  native text edges are aliased under core (1 Eevee sample, filter 0): use engine='raster' for final text, see docs/text.md")

# ------------------------------------------------------------------ 2. blurred edge sigma (probe colour layer, blur=2)
# a glyph edge is too noisy; the probe is a colour_layer with the same blur=2 on a flat black backdrop
f1 = fr[1][..., 0]
px = f1[300, 1520 - 24:1520 + 24]
py = f1[150 - 24:150 + 24, 1650]
sx, sy = blur.step_sigma(px), blur.step_sigma(py)
check(abs(sx - 2.0) <= 0.1, f"probe edge sigma x = {sx:.3f} px (target 2 +- 0.1)")
check(abs(sy - 2.0) <= 0.1, f"probe edge sigma y = {sy:.3f} px (target 2 +- 0.1)")
sx_r = blur.step_sigma(f1[300, 1800 - 24:1800 + 24][::-1])
check(abs(sx_r - 2.0) <= 0.1, f"probe right edge sigma = {sx_r:.3f} px")
# the CN text really is blurred: its glyph edges are softer than EN's (steepest 1-px step along rows)
def sharpness(region):
    return float(np.abs(np.diff(region.astype(float), axis=1)).max())
cx0, cy0, cx1, cy1 = plane_rect(cn)
print(f"  max horizontal step: CN (blur 2) {sharpness(fr[1][cy0:cy1, cx0:cx1, 0]):.0f}, "
      f"EN (no blur) {sharpness(fr[1][y0:y1, x0:x1, 0]):.0f}")

# ------------------------------------------------------------------ 3. the opacity cut is exact
rx0, ry0, rx1, ry1 = 1000, 60, 1300, 260
inside1 = fr[1][ry0:ry1, rx0:rx1]
check(int(np.abs(inside1 - hexrgb("#00ff88")).max()) == 0, "cut: frame 1 rect is exactly #00ff88")
check(int(np.abs(fr[2][ry0:ry1, rx0:rx1] - fr[3][ry0:ry1, rx0:rx1]).max()) == 0, "cut: frame 2 rect == frame 3 rect (gone from frame 2)")
check(int(np.abs(fr[2][ry0:ry1, rx0:rx1] - hexrgb("#00ff88")).min()) > 0 and
      int(np.abs(fr[2][ry0:ry1, rx0:rx1] - hexrgb("#00ff88")).max(axis=2).min()) > 10, "cut: frame 2 rect shows the backdrop")
d12 = (np.abs(fr[1] - fr[2]).max(axis=2) > 0)
check(int((d12 & ~mask_of([(rx0, ry0, rx1, ry1)])).sum()) == 0, "cut: frame 1 vs 2 differ only inside the cut rect (0 px outside)")
d23 = (np.abs(fr[2] - fr[3]).max(axis=2) > 0)
cnr = mask_of([plane_rect(cn, 12)])
check(int((d23 & ~cnr).sum()) == 0 and int((d23 & cnr).sum()) > 500,
      f"CN opacity key 1 -> 0.5 at frame 3: only the CN rect changes ({int((d23 & cnr).sum())} px)")

# ------------------------------------------------------------------ 4. edit text properties, refresh_all
before = {o.name: layer_state(o) for o in (cn, en, mul, nat)}
rects0 = {o.name: plane_rect(o, 16) for o in (cn, en, mul)}
cn["k2d_text_text"] = "喵喵喵"
cn["k2d_text_size_px"] = 170.0
mul["k2d_text_text"] = "MULTIPLY ME"
mul["k2d_text_tracking"] = 6.0
t2 = time.time()
changed = text.refresh_all(sc)
print(f"refresh_all: {time.time() - t2:.2f}s, rebuilt {[o.name for o in changed]}")
check(sorted(o.name for o in changed) == ["cn", "mul", "nat"], "refresh_all rebuilt cn, mul and the native layer only (native always)")
after = {o.name: layer_state(o) for o in (cn, en, mul, nat)}
for n in before:
    check(before[n] == after[n], f"{n}: z / blend / blur / soft / keys / collection preserved ({before[n]['z']:g}, {before[n]['blend']}, "
          f"{before[n]['blur']}, {len(before[n]['keys'])} fcurves)")
paths2 = core.render(sc, [1, 3], OUT / "b")
g1, g3 = core._pixels(paths2[0]), core._pixels(paths2[1])
rects1 = {o.name: plane_rect(o, 16) for o in (cn, mul)}
region = mask_of([rects0["cn"], rects0["mul"], rects1["cn"], rects1["mul"]])
for f, g in ((1, g1), (3, g3)):
    d = np.abs(fr[f] - g).max(axis=2) > 0
    check(int((d & ~region).sum()) == 0, f"frame {f} after refresh: {int((d & ~region).sum())} px changed outside the edited layers' regions")
d = np.abs(fr[1] - g1).max(axis=2) > 0
for n in ("cn", "mul"):
    m = mask_of([rects0[n], rects1[n]])
    check(int((d & m).sum()) > 500, f"{n}: {int((d & m).sum())} px changed inside its region")
check(int((d & mask_of([rects0["en"]])).sum()) == 0, "en: untouched")
check(len([o for o in sc.objects if o.get("k2d_blend") == "multiply" and o.name == "mul"]) == 1, "mul still multiply")
blur_nodes2 = [n for n in core.comp_tree(sc).nodes if n.bl_idname == "CompositorNodeBlur"]
check(len(blur_nodes2) == 3, f"compositor still has {len(blur_nodes2)} Blur nodes after refresh")
check(text.refresh_all(sc) == [nat], "second refresh_all: only the native layer is rebuilt")

# engine switch keeps z / blend / blur / keys / opacity
mul["k2d_text_engine"] = "native"
mul = text.refresh_text(mul)
st = layer_state(mul)
check(isinstance(mul.data, bpy.types.TextCurve) and st == {**before["mul"], "keys": st["keys"]}, "engine switch raster->native keeps z/blend/soft")
cn["k2d_text_engine"] = "native"
cn = text.refresh_text(cn)
check(layer_state(cn) == before["cn"], "engine switch keeps CN keys (opacity animation) and blur")
check(len([o for o in sc.objects if o.name in ("cn", "mul")]) == 2, "no duplicate objects after engine switch")

# ------------------------------------------------------------------ 5. clear error when sharp is missing
old = os.environ.get("SHARP_MODULE")
os.environ["SHARP_MODULE"] = "D:/definitely/not/here/node_modules/sharp"
try:
    try:
        text.text_layer("nosharp", "x", "Barlow", 20, 10, 30, z=20)
        check(False, "missing sharp raises")
    except RuntimeError as e:
        msg = str(e)
        print("  error text:", msg)
        check("SHARP_MODULE" in msg and "sharp" in msg, "missing sharp -> RuntimeError that names SHARP_MODULE")
finally:
    if old is None:
        del os.environ["SHARP_MODULE"]
    else:
        os.environ["SHARP_MODULE"] = old
for o in [o for o in bpy.data.objects if o.name.startswith("nosharp")]:
    bpy.data.objects.remove(o)

core.save(OUT / "platform.blend")
print(f"total {time.time() - t0:.1f}s; failures: {len(FAIL)}")
sys.exit(1 if FAIL else 0)
