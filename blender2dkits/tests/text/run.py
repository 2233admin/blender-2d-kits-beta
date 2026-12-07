"""blender2dkits.text test: four layers, edit two through custom properties, refresh_all, verify the pixel change is local.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/text/run.py
Prints numbers, writes PNGs to blender2dkits/tests/text/out/, exits non-zero on failure.
"""
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(ROOT))
import bpy
import numpy as np
from blender2dkits import core, text as kt

_MISS = kt.missing_requirements(["Barlow", "IBM Plex Mono", "Microsoft YaHei"])
if _MISS:
    print("RESULT: SKIPPED (missing: " + ", ".join(_MISS) + "; fonts are not bundled, see docs/install.md)")
    sys.exit(0)

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
shutil.rmtree(OUT / "raster", ignore_errors=True)     # start from an empty PNG cache
kt.set_raster_dir(OUT / "raster")
W, H = 640, 360
BG = 0x20
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def new_scene(filter_px=0.0):
    sc = core.new_scene("text", 1, 1, W, H)
    sc.render.filter_size = filter_px
    sc.eevee.taa_render_samples = 16
    sc.view_settings.view_transform = "Raw"      # code values come out unchanged (see text.py module doc)
    sc.render.image_settings.color_mode = "RGB"
    mesh = bpy.data.meshes.new("bg")
    mesh.from_pydata([(0, 0, 0), (W * .01, 0, 0), (W * .01, -H * .01, 0), (0, -H * .01, 0)], [], [(0, 1, 2, 3)])
    bg = bpy.data.objects.new("bg", mesh)
    sc.collection.objects.link(bg)
    bg.location.z = -0.5
    mat = bpy.data.materials.new("bg")
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    em = mat.node_tree.nodes.new("ShaderNodeEmission")
    v = BG / 255.0
    em.inputs["Color"].default_value = (v, v, v, 1)
    out = mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
    mat.node_tree.links.new(em.outputs[0], out.inputs[0])
    mesh.materials.append(mat)
    return sc


new_scene()
title = kt.glyph_layers("title", "AB", size_px=20)
outer = core.group("card", title)
assert outer.members == [title.obj] and all(o.parent == title.obj for o in title)
try:
    core.group("invalid", title.members)
except ValueError as exc:
    assert "pass the group" in str(exc)
else:
    raise AssertionError("glyphs should retain their existing parent")


def render(sc, path):
    core.finalize(sc)                                         # wires the compositor output, as core.render does
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True, scene=sc.name)
    im = bpy.data.images.load(str(path), check_existing=False)
    a = np.empty(W * H * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    a = a.reshape(H, W, 4)[::-1, :, :3]
    return np.rint(a * 255).astype(np.int16)


def rect(obj):
    """Pixel rectangle (x0, y0, x1, y1) covered by a raster layer plane."""
    xs = [obj.location.x + v.co.x for v in obj.data.vertices]
    ys = [-(obj.location.y + v.co.y) for v in obj.data.vertices]
    return (int(round(min(xs) / .01)), int(round(min(ys) / .01)), int(round(max(xs) / .01)), int(round(max(ys) / .01)))


def mask_of(rects):
    m = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in rects:
        m[max(0, y0):y1, max(0, x0):x1] = True
    return m


def build_layers():
    en = kt.text_layer("en", "Hello Barlow Line", "Barlow", 44, 30, 70, "#f2f2f2", tracking=1)
    mono = kt.text_layer("mono", "LABEL 0123 / MONO", "IBM Plex Mono", 22, 30, 120, "#9fd0ff")
    cn = kt.text_layer("cn", "喵喵喵，喵喵喵", "Microsoft YaHei", 40, 30, 190, "#ffd166")
    cv = kt.text_layer("curve", "CURVED LINE OF TEXT", "Barlow", 26, 400, 250, "#ff7a90", tracking=2,
                       curve=kt.arc_curve(0, 160, 160, 215, 325))
    return en, mono, cn, cv


t0 = time.time()
# ------------------------------------------------------------- 1. build, render twice (determinism)
sc = new_scene()
en, mono, cn, cv = build_layers()
print(f"built 4 layers in {time.time() - t0:.2f}s")
imgA = render(sc, OUT / "A_before.png")
imgA2 = render(sc, OUT / "A_before_2.png")
check(np.abs(imgA - imgA2).max() == 0, "render is deterministic (two renders identical)")
check(int((np.abs(imgA - BG).sum(axis=2) > 0).sum()) > 2000, "text drawn (non-background pixels)")
for o in (en, mono, cn, cv):
    check(o.get("k2d_kind") == "text" and o["k2d_text_text"] != "" and o["k2d_text_engine"] == "raster",
          f"{o.name}: custom properties stored ({sum(1 for k in o.keys() if k.startswith('k2d_'))} k2d_* props (text_* + core))")
rects0 = {o.name: rect(o) for o in (en, mono, cn, cv)}
print("rects before", rects0)

# ------------------------------------------------------------- 2. edit two layers via properties, refresh_all
en["k2d_text_text"] = "Edited!"
en["k2d_text_tracking"] = 8.0
cn["k2d_text_text"] = "喵喵喵"
cn["k2d_text_tracking"] = 12.0
t1 = time.time()
changed = kt.refresh_all(sc)
print(f"refresh_all: {time.time() - t1:.2f}s, rebuilt {[o.name for o in changed]}")
check(sorted(o.name for o in changed) == ["cn", "en"], "refresh_all rebuilt only the two edited layers")
imgB = render(sc, OUT / "B_after.png")
rects1 = {o.name: rect(o) for o in (en, mono, cn, cv)}
print("rects after ", rects1)
diff = np.abs(imgA - imgB).sum(axis=2) > 0
edited = mask_of([rects0["en"], rects1["en"], rects0["cn"], rects1["cn"]])
outside = int((diff & ~edited).sum())
check(outside == 0, f"pixels changed outside edited rectangles: {outside}")
for n in ("en", "cn"):
    inside = int((diff & mask_of([rects0[n], rects1[n]])).sum())
    check(inside > 200, f"{n}: {inside} pixels changed inside its rectangle")
for n in ("mono", "curve"):
    check(rects0[n] == rects1[n] and not (diff & mask_of([rects0[n]])).any(), f"{n}: untouched (rect and pixels)")
check(rects1["en"][2] - rects1["en"][0] != rects0["en"][2] - rects0["en"][0], "en rectangle resized after edit")
check(len([i for i in bpy.data.images if i.name.startswith("k2d.text.")]) == 4, "texture swap leaves one image per layer")
check(kt.refresh_all(sc) == [], "second refresh_all is a no-op")

mono["k2d_text_x"] = 60.0                       # anchor edit through the property moves the layer
kt.refresh_all(sc)
check(abs(mono.location.x - 0.60) < 1e-6 and rect(mono)[0] == rects1["mono"][0] + 30, "k2d_text_x edit moves the layer by 30 px")


# ------------------------------------------------------------- 3. raster vs native, same line
def cmp_engines(label, filter_px, tag, **kw):
    res = {}
    for eng in ("raster", "native"):
        new_scene(filter_px)
        args = dict(text="Hello Barlow Line", font="Barlow", size_px=44, x=30, y=70, color="#f2f2f2")
        args.update(kw)
        kt.text_layer("cmp", engine=eng, **args)
        res[eng] = render(bpy.context.scene, OUT / f"engine_{tag}_{eng}.png")
    d = np.abs(res["raster"] - res["native"]).astype(np.float32)
    ink = {k: np.where(np.abs(v - BG).sum(axis=2) > 30) for k, v in res.items()}
    x0 = min(i[1].min() for i in ink.values())
    x1 = max(i[1].max() for i in ink.values()) + 1
    y0 = min(i[0].min() for i in ink.values())
    y1 = max(i[0].max() for i in ink.values()) + 1
    mae_frame, mae_box = float(d.mean()), float(d[y0:y1, x0:x1].mean())
    print(f"engines [{label}] filter={filter_px}: MAE frame {mae_frame:.3f}, ink box {mae_box:.3f}; ink bbox "
          f"raster x{ink['raster'][1].min()}..{ink['raster'][1].max()} y{ink['raster'][0].min()}..{ink['raster'][0].max()}"
          f" | native x{ink['native'][1].min()}..{ink['native'][1].max()} y{ink['native'][0].min()}..{ink['native'][0].max()}")
    side = np.concatenate([res["raster"], res["native"]], axis=1).astype(np.uint8)
    im = bpy.data.images.new("side", W * 2, H, alpha=False)
    rgba = np.ones((H, W * 2, 4), np.float32)
    rgba[:, :, :3] = side[::-1] / 255.0
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = str(OUT / f"engine_{tag}_side_by_side.png")
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)
    wr = ink["raster"][1].max() - ink["raster"][1].min()
    wn = ink["native"][1].max() - ink["native"][1].min()
    return mae_frame, mae_box, wr, wn


cmp_engines("straight", 0.0, "straight_f0")
m1 = cmp_engines("straight", 1.0, "straight")
mt = cmp_engines("tracking 6px", 1.0, "tracking", tracking=6.0)
mc = cmp_engines("curve", 1.0, "curve", text="CURVED LINE OF TEXT", size_px=26, x=400, y=250,
                 curve=kt.arc_curve(0, 160, 160, 215, 325))
check(abs(m1[2] - m1[3]) <= 0.02 * m1[3], f"straight line ink width raster {m1[2]} vs native {m1[3]} px (within 2%)")
check(abs(mt[2] - mt[3]) <= 0.02 * mt[3], f"tracking 6 px: ink width raster {mt[2]} vs native {mt[3]} px (within 2%)")
check(mc[1] < 30.0, f"native vs raster curved line, ink-box MAE {mc[1]:.2f} < 30 (loose sanity bound)")

# ------------------------------------------------------------- 4. engine switch through the property
sc3 = new_scene()
o = kt.text_layer("sw", "Switch", "Barlow", 40, 30, 80, "#ffffff")
o["k2d_text_engine"] = "native"
o2 = kt.refresh_text(o)
check(isinstance(o2.data, bpy.types.TextCurve) and o2.name == "sw"
      and len([x for x in sc3.objects if x.name.startswith("sw")]) == 1,
      "k2d_text_engine raster->native converts the object in place")

print(f"total {time.time() - t0:.1f}s; failures: {len(FAIL)}")
if FAIL:
    sys.exit(1)
