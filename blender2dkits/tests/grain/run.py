"""blender2dkits.grain test: numpy feTurbulence port vs librsvg (Node + sharp), Blender layer vs numpy, animate, effects /
mask / group, save + reopen, readback.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/grain/run.py
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import core, fx, grain, mask, readback, text
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
grain.set_cache_dir(OUT / "cache")
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def read_png(path):
    """PNG -> float64 [h, w, 4] code values (0..255), top row first, no colour management, straight alpha."""
    img = bpy.data.images.load(str(Path(path).resolve()), check_existing=False)
    try:
        img.colorspace_settings.name = "Non-Color"
        img.alpha_mode = "CHANNEL_PACKED"
        w, h = img.size
        a = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(a)
        return np.rint(a.reshape(h, w, 4)[::-1] * 255).astype(np.float64)
    finally:
        bpy.data.images.remove(img)


def premult(a8):
    """uint8-valued straight RGBA [h, w, 4] -> premultiplied rgb code values (rounded)."""
    return np.round(a8[..., :3] * a8[..., 3:] / 255.0)


# ---------------------------------------------------------------- 1. numpy port vs librsvg
if not text.missing_requirements(raster=True):
    print("== numpy port vs librsvg (Node + sharp)")
    REF_JS = HERE / "ref.cjs"
    CASES = [  # (w, h, baseFrequency, octaves, seed, type, stitch, colour interpolation)
        (200, 120, "0.05", 1, 0, "turbulence", False, "linearRGB"),
        (200, 120, "0.05", 1, 0, "turbulence", False, "sRGB"),
        (200, 120, "0.05", 4, 7, "fractalNoise", False, "sRGB"),
        (200, 120, "0.05", 4, 7, "fractalNoise", False, "linearRGB"),
        (200, 120, "0.9", 4, 3, "fractalNoise", False, "linearRGB"),
        (200, 120, "0.9", 4, 3, "fractalNoise", False, "sRGB"),
        (200, 120, "0.03 0.08", 3, 123, "turbulence", True, "sRGB"),
        (200, 120, "0.03 0.08", 3, 123, "turbulence", True, "linearRGB"),
        (200, 120, "0.07", 2, -5, "fractalNoise", True, "sRGB"),
        (200, 120, "0.0137", 5, 99999, "turbulence", False, "sRGB"),
        (200, 120, "0.0137", 5, 99999, "turbulence", True, "linearRGB"),
        (160, 90, "0.11 0", 2, 1, "fractalNoise", False, "sRGB"),
        (1920, 1080, "0.8", 4, 11, "fractalNoise", False, "sRGB"),
    ]
    jobs = []
    for i, (w, h, bf, o, sd, ty, st, ci) in enumerate(CASES):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><filter id="f" filterUnits="userSpaceOnUse" '
               f'x="0" y="0" width="{w}" height="{h}" color-interpolation-filters="{ci}"><feTurbulence baseFrequency="{bf}" '
               f'numOctaves="{o}" seed="{sd}" type="{ty}" stitchTiles="{"stitch" if st else "noStitch"}"/></filter>'
               f'<rect width="{w}" height="{h}" filter="url(#f)"/></svg>')
        jobs.append(dict(svg=svg, out=(OUT / f"ref{i}.raw").as_posix()))
    (OUT / "job.json").write_text(json.dumps(jobs))
    r = subprocess.run([text._find_node(), str(REF_JS), text._sharp_module(), str(OUT / "job.json")], capture_output=True, text=True)
    check(r.returncode == 0, "reference render with Node + sharp" + ("" if r.returncode == 0 else ": " + r.stderr[-500:]))
    THIS_MAX_EMU, THIS_MEAN_EMU, THIS_MAX_SRGB = 3.0, 0.08, 2.5   # librsvg works in f32 and rounds ties inconsistently
    if r.returncode == 0:
        for i, (w, h, bf, o, sd, ty, st, ci) in enumerate(CASES):
            ref = np.fromfile(OUT / f"ref{i}.raw", np.uint8).reshape(h, w, 4).astype(np.float64)
            f = [float(v) for v in bf.split()]
            kw = dict(base_frequency=f[0] if len(f) == 1 else tuple(f), num_octaves=o, seed=sd, type=ty, stitch_tiles=st,
                      color_interpolation=ci)
            t0 = time.time()
            ex = grain.turbulence(w, h, **kw)
            dt = time.time() - t0
            em = grain.turbulence(w, h, emulate_8bit=True, **kw)
            ref_pm = premult(ref)
            a_err = np.abs(np.round(ex[..., 3] * 255) - ref[..., 3]).max()
            e_ex = np.abs(ex[..., :3] * ex[..., 3:] * 255 - ref_pm)
            em8 = np.round(em * 255)
            e_em = np.abs(premult(em8) - ref_pm)
            e_a_em = np.abs(em8[..., 3] - ref[..., 3]).max()
            sel = ref[..., 3] >= 128
            e_st = np.abs(em8[..., :3] - ref[..., :3])[sel].max(initial=0)
            tag = f"#{i} {w}x{h} bf={bf} oct={o} seed={sd} {ty} stitch={st} {ci}"
            print(f"   {tag}: exact premult max {e_ex.max():.2f} mean {e_ex.mean():.3f} | emulate_8bit premult max {e_em.max():.0f} "
                  f"mean {e_em.mean():.4f}, alpha max {e_a_em:.0f}, straight(a>=128) max {e_st:.0f} | {dt:.2f} s")
            if ci == "sRGB":
                check(e_ex.max() <= THIS_MAX_SRGB and a_err <= 1.0,
                      f"{tag}: exact float vs librsvg premult max {e_ex.max():.2f} (<= {THIS_MAX_SRGB}), alpha {a_err:.2f}")
            check(e_em.max() <= THIS_MAX_EMU and e_em.mean() <= THIS_MEAN_EMU and e_a_em <= 1,
                  f"{tag}: emulate_8bit vs librsvg premult max {e_em.max():.0f} mean {e_em.mean():.4f}, alpha max {e_a_em:.0f}")
else:
    print('SKIP librsvg comparison: Node + sharp not found (see docs/install.md)')

# ---------------------------------------------------------------- 2. Blender layer vs numpy
print("== Blender layer vs numpy")
W, H = 320, 200
sc = core.new_scene("grain", 1, 6, W, H)
text.set_raster_dir(OUT / "raster")
bg = core.color_layer("bg", (0, 0, W, H), (0.3, 0.55, 0.8), z=0)
KW = dict(base_frequency=0.06, num_octaves=3, seed=5, type="fractalNoise")
g1 = grain.grain_layer("g_rgba", (0, 0, W, H), z=1, **KW)
core.show(bg, [])        # first render: grain alone over black
core.show(g1, [1])
f_rgba = grain.field(W, H, color_interpolation="linearRGB", **KW)
png = core.render(sc, [1], OUT / "r1")[0]
img = read_png(png)
exp = premult(f_rgba.astype(np.float64))
d = np.abs(img[..., :3] - exp)
check(d.max() <= 1.0, f"RGBA grain over black = premultiplied numpy field, max err {d.max():.0f} mean {d.mean():.4f}")

# alpha: render over white; out = c*a + 255*(1 - a)  ->  a = 1 - (out - c*a)/255 ; check with the exact formula
core.show(bg, [])
white = core.color_layer("white", (0, 0, W, H), "#ffffff", z=0.5)
core.show(white, [2])
core.show(g1, [2])
png = core.render(sc, [2], OUT / "r2")[0]
img = read_png(png)
a8 = f_rgba[..., 3:].astype(np.float64) / 255
exp = f_rgba[..., :3] * a8 + 255 * (1 - a8)
d = np.abs(img[..., :3] - exp)
check(d.max() <= 1.5, f"RGBA grain over white (checks alpha) max err {d.max():.2f} mean {d.mean():.4f}")

# overlay, the documented use: monochrome opaque grain, opacity 0.5, blend overlay, over a gradient backdrop
sc = core.new_scene("grain2", 1, 6, W, H)
ramp = np.linspace(0, 1, W)
core.gradient_layer("back", (0, 0, W, H), [(0, "#202020", 1), (0.5, "#808080", 1), (1, "#e0e0e0", 1)], (0, 0, W, 0), z=1)
ov = grain.grain_layer("ov", (0, 0, W, H), z=2, opacity=0.5, blend="overlay", monochrome=True, alpha=1.0, **KW)
f_mono = grain.field(W, H, monochrome=True, alpha=1.0, **KW).astype(np.float64)
png = core.render(sc, [1], OUT / "r3")[0]
img = read_png(png)
stops = [(0, 0x20), (0.5, 0x80), (1, 0xe0)]
bx = (np.arange(W) + 0.5) / W
cb = np.interp(bx, [s[0] for s in stops], [s[1] for s in stops])[None, :, None] * np.ones((H, 1, 3)) / 255
cs = f_mono[..., :3] / 255
B = np.where(cb <= 0.5, 2 * cb * cs, 1 - 2 * (1 - cb) * (1 - cs))      # overlay = hard-light with swapped arguments
exp = (cb * 0.5 + B * 0.5) * 255
d = np.abs(img[..., :3] - exp)
check(d.max() <= 3.0, f"overlay grain at 0.5 over a gradient vs numpy W3C formula: max err {d.max():.2f} mean {d.mean():.3f}")

# ---------------------------------------------------------------- 3. animate
print("== animate")
sc = core.new_scene("grain3", 1, 6, 96, 64)
anim = grain.grain_layer("an", (0, 0, 96, 64), 0.1, num_octaves=2, seed=10, monochrome=True, alpha=1.0, animate=2, z=1)
frames = [1, 2, 3, 4, 5, 6]
pngs = core.render(sc, frames, OUT / "anim")
exp_seed = {1: 10, 2: 10, 3: 11, 4: 11, 5: 12, 6: 12}
for f, p in zip(frames, pngs):
    assert grain.block_seed(2, 10, f, 1) == exp_seed[f]
    ref = grain.field(96, 64, 0.1, 2, exp_seed[f], monochrome=True, alpha=1.0).astype(np.float64)
    d = np.abs(read_png(p)[..., :3] - ref[..., :3]).max()
    check(d <= 1.0, f"animate every 2: frame {f} shows seed {exp_seed[f]} (max err {d:.0f})")
a, b = read_png(pngs[0]), read_png(pngs[2])
check(np.abs(a - b).max() > 20, "frame 1 and frame 3 are different grain")
sc = core.new_scene("grain3b", 1, 7, 64, 48)
grain.grain_layer("an2", (0, 0, 64, 48), 0.1, seed=3, monochrome=True, alpha=1.0, z=1, animate=dict(every=3, start=2, seed_step=5))
pngs = core.render(sc, [1, 2, 4, 5, 7], OUT / "anim2")
want = {1: 3, 2: 3, 4: 3, 5: 8, 7: 8}
for f, p in zip([1, 2, 4, 5, 7], pngs):
    ref = grain.field(64, 48, 0.1, 1, want[f], monochrome=True, alpha=1.0).astype(np.float64)
    d = np.abs(read_png(p)[..., :3] - ref[..., :3]).max()
    check(d <= 1.0, f"animate every=3 start=2 seed_step=5: frame {f} shows seed {want[f]} (max err {d:.0f})")

# ---------------------------------------------------------------- 4. effects, mask, group
print("== effects / mask / group / keys")
sc = core.new_scene("grain4", 1, 3, 128, 96)
L = grain.grain_layer("fxg", (0, 0, 128, 96), 0.1, num_octaves=2, seed=2, monochrome=True, alpha=1.0, z=1,
                      effects=[fx.invert(1.0)])
png = core.render(sc, [1], OUT / "fx")[0]
ref = grain.field(128, 96, 0.1, 2, 2, monochrome=True, alpha=1.0).astype(np.float64)
d = np.abs(read_png(png)[..., :3] - (255 - ref[..., :3])).max()
check(d <= 1.0, f"effects=[fx.invert] on a grain layer (max err {d:.0f})")

sc = core.new_scene("grain5", 1, 3, 128, 96)
L = grain.grain_layer("mk", (0, 0, 128, 96), 0.1, num_octaves=2, seed=2, monochrome=True, alpha=1.0, z=1)
mask.add_mask(L, "rect", rect=(32, 16, 64, 48))
png = core.render(sc, [1], OUT / "mask")[0]
img = read_png(png)[..., :3]
inside, outside = img[16:64, 32:96], img.copy()
outside[16:64, 32:96] = 0
check(np.abs(inside - ref[16:64, 32:96, :3]).max() <= 1.0 and outside.max() == 0, "rect mask on a grain layer")

sc = core.new_scene("grain6", 1, 3, 128, 96)
L = grain.grain_layer("gr", (0, 0, 128, 96), 0.1, num_octaves=2, seed=2, monochrome=True, alpha=1.0, z=1)
G = core.group("G", [L], opacity=0.5)
core.key_opacity(G, 0.5, 1)
core.key_opacity(G, 0.25, 2)
pngs = core.render(sc, [1, 2], OUT / "grp")
e1 = np.abs(read_png(pngs[0])[..., :3] - ref[..., :3] * 0.5).max()
e2 = np.abs(read_png(pngs[1])[..., :3] - ref[..., :3] * 0.25).max()
check(e1 <= 1.0 and e2 <= 1.0, f"group opacity 0.5, keyed 0.25 on frame 2 (max err {e1:.0f}, {e2:.0f})")

# ---------------------------------------------------------------- 4b. tint, and what linearRGB + overlay does to the level
print("== tint / linearRGB overlay level")
TK = dict(base_frequency=0.1, num_octaves=2, seed=3, type="fractalNoise", monochrome=True, alpha=1.0)
f_plain = grain.field(64, 48, **TK).astype(np.float64)
f_tint = grain.field(64, 48, tint="#ff8000", **TK).astype(np.float64)
check(np.abs(f_tint[..., 0] - f_plain[..., 0]).max() == 0 and np.abs(f_tint[..., 1] - f_plain[..., 1] * 128 / 255).max() <= 1.0
      and f_tint[..., 2].max() == 0 and np.abs(f_tint[..., 3] - f_plain[..., 3]).max() == 0,
      "field(tint='#ff8000'): R unchanged, G x 128/255, B 0, alpha unchanged")
check(np.abs(grain.field(64, 48, tint=None, **TK).astype(np.float64) - f_plain).max() == 0, "tint=None = the untinted field")
sc = core.new_scene("grain_tint", 1, 1, 64, 48)
LT = grain.grain_layer("tn", (0, 0, 64, 48), 0.1, num_octaves=2, seed=3, type="fractalNoise", monochrome=True, alpha=1.0,
                      z=1, tint="#ff8000")
img = read_png(core.render(sc, [1], OUT / "tint")[0])[..., :3]
dt_ = np.abs(img - f_tint[..., :3]).max()
check(dt_ <= 1.0, f"grain_layer(tint='#ff8000') renders the tinted field (max err {dt_:.0f}); R - B mean {float((img[..., 0] - img[..., 2]).mean()):.0f}")
rows = {r["name"]: r for r in readback.describe(sc)}
check(rows["tn"]["source"].get("tint") == [1.0, 128 / 255, 0.0] or
      all(abs(a - b) < 1e-6 for a, b in zip(rows["tn"]["source"].get("tint", [9, 9, 9]), [1.0, 128 / 255, 0.0])),
      f"readback source carries the tint {rows['tn']['source'].get('tint')}")
sc = core.new_scene("grain_tint0", 1, 1, 64, 48)
L0 = grain.grain_layer("t0", (0, 0, 64, 48), 0.1, seed=3, z=1)
check("tint" not in {r["name"]: r for r in readback.describe(sc)}["t0"]["source"], "an untinted layer has no 'tint' in its source (old files and caches unchanged)")

# the documented example: monochrome alpha 1 overlay 0.12. Default linearRGB noise has mean ~186, not 127: overlay lifts the picture
means = {}
for ci in ("linearRGB", "sRGB"):
    sc = core.new_scene(f"grain_lvl_{ci}", 1, 1, 128, 80)
    core.color_layer("bg", (0, 0, 128, 80), "#808080", z=1)
    grain.grain_layer("g", (0, 0, 128, 80), 0.8, num_octaves=3, seed=4, type="fractalNoise", color_interpolation=ci,
                      monochrome=True, alpha=1.0, z=50, opacity=0.12, blend="overlay")
    means[ci] = float(read_png(core.render(sc, [1], OUT / f"lvl_{ci}")[0])[..., 0].mean())
STATS = f"mid grey 128 + 12 % overlay grain: linearRGB -> {means['linearRGB']:.1f}, sRGB -> {means['sRGB']:.1f}"
check(means["linearRGB"] - 128 > 3.0 and abs(means["sRGB"] - 128) < 1.0, STATS + " (docs/grain.md quotes these)")

# ---------------------------------------------------------------- 5. save + reopen + readback
print("== save / reopen / readback")
sc = core.new_scene("grain7", 1, 4, 160, 100)
core.color_layer("bgc", (0, 0, 160, 100), "#406080", z=0)
S1 = grain.grain_layer("stat", (0, 0, 160, 100), 0.07, num_octaves=3, seed=9, type="fractalNoise", z=2, opacity=0.6,
                       blend="soft-light")
S2 = grain.grain_layer("anim", (20, 10, 100, 60), (0.05, 0.1), num_octaves=2, seed=4, monochrome=True, alpha=1.0, z=3,
                       opacity=0.8, blend="overlay", animate=dict(every=2), stitch_tiles=True)
blend = OUT / "g.blend"
before = core.render(sc, [1, 2, 3, 4], OUT / "before")
core.save(str(blend))
rows = readback.describe(sc)
by = {r["name"]: r for r in rows}
check(by["stat"]["kind"] == "grain" and by["anim"]["kind"] == "grain", "readback kind == grain")
src = by["stat"]["source"]
check(src["seed"] == 9 and src["type"] == "fractalNoise" and src["num_octaves"] == 3 and src["base_frequency"] == [0.07, 0.07],
      f"readback source params {src}")
check(by["anim"]["source"]["animate"] == dict(every=2, start=1, seed_step=1) and len(by["anim"]["source"]["files"]) == 2,
      "readback animate params + files")
check(by["stat"]["blend"] == "soft-light" and abs(by["stat"]["opacity"] - 0.6) < 1e-6 and by["stat"]["rect"] == [0, 0, 160, 100],
      "readback blend / opacity / rect of a grain layer")
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend), str(HERE / "reopen.py"), "--",
       str(OUT / "after")]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"fresh Blender reopen exit code {r.returncode}"
      + ("" if r.returncode == 0 else "\n" + (r.stdout or "")[-900:] + (r.stderr or "")[-400:]))
if r.returncode == 0:
    for i, f in enumerate([1, 2, 3, 4]):
        pa = OUT / "after" / f"F{f:04d}.png"
        d = np.abs(read_png(pa)[..., :3] - read_png(before[i])[..., :3]).max()
        check(d == 0, f"reopened render of frame {f} identical (max diff {d:.0f})")
    again = json.loads((OUT / "after" / "rows.json").read_text())
    check(json.dumps(again, sort_keys=True) == json.dumps(rows, sort_keys=True), "readback rows identical after reopen")

print("\n" + ("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED:\n  " + "\n  ".join(FAIL)))
sys.exit(1 if FAIL else 0)
