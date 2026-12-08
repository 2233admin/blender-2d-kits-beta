"""blender2dkits.glsl test. Run from the repo root:  python tools/run.py tests/glsl/run.py

Shaders are small and written here; every reference is a numpy formula. Frames are 320x180 and 1:1 with the scene, over black.
 1. gradient (three.js): exact within 1 code vs (x+.5)/w, (h-y-.5)/h, no time -> three frames share one render (dedupe)
 2. moving circle with `time` + vec3 uniform: centroid vs formula at 3 frames; the uniform colour
 3. texture lookup (texture2D, ClampToEdge past 0..1) vs numpy bilinear clamp
 4. ShaderToy mainImage: fragCoord origin / centre, iTime, alpha forced to 1, iChannel0 + iChannelResolution
 5. uniform keyed at two frames (hard cut) and LINEAR; function uniform
 6. cache: rebuild renders nothing; changed uniform renders only the changed frames
 7. converter + compile errors name the line
 8. composes with a rect mask and the multiply blend (numpy W3C)
 9. output='linear'; raw kind
10. save + reopen in a fresh Blender: identical render; readback rows
Then tests/readback, core, sequence (run separately).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import core, fx, glsl, mask, readback
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
glsl.set_cache_dir(OUT / "cache")
FAIL = []
W, H = 320, 180


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def scene(f0, f1, w=W, h=H, name="t"):
    return core.new_scene(name, f0, f1, w, h)


def render(sc, frames, tag):
    paths = core.render(sc, frames, OUT / tag)
    return {f: core.pixels(p) for f, p in zip(frames, paths)}


def lin_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


yy, xx = np.mgrid[0:H, 0:W]
U = (xx + 0.5) / W
V = (H - yy - 0.5) / H                      # uv.y points up; row 0 of the picture is the top

# ------------------------------------------------------------------ 1 gradient
GRAD = """
uniform vec2 resolution;
varying vec2 vUv;
void main() { gl_FragColor = vec4(vUv.x, vUv.y, 0.25, 1.0); }
"""
sc = scene(1, 3)
L = glsl.glsl_layer("grad", GRAD, (0, 0, W, H), frames=(1, 3))
px = render(sc, [1, 2, 3], "t1")
want = np.stack([U * 255, V * 255, np.full_like(U, 63.75)], -1)
errs = [np.abs(px[f] - want).max() for f in px]
check(max(errs) <= 1.0, f"1 gradient vs formula: max err per frame {[round(e, 3) for e in errs]} (<= 1 code)")
check(L.bake["rendered"] == 1 and L.bake["cached"] == 2, f"1 static shader over 3 frames renders once: {L.bake}")
check(L.obj["k2d_kind"] == "glsl", "1 layer kind is glsl")

ONE = "precision highp float; uniform float time; uniform vec2 resolution; varying vec2 vUv; void main(){ gl_FragColor = vec4(vUv, time, 1.0); }"
c1 = glsl.convert(ONE)
check([n for _, n in c1.uniforms] == ["time", "resolution"] and "uniform" not in c1 and "varying" not in c1 and "precision" not in c1,
      f"1 declarations on one line with the code are lifted: {c1.uniforms}")

# ------------------------------------------------------------------ 2 moving circle, time + vec3 uniform
CIRCLE = """
uniform float time;
uniform vec2 resolution;
uniform vec3 tint;
varying vec2 vUv;
void main() {
    vec2 p = vUv * resolution;
    vec2 c = vec2(40.0 + 300.0 * time, 60.0);
    float a = step(length(p - c), 30.0);
    gl_FragColor = vec4(tint, a);
}
"""
sc = scene(1, 9)
glsl.glsl_layer("circ", CIRCLE, (0, 0, W, H), frames=(1, 9), uniforms={"tint": (1.0, 0.5, 0.25)})
frames = [1, 5, 9]
px = render(sc, frames, "t2")
for f in frames:
    t = (f - 1) / 30.0
    cx, cy = 40.0 + 300.0 * t, H - 60.0
    m = px[f][..., 0] > 127
    ys, xs = np.nonzero(m)
    gx, gy = xs.mean() + 0.5, ys.mean() + 0.5
    col = px[f][m].mean(0)
    check(abs(gx - cx) < 0.15 and abs(gy - cy) < 0.15 and m.sum() > 2000,
          f"2 circle f{f}: centroid ({gx:.3f}, {gy:.3f}) vs formula ({cx:.3f}, {cy:.3f}), {int(m.sum())} px")
    check(np.abs(col - np.array([255, 127.5, 63.75])).max() <= 1.0, f"2 circle f{f}: colour {col.round(2).tolist()} vs tint x 255")

# ------------------------------------------------------------------ 3 texture lookup with clamp
TW, TH = 64, 48
ty, tx = np.mgrid[0:TH, 0:TW]
tex = np.zeros((TH, TW, 4))
tex[..., 0] = tx * 255 / (TW - 1)
tex[..., 1] = ty * 255 / (TH - 1)
tex[..., 2] = np.where((tx // 8 + ty // 8) % 2 == 0, 200.0, 40.0)
tex[..., 3] = 255
tex[:6, :10, :3] = 255                       # white marker top-left (flip check)
write_tex = OUT / "tex.png"
glsl._write_png(write_tex, tex.astype(np.uint8))
TEXSH = """
uniform sampler2D tDiffuse;
varying vec2 vUv;
void main() { gl_FragColor = texture2D(tDiffuse, vUv * 1.5 - 0.25); }
"""
sc = scene(1, 1)
glsl.glsl_layer("tex", TEXSH, (0, 0, W, H), frames=1, textures={"tDiffuse": write_tex})
px = render(sc, [1], "t3")[1]
texf = tex.astype(np.float64)


def bilinear_clamp(img, u, v):
    """img (h, w, c) row 0 = TOP; u, v in image uv with v up. ClampToEdge, texel centres at (i + .5) / size."""
    h, w, _ = img.shape
    fx = np.clip(u * w - 0.5, 0, w - 1)
    fy = np.clip((1 - v) * h - 0.5, 0, h - 1)
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    ax, ay = (fx - x0)[..., None], (fy - y0)[..., None]
    return (img[y0, x0] * (1 - ax) * (1 - ay) + img[y0, x1] * ax * (1 - ay) + img[y1, x0] * (1 - ax) * ay + img[y1, x1] * ax * ay)


want = bilinear_clamp(texf, U * 1.5 - 0.25, V * 1.5 - 0.25)[..., :3]
d = np.abs(px - want)
check(d.max() <= 2.0 and d.mean() < 0.3, f"3 texture lookup vs numpy bilinear + ClampToEdge: max {d.max():.2f}, mean {d.mean():.3f} (<= 2)")
edge = (U * 1.5 - 0.25 < 0) | (U * 1.5 - 0.25 > 1)
check(d[edge].max() <= 2.0, f"3 outside 0..1 (clamped) region {int(edge.sum())} px: max {d[edge].max():.2f}")

# ------------------------------------------------------------------ 4 ShaderToy
TOY = """
void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    vec2 uv = fragCoord / iResolution.xy;
    fragColor = vec4(uv, 0.5 + 0.5 * sin(iTime * 6.0), 0.3);
}
"""
sc = scene(1, 5)
L = glsl.glsl_layer("toy", TOY, (0, 0, W, H), frames=(1, 5), start_frame=2)
px = render(sc, [1, 3, 5], "t4")
for f in (1, 3, 5):
    t = (f - 2) / 30.0
    want = np.stack([U * 255, V * 255, np.full_like(U, 255 * (0.5 + 0.5 * np.sin(t * 6.0)))], -1)
    e = np.abs(px[f] - want).max()
    check(e <= 1.0, f"4 shadertoy f{f} (start_frame 2, iTime {t:.4f}): fragCoord uv + iTime max err {e:.3f}")
conv = glsl.convert(TOY, "shadertoy")
check(["iResolution", "iTime"] == sorted(n for _, n in conv.uniforms), f"4 shadertoy declares only the builtins used: {conv.uniforms}")
# alpha forced to 1: the layer over transparent nothing would show alpha 0.3 otherwise -> check the cached PNG alpha plane
frame_png = Path(L.bake["folder"]) / "F0003.png"
alpha = core.pixels(frame_png, alpha=True)[..., 3]
check(alpha.min() == 255, f"4 shadertoy alpha forced to 1 (min alpha {alpha.min()})")
TOY2 = """
void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    vec2 uv = fragCoord / iResolution.xy;
    fragColor = vec4(iChannelResolution[0].xy / 255.0, texture(iChannel0, uv).b * 0.5, 0.0);
}
"""
sc = scene(1, 1)
glsl.glsl_layer("toy2", TOY2, (0, 0, W, H), frames=1, textures={"iChannel0": write_tex})
px = render(sc, [1], "t4b")[1]
want = bilinear_clamp(texf, U, V)[..., 2] * 0.5
inner = (U > 0.03) & (U < 0.97) & (V > 0.03) & (V < 0.97)
e = np.abs(px[..., 2] - want)[inner].max()
check(e <= 2.0, f"4 iChannel0 lookup (shadertoy default REPEAT sampler, inside 0..1): max {e:.2f}")
check(np.abs(px[..., 0] - TW).max() <= 1.0 and np.abs(px[..., 1] - TH).max() <= 1.0,
      f"4 iChannelResolution[0] = ({TW}, {TH}) read back as ({px[0, 0, 0]:.0f}, {px[0, 0, 1]:.0f})")

# ------------------------------------------------------------------ 5 keyed uniforms
KEYED = """
uniform vec3 tint;
uniform float level;
uniform float gain;
void main() { gl_FragColor = vec4(tint * level * gain, 1.0); }
"""
sc = scene(1, 5)
glsl.glsl_layer("keyed", KEYED, (0, 0, 40, 40), frames=(1, 5),
                uniforms={"tint": {1: (1.0, 0.0, 0.0), 3: (0.0, 1.0, 0.0)}, "level": {1: 0.0, 5: 1.0},
                          "gain": lambda f: 0.5 if f >= 4 else 1.0}, interpolation="LINEAR")
px = render(sc, [1, 2, 3, 4, 5], "t5")
# LINEAR: tint 1 -> 3 gives (0.5, 0.5, 0) at f2, level = (f - 1) / 4; gain 1 until f3, 0.5 from f4
exp = {1: (0, 0, 0), 2: (0.5 * 0.25, 0.5 * 0.25, 0), 3: (0, 0.5, 0), 4: (0, 0.75 * 0.5, 0), 5: (0, 0.5, 0)}
bad = {f: (px[f][20, 20].round(2).tolist(), (np.array(exp[f]) * 255).round(2).tolist()) for f in exp
       if np.abs(px[f][20, 20] - np.array(exp[f]) * 255).max() > 1.0}
check(not bad, f"5 keyed tint (LINEAR table), level (LINEAR table), gain (function) at frames 1-5, bad={bad}")
sc = scene(1, 4)
glsl.glsl_layer("hard", KEYED, (0, 0, 40, 40), frames=(1, 4),
                uniforms={"tint": {1: (1.0, 0.0, 0.0), 3: (0.0, 1.0, 0.0)}, "level": 1.0, "gain": 1.0})
px = render(sc, [1, 2, 3, 4], "t5b")
got = [px[f][20, 20].round().astype(int).tolist() for f in (1, 2, 3, 4)]
check(got == [[255, 0, 0], [255, 0, 0], [0, 255, 0], [0, 255, 0]], f"5 hard-cut table (default CONSTANT): {got}")

# ------------------------------------------------------------------ 6 cache
sc = scene(1, 4)
L1 = glsl.glsl_layer("c1", CIRCLE, (0, 0, W, H), frames=(1, 4), uniforms={"tint": (1, 1, 1)})
L2 = glsl.glsl_layer("c2", CIRCLE, (0, 0, W, H), frames=(1, 4), uniforms={"tint": (1, 1, 1)})
check(L2.bake["rendered"] == 0 and L2.bake["cached"] == 4, f"6 identical rebuild: nothing rendered {L2.bake}")
L3 = glsl.glsl_layer("c3", CIRCLE, (0, 0, W, H), frames=(1, 4), uniforms={"tint": {1: (1, 1, 1), 3: (0, 1, 1)}})
check(L3.bake["rendered"] == 2 and L3.bake["cached"] == 2, f"6 tint changes from frame 3: only frames 3, 4 re-render {L3.bake}")
L4 = glsl.glsl_layer("c4", CIRCLE.replace("30.0", "31.0"), (0, 0, W, H), frames=(1, 4), uniforms={"tint": (1, 1, 1)})
check(L4.bake["rendered"] == 4, f"6 source change invalidates all {L4.bake}")


# ------------------------------------------------------------------ 7 errors
def expect_error(label, fn, line=None, contains=None):
    try:
        fn()
    except glsl.GlslError as e:
        ok = (line is None or e.line == line) and (contains is None or contains in str(e))
        check(ok, f"7 {label}: line={e.line} {str(e).splitlines()[0][:110]!r}")
        return e
    except Exception as e:                    # noqa: BLE001
        check(False, f"7 {label}: wrong exception {type(e).__name__}: {e}")
        return None
    check(False, f"7 {label}: no error")


expect_error("array uniform", lambda: glsl.convert("uniform float w;\nuniform float k[4];\nvoid main(){gl_FragColor=vec4(k[0]);}"),
             line=2, contains="array")
expect_error("matrix uniform", lambda: glsl.convert("\n\nuniform mat4 m;\nvoid main(){gl_FragColor=vec4(1.);}"), line=3, contains="mat4")
expect_error("varying vec3", lambda: glsl.convert("varying vec2 vUv;\nvarying vec3 vN;\nvoid main(){gl_FragColor=vec4(vN,1.);}"),
             line=2, contains="vec3")
expect_error("#include chunk", lambda: glsl.convert("void main(){}\n#include <common>\n"), line=2, contains="#include")
expect_error("no output", lambda: glsl.convert("void main(){ }"), contains="gl_FragColor")
expect_error("uniform initialiser", lambda: glsl.convert("uniform float a = 1.0;\nvoid main(){gl_FragColor=vec4(a);}"),
             line=1, contains="initialis")
expect_error("shadertoy without mainImage", lambda: glsl.convert("void main(){}", "shadertoy"), contains="mainImage")
sc = scene(1, 1)
expect_error("unknown uniform passed", lambda: glsl.glsl_layer("x", GRAD, (0, 0, W, H), frames=1, uniforms={"speed": 1}),
             contains="speed")
expect_error("missing uniform value", lambda: glsl.glsl_layer("x", KEYED, (0, 0, W, H), frames=1, uniforms={"tint": (1, 1, 1)}),
             contains="level")
expect_error("vec3 given 2 numbers", lambda: glsl.glsl_layer("x", KEYED, (0, 0, W, H), frames=1,
                                                              uniforms={"tint": (1, 1), "level": 1, "gain": 1}), contains="tint")
BAD = "uniform float k;\nvoid main() {\n    float a = k;\n    gl_FragColor = vec4(a, undefined_name, 0.0, 1.0);\n}\n"
e = expect_error("GPU compile error", lambda: glsl.glsl_layer("x", BAD, (0, 0, W, H), frames=1, uniforms={"k": 1}),
                 contains="compiler")
if e is not None:
    check(e.line == 4, f"7 compile error mapped to the source line: got {e.line} (want 4); log: {str(getattr(e, 'log', ''))[:300]!r}")

BAD2 = """uniform sampler2D s;
varying vec2 vUv;
void main() {
    vec4 c = texture2D(s, vUv);
    gl_FragColor = c * nope;
}
"""
e = expect_error("GPU compile error after a prelude (texture2D)", lambda: glsl.glsl_layer("x", BAD2, (0, 0, W, H), frames=1,
                                                                                         textures={"s": write_tex}), contains="compiler")
if e is not None:
    check(e.line == 5, f"7 compile error line with prelude lines: got {e.line} (want 5)")

# ------------------------------------------------------------------ 8 mask + blend
BG = (204, 102, 51)
sc = scene(1, 1)
core.color_layer("bg", (0, 0, W, H), "#cc6633", z=0)
L = glsl.glsl_layer("gm", GRAD, (0, 0, W, H), frames=1, z=1, blend="multiply")
mask.add_mask(L, "rect", rect=(40, 30, 200, 100))
px = render(sc, [1], "t8")[1]
grad = np.stack([U * 255, V * 255, np.full_like(U, 63.75)], -1)
want = np.broadcast_to(np.array(BG, float), (H, W, 3)).copy()
inside = np.zeros((H, W), bool)
inside[30:130, 40:240] = True
want[inside] = np.array(BG) * grad[inside] / 255.0
core_in = np.zeros((H, W), bool)
core_in[33:127, 43:237] = True
core_out = np.ones((H, W), bool)
core_out[27:133, 37:243] = False
e_in = np.abs(px - want)[core_in].max()
e_out = np.abs(px - want)[core_out].max()
check(e_in <= 1.5 and e_out <= 1.0, f"8 multiply + rect mask vs numpy: inside err {e_in:.2f}, outside err {e_out:.2f}")

# ------------------------------------------------------------------ 9 output linear, raw kind
LINSH = "varying vec2 vUv;\nvoid main() { gl_FragColor = vec4(vec3(vUv.x), 1.0); }"
sc = scene(1, 1)
glsl.glsl_layer("lin", LINSH, (0, 0, W, H), frames=1, output="linear")
px = render(sc, [1], "t9")[1]
want = np.rint(lin_srgb(U) * 255)
e = np.abs(px - want[..., None]).max()
check(e <= 1.0, f"9 output='linear': sRGB-encoded ramp max err {e:.2f}")
RAW = "void main() { fragColor = vec4(vUv.x, 0.0, vUv.y, 1.0); }"
sc = scene(1, 1)
glsl.glsl_layer("raw", RAW, (0, 0, W, H), frames=1, kind="raw")
px = render(sc, [1], "t9b")[1]
check(np.abs(px[..., 0] - U * 255).max() <= 1.0 and np.abs(px[..., 2] - V * 255).max() <= 1.0, "9 raw kind (fragColor / vUv) as written")

# ------------------------------------------------------------------ 9b bit_depth: 8 (default) or 16 bits per channel in the cached PNGs
DARK = """
uniform vec2 resolution;
varying vec2 vUv;
void main() { gl_FragColor = vec4(vUv.x * 0.0625, 0.0, 0.0, 1.0); }
"""
dconv = glsl.convert(DARK)
f8 = glsl.render_frame(dconv, W, H, {"resolution": (W, H)})
f16 = glsl.render_frame(dconv, W, H, {"resolution": (W, H)}, bit_depth=16)
check(f8.dtype == np.uint8 and f16.dtype == np.uint16, f"9b render_frame returns uint8 / uint16: {f8.dtype} / {f16.dtype}")
want16 = U * 0.0625 * 65535
check(np.abs(f16[..., 0].astype(float) - want16).max() <= 1.5 and np.abs(f8[..., 0].astype(float) - U * 0.0625 * 255).max() <= 0.6,
      f"9b 16-bit values match the formula within 1.5 / 65535 (max err {np.abs(f16[..., 0].astype(float) - want16).max():.2f}); 8-bit within 0.6 / 255")
check(len(np.unique(f16[0, :, 0])) > 250 and len(np.unique(f8[0, :, 0])) <= 17,
      f"9b a slow dark ramp: {len(np.unique(f8[0, :, 0]))} distinct levels in 8 bits, {len(np.unique(f16[0, :, 0]))} in 16 bits")
try:
    glsl.render_frame(dconv, W, H, {"resolution": (W, H)}, bit_depth=12)
    check(False, "9b bit_depth=12 rejected")
except ValueError:
    check(True, "9b bit_depth=12 rejected")
try:
    glsl.glsl_layer("bad12", DARK, (0, 0, W, H), frames=1, bit_depth=12)
    check(False, "9b glsl_layer bit_depth=12 rejected")
except ValueError:
    check(True, "9b glsl_layer bit_depth=12 rejected")
rows_ = {}
for bd in (8, 16):
    sc = scene(1, 1)
    glsl.glsl_layer(f"dark{bd}", DARK, (0, 0, W, H), frames=1, bit_depth=bd, effects=[fx.levels(0.0, 0.0625)])
    rows_[bd] = render(sc, [1], f"t9b_{bd}")[1]
u8, u16 = len(np.unique(rows_[8][H // 2, :, 0])), len(np.unique(rows_[16][H // 2, :, 0]))
check(u8 <= 20 and u16 >= 120, f"9b the same shader stretched 16x by fx.levels: {u8} distinct levels (bit_depth=8, banded) vs {u16} (bit_depth=16)")
import glob
import struct as _st
depths = {}
for f in glob.glob(str(OUT / "cache" / "**" / "*.png"), recursive=True):
    with open(f, "rb") as fh:
        head = fh.read(26)
    depths[head[24]] = depths.get(head[24], 0) + 1
check(8 in depths and 16 in depths, f"9b cache holds both 8-bit and 16-bit PNGs (bit depth: count {depths})")

# ------------------------------------------------------------------ 10 save + reopen + readback
sc = scene(1, 5, name="reo")
core.color_layer("bg", (0, 0, W, H), "#102030", z=0)
L = glsl.glsl_layer("circ_saved", CIRCLE, (0, 0, W, H), frames=(1, 5),
                    uniforms={"tint": {1: (1.0, 0.5, 0.25), 3: (0.2, 0.9, 0.4)}}, z=2, opacity=0.8, blend="screen")
core.key_opacity(L, 0.5, 4)
frames = [1, 3, 4]
pre = render(sc, frames, "t10")
rows = readback.describe(sc)
row = next(r for r in rows if r["name"] == "circ_saved")
src = row.get("source", {})
check(row["kind"] == "glsl" and src.get("kind") == "threejs" and src.get("size") == [W, H] and src.get("frames") == [1, 5]
      and "tint" in src.get("uniforms", {}) and len(src.get("source_hash", "")) == 40 and "gl_FragColor" in src.get("source", ""),
      f"10 readback row: kind {row['kind']}, source keys {sorted(src)}")
check(row["blend"] == "screen" and row["rect"] == [0.0, 0.0, float(W), float(H)] and "sequence" in row,
      f"10 readback rect/blend/sequence: {row['rect']} {row['blend']} seq={row.get('sequence', {}).get('hold')}")
check(json.loads(json.dumps(rows)) == rows, "10 rows JSON round trip")
print("     readback keys paths:", [k["path"] for k in row.get("keys", [])])
blend = OUT / "glsl.blend"
core.save(blend)
RE = OUT / "reopen"
py = python_exe()
cmd = [py, str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend), str(HERE / "reopen.py"), "--", str(RE)] + [str(f) for f in frames]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"10 fresh Blender reopen + render exit {r.returncode}"
      + ("" if r.returncode == 0 else "\n" + r.stdout[-900:] + r.stderr[-500:]))
if r.returncode == 0:
    for f in frames:
        d = np.abs(core.pixels(RE / f"F{f:04d}.png") - pre[f]).max()
        check(d == 0, f"10 reopened frame {f} identical (max diff {d})")
    check(json.loads((RE / "rows.json").read_text()) == rows, "10 readback rows identical after reopen")

print("\nFAILURES: %d" % len(FAIL) if FAIL else "\nALL PASS")
for m in FAIL:
    print("  -", m)
sys.exit(1 if FAIL else 0)
