"""blender2dkits.bake test: the 'bake' effect stage (the port interface) and bake_layer.

Run (from the repo root):  python tools/run.py tests/bake/run.py
Prints PASS / FAIL lines and the measured numbers; exits non-zero on any failure.

Test effects (port_effects.py, registered like a user's port would be): box_h = horizontal box blur with a keyed gain, slow_mul =
a builder that sleeps 0.12 s, frame_tint = depends on ctx.frame, static_mul = frame_dependent=False, stripes = procedural.
Source: a 48 x 36 opaque image placed at (8, 6) in a 64 x 48 frame over black. Expected pictures are numpy (the builder function
itself on the numpy frame, W3C maths for the shader / comp effects), with the 8-bit rounding of the baked PNG.

1. numpy equality + keyed parameter + frame lists          5. group target (inner bake first, then the group's)
2. ordering: shader before, comp after, a chain of two     6. save + reopen in a fresh Blender (re-imports port_effects)
3. cache: hit (builder skipped, timing), param change,     7. readback row
   keyed partial change, frame_dependent, source change    8. bake_layer (procedural), and error messages
4. every step above also renders frame 4 only etc.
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
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import port_effects as pe
from blender2dkits import bake, core, fx, readback
from blender2dkits.tools.run import python_exe

OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
bake.set_cache_dir(OUT / "cache")
FAIL = []
W, H = 64, 48
RECT = (8, 6, 48, 36)
TOL = 2.0


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def raises(fn, text=None):
    try:
        fn()
    except ValueError as e:
        return text is None or text in str(e)
    except Exception as e:      # noqa: BLE001
        print("   (raised", type(e).__name__, e, ")")
        return False
    return False


rng = np.random.default_rng(5)
yy, xx = np.mgrid[0:RECT[3], 0:RECT[2]]
SRC = np.stack([xx * 5 % 256, yy * 7 % 256, rng.integers(0, 256, (RECT[3], RECT[2]))], axis=-1).astype(np.uint8)
SRC4 = np.concatenate([SRC, np.full(SRC.shape[:2] + (1,), 255, np.uint8)], axis=2)
core.write_png(OUT / "src.png", SRC4)


def place(rgb01, rect=RECT):
    """float32 straight RGBA frame (H, W, 4): rgb01 (h, w, 3) opaque at rect, transparent elsewhere."""
    f = np.zeros((H, W, 4), np.float32)
    x, y, w, h = rect
    f[y:y + h, x:x + w, :3] = rgb01
    f[y:y + h, x:x + w, 3] = 1.0
    return f


def q(frame):
    """8-bit rounding of a baked straight frame."""
    return np.rint(np.clip(frame, 0, 1) * 255) / 255


def shown(frame):
    """What the final PNG holds for a straight RGBA frame over black: colour * alpha, 0..255."""
    return frame[..., :3] * frame[..., 3:] * 255.0


def cell_mean(img, c):
    h, w = img.shape[:2]
    return img.reshape(h // c, c, w // c, c, -1).mean(axis=(1, 3)).repeat(c, 0).repeat(c, 1)


def render_px(sc, frames, tag):
    paths = core.render(sc, frames, OUT / tag)
    return {f: core.pixels(p) for f, p in zip(frames, paths)}


def new(name, f0=1, f1=4):
    sc = core.new_scene(name, f0, f1, width=W, height=H)
    core.color_layer("bg", (0, 0, W, H), (0, 0, 0, 1), z=1)
    return sc


def src_layer(name="A", z=2, effects=None):
    return core.image_layer(name, OUT / "src.png", RECT, z=z, interpolation="Closest", effects=effects)


def maxdiff(a, b):
    return float(np.abs(a - b).max())


# ---------------------------------------------------------------- 1. numpy equality, keyed parameter, frame lists
print("== numpy equality, keyed parameter, frame lists")
sc = new("s1")
A = src_layer(effects=[fx.invert(1.0), fx.box_h(0.5, 2), fx.pixelate(4)])
h = fx.of(A)[1]
h.key("gain", 0.5, 1)
h.key("gain", 1.0, 3)
GAIN = {1: 0.5, 2: 0.5, 3: 1.0, 4: 1.0}


def ref1(f):
    inv = 1.0 - SRC.astype(np.float32) / 255.0
    out = q(pe.box_h_np(place(inv), GAIN[f], 2))
    return cell_mean(out[..., :3] * out[..., 3:], 4) * 255.0


pe.CALLS.clear()
px = render_px(sc, [4, 1], "s1_gap")            # unsorted, with a gap: only these two frames are baked
st = dict(bake.last_stats)
check(st["frames"] == 2 and st["built"] == 2 and pe.CALLS.get("box_h") == 2,
      f"core.render(sc, [4, 1]) bakes just those frames ({st['frames']} taps, {st['built']} built, builder called {pe.CALLS.get('box_h')}x)")
for f in (1, 4):
    d = maxdiff(px[f], ref1(f))
    check(d <= TOL, f"[invert (shader) -> box_h (bake) -> pixelate(4) (comp)] frame {f} gain {GAIN[f]}: max diff to numpy {d:.2f}")
rec = json.loads(A.obj["k2d_bake_1"])
check(rec["n"] == 2 and rec["first"] == 1 and rec["last"] == 4, f"the record lists 2 baked frames from 1 to 4: {rec['n']}, {rec['first']}..{rec['last']}")
px = render_px(sc, [1, 2, 3, 4], "s1_all")
st = dict(bake.last_stats)
check(st["hits"] == 2 and st["built"] == 2, f"rendering all 4 frames afterwards: frames 1 and 4 hit the cache, 2 and 3 are built ({st['hits']} hits, {st['built']} built)")
worst = 0.0
for f in (1, 2, 3, 4):
    d = maxdiff(px[f], ref1(f))
    worst = max(worst, d)
check(worst <= TOL, f"all 4 frames equal the numpy picture (worst {worst:.2f} code values; the floor is 0.5 from 8-bit rounding)")
check(maxdiff(px[1], px[3]) > 5 and maxdiff(px[1], px[2]) <= 0.5 and maxdiff(px[3], px[4]) <= 0.5,
      "the keyed gain changes the picture at frame 3 and holds before / after (hard cut)")
check(core.pixels(core.render(sc, [2], OUT / "s1_one")[0]).shape == (H, W, 3) and bake.last_stats["frames"] == 1,
      "a single-frame list bakes one frame")
# bake.run: the builder on a numpy frame without a scene
frame = place(rng.random((RECT[3], RECT[2], 3)).astype(np.float32))
r = bake.run("box_h", frame, {"gain": 0.8, "radius": 3})
check(maxdiff(r, q(pe.box_h_np(frame, 0.8, 3))) <= 1e-6, "bake.run(effect, frame, params) = the builder on that frame (8-bit rounded)")
check(raises(lambda: bake.run("blur", frame)) and raises(lambda: bake.run("box_h", frame, {"nope": 1})), "bake.run rejects non-bake effects and unknown parameters")
check(raises(lambda: fx.box_h(radius=0)) and raises(lambda: fx.box_h(radius=1.5)) and raises(lambda: fx.box_h(gain=-1)),
      "bake parameters are validated like any fx parameter (range, whole number)")

# ---------------------------------------------------------------- 2. ordering
print("== ordering with shader and comp effects, chain of two bake effects")
sc = new("s2")
B = src_layer(effects=[fx.invert(1.0), fx.box_h(1.0, 1), fx.brightness(0.5), fx.box_h(1.0, 2)])
px = render_px(sc, [2], "s2")
inv = 1.0 - SRC.astype(np.float32) / 255.0
b1 = q(pe.box_h_np(place(inv), 1.0, 1))
b1[..., :3] *= 0.5                                    # brightness runs in the compositor on the straight colour
b1 = q(b1)                                            # its result is what the second bake effect gets (half float, not 8 bit, but close)
b1[..., :3] *= b1[..., 3:]                            # the pass between two stages is premultiplied: the colour of alpha 0 is lost
b2 = q(pe.box_h_np(b1, 1.0, 2))
d = maxdiff(px[2], shown(b2))
check(d <= 3.0, f"[invert, box_h(1), brightness(0.5), box_h(2)]: shader before, bake, comp-stage shader after, second bake (max diff {d:.2f})")
check(all(json.loads(B.obj[f"k2d_bake_{i}"])["effect"] == "box_h" for i in (1, 3)) and "k2d_bake_0" not in B.obj and "k2d_bake_2" not in B.obj,
      "records exist for the two bake effects (indices 1 and 3) only")
sc = new("s2b")
C = src_layer(effects=[fx.box_h(1.0, 2)])
core.set_blur(C, 1.5)                                  # the legacy blur shorthand runs after the stack
px = render_px(sc, [1], "s2b")
sc2 = new("s2c")
src_layer(effects=[fx.box_h(1.0, 2), fx.blur(1.5)])
px2 = render_px(sc2, [1], "s2c")
check(maxdiff(px[1], px2[1]) == 0 and px[1].max() > 0, "blur= after a bake effect equals fx.blur after it (pixel-identical)")

# ---------------------------------------------------------------- 3. cache
print("== cache")
sc = new("s3", 1, 6)
L = src_layer(effects=[fx.slow_mul(0.5)])
pe.CALLS.clear()
t0 = time.perf_counter()
p1 = render_px(sc, range(1, 7), "s3_a")
t_first = time.perf_counter() - t0
st1 = dict(bake.last_stats)
check(pe.CALLS.get("slow_mul") == 6 and st1["built"] == 6 and st1["hits"] == 0, f"first render builds 6 frames (builder called {pe.CALLS.get('slow_mul')}x)")
t0 = time.perf_counter()
p2 = render_px(sc, range(1, 7), "s3_b")
t_second = time.perf_counter() - t0
st2 = dict(bake.last_stats)
saved = 6 * pe.SLEEP
check(pe.CALLS.get("slow_mul") == 6 and st2["built"] == 0 and st2["hits"] == 6,
      f"second render: 6 cache hits, builder not called again ({st2['hits']} hits, {st2['built']} built)")
check(t_first - t_second >= 0.6 * saved,
      f"timing: first render {t_first:.2f} s (build {st1['build_s']:.2f} s), second {t_second:.2f} s; the builder sleeps {saved:.2f} s in total "
      f"(tap renders {st2['tap_s']:.2f} s for 6 frames = {st2['tap_s'] / 6 * 1000:.0f} ms each remain on a hit)")
check(all(maxdiff(p1[f], p2[f]) == 0 for f in p1), "cached frames render identically")
ref = shown(q(np.concatenate([np.clip(place(SRC / 255.0)[..., :3] * 0.5, 0, 1), place(SRC / 255.0)[..., 3:]], axis=2)))
check(maxdiff(p1[3], ref) <= TOL, f"slow_mul(0.5) matches numpy (max diff {maxdiff(p1[3], ref):.2f})")
fx.set(L, [fx.slow_mul(0.7)])
render_px(sc, range(1, 7), "s3_c")
st3 = dict(bake.last_stats)
check(st3["built"] == 6 and st3["hits"] == 0 and pe.CALLS["slow_mul"] == 12, f"a changed parameter invalidates all frames ({st3['built']} rebuilt)")
fx.of(L)[0].key("factor", 0.7, 1)
fx.of(L)[0].key("factor", 0.9, 4)
p4 = render_px(sc, range(1, 7), "s3_d")
st4 = dict(bake.last_stats)
check(st4["hits"] == 3 and st4["built"] == 3, f"a key at frame 4 changes only frames 4-6 ({st4['hits']} hits, {st4['built']} rebuilt)")
ref9 = shown(q(np.concatenate([np.clip(place(SRC / 255.0)[..., :3] * 0.9, 0, 1), place(SRC / 255.0)[..., 3:]], axis=2)))
check(maxdiff(p4[5], ref9) <= TOL and maxdiff(p4[2], p1[2]) > 1, "frames 4-6 show factor 0.9, frames 1-3 factor 0.7")
# frame_dependent
sc = new("s3b", 1, 6)
src_layer(effects=[fx.static_mul(0.5)])
pe.CALLS.clear()
render_px(sc, range(1, 7), "s3_static")
check(pe.CALLS.get("static_mul") == 1 and bake.last_stats["hits"] == 5,
      f"frame_dependent=False: 6 identical frames built once ({pe.CALLS.get('static_mul')} call, {bake.last_stats['hits']} hits)")
sc = new("s3c", 1, 6)
src_layer(effects=[fx.frame_tint(0.1)])
pe.CALLS.clear()
pt = render_px(sc, range(1, 7), "s3_tint")
check(pe.CALLS.get("frame_tint") == 6, f"frame_dependent (default): the frame number is part of the key ({pe.CALLS.get('frame_tint')} builds)")
ok = all(maxdiff(pt[f], shown(q(np.concatenate([np.clip(place(SRC / 255.0)[..., :3] * (1 - 0.1 * f), 0, 1), place(SRC / 255.0)[..., 3:]], axis=2)))) <= TOL
         for f in range(1, 7))
check(ok, "ctx.frame reaches the builder: every frame darkened by its own number")
# the source pixels are part of the key
sc = new("s3d", 1, 4)
S = src_layer(effects=[fx.invert(0.0), fx.static_mul(0.5)])
fx.of(S)[0].key("amount", 0.0, 1)
fx.of(S)[0].key("amount", 1.0, 3)
pe.CALLS.clear()
ps = render_px(sc, range(1, 5), "s3_src")
check(pe.CALLS.get("static_mul") == 1 and bake.last_stats["hits"] == 3,
      f"a changed source picture changes the key: frames 1-2 (plain source) hit the frame baked by the previous scene, frames 3-4 "
      f"(inverted) are built once ({pe.CALLS.get('static_mul')} build, {bake.last_stats['hits']} hits)")
check(maxdiff(ps[1], ps[3]) > 5 and maxdiff(ps[3], shown(q(place(np.clip((1 - SRC / 255.0) * 0.5, 0, 1))))) <= TOL
      and maxdiff(ps[1], shown(q(place(np.clip(SRC / 255.0 * 0.5, 0, 1))))) <= TOL,
      "frames 1-2 show the plain source baked, frames 3-4 the inverted one")
k1 = bake._key("fx", "e", 0, "c", {"a": 1.0}, 3, (4, 4), "s")
check(k1 == bake._key("fx", "e", 0, "c", {"a": 1.0}, 3, (4, 4), "s") and len({k1, bake._key("fx", "e", 1, "c", {"a": 1.0}, 3, (4, 4), "s"),
      bake._key("fx", "e", 0, "d", {"a": 1.0}, 3, (4, 4), "s"), bake._key("fx", "e", 0, "c", {"a": 1.1}, 3, (4, 4), "s"),
      bake._key("fx", "e", 0, "c", {"a": 1.0}, 4, (4, 4), "s"), bake._key("fx", "e", 0, "c", {"a": 1.0}, 3, (5, 4), "s"),
      bake._key("fx", "e", 0, "c", {"a": 1.0}, 3, (4, 4), "t")}) == 7,
      "the key changes with version, builder text, parameters, frame, size and source, and is stable otherwise")
check(bake._code_hash(pe._box_h) != bake._code_hash(pe._slow_mul) and bake._code_hash(pe._box_h) == bake._code_hash(pe._box_h),
      "the builder's source text is hashed (editing the function invalidates its frames)")
check(bake.cache_dir() == OUT / "cache" and (OUT / "cache" / "store").is_dir() and not (OUT / "cache" / "tap" / str(os.getpid())).exists(),
      "cache folder is the one set with set_cache_dir; the tap folder is cleaned up")

# ---------------------------------------------------------------- 5. group
print("== group target")
sc = new("s5", 1, 3)
M = src_layer("M", z=2, effects=[fx.box_h(1.0, 1)])
Cc = core.color_layer("C", (30, 10, 25, 20), (0.9, 0.2, 0.1, 1), z=3)
G = core.group("G", [M, Cc], z=2, effects=[fx.box_h(1.0, 3)])
pe.CALLS.clear()
px = render_px(sc, [1], "s5")
inner = q(pe.box_h_np(place(SRC / 255.0), 1.0, 1))                        # member after its own bake effect
comp = inner[..., :3] * inner[..., 3:]
cx, cy, cw, chh = 30, 10, 25, 20
comp = comp.copy()
comp[cy:cy + chh, cx:cx + cw] = np.array([0.9, 0.2, 0.1])
alpha = np.maximum(inner[..., 3:], 0)
alpha[cy:cy + chh, cx:cx + cw] = 1.0
straight = np.concatenate([np.divide(comp, alpha, out=np.zeros_like(comp), where=alpha > 0), alpha], axis=2).astype(np.float32)
final = q(pe.box_h_np(straight, 1.0, 3))
d = maxdiff(px[1], shown(final))
check(d <= 3.0, f"group effect box_h(3) on the composite of a member with its own box_h(1) and a colour layer: max diff {d:.2f}")
check(pe.CALLS.get("box_h") == 2 and "k2d_bake_0" in G.obj and "k2d_bake_0" in M.obj, "inner layer baked first, then the group (2 builder calls, a record on each)")

# ---------------------------------------------------------------- 6. save + reopen
print("== save / reopen")
sc = new("s6")
A = src_layer(effects=[fx.invert(1.0), fx.box_h(0.5, 2), fx.pixelate(4)])
h = fx.of(A)[1]
h.key("gain", 0.5, 1)
h.key("gain", 1.0, 3)
orig = render_px(sc, [2, 4], "s6_orig")
blend = OUT / "s6.blend"
pe.CALLS.clear()
core.save(blend)
check(bake.last_stats["frames"] == 4 and bake.last_stats["built"] == 0 and bake.last_stats["hits"] == 4,
      f"core.save bakes the whole frame range (4 taps; all 4 are in the cache from section 1: {bake.last_stats['built']} built, {bake.last_stats['hits']} hits)")
env = dict(os.environ, BLENDER2DKITS_BAKE_CACHE=str(OUT / "cache"))
py = python_exe()
for mode in ("import", "noimport"):
    RE = OUT / f"s6_reopen_{mode}"
    cmd = [py, str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend), str(HERE / "reopen.py"), "--", str(RE), mode, "2", "4"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB), env=env)
    if mode == "import":
        check(r.returncode == 0, f"fresh Blender reopen + render exit code {r.returncode}" + ("" if r.returncode == 0 else "\n" + (r.stdout or "")[-1200:]))
        if r.returncode == 0:
            for f in (2, 4):
                again = core.pixels(RE / f"F{f:04d}.png")
                d = maxdiff(again, orig[f])
                check(d == 0 and orig[f].max() > 0, f"reopened frame {f} identical to the original render (max diff {d:.0f})")
            info = json.loads((RE / "info.json").read_text())
            check(info["stack"] == [["invert", "shader"], ["box_h", "bake"], ["pixelate", "comp"]],
                  f"stack read back in the fresh Blender {info['stack']}")
            check(info["stats"]["built"] == 0 and info["stats"]["hits"] == 2 and info["calls"] == {},
                  f"the reopened scene finds its frames in the cache (builder not called: {info['stats']['hits']} hits, {info['stats']['built']} built)")
            check(info["keys"] == 2, "the keys on the bake parameter survived (2 keys)")
    else:
        info = json.loads((RE / "info.json").read_text()) if (RE / "info.json").exists() else {}
        check(r.returncode == 0 and "unknown effect 'box_h'" in info.get("error", ""),
              f"reopening without importing the module that registers the effect: a clear ValueError ({info.get('error', r.stdout[-300:])[:90]}...)")

# ---------------------------------------------------------------- 7. readback
print("== readback")
sc = new("s7")
A = src_layer(effects=[fx.invert(1.0), fx.box_h(0.5, 2)])
fx.of(A)[1].key("gain", 0.5, 1)
fx.of(A)[1].key("gain", 1.0, 3)
rows = {r["name"]: r for r in readback.describe(sc)}
eff = rows["A"]["effects"]
check([e["id"] for e in eff] == ["invert", "box_h"] and eff[1]["stage"] == "bake", f"readback lists the bake effect with stage 'bake': {[(e['id'], e['stage']) for e in eff]}")
gp = eff[1]["params"]["gain"]
check(gp["frames"] == [1, 3] and gp["values"] == [0.5, 1.0] and eff[1]["params"]["radius"] == 2,
      f"keyed gain read back as keys, radius as a number: {eff[1]['params']}")
check("box_h" in readback.describe_text(sc), "describe_text mentions it")
json.dumps(rows)

# ---------------------------------------------------------------- 8. bake_layer
print("== bake_layer")
sc = core.new_scene("s8", 1, 6, width=W, height=H)
core.color_layer("bg", (0, 0, W, H), (0, 0, 0, 1), z=1)
pe.CALLS.clear()
SR = (8, 6, 48, 36)
S1 = bake.bake_layer("stripes", pe.stripes, {"period": lambda f: 10.0 + f, "speed": 2.0, "alpha": 1.0}, [2, 3, 4], SR, z=2)
st = dict(bake.last_stats)
check(st["built"] == 3 and st["hits"] == 0, f"bake_layer bakes the 3 frames ({st['built']} built)")
px = render_px(sc, range(1, 7), "s8")


def stripes_ref(f):
    class C:
        pass
    c = C()
    c.frame, c.width, c.height = f, 48, 36
    out = pe.stripes(None, {"period": 10.0 + f, "speed": 2.0, "alpha": 1.0}, c)
    full = np.zeros((H, W, 3))
    full[6:42, 8:56] = q(out)[..., :3] * q(out)[..., 3:] * 255
    return full
worst = max(maxdiff(px[f], stripes_ref(f)) for f in (2, 3, 4))
check(worst <= 0.51, f"frames 2-4 equal the numpy function (max diff {worst:.2f})")
check(px[1].max() == 0 and px[5].max() == 0 and px[6].max() == 0, "frames that were not baked are hidden")
check(maxdiff(px[2], px[3]) > 20, "the picture moves from frame to frame")
S1b = bake.bake_layer("stripes2", pe.stripes, {"period": lambda f: 10.0 + f, "speed": 2.0, "alpha": 1.0}, [2, 3, 4], SR, z=3, opacity=0.0)
check(bake.last_stats["hits"] == 3 and bake.last_stats["built"] == 0, "same function, parameters and frames again: 3 cache hits, nothing built")
row = {r["name"]: r for r in readback.describe(sc)}["stripes"]
check(row["kind"] == "bake" and row["source"]["fn"] == "stripes" and row["source"]["frames"] == [2, 4, 3] and row["rect"] == list(SR),
      f"readback: kind 'bake', source {row['source']['fn']}, frames {row['source']['frames']}")
sc = core.new_scene("s8b", 1, 3, width=W, height=H)
core.color_layer("bg", (0, 0, W, H), (0, 0, 0, 1), z=1)
bake.bake_layer("st", pe.stripes, {"period": 10.0, "speed": 0.0, "alpha": 0.5}, [1], SR, z=2, effects=[fx.brightness(0.5)])
px = render_px(sc, [1, 2], "s8b")
check(px[2].max() == 0 and px[1].max() > 0, "effects= on a bake_layer work; a single baked frame shows only on that frame")
check(raises(lambda: bake.bake_layer("e", lambda f, p, c: np.zeros((3, 3, 4)), None, [1], SR), "expected"),
      "wrong output size raises ValueError that names the expected size")
check(raises(lambda: bake.bake_layer("e", lambda f, p, c: np.full((36, 48, 4), np.nan), None, [1], SR), "NaN"), "NaN output raises ValueError")
check(raises(lambda: bake.bake_layer("e", lambda f, p, c: np.zeros((36, 48, 4), np.int16), None, [1], SR), "dtype"), "int16 output raises ValueError")
check(raises(lambda: bake.bake_layer("e", pe.stripes, {"period": 1, "speed": 0, "alpha": 1}, [-1], SR), "negative"), "negative frames raise ValueError")
check(raises(lambda: bake.bake_layer("e", pe.stripes, {}, [1], (0, 0, 3.5, 4))), "a fractional rect size raises ValueError")
u8 = bake.bake_layer("u8", lambda f, p, c: np.full((36, 48, 3), 200, np.uint8), None, [1], SR, z=4)
px = render_px(sc, [1], "s8c")
check(abs(px[1][20, 20, 0] - 200) <= 1, "a uint8 (h, w, 3) result is taken as code values 0..255, opaque")

# errors raised while rendering an effect
sc = new("s9", 1, 2)
src_layer(effects=[fx.bad_shape()])
check(raises(lambda: core.render(sc, [1], OUT / "s9"), "fx.bad_shape on 'A' at frame 1"), "a builder returning the wrong size: ValueError names effect, layer and frame")
sc = new("s9b", 1, 2)
src_layer(effects=[fx.bad_nan()])
check(raises(lambda: core.render(sc, [2], OUT / "s9b"), "at frame 2"), "a builder returning NaN: ValueError names the frame")
sc = new("s9c", 1, 2)
L = src_layer(effects=[fx.box_h(1.0, 1)])
try:
    core.finalize(sc)
    check(False, "finalize without baked frames should raise")
except ValueError as e:
    check("bake.ensure" in str(e), "finalize before anything was baked: ValueError says to call bake.ensure")
core.render(sc, [1], OUT / "s9c")
fx.set(L, [fx.static_mul(0.5)])
check("k2d_bake_0" not in L.obj, "fx.set drops the old baked-frame records")
check(raises(lambda: fx.register("box_h", "bake", [], "")(lambda a, b, c: a), "already registered"), "registering a bake effect twice raises ValueError")
check(fx.catalog() and any(r["id"] == "box_h" and r["stage"] == "bake" for r in fx.catalog()), "fx.catalog lists the bake effects with stage 'bake'")
check(bake.ensure(core.new_scene("empty", 1, 2, width=W, height=H)) == {}, "bake.ensure on a scene without bake effects does nothing")

# ---------------------------------------------------------------- 9. the worked example of docs/porting.md
print("== worked example: Kuwahara filter (docs/porting.md)")
import kuwahara_port as kp
rr = np.random.default_rng(9)
worst = 0.0
for shape, r in (((13, 11), 1), ((13, 11), 2), ((13, 11), 4), ((7, 9), 3), ((1, 1), 2), ((2, 3), 2), ((5, 1), 1)):
    a = rr.random(shape + (3,))
    worst = max(worst, float(np.abs(kp.kuwahara(a, r) - kp.kuwahara_scalar(a, r)).max()))
check(worst < 1e-9, f"kuwahara (summed-area tables) = the independent scalar version on 7 odd shapes / radii (max diff {worst:.1e})")
flat = np.full((6, 6, 3), 0.4)
check(np.allclose(kp.kuwahara(flat, 2), 0.4), "a flat picture stays flat")
t0 = time.perf_counter()
big = rr.random((1080, 1920, 3))
kp.kuwahara(big, 3)
t_big = time.perf_counter() - t0
print(f"   measured: kuwahara(1920 x 1080, radius 3) took {t_big:.2f} s in numpy on this machine")
sc = new("s10", 1, 2)
K = src_layer(effects=[fx.kuwahara(3, 1.0)])
fx.of(K)[0].key("amount", 0.0, 1)
fx.of(K)[0].key("amount", 1.0, 2)
px = render_px(sc, [1, 2], "s10")
src_f = place(SRC.astype(np.float32) / 255.0)
ref2 = src_f.copy()
ref2[..., :3] = kp.kuwahara(src_f[..., :3], 3)
d1 = maxdiff(px[1], shown(q(src_f)))
err = np.abs(px[2] - shown(q(ref2))).max(axis=2)
frac = float((err > 2.0).mean())
check(d1 <= 1.0, f"amount keyed to 0 at frame 1: the original picture comes back (max diff {d1:.2f})")
check(frac < 0.01, f"in the scene, frame 2 (amount 1) equals numpy: {100 * (1 - frac):.2f} % of the pixels within 2 code values, "
                   f"median error {np.median(err):.2f}, 99th percentile {np.percentile(err, 99):.2f} (a pixel can pick the other quadrant "
                   f"when two variances differ by less than the half-float rounding of the source)")
check(maxdiff(px[1], px[2]) > 10, "the filter really changes the picture")

print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
