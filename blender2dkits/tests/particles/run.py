"""blender2dkits.particles test: Geometry Nodes Simulation Zone emitters. Rendered isolated particles vs the positions, sizes,
alpha and colours Blender itself evaluated (depsgraph-evaluated geometry); motion sanity vs the exact formula; life / fade /
colour / size over life; emitter shapes; pre-warm; keyed inputs and re-bake; sprites; effects, blend, clip; determinism;
readback; save + reopen in a fresh Blender (renders, evaluated particles, editing an input there); timing.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/particles/run.py
"""
import json
import math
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
from blender2dkits import core, fx, particles, readback
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
MAXERR = {}


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def note(tag, v):
    MAXERR[tag] = max(MAXERR.get(tag, 0.0), float(v))


def overlap(u, half, e=0.5):
    return np.clip(np.minimum(u + e, half) - np.maximum(u - e, -half), 0.0, 2 * e) / (2 * e)


def coverage(shape, cx, cy, w, h, W, H):
    """The material's coverage formula at pixel centres (axis-aligned boxes)."""
    dx = (np.arange(W) + 0.5 - cx)[None, :]
    dy = (np.arange(H) + 0.5 - cy)[:, None]
    if shape == "circle":
        return np.clip(w / 2 + 0.5 - np.hypot(dx, dy), 0, 1)
    return overlap(dx, w / 2) * overlap(dy, h / 2)


def expected(layers, frame, W, H, bg=(0, 0, 0)):
    """Expected RGB (0..255) of non-overlapping particle layers over a flat background, from `particles.evaluate`."""
    img = np.zeros((H, W, 3)) + np.array(bg, float)
    parts = []
    for L, shape, gain in layers:
        ev = particles.evaluate(L, frame)
        for i in range(len(ev["x"])):
            cov = coverage(shape, ev["x"][i], ev["y"][i], ev["w"][i], ev["h"][i], W, H)
            c = np.array(ev["color"][i])
            a = (cov * ev["alpha"][i] * c[3])[..., None]
            img = img * (1 - a) + 255 * c[:3] * gain * a
            parts.append((L.name, ev["id"][i], ev["x"][i], ev["y"][i], ev["w"][i], ev["alpha"][i]))
    return img, parts


def centroid(img, x, y, r):
    x0, x1 = max(0, int(x - r)), int(x + r) + 2
    y0, y1 = max(0, int(y - r)), int(y + r) + 2
    wgt = img[y0:y1, x0:x1].sum(axis=2)
    yy, xx = np.mgrid[y0:y0 + wgt.shape[0], x0:x0 + wgt.shape[1]]
    s = wgt.sum()
    return ((wgt * (xx + 0.5)).sum() / s, (wgt * (yy + 0.5)).sum() / s) if s > 0 else (None, None)


# ---------------------------------------------------------------- 1. the node group and the modifier inputs
print("== node group, modifier inputs, keys")
W, H = 320, 240
sc = core.new_scene("parts", 1, 24, W, H)
core.color_layer("bg", (0, 0, W, H), "#000000", z=0)
t0 = time.perf_counter()
BALL = particles.emitter_layer("ball", None, None, count=1, emitter=("point", 60, 200), speed=6, direction=-60, gravity=0.35,
                               size=8, life=40, z=2)
DRAG = particles.emitter_layer("drag", None, None, count=1, seed=11, emitter=("point", 250, 40), speed=9, speed_jitter=3,
                               direction=120, spread=90, gravity=(0.1, 0.3), drag=0.1, size=6, shape="square", life=40, z=3,
                               color="#ff8000")
STREAM = particles.emitter_layer("stream", None, None, rate=0.3, emit=(1, 12), seed=2, emitter=("point", 20, 120), speed=4,
                                 direction=0, size=5, life=15, life_jitter=4, z=4)
FADE = particles.emitter_layer("fade", None, None, count=1, emitter=("point", 280, 200), speed=0, size=14, life=20,
                               fade_in=0.2, fade_out=0.5, z=5)
COLOUR = particles.emitter_layer("colour", None, None, count=1, emitter=("point", 200, 200), speed=0, size=10, life=10,
                                 color=["#ff0000", "#0000ff"], color_life=True, z=6)
SIZE = particles.emitter_layer("size", None, None, count=1, emitter=("point", 280, 110), speed=0, size=(4, 16), life=24, z=7,
                               effects=[fx.brightness(0.5)])
build_s = time.perf_counter() - t0
ALL = [BALL, DRAG, STREAM, FADE, COLOUR, SIZE]
groups = {L.obj.modifiers[particles.MODIFIER].node_group.name for L in ALL}
check(groups == {particles.GROUP} and len([g for g in bpy.data.node_groups if g.name.startswith(particles.GROUP)]) == 1,
      f"all layers share the one node group {particles.GROUP}")
ng = bpy.data.node_groups[particles.GROUP]
names = [it.name for it in ng.interface.items_tree if getattr(it, "in_out", None) == "INPUT"]
check(names == ["Geometry"] + [r[0] for r in particles.INPUTS], f"{len(particles.INPUTS)} parameters are modifier inputs")
check(any(n.bl_idname == "GeometryNodeSimulationOutput" for n in ng.nodes), "the group has a Simulation Zone")
mi = particles.inputs(DRAG)
check(mi["Seed"] == 11 and mi["Drag"] == 0.1 and mi["Shape"] == "Square" and mi["Emitter"] == "Point"
      and mi["Gravity"][:2] == [0.1, 0.3] and abs(mi["Color 1"][1] - 128 / 255) < 1e-6,
      f"inputs read back: seed, drag, menus by name, gravity, colour as code values")
check(all(particles.is_baked(L) for L in ALL), f"every layer baked at creation ({build_s:.2f} s for {len(ALL)} layers)")

# ---------------------------------------------------------------- 2. motion sanity: evaluated vs the exact formula
print("== evaluated motion vs the exact formula")
for f in (1, 5, 12, 20, 24):
    a = f - 1
    ev = particles.evaluate(BALL, f)
    x = 60 + 6 * math.cos(math.radians(-60)) * a
    y = 200 + 6 * math.sin(math.radians(-60)) * a + 0.175 * a * a
    e = math.hypot(ev["x"][0] - x, ev["y"][0] - y)
    note("evaluated vs formula px", e)
    check(e < 2e-3, f"ballistic frame {f}: evaluated ({ev['x'][0]:.3f}, {ev['y'][0]:.3f}) vs formula ({x:.3f}, {y:.3f})")
ev1, ev20 = particles.evaluate(DRAG, 1), particles.evaluate(DRAG, 20)
ev2 = particles.evaluate(DRAG, 2)
v0 = np.array([ev2["x"][0] - ev1["x"][0], ev2["y"][0] - ev1["y"][0]])
k = -math.log(0.9)
gx, gy = 0.1, 0.3
# recover v0 from the first step, then predict frame 20 with the closed form
E1 = (1 - math.exp(-k)) / k
v0x = (v0[0] - gx / k * 1) / E1 + gx / k
v0y = (v0[1] - gy / k * 1) / E1 + gy / k
E = (1 - math.exp(-k * 19)) / k
px = ev1["x"][0] + gx / k * 19 + (v0x - gx / k) * E
py = ev1["y"][0] + gy / k * 19 + (v0y - gy / k) * E
e = math.hypot(ev20["x"][0] - px, ev20["y"][0] - py)
note("evaluated vs formula px", e)
check(e < 0.01, f"drag 0.1 + gravity: 19 simulation steps == closed form of dv/dt = g - k v ({e:.4f} px)")
births = [1, 1 + 1 / 0.3, 1 + 2 / 0.3]
ev = particles.evaluate(STREAM, 12)
want = [20 + 4 * (12 - b) for b in births]
check(len(ev["x"]) == 3 and max(abs(a - b) for a, b in zip(ev["x"], want)) < 2e-3,
      f"rate 0.3: births at 1, 4.333, 7.667, sub-frame ages (x {np.round(ev['x'], 3).tolist()} vs {np.round(want, 3).tolist()})")
check(ev["id"] == [0, 1, 2], f"draw order = birth order (ids {ev['id']})")

# ---------------------------------------------------------------- 3. rendered vs evaluated
print("== rendered pixels vs evaluated particles")
FRAMES = [1, 2, 5, 9, 12, 16, 20, 21, 24]
pngs = core.render(sc, FRAMES, OUT / "main")
spec = [(BALL, "circle", 1), (DRAG, "square", 1), (STREAM, "circle", 1), (FADE, "circle", 1), (COLOUR, "circle", 1),
        (SIZE, "circle", 0.5)]
for f, png in zip(FRAMES, pngs):
    img = core.pixels(png)
    exp, parts = expected(spec, f, W, H)
    err = np.abs(img - exp).max()
    note("pixels vs evaluated", err)
    check(err <= 2.0, f"frame {f}: {len(parts)} particles, every pixel within 2 code values of the evaluated particles (max {err:.2f})")
    for nm, pid, x, y, w, a in parts:
        if a < 0.3 or not (8 < x < W - 8 and 8 < y < H - 8):
            continue
        cx, cy = centroid(img, x, y, w / 2 + 2)
        e = math.hypot(cx - x, cy - y)
        note("centroid px", e)
        if nm in ("ball", "drag", "stream"):
            check(e < 0.05, f"frame {f} {nm}[{pid}] centroid ({cx:.3f}, {cy:.3f}) vs evaluated ({x:.3f}, {y:.3f}): {e:.4f} px")

# ---------------------------------------------------------------- 4. life, fade, colour, size over life
print("== life, fade, colour and size over the life")
img = {f: core.pixels(p) for f, p in zip(FRAMES, pngs)}
for f in (1, 2, 5, 12, 16, 20, 21):
    ev = particles.evaluate(FADE, f)
    t = (f - 1) / 20
    want = min(1, t / 0.2, (1 - t) / 0.5) if f < 21 else None
    if want is None:
        check(len(ev["x"]) == 0 and img[21][200, 280].max() == 0, "fade particle gone at age 20 = life")
        continue
    v = img[f][200, 280, 0] if f in img else None
    ok = abs(ev["alpha"][0] - want) < 1e-5 and (v is None or abs(v - 255 * want) <= 1.0)
    check(ok, f"fade_in 0.2 / fade_out 0.5, t={t:.2f}: alpha {ev['alpha'][0]:.4f} (want {want:.4f}), centre pixel {v}")
c = img[5][200, 200]
check(np.abs(c - np.array([153, 0, 102])).max() <= 1, f"color_life red -> blue at t=0.4: {c} vs [153, 0, 102]")
check(img[12][200, 200].max() == 0, "colour particle gone at age 11 >= life 10")
for f in (1, 13, 24):
    ev = particles.evaluate(SIZE, f)
    check(abs(ev["w"][0] - (4 + 12 * (f - 1) / 24)) < 1e-4, f"size (4, 16) over life 24 at frame {f}: {ev['w'][0]:.3f} px")
check(abs(img[24][110, 280, 0] - 127.5) <= 1, f"effects=[fx.brightness(0.5)] halves the particle ({img[24][110, 280, 0]})")
for i, b in enumerate(births):
    alive = [f for f in FRAMES if i in particles.evaluate(STREAM, f)["id"]]
    first = min(f for f in FRAMES if f >= b)         # life 15 +- 4: a contiguous run from the birth, shorter than 19 frames
    check(alive and alive[0] == first and alive == [f for f in FRAMES if first <= f <= alive[-1]] and alive[-1] - b < 19,
          f"stream[{i}] born {b:.3f}: alive on a contiguous run from its birth {alive}")

# ---------------------------------------------------------------- 6. keyed inputs, staleness, re-bake
print("== keyed inputs and re-bake")
particles.key_input(FADE, "Alpha", 1.0, 1)
particles.key_input(FADE, "Alpha", 0.5, 8)
check(not particles.is_baked(FADE), "keying an input marks the bake stale (is_baked False)")
done = particles.bake(scene=sc)
check(done == ["fade"] and particles.is_baked(FADE), f"bake() re-bakes only the stale layer {done}")
ev7, ev9 = particles.evaluate(FADE, 7, sc), particles.evaluate(FADE, 9, sc)
check(abs(ev7["alpha"][0] - 1.0) < 1e-5 and abs(ev9["alpha"][0] - 0.5) < 1e-5,
      f"Alpha keyed 1 -> 0.5 at frame 8 (hard cut): {ev7['alpha'][0]:.3f} at 7, {ev9['alpha'][0]:.3f} at 9")
fc = [f for f in core._fcurves(FADE.obj.animation_data.action) if 'properties.inputs' in f.data_path]
check(fc and all(k.interpolation == "CONSTANT" for k in fc[0].keyframe_points), "keys are hard cuts by default")
particles.key_input(FADE, "Alpha", 1.0, 1)
particles.key_input(FADE, "Alpha", 1.0, 8)
particles.bake(FADE, sc)

# ---------------------------------------------------------------- 8. determinism
print("== determinism")
twin = particles.emitter_layer("drag_twin", scene=sc, **{k: v for k, v in particles.params_of(DRAG).items()
                                                                     if k not in ("name",)})
same = all(particles.evaluate(twin, f, sc)["x"] == particles.evaluate(DRAG, f, sc)["x"] for f in (3, 11, 24))
check(same, "a second layer with the same parameters: bit-identical evaluated positions")
particles.set_input(twin, "Seed", 12)
particles.bake(twin, sc)
check(particles.evaluate(twin, 10, sc)["x"] != particles.evaluate(DRAG, 10, sc)["x"], "a different seed moves the particle")
before = particles.evaluate(DRAG, 17, sc)
particles.bake(DRAG, sc, force=True)
check(particles.evaluate(DRAG, 17, sc) == before, "re-baking gives the same result")
bpy.data.objects.remove(twin.obj)
r1 = core.pixels(core.render(sc, [17], OUT / "det1")[0])
r2 = core.pixels(core.render(sc, [17], OUT / "det2")[0])
check(np.array_equal(r1, r2), "rendering the same frame twice: identical pixels")

# ---------------------------------------------------------------- 9. readback, save + reopen
print("== readback, save / reopen")
rows = {r["name"]: r for r in readback.describe(sc)}
rw = rows["drag"]
check(rw["kind"] == "particles" and rw["source"]["seed"] == 11 and rw["source"]["drag"] == 0.1
      and rw["source"]["emitter"] == ["point", 250, 40] and rw["rect"] == [0, 0, W, H],
      "readback: kind particles, source seed / drag / emitter, rect")
check(rows["size"]["effects"][0]["id"] == "brightness", "readback lists the effect stack")
check(any(k["path"] == "Particles.Alpha" for k in rows["fade"].get("keys", [])),
      "readback lists the keyed modifier input by name (Particles.Alpha)")
kw = particles.params_of(STREAM)
check(kw["rate"] == 0.3 and kw["seed"] == 2 and kw["z"] == STREAM.obj["k2d_z"], "params_of gives the call parameters back")
blend = OUT / "p.blend"
before = core.render(sc, [3, 12, 24], OUT / "before")
core.save(str(blend))
rows_all = readback.describe(sc)
evs = {L.name: particles.evaluate(L, 17, sc) for L in (BALL, DRAG, STREAM)}
(OUT / "ev_before.json").write_text(json.dumps(evs))
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend), str(HERE / "reopen.py"), "--",
       str(OUT / "after")]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"fresh Blender reopen exit code {r.returncode}"
      + ("" if r.returncode == 0 else "\n" + (r.stdout or "")[-1500:] + (r.stderr or "")[-400:]))
if r.returncode == 0:
    for i, f in enumerate([3, 12, 24]):
        d = np.abs(core.pixels(OUT / "after" / f"F{f:04d}.png") - core.pixels(before[i])).max()
        check(d == 0, f"reopened render of frame {f} identical (max diff {d:.0f})")
    again = json.loads((OUT / "after" / "rows.json").read_text())
    check(json.dumps(again, sort_keys=True) == json.dumps(rows_all, sort_keys=True), "readback rows identical after reopen")
    res = json.loads((OUT / "after" / "result.json").read_text())
    check(res["evaluated_same"], "evaluated particles identical after reopen (the packed bake is in the .blend)")
    check(res["baked_flag"], "is_baked() still True after reopen")
    check(res["seed_changed_moves"] and res["seed_back_same"],
          "after reopen: changing the Seed input + bake moves the particles; setting it back restores them")

# ---------------------------------------------------------------- 5. emitter shapes, pre-warm (evaluated)
print("== emitter shapes, pre-warm")
sc2 = core.new_scene("shapes", 1, 10, 400, 300)
N = 600


def emitted(name, emitter, **kw):
    L = particles.emitter_layer(name, None, None, count=N, seed=9, emitter=emitter, speed=0, life=20, **kw)
    ev = particles.evaluate(L, 1)
    return L, np.array(ev["x"]), np.array(ev["y"])


L, x, y = emitted("e_rect", ("rect", 30, 40, 200, 100))
check(len(x) == N and x.min() >= 30 and x.max() <= 230 and y.min() >= 40 and y.max() <= 140 and x.std() > 50,
      f"rect emitter: {len(x)} points spread inside the rect")
L, x, y = emitted("e_line", ("line", (10, 20), (210, 120)))
check(np.abs((x - 10) * 100 - (y - 20) * 200).max() < 0.05 * 200 and x.min() >= 9.99 and x.max() <= 210.01,
      "line emitter: points on the segment")
L, x, y = emitted("e_circle", ("circle", 200, 150, 50))
r = np.hypot(x - 200, y - 150)
check(r.max() <= 50.01 and abs((r < 25).mean() - 0.25) < 0.06, f"circle emitter: inside, area-uniform (r<R/2: {(r < 25).mean():.3f})")
L, x, y = emitted("e_ring", ("ring", 200, 150, 50))
check(np.abs(np.hypot(x - 200, y - 150) - 50).max() < 0.01, "ring emitter: on the circle")
L, x, y = emitted("e_path", ("path", "M 10 10 L 110 10 L 110 60 Z"))
d1 = np.where((x >= 9.99) & (x <= 110.01), np.abs(y - 10), 1e9)
d2 = np.where((y >= 9.99) & (y <= 60.01), np.abs(x - 110), 1e9)
d3 = np.abs((x - 10) * 50 - (y - 10) * 100) / math.hypot(100, 50)
dist = np.minimum(np.minimum(d1, d2), d3)
frac = (d1 < 1e-3).mean()
Lp = 100 + 50 + math.hypot(100, 50)
check(dist.max() < 0.01 and abs(frac - 100 / Lp) < 0.06, f"path emitter: on the outline, by length (edge 1: {frac:.3f} vs {100 / Lp:.3f})")
L = particles.emitter_layer("e_radial", None, None, count=100, seed=4, emitter=("circle", 200, 150, 40), speed=5,
                            direction="radial", life=20)
e1, e2 = particles.evaluate(L, 1), particles.evaluate(L, 2)
dr = np.hypot(np.array(e2["x"]) - 200, np.array(e2["y"]) - 150) - np.hypot(np.array(e1["x"]) - 200, np.array(e1["y"]) - 150)
check(np.abs(dr - 5).max() < 0.01, "direction='radial': straight away from the emitter centre")
L = particles.emitter_layer("e_streak", None, None, count=1, emitter=("point", 20, 30), speed=10, direction=0, size=4,
                            shape="streak", stretch=2, life=20)
ev = particles.evaluate(L, 2)
check(abs(ev["x"][0] - 20) < 1e-3 and abs(ev["w"][0] - 24) < 1e-3 and abs(ev["h"][0] - 4) < 1e-6 and abs(ev["rotation"][0]) < 1e-4,
      f"streak: centre trails by speed x stretch / 2, length size + speed x stretch, along the velocity {ev['x'][0]:.2f} {ev['w'][0]:.2f}")
L = particles.emitter_layer("e_spin", None, None, count=1, emitter=("point", 200, 150), speed=0, size=10, shape="square",
                            rotation=10, spin=45, life=20)
check(abs(particles.evaluate(L, 3)["rotation"][0] - 100) < 1e-3, "spin 45 deg/frame from rotation 10: 100 deg at age 2")
L = particles.emitter_layer("e_flip", None, None, count=1, emitter=("point", 200, 150), speed=0, size=10, shape="square",
                            flip=30, life=20)
hs = [particles.evaluate(L, f)["h"][0] for f in range(1, 8)]
check(max(hs) <= 10 + 1e-4 and max(hs) - min(hs) > 3, f"flip 30 deg/frame: height tumbles {np.round(hs, 2).tolist()}")
L = particles.emitter_layer("e_pre", None, None, rate=2, emit=(-29, 10), seed=1, emitter=("point", 50, 150), speed=3,
                            direction=0, life=20)
ev = particles.evaluate(L, 1)
ages = 1 - (-29 + np.array(ev["id"]) / 2)
check(len(ev["x"]) == 40 and ages.max() < 20 and ages.min() >= 0 and abs(max(ev["x"]) - (50 + 3 * ages.max())) < 0.01,
      f"pre-warm (emit from frame -29): frame 1 already holds {len(ev['x'])} particles aged {ages.min():.1f}..{ages.max():.1f}")

# ---------------------------------------------------------------- 7. sprites, clip, blend
print("== sprite, clip, blend")
sc3 = core.new_scene("sprite", 1, 4, 100, 80)
core.color_layer("bg3", (0, 0, 100, 80), "#000000", z=0)
spr = np.zeros((8, 16, 4), np.uint8)
spr[:, :8] = (255, 0, 0, 255)
spr[:, 8:] = (0, 255, 0, 255)
spr[:2] = (0, 0, 255, 255)
sp = core.write_png(OUT / "sprite.png", spr)
S1 = particles.emitter_layer("spr", None, None, count=1, emitter=("point", 30, 20), speed=0, sprite=str(sp), size=16, life=10, z=2)
S2 = particles.emitter_layer("spr90", None, None, count=1, emitter=("point", 70, 50), speed=0, sprite=str(sp), size=16,
                             rotation=90, life=10, z=3)
CL = particles.emitter_layer("clip", (10, 50, 30, 20), None, count=1, emitter=("point", 40, 60), speed=0, size=20, life=10, z=4)
p = core.pixels(core.render(sc3, [1], OUT / "spr")[0])
e = np.abs(p[16:24, 22:38] - spr[..., :3]).max()
check(e <= 2, f"sprite at native size: pixels equal the sprite (max {e:.1f})")
rot = np.rot90(spr, k=-1)[..., :3]
e = np.abs(p[42:58, 66:74] - rot).max()
check(e <= 2, f"sprite rotation=90: turned clockwise, blue top row on the right (max {e:.1f})")
check(p[60, 39].max() == 255 and p[60, 41].max() == 0 and p[48, 35].max() == 0 and p[52, 35].max() == 255,
      "rect clip: drawn inside (10, 50, 30, 20) only")

# ---------------------------------------------------------------- 8. softness, colour stops, tint_mode
print("== softness, color_life='stops', tint_mode")
scn = core.new_scene("newparams", 1, 6, 100, 80)
core.color_layer("bgn", (0, 0, 100, 80), "#000000", z=0)
SOFT0 = particles.emitter_layer("soft0", None, None, count=1, emitter=("point", 25, 40), speed=0, size=40, life=10, z=2)
SOFT1 = particles.emitter_layer("soft1", None, None, count=1, emitter=("point", 75, 40), speed=0, size=40, life=10, z=3, softness=1.0)
pn = core.pixels(core.render(scn, [1], OUT / "soft")[0])
yy_, xx_ = np.mgrid[0:80, 0:100]
d1 = np.hypot(xx_ + 0.5 - 75, yy_ + 0.5 - 40)
ramp = np.clip((20 + 0.5 - d1) / (1 + 1.0 * 20), 0, 1)
want = ramp * ramp * (3 - 2 * ramp) * 255
reg = (xx_ >= 50)
e = np.abs(pn[..., 0] - want)[reg].max()
check(e <= 2.0, f"softness=1: the circle follows the smoothstep ramp over the whole radius (max err {e:.2f}; centre {pn[40, 75, 0]:.0f}, half radius {pn[40, 85, 0]:.0f}, rim {pn[40, 94, 0]:.0f})")
d0 = np.hypot(xx_ + 0.5 - 25, yy_ + 0.5 - 40)
hard = np.clip(20 + 0.5 - d0, 0, 1) * 255
check(np.abs(pn[..., 0] - hard)[~reg].max() <= 1.5, "softness=0 (default): the hard 1 px rim as before")
check(pn[40, 85, 0] < 200 < pn[40, 35, 0] + 1 and pn[40, 35, 0] >= 254, "softness=1 is dimmer than the hard disc at half the radius")
try:
    particles.emitter_layer("bad_soft", None, None, count=1, emitter=("point", 5, 5), size=4, life=3, softness=1.5)
    check(False, "softness > 1 rejected")
except ValueError:
    check(True, "softness > 1 rejected")
ST = particles.emitter_layer("stops", None, None, count=1, emitter=("point", 50, 10), speed=0, size=6, life=10, z=5,
                             color=["#ff0000", "#00ff00", "#0000ff"], color_life="stops")
ST4 = particles.emitter_layer("stops4", None, None, count=1, emitter=("point", 50, 70), speed=0, size=6, life=10, z=6,
                              color=["#ff0000", "#00ff00", "#0000ff", "#ffffff"], color_life="stops")
LIFE2 = particles.emitter_layer("life2", None, None, count=1, emitter=("point", 10, 70), speed=0, size=6, life=10, z=7,
                                color=["#ff0000", "#00ff00", "#0000ff"], color_life=True)
pst = {f: core.pixels(core.render(scn, [f], OUT / f"stops{f}")[0]) for f in (1, 3, 6)}
for f, (pa, c3, c4, c2) in {1: (0.0, (255, 0, 0), (255, 0, 0), (255, 0, 0)),
                            3: (0.2, None, None, None), 6: (0.5, None, None, None)}.items():
    t = (f - 1) / 10
    stops3 = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], float)
    stops4 = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]], float)
    def along(stops, t):
        x = t * (len(stops) - 1)
        i = min(int(x), len(stops) - 2)
        return stops[i] + (x - i) * (stops[i + 1] - stops[i])
    w3, w4 = along(stops3, t), along(stops4, t)
    g3, g4 = pst[f][10, 50], pst[f][70, 50]
    check(np.abs(g3 - w3).max() <= 1.5 and np.abs(g4 - w4).max() <= 1.5,
          f"color_life='stops' at t={t:.1f}: 3 colours {g3} vs {w3.round(0)}, 4 colours {g4} vs {w4.round(0)}")
g2 = pst[6][70, 10]
check(np.abs(g2 - np.array([127.5, 127.5, 0])).max() <= 1.5, f"color_life=True still blends only colour 1 -> 2 (t=0.5: {g2} vs [128, 128, 0])")
try:
    particles.emitter_layer("bad_stops", None, None, count=1, emitter=("point", 5, 5), size=4, life=3, color="#ffffff", color_life="stops")
    check(False, "color_life='stops' with one colour rejected")
except ValueError:
    check(True, "color_life='stops' with one colour rejected")
check(particles.inputs(ST)["Color Stops"] is True and particles.inputs(LIFE2)["Color Stops"] is False, "the Color Stops modifier input is set only for 'stops'")

sct2 = core.new_scene("tintmodes", 1, 2, 100, 80)
core.color_layer("bgt2", (0, 0, 100, 80), "#000000", z=0)
spr2 = np.zeros((16, 16, 4), np.uint8)
spr2[:] = (180, 90, 30, 255)
sp2 = core.write_png(OUT / "sprite2.png", spr2)
s_ = np.array([180, 90, 30]) / 255
c_ = np.array([64, 128, 192]) / 255
want_modes = {None: s_, "multiply": s_ * c_, "screen": 1 - (1 - s_) * (1 - c_), "add": np.minimum(s_ + c_, 1), "flat": c_}
for i, (mode, w_) in enumerate(want_modes.items()):
    kw = {"tint": True} if mode is None else {"tint_mode": mode}
    if mode is None:
        kw = {}
    particles.emitter_layer(f"tm{i}", None, None, count=1, emitter=("point", 10 + 16 * i, 20), speed=0, sprite=str(sp2), size=16,
                            life=10, z=2 + i, color="#4080c0", **kw)
pt = core.pixels(core.render(sct2, [1], OUT / "tintmodes")[0])
for i, (mode, w_) in enumerate(want_modes.items()):
    got = pt[20, 10 + 16 * i]
    check(np.abs(got - 255 * w_).max() <= 1.5, f"sprite tint_mode={mode}: {got} vs {(255 * w_).round(0)}" + (" (tint off: the sprite's own colour)" if mode is None else ""))
sct3 = core.new_scene("tintold", 1, 2, 100, 80)
core.color_layer("bgt3", (0, 0, 100, 80), "#000000", z=0)
particles.emitter_layer("old", None, None, count=1, emitter=("point", 10, 20), speed=0, sprite=str(sp2), size=16, life=10, z=2, color="#4080c0", tint=True)
particles.emitter_layer("new", None, None, count=1, emitter=("point", 30, 20), speed=0, sprite=str(sp2), size=16, life=10, z=3, color="#4080c0", tint_mode="multiply")
po = core.pixels(core.render(sct3, [1], OUT / "tintold")[0])
check(np.abs(po[20, 10] - po[20, 30]).max() <= 0.5, "tint=True alone = tint_mode='multiply' (the old behaviour)")
try:
    particles.emitter_layer("bad_tm", None, None, count=1, emitter=("point", 5, 5), size=4, life=3, sprite=str(sp2), tint_mode="burn")
    check(False, "tint_mode='burn' rejected")
except ValueError:
    check(True, "tint_mode='burn' rejected")

# ---------------------------------------------------------------- 10. timing (1920 x 1080, steady state)
print("== timing")
for n in (500, 3000):
    sct = core.new_scene(f"t{n}", 1, 30, 1920, 1080)
    core.color_layer("bgt", (0, 0, 1920, 1080), "#101418", z=0)
    t0 = time.perf_counter()
    Lt = particles.emitter_layer("p", None, None, rate=n / 30.0, emit=(-40, 30), seed=3, emitter=("rect", 200, 200, 1520, 680),
                                 speed=3, speed_jitter=2, direction="radial", spread=40, gravity=0.05, drag=0.01, life=30,
                                 size=(6, 2), fade_out=1.0, color=["#ffd27a", "#ff8a3d", "#ffffff"], z=5, blend="screen")
    tb = time.perf_counter() - t0
    alive = len(particles.evaluate(Lt, 15, sct)["x"])
    t1 = time.perf_counter()
    core.render(sct, [10, 11, 12], OUT / f"t{n}")
    tr = (time.perf_counter() - t1) / 3
    print(f"  {n} particles ({alive} alive): build + bake 30 frames {tb:.2f} s, render {tr * 1000:.0f} ms/frame")
    check(abs(alive - n) <= 1 and tr < 3.0, f"{n} particles at 1080p: bake {tb:.2f} s / 30 frames, render {tr * 1000:.0f} ms/frame")

print("\nmax errors: " + ", ".join(f"{k} {v:.4f}" for k, v in MAXERR.items()))
print("\n" + ("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED:\n  " + "\n  ".join(FAIL)))
sys.exit(1 if FAIL else 0)
