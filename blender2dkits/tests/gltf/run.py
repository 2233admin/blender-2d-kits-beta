"""blender2dkits.gltf test. Run from the repo root:  python tools/run.py tests/gltf/run.py

A glTF written here (4 unlit quads: static, animated, one in front at z = +1, one half transparent; an orthographic and a
perspective camera) and, when node + the `three` npm package exist, a real three.js GLTFExporter export (THREE_DIR env =
the package folder, else node_modules/three in the repo, its parent folder, ~/.blender2dkits or the global npm folder). 1920 x 1080, 30 fps.
 1. toolkit camera: static quad on the documented pixels (exact bbox), colour = sRGB code of the linear baseColorFactor
 2. animated quad: IoU + centroid vs the analytic rotated polygon at 3 frames (time = (frame - start) / fps)
 3. fps 24 (set before import) and start_frame
 4. camera='file' (orthographic): identical picture to the toolkit camera; perspective: z = 0 quads 1:1, z = +1 quad x 10/9
 5. rect crop = crop of the full render; units_px / origin
 6. half transparent quad over black = 0.5 x colour (straight alpha PNG)
 7. cache hit; private scene and imported data are gone; readback; save + reopen identical
 8. errors; three.js export: box polygon IoU, plane rect, lit material auto-converted
Then tests/readback, core, sequence (run separately).
"""
import base64
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import core, gltf, readback
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
gltf.set_cache_dir(OUT / "cache")
FAIL = []
W, H = 1920, 1080


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def srgb_enc(v):
    v = np.clip(np.asarray(v, float), 0, 1)
    return np.where(v <= .0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - .055)


# ------------------------------------------------------------------ the test glTF
LIN = {"static": (0.9, 0.2, 0.1), "mover": (0.2, 0.5, 0.8), "front": (0.1, 0.6, 0.2), "half": (0.9, 0.5, 0.1)}
CODE = {k: srgb_enc(v) * 255 for k, v in LIN.items()}


def make_gltf(path, cameras=True):
    buf = bytearray()
    views, accs = [], []

    def add(data, target=None):
        while len(buf) % 4:
            buf.append(0)
        v = {"buffer": 0, "byteOffset": len(buf), "byteLength": len(data)}
        if target:
            v["target"] = target
        buf.extend(data)
        views.append(v)
        return len(views) - 1

    def acc(view, ctype, count, typ, mn=None, mx=None):
        d = {"bufferView": view, "componentType": ctype, "count": count, "type": typ}
        if mn is not None:
            d["min"], d["max"] = mn, mx
        accs.append(d)
        return len(accs) - 1
    pos = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
    a_pos = acc(add(struct.pack("<12f", *[c for p in pos for c in p]), 34962), 5126, 4, "VEC3", [-1, -1, 0], [1, 1, 0])
    a_nrm = acc(add(struct.pack("<12f", *([0, 0, 1] * 4)), 34962), 5126, 4, "VEC3")
    a_idx = acc(add(struct.pack("<6H", 0, 1, 2, 0, 2, 3), 34963), 5123, 6, "SCALAR")
    a_t = acc(add(struct.pack("<2f", 0.0, 1.0)), 5126, 2, "SCALAR", [0.0], [1.0])
    a_tr = acc(add(struct.pack("<6f", 3, -1, 0, 5, -1, 0)), 5126, 2, "VEC3")
    s = math.sin(math.radians(45) / 2)
    a_rot = acc(add(struct.pack("<8f", 0, 0, 0, 1, 0, 0, s, math.cos(math.radians(45) / 2))), 5126, 2, "VEC4")
    names = ["static", "mover", "front", "half"]
    mats = []
    for n in names:
        m = {"name": "M_" + n, "pbrMetallicRoughness": {"baseColorFactor": list(LIN[n]) + [0.5 if n == "half" else 1.0],
                                                        "metallicFactor": 0.0, "roughnessFactor": 1.0},
             "extensions": {"KHR_materials_unlit": {}}}
        if n == "half":
            m["alphaMode"] = "BLEND"
        mats.append(m)
    nodes = [{"name": "Static", "mesh": 0, "translation": [-4, 2, 0]},
             {"name": "Mover", "mesh": 1, "translation": [3, -1, 0]},
             {"name": "Front", "mesh": 2, "translation": [0, -3, 1]},
             {"name": "Half", "mesh": 3, "translation": [-6, -3, 0], "scale": [1, 0.5, 1]}]
    g = {"asset": {"version": "2.0", "generator": "blender2dkits tests/gltf"}, "scene": 0,
         "extensionsUsed": ["KHR_materials_unlit"],
         "meshes": [{"name": "Q_" + n, "primitives": [{"attributes": {"POSITION": a_pos, "NORMAL": a_nrm}, "indices": a_idx,
                                                       "material": i}]} for i, n in enumerate(names)],
         "materials": mats,
         "animations": [{"name": "Move", "samplers": [{"input": a_t, "output": a_tr, "interpolation": "LINEAR"},
                                                      {"input": a_t, "output": a_rot, "interpolation": "LINEAR"}],
                         "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}},
                                      {"sampler": 1, "target": {"node": 1, "path": "rotation"}}]}],
         "bufferViews": views, "accessors": accs,
         "buffers": [{"byteLength": len(buf), "uri": "data:application/octet-stream;base64," + base64.b64encode(bytes(buf)).decode()}]}
    if cameras:
        nodes += [{"name": "CamOrtho", "camera": 0, "translation": [0, 0, 10]}, {"name": "CamPersp", "camera": 1, "translation": [0, 0, 10]}]
        g["cameras"] = [{"name": "Ortho", "type": "orthographic", "orthographic": {"xmag": 9.6, "ymag": 5.4, "znear": 0.01, "zfar": 100.0}},
                        {"name": "Persp", "type": "perspective", "perspective": {"yfov": 2 * math.atan(5.4 / 10.0), "aspectRatio": 16 / 9,
                                                                                   "znear": 0.01, "zfar": 100.0}}]
    g["nodes"] = nodes
    g["scenes"] = [{"nodes": list(range(len(nodes)))}]
    Path(path).write_text(json.dumps(g))


GLTF = OUT / "scene.gltf"
make_gltf(GLTF)
make_gltf(OUT / "nocam.gltf", cameras=False)
yy, xx = np.mgrid[0:H, 0:W]
PX, PY = xx + 0.5, yy + 0.5


def poly_mask(poly, w=W, h=H):
    """Pixel centres inside a convex polygon (frame px)."""
    xs, ys = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    m = np.ones((h, w), bool)
    n = len(poly)
    area = sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n))
    sg = 1 if area > 0 else -1
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        m &= ((x2 - x1) * (ys - y1) - (y2 - y1) * (xs - x1)) * sg >= 0
    return m


def colour_mask(px, code, tol=2.5):
    return np.abs(px - np.asarray(code)).max(-1) <= tol


def bbox(m):
    ys, xs = np.nonzero(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None


def mover_poly(t):
    cx, ang = 3 + 2 * t, math.radians(45) * t
    c, s = math.cos(ang), math.sin(ang)
    return [(960 + (cx + x * c - y * s) * 100, 540 - (-1 + x * s + y * c) * 100) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def scene(f0, f1, fps=30, w=W, h=H, name="g"):
    sc = core.new_scene(name, f0, f1, w, h, fps)
    return sc


def render(sc, frames, tag):
    paths = core.render(sc, frames, OUT / tag)
    return {f: core.pixels(p) for f, p in zip(frames, paths)}


# ------------------------------------------------------------------ 1, 2 toolkit camera
sc = scene(1, 31)
L = gltf.gltf_layer("g", GLTF, frames=(1, 31), z=1)
check(L.bake["rendered"] == 31, f"0 baked 31 frames: {L.bake['rendered']} rendered")
fr = [1, 16, 31]
px = render(sc, fr, "t1")
p = px[1]
sq = colour_mask(p, CODE["static"])
check(bbox(sq) == (460, 240, 660, 440) and sq.sum() == 200 * 200,
      f"1 static quad bbox {bbox(sq)} (want (460, 240, 660, 440)), {int(sq.sum())} px (want 40000)")
col = p[sq].mean(0)
check(np.abs(col - CODE["static"]).max() <= 1.0, f"1 static colour {col.round(2).tolist()} vs sRGB code of baseColorFactor {CODE['static'].round(2).tolist()}")
fq = colour_mask(p, CODE["front"])
check(bbox(fq) == (860, 740, 1060, 940), f"1 front quad (z = +1, orthographic) bbox {bbox(fq)} (want (860, 740, 1060, 940))")
ious = []
for f in fr:
    t = (f - 1) / 30.0
    mk = colour_mask(px[f], CODE["mover"])
    ex = poly_mask(mover_poly(t))
    iou = (mk & ex).sum() / (mk | ex).sum()
    ys, xs = np.nonzero(mk)
    ecx = np.mean([q[0] for q in mover_poly(t)])
    ecy = np.mean([q[1] for q in mover_poly(t)])
    d = math.hypot(xs.mean() + .5 - ecx, ys.mean() + .5 - ecy)
    ious.append(iou)
    check(iou > 0.998 and d < 0.1, f"2 mover f{f} (t = {t:.3f} s): IoU {iou:.5f}, centroid off by {d:.3f} px")

# ------------------------------------------------------------------ 3 fps 24, start_frame
sc = scene(1, 25, fps=24)
gltf.gltf_layer("g24", GLTF, frames=(1, 25))
px = render(sc, [1, 13, 25], "t3")
for f, cx in ((1, 1260.0), (13, 1360.0), (25, 1460.0)):
    mk = colour_mask(px[f], CODE["mover"])
    ys, xs = np.nonzero(mk)
    check(abs(xs.mean() + .5 - cx) < 0.2, f"3 fps 24: f{f} t = {(f - 1) / 24:.4f} s, quad centre x {xs.mean() + .5:.2f} (want {cx})")
sc = scene(1, 40)
gltf.gltf_layer("gs", GLTF, frames=(1, 40), start_frame=10)
px = render(sc, [1, 10, 25], "t3b")
got = [colour_mask(px[f], CODE["mover"]) for f in (1, 10, 25)]
cxs = [np.nonzero(m)[1].mean() + .5 for m in got]
check(abs(cxs[0] - 1260) < 0.2 and abs(cxs[1] - 1260) < 0.2 and abs(cxs[2] - 1360) < 0.2,
      f"3 start_frame 10: centre x at f1, f10, f25 = {[round(c, 2) for c in cxs]} (want 1260, 1260, 1360)")

# ------------------------------------------------------------------ 4 file cameras
sc = scene(1, 16)
gltf.gltf_layer("gf", GLTF, frames=(1, 16), camera="file", camera_name="CamOrtho")
pf = render(sc, [1, 16], "t4a")
sc = scene(1, 16)
gltf.gltf_layer("gt", GLTF, frames=(1, 16))
pt = render(sc, [1, 16], "t4t")
d = max(np.abs(pf[f] - pt[f]).max() for f in (1, 16))
check(d == 0, f"4 camera='file' (orthographic) vs toolkit camera: max diff {d}")
sc = scene(1, 16)
Lp = gltf.gltf_layer("gp", GLTF, frames=(1, 16), camera="file", camera_name="CamPersp")
pp = render(sc, [1, 16], "t4p")
sq = colour_mask(pp[1], CODE["static"])
check(bbox(sq) == (460, 240, 660, 440), f"4 perspective: z = 0 quad 1:1, bbox {bbox(sq)}")
fq = colour_mask(pp[1], CODE["front"])
bb = bbox(fq)
want = (960 - 100 * 10 / 9, 540 + 300 * 10 / 9 - 100 * 10 / 9, 960 + 100 * 10 / 9, 540 + 300 * 10 / 9 + 100 * 10 / 9)
check(max(abs(a - b) for a, b in zip(bb, want)) <= 1.0, f"4 perspective: z = +1 quad scaled 10/9, bbox {bb} (want {tuple(round(x, 1) for x in want)})")
ex = poly_mask([(want[0], want[1]), (want[2], want[1]), (want[2], want[3]), (want[0], want[3])])
iou = (fq & ex).sum() / (fq | ex).sum()
check(iou > 0.995, f"4 perspective front quad IoU {iou:.5f}")
check(np.abs(pp[1] - pt[1]).max() > 50, "4 perspective render differs from orthographic (the z = +1 quad moved)")

# ------------------------------------------------------------------ 5 rect crop, units_px, origin
sc = scene(1, 1)
gltf.gltf_layer("gr", GLTF, rect=(400, 200, 600, 300), frames=1)
pr = render(sc, [1], "t5")[1]
sc = scene(1, 1)
gltf.gltf_layer("gfull", GLTF, frames=1)
pfull = render(sc, [1], "t5f")[1]
want = np.zeros_like(pfull)
want[200:500, 400:1000] = pfull[200:500, 400:1000]
d = np.abs(pr - want).max()
check(d == 0, f"5 rect=(400, 200, 600, 300) equals the crop of the full render: max diff {d}")
sc = scene(1, 1)
gltf.gltf_layer("gu", GLTF, frames=1, units_px=50, origin=(300, 300))
pu = render(sc, [1], "t5u")[1]
sq = colour_mask(pu, CODE["static"])
check(bbox(sq) == (50, 150, 150, 250), f"5 units_px 50, origin (300, 300): static quad bbox {bbox(sq)} (want (50, 150, 150, 250))")

# ------------------------------------------------------------------ 6 half transparent
sc = scene(1, 1)
gltf.gltf_layer("gh", GLTF, frames=1)
ph = render(sc, [1], "t6")[1]
box = ph[795:885, 265:455]
want = CODE["half"] * 0.5
check(np.abs(box - want).max() <= 1.5, f"6 half transparent quad over black {box[40, 90].round(2).tolist()} vs 0.5 x code {want.round(2).tolist()}")

# ------------------------------------------------------------------ 7 cache, hygiene, readback, save + reopen
sc = scene(1, 31, name="reo")
core.color_layer("bg", (0, 0, W, H), "#102030", z=0)
n_meshes0, n_mats0, n_scenes0 = len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.scenes)
L1 = gltf.gltf_layer("g1", GLTF, frames=(1, 31), z=2, opacity=0.9, blend="screen")
L2 = gltf.gltf_layer("g2", GLTF, frames=(1, 31), z=3, units_px=60, origin=(500, 700))
check(L1.bake["rendered"] == 0 and L1.bake["cached"] == 31, f"7 identical rebuild renders nothing: {L1.bake['rendered']} rendered")
check(L2.bake["rendered"] == 31, f"7 other units_px re-renders: {L2.bake['rendered']}")
left = [m.name for m in bpy.data.meshes if m.name.startswith("Q_")] + [m.name for m in bpy.data.materials if m.name.startswith("M_")]
check(not left and len(bpy.data.scenes) == n_scenes0 and not [o for o in bpy.data.objects if o.name in ("Static", "Mover")],
      f"7 imported data and the private scene are removed again (left: {left}, scenes {len(bpy.data.scenes)})")
check(len(bpy.data.cameras) == 1 and bpy.context.scene.camera.name == "Cam2D", "7 only the toolkit camera remains; active camera unchanged")
rows = readback.describe(sc)
row = next(r for r in rows if r["name"] == "g2")
src = row.get("source", {})
check(row["kind"] == "gltf" and src.get("units_px") == 60.0 and src.get("origin") == [500.0, 700.0] and src.get("camera") == "toolkit"
      and len(src.get("file_hash", "")) == 40 and src.get("frames") == [1, 31] and np.allclose(row["rect"], [0, 0, W, H], atol=1e-3),
      f"7 readback: kind {row['kind']}, rect {row['rect']}, source { {k: v for k, v in src.items() if k not in ('cache', 'path')} }")
check(json.loads(json.dumps(rows)) == rows, "7 rows JSON round trip")
frames = [1, 16, 31]
pre = render(sc, frames, "t7")
core.save(OUT / "gltf.blend")
RE = OUT / "reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(OUT / "gltf.blend"), str(HERE.parent / "glsl" / "reopen.py"), "--", str(RE)] + [str(f) for f in frames]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"7 fresh Blender reopen + render exit {r.returncode}" + ("" if r.returncode == 0 else "\n" + r.stdout[-900:] + r.stderr[-500:]))
if r.returncode == 0:
    for f in frames:
        d = np.abs(core.pixels(RE / f"F{f:04d}.png") - pre[f]).max()
        check(d == 0, f"7 reopened frame {f} identical (max diff {d})")
    check(json.loads((RE / "rows.json").read_text()) == rows, "7 readback rows identical after reopen")


# ------------------------------------------------------------------ 8 errors, three.js export
def expect_error(label, fn, exc=gltf.GltfError, contains=None):
    try:
        fn()
    except exc as e:
        check(contains is None or contains in str(e), f"8 {label}: {str(e)[:100]!r}")
        return
    except Exception as e:                    # noqa: BLE001
        check(False, f"8 {label}: wrong exception {type(e).__name__}: {e}")
        return
    check(False, f"8 {label}: no error")


sc = scene(1, 1)
expect_error("camera='file' without a camera in the file", lambda: gltf.gltf_layer("x", OUT / "nocam.gltf", frames=1, camera="file"), contains="no camera")
expect_error("unknown camera_name", lambda: gltf.gltf_layer("x", GLTF, frames=1, camera="file", camera_name="Nope"), contains="Nope")
expect_error("missing file", lambda: gltf.gltf_layer("x", OUT / "nothere.gltf", frames=1), exc=FileNotFoundError)
expect_error("bad camera argument", lambda: gltf.gltf_layer("x", GLTF, frames=1, camera="both"), exc=ValueError)
info = gltf.inspect(GLTF)
check([c["node"] for c in info["cameras"]] == ["CamOrtho", "CamPersp"] and info["animations"][0]["duration_s"] == 1.0 and info["unlit"],
      f"8 inspect(): {info['cameras'][0]['type']}, {info['cameras'][1]['type']}, animation {info['animations']}")

def find_three():
    """The `three` npm package folder (THREE_DIR env, else node_modules/three next to the repo, ~/.blender2dkits, global npm)."""
    if os.environ.get("THREE_DIR"):
        return Path(os.environ["THREE_DIR"])
    roots = [LAB / "blender2dkits" / "node_modules", LAB / "node_modules",
             Path(os.environ.get("BLENDER2DKITS_HOME", Path.home() / ".blender2dkits")) / "node_modules"]
    if os.environ.get("APPDATA"):
        roots.append(Path(os.environ["APPDATA"]) / "npm" / "node_modules")
    npm = shutil.which("npm")
    if npm:
        try:
            rr = subprocess.run([npm, "root", "-g"], capture_output=True, text=True, timeout=20)
            if rr.returncode == 0 and rr.stdout.strip():
                roots.append(Path(rr.stdout.strip().splitlines()[-1]))
        except (OSError, subprocess.SubprocessError):
            pass
    for root in roots:
        if (root / "three" / "build" / "three.module.js").is_file():
            return root / "three"
    return Path("three-not-found")


THREE = find_three()
node = shutil.which("node")
if node and (THREE / "build" / "three.module.js").is_file():
    TG = OUT / "three.gltf"
    r = subprocess.run([node, str(HERE / "three_export.mjs"), str(THREE), str(TG)], capture_output=True, text=True, cwd=str(OUT))
    check(r.returncode == 0 and TG.is_file(), f"8 three.js export ran: {r.stdout.strip() or r.stderr.strip()[:200]}")
    if TG.is_file():
        sc = scene(1, 31)
        gltf.gltf_layer("three", TG, frames=(1, 31))                   # lit box: auto-converted to emission (no lights in the file)
        px = render(sc, [1, 16, 31], "t8")
        plane = colour_mask(px[1], (0x3a, 0x8f, 0xd9))
        check(bbox(plane) == (360, 340, 760, 540), f"8 three.js plane (unlit MeshBasicMaterial) bbox {bbox(plane)} (want (360, 340, 760, 540))")
        for f in (1, 16, 31):
            t = (f - 1) / 30.0
            cx, ang = 3 + 2 * t, math.radians(45) * t
            c, s = math.cos(ang), math.sin(ang)
            poly = [(960 + (cx + x * c - y * s) * 100, 540 - (-1 + x * s + y * c) * 100) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            mk = colour_mask(px[f], srgb_enc((0.2, 0.5, 0.8)) * 255)
            ex = poly_mask(poly)
            iou = (mk & ex).sum() / (mk | ex).sum()
            check(iou > 0.998, f"8 three.js box (MeshStandardMaterial -> emission) f{f}: IoU {iou:.5f}")
        sc = scene(1, 1)
        gltf.gltf_layer("three_o", TG, frames=1, camera="file", camera_name="CamOrtho")
        po = render(sc, [1], "t8o")[1]
        check(np.abs(po - px[1]).max() == 0, "8 three.js file orthographic camera (xmag 9.6) == toolkit camera render")
else:
    print("SKIP three.js export section: node or the three npm package not found (set THREE_DIR to the package folder)")

print("\nFAILURES: %d" % len(FAIL) if FAIL else "\nALL PASS")
for m in FAIL:
    print("  -", m)
sys.exit(1 if FAIL else 0)
