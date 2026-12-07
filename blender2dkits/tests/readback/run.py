"""blender2dkits.readback test: describe() on a scene that uses most features, easing read-back, JSON, save + reopen.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/readback/run.py
No rendering is needed for the rows themselves (the reopen step loads the saved file in a fresh Blender and describes it there).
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
from blender2dkits import anim, core, fx, mask, readback, sequence, text
from blender2dkits.tools.run import python_exe

TEXT_FONT = text.any_font("IBM Plex Mono")   # raster text needs a font plus Node + sharp
if TEXT_FONT is None or text.missing_requirements():
    print("RESULT: SKIPPED (needs a font and Node + sharp for the raster text layer, see docs/install.md)")
    sys.exit(0)

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
text.set_raster_dir(OUT / "raster")
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def write_png(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def near(a, b, tol=1e-3):
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(near(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) <= tol


img = np.zeros((16, 16, 4), np.uint8)
img[..., 0], img[..., 1], img[..., 3] = np.arange(16)[None, :] * 16, np.arange(16)[:, None] * 16, 255
write_png(OUT / "hero.png", img)
(OUT / "seq").mkdir()
for i in (1, 2, 3):
    img[..., 2] = i * 80
    write_png(OUT / "seq" / f"band{i:03d}.png", img)

# ---------------------------------------------------------------- the scene
sc = core.new_scene("rb", 1, 30, width=640, height=360)
bg = core.color_layer("bg", (0, 0, 640, 360), "#112233", z=1)
bg2 = core.color_layer("bg2", (10, 10, 100, 60), "#334455", z=1.5, pixelate=(4, 2))
hero = core.image_layer("hero", OUT / "hero.png", (40, 40, 200, 120), z=2, blend="screen", opacity=0.8, soft=(3, 0.5),
                        effects=[fx.saturate(1.2), fx.hue_rotate(20), fx.blur(6)])
h0 = fx.of(hero)[0]
h0.key("amount", 1.2, 1, curve="ease-out")
h0.key("amount", 2.0, 20)
anim.ease(hero.opacity_socket, "default_value", [(1, 0.0), (10, 1.0), (20, 0.5)], ["ease-in-out", (0.2, 0.9, 0.7, 0.1)])
core.key_blur(hero, 3, 1, "LINEAR")
core.key_blur(hero, 8, 10, "LINEAR")

ms = core.color_layer("ms", (500, 20, 100, 100), "#ffffff", z=2.5)
grad = core.gradient_layer("grad", (300, 40, 200, 100), [(0, "#ff0000", 1), (1, "#0000ff", 1)], (0, 0, 200, 0), z=3)
core.key_position(grad, 300, 40, 1)
core.key_position(grad, 320, 60, 10)
m1 = mask.add_mask(grad, "rect", rect=(310, 50, 80, 60), feather=2)
m2 = mask.add_mask(grad, "ellipse", rect=(330, 60, 40, 40), mode="subtract")
m1.key("Feather", 0, 1, curve="ease")
m1.key("Feather", 10, 10, curve="step")
m1.key("Feather", 4, 20)

PTS = [(420, 200), (560, 220), (500, 330)]
tri = core.poly_layer("tri", PTS, "#00ff88", z=4, aa=True)
G = core.group("G", [grad, tri], blend="multiply", opacity=0.9, effects=[fx.grayscale(0.5), fx.pixelate(4)])
core.key_opacity(G, 1.0, 1)
core.key_opacity(G, 0.5, 10)
fx.of(G)[0].key("amount", 0.0, 1, curve="linear")
fx.of(G)[0].key("amount", 0.5, 8)

ring = core.ring_layer("ring", 100, 250, 40, 6, "#ffcc00", dash=dict(count=8, duty=0.5, phase=0), z=5)
core.key_ring(ring, 1, r=50)
core.key_ring(ring, 10, r=80)
anim.key_scale(ring, 1, 1, 1, anchor=(100, 250))
anim.key_scale(ring, 1.5, 1.5, 10, curve="ease-out")
anim.key_scale(ring, 2, 2, 20)
anim.key_rotation(ring, 0, 1)
anim.key_rotation(ring, 45, 20, curve="ease-in-out")

line = core.line_layer("line", (20, 340), (300, 300), 4, "#ffffff", z=6)
core.matte(line, ms, "luma")
anim.parallax([(line, 0.5)], [(1, 0, 0, 1, "ease-in-out"), (30, 100, 0, 1.2)])

txt = text.text_layer("txt", "Hi", TEXT_FONT, 40, x=200, y=330, color="#ffffff", z=7)
fx.add(txt, fx.invert(1.0))
core.show(txt, [(3, 5), 9, 12], sc)

seq = sequence.sequence_layer("seq", str(OUT / "seq" / "band%03d.png"), (400, 10, 60, 60), z=8, hold="loop")
marks = mask.points_layer("marks", [(540, 300), (560, 310)], "#ff00ff", radius=5, z=9)

# ---------------------------------------------------------------- rows
rows = readback.describe(sc)
json.dumps(rows)
check(True, "describe() output is JSON-serialisable")
names = [r["name"] for r in rows]
check(names == ["bg", "bg2", "hero", "ms", "G", "ring", "line", "txt", "seq", "marks"], f"top-level rows in stacking order {names}")
R = {r["name"]: r for r in rows}
for m in R["G"]["members"]:
    R["G/" + m["name"]] = m
check([m["name"] for m in R["G"]["members"]] == ["grad", "tri"], "group members nested, in stacking order")
check(R["G/grad"]["group"] == "G" and R["G/tri"]["group"] == "G", "member rows name their group")
kinds = {n: R[n]["kind"] for n in ("bg", "bg2", "hero", "G", "G/grad", "G/tri", "ring", "line", "txt", "seq", "marks")}
check(kinds == {"bg": "color", "bg2": "color", "hero": "image", "G": "group", "G/grad": "gradient", "G/tri": "poly", "ring": "ring",
                "line": "line", "txt": "text", "seq": "sequence", "marks": "marks"}, f"kinds {kinds}")
check(near(R["bg"]["rect"], [0, 0, 640, 360]) and near(R["hero"]["rect"], [40, 40, 200, 120]) and R["hero"]["z"] == 2
      and R["bg2"]["z"] == 1.5, f"rect / z: {R['hero']['rect']}")
check(near(R["G/tri"]["rect"], [420, 200, 140, 130]), f"aa polygon rect is the polygon bounding box {R['G/tri']['rect']}")
check(near(R["G/grad"]["rect"], [300, 40, 200, 100]) and near(R["G"]["rect"], [300, 40, 260, 290]), f"group rect = union of members {R['G']['rect']}")
check(R["hero"]["blend"] == "screen" and R["G"]["blend"] == "multiply" and R["bg"]["blend"] == "normal", "blend")
check(R["bg2"]["pixelate"] == [4, 2] and R["hero"]["soft"] == [3, 0.5], "pixelate / soft")
check("blur" in R["hero"] and R["hero"]["blur"]["frames"] == [1, 10] and R["hero"]["blur"]["values"] == [3, 8]
      and R["hero"]["blur"]["curves"] == ["linear"], f"keyed blur {R['hero']['blur']}")
o = R["hero"]["opacity"]
check(o["frames"] == [1, 10, 20] and o["values"] == [0, 1, 0.5] and o["curves"] == ["ease-in-out", [0.2, 0.9, 0.7, 0.1]],
      f"opacity keys with their curves {o}")
check(R["bg"]["opacity"] == 1 and R["G"]["opacity"]["frames"] == [1, 10] and R["G"]["opacity"]["values"] == [1, 0.5]
      and R["G"]["opacity"]["curves"] == ["step"], f"static opacity / keyed group opacity {R['G']['opacity']}")

e = R["hero"]["effects"]
check([x["id"] for x in e] == ["saturate", "hue_rotate", "blur"] and [x["stage"] for x in e] == ["shader", "shader", "comp"],
      "effect ids and stages")
check(e[0]["params"]["amount"] == {"frames": [1, 20], "values": [1.2, 2.0], "curves": ["ease-out"]}, f"keyed fx param {e[0]['params']}")
check(e[1]["params"] == {"angle": 20.0} and e[2]["params"] == {"sigma_x": 6.0, "sigma_y": 6.0}, "static fx params")
ge = R["G"]["effects"]
check([x["id"] for x in ge] == ["grayscale", "pixelate"] and ge[1]["params"] == {"cx": 4, "cy": 4}
      and ge[0]["params"]["amount"]["curves"] == ["linear"], f"group effects {ge}")
check(R["txt"]["effects"][0]["id"] == "invert", "text layer effect")

mk = R["G/grad"]["masks"]
check([m["kind"] for m in mk] == ["rect", "ellipse"] and [m["mode"] for m in mk] == ["intersect", "subtract"], f"masks and modes {mk}")
p = mk[0]["params"]
check(near([p["X"], p["Y"], p["W"], p["H"]], [310, 50, 80, 60]) and p["Feather"]["frames"] == [1, 10, 20]
      and p["Feather"]["values"] == [0, 10, 4] and p["Feather"]["curves"] == ["ease", "step"], f"rect mask params {p}")
check(R["marks"]["masks"][0]["kind"] == "marks", "marks layer: mask kind")

check(R["line"]["matte"] == {"source": "ms", "mode": "luma", "show_source": False}, f"matte {R['line'].get('matte')}")
pa = R["line"]["parallax"]
check(pa["factor"] == 0.5 and pa["center"] == [320, 180] and pa["keys"] == [[1, 0, 0, 1, "ease-in-out"], [30, 100, 0, 1.2, "linear"]],
      f"parallax {pa}")
check(R["ring"]["rig"] == {"anchor": [100, 250]}, "rig anchor")
K = {k["path"]: k for k in R["ring"]["keys"]}
check(K["rig.scale"]["frames"] == [1, 10, 20] and K["rig.scale"]["values"] == [[1, 1], [1.5, 1.5], [2, 2]]
      and K["rig.scale"]["curves"] == ["linear", "ease-out"], f"rig scale keys {K['rig.scale']}")
check(K["rig.rotation"]["frames"] == [1, 20] and near(K["rig.rotation"]["values"], [0, 45]) and K["rig.rotation"]["curves"] == ["linear"],
      f"rig rotation (clockwise degrees) {K['rig.rotation']}")
check(K["Stroke.R"]["frames"] == [1, 10] and K["Stroke.R"]["values"] == [50, 80] and K["Stroke.R"]["curves"] == ["step"],
      f"node socket keys under their input name {K.get('Stroke.R')}")
check({"rig.scale", "rig.rotation", "Stroke.R"} <= set(K), f"ring keys {sorted(K)}")
gk = {k["path"]: k for k in R["G/grad"]["keys"]}
check(gk["position"]["frames"] == [1, 10] and gk["position"]["values"] == [[300, 40], [320, 60]] and gk["position"]["curves"] == ["step"],
      f"position keys (px, key_position's own x / y) {gk['position']}")
check(R["txt"]["show"] == [[3, 5], [9, 9], [12, 12]], f"show runs {R['txt']['show']}")
t = R["txt"]["text"]
check(t["text"] == "Hi" and t["font"] == TEXT_FONT and t["size_px"] == 40 and t["engine"] == "raster", f"text props {t}")
check(R["seq"]["sequence"]["files"] == 3 and R["seq"]["sequence"]["hold"] == "loop", f"sequence {R['seq']['sequence']}")
check("show" not in R["hero"] and "matte" not in R["hero"] and "masks" not in R["hero"], "empty fields are left out")
used = {k for r in rows for k in r}
check(not (used & {"_rect"}), "no internal fields leak")

tbl = readback.describe_text(sc)
check(tbl.count("\n") == 2 + 12 - 1 and "| G/grad | gradient |" in tbl and "saturate(keyed(2)" in tbl and "mask rect" in tbl, "describe_text table")
print(tbl)
blend = OUT / "rb.blend"
core.save(blend)                                  # saved now: the easing test below resets the Blender file

# ---------------------------------------------------------------- easing read-back: named curves and tuples
print("== easing")
sc2 = core.new_scene("ease", 1, 100, width=64, height=64)
L = core.color_layer("e", (0, 0, 8, 8), "#ffffff", z=1)
CURVES = ["ease", "ease-in", "ease-out", "ease-in-out", "linear", "step", (0.2, 0.9, 0.7, 0.1), (0.1, -0.5, 0.9, 1.5),
          "cubic-bezier(0.3,0.1,0.6,0.8)"]
want = ["ease", "ease-in", "ease-out", "ease-in-out", "linear", "step", [0.2, 0.9, 0.7, 0.1], [0.1, -0.5, 0.9, 1.5],
        [0.3, 0.1, 0.6, 0.8]]
keys = [(1 + 10 * i, (i % 2) * 0.6 + 0.2 + 0.01 * i) for i in range(len(CURVES) + 1)]
anim.ease(L.opacity_socket, "default_value", keys, CURVES)


def got_curves():
    return readback.describe(sc2)[0]["opacity"]["curves"]


def same(a, b):
    return len(a) == len(b) and all((x == y) if isinstance(x, str) or isinstance(y, str) else near(x, y, 2e-3) for x, y in zip(a, b))


g = got_curves()
check(same(g, want), f"easing read back from k2d_anim_curves matches what was written {g}")
del L.material.mat.node_tree["k2d_anim_curves"]
g = got_curves()
check(same(g, want), f"... and inverted from the key handles when that property is missing {g}")
anim.ease(L.obj, "location", [(1, (0, 0, 0)), (20, (3, 0, 0)), (40, (3, -2, 0))], ["ease-in", (0.5, 0.0, 0.5, 1.0)])
pos = {k["path"]: k for k in readback.describe(sc2)[0]["keys"]}["position"]
check(same(pos["curves"], ["ease-in", [0.5, 0.0, 0.5, 1.0]]) and pos["frames"] == [1, 20, 40], f"array property curves {pos['curves']}")
del L.obj["k2d_anim_curves"]
pos = {k["path"]: k for k in readback.describe(sc2)[0]["keys"]}["position"]
check(same(pos["curves"], ["ease-in", [0.5, 0.0, 0.5, 1.0]]), "array property curves from the handles")
core.key(L.obj, "rotation_euler", (0.0, 0.0, 1.0), 5, "BEZIER")
core.key(L.obj, "rotation_euler", (0.0, 0.0, 2.0), 15, "BEZIER")
rk = {k["path"]: k for k in readback.describe(sc2)[0]["keys"]}["rotation_euler"]
check(rk["curves"] == ["bezier"], f"Blender's own automatic handles read as 'bezier' {rk['curves']}")

# ---------------------------------------------------------------- save + reopen
print("== save / reopen")
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend),
       str(HERE / "reopen.py"), "--", str(OUT / "reopen.json")]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"fresh Blender reopen exit code {r.returncode}"
      + ("" if r.returncode == 0 else "\n" + (r.stdout or "")[-900:] + (r.stderr or "")[-400:]))
if r.returncode == 0:
    again = json.loads((OUT / "reopen.json").read_text())
    check(json.dumps(again, sort_keys=True) == json.dumps(rows, sort_keys=True), "rows after save + reopen are identical")
    if again != rows:
        for a, b in zip(again, rows):
            if a != b:
                print("  differs:", a["name"], {k for k in set(a) | set(b) if a.get(k) != b.get(k)})
    check((OUT / "reopen_text.md").read_text() == tbl, "describe_text identical after reopen")

print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
