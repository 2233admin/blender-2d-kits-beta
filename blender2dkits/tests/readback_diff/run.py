"""readback.diff / diff_text / to_script test: exact diffs of a hand-tuned copy, identical scenes, script round trip, TODO comments.

Run from the repo:  python tools/run.py tests/readback_diff/run.py
No rendering. The .blend comparisons start background Blenders (one per .blend path).
"""
import json
import os
import shutil
import struct
import sys
import zlib
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import anim, core, fx, mask, readback

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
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


img = np.zeros((16, 16, 4), np.uint8)
img[..., 0], img[..., 1], img[..., 3] = np.arange(16)[None, :] * 16, np.arange(16)[:, None] * 16, 255
write_png(OUT / "hero.png", img)


def keys(changes):
    return sorted((c["layer"], c["path"]) for c in changes)


# ---------------------------------------------------------------- the scene (every part is in the to_script subset)
def build():
    sc = core.new_scene("rt", 1, 30, width=640, height=360)
    core.color_layer("bg", (0, 0, 640, 360), "#112233", z=1)
    bg2 = core.color_layer("bg2", (10, 10, 100, 60), "#334455", z=1.5, blend="multiply", pixelate=(4, 2), blur=(2, 3),
                           soft=(3, 0.5), opacity=0.7)
    anim.ease(bg2.opacity_socket, "default_value", [(1, 0.0), (10, 1.0), (20, 0.5)], ["ease", "linear"])
    hero = core.image_layer("hero", OUT / "hero.png", (40, 40, 200, 120), z=2, blend="screen", opacity=0.8,
                            effects=[fx.saturate(1.2), fx.hue_rotate(20), fx.blur(6)])
    fx.of(hero)[0].ease("amount", [(1, 1.2), (20, 2.0)], ["ease-out"])
    core.key_blur(hero, 3, 1, "LINEAR")
    core.key_blur(hero, 8, 10, "LINEAR")
    ms = core.color_layer("ms", (500, 20, 100, 100), "#ffffff", z=2.5)
    core.matte(hero, ms, "luma")
    mk = core.color_layer("mk", (300, 40, 200, 100), "#ff0000", z=3)
    m1 = mask.add_mask(mk, "rect", rect=(310, 50, 80, 60), feather=2)
    mask.add_mask(mk, "ellipse", mode="subtract", rect=(330, 60, 40, 40))
    m3 = mask.add_mask(mk, "gradient", p1=(300, 40), p2=(500, 40), opacity=0.9)
    m3.key("Feather", 0, 1, curve="ease")
    m3.key("Feather", 10, 10, curve="step")
    m3.key("Feather", 4, 20)
    core.key_position(mk, 300, 40, 1)
    core.key_position(mk, 320, 60, 10)
    core.key_position(mk, 340, 70, 20)
    box = core.color_layer("box", (420, 200, 140, 130), "#00ff88", z=4)
    G = core.group("G", [mk, box], blend="multiply", opacity=0.9, effects=[fx.grayscale(0.5), fx.pixelate(4)])
    core.key_opacity(G, 1.0, 1)
    core.key_opacity(G, 0.5, 10, "LINEAR")
    fx.of(G)[0].key("amount", 0.0, 1, curve="linear")
    fx.of(G)[0].key("amount", 0.5, 8)
    rg = core.color_layer("rg", (100, 200, 60, 40), "#ffcc00", z=5)
    anim.key_scale(rg, 1, 1, 1, anchor=(130, 220))
    anim.key_scale(rg, 1.5, 1.5, 10, curve="ease-out")
    anim.key_scale(rg, 2, 2, 20)
    anim.key_rotation(rg, 0, 1)
    anim.key_rotation(rg, 45, 20, curve="ease-in-out")
    mv = core.color_layer("mover", (50, 300, 40, 40), "#ffffff", z=6)
    ox, oy = mv.obj["k2d_origin"]
    anim.ease(mv.obj, "location", [(1, ((50 + ox) * core.S, -(300 + oy) * core.S, mv.obj.location.z)),
                                   (15, ((200 + ox) * core.S, -(310 + oy) * core.S, mv.obj.location.z)),
                                   (30, ((100 + ox) * core.S, -(250 + oy) * core.S, mv.obj.location.z))],
              ["ease-in-out", (0.2, 0.9, 0.7, 0.1)])
    blink = core.color_layer("blink", (500, 200, 30, 30), "#ff00ff", z=7)
    core.show(blink, [(3, 5), 9, 12], sc)
    par = core.color_layer("par", (400, 300, 30, 30), "#00ffff", z=8)
    anim.parallax([(par, 0.5)], [(1, 0, 0, 1, "ease-in-out"), (30, 100, 0, 1.2)])
    core.color_layer("doomed", (5, 5, 20, 20), "#ffffff", z=9)
    return sc, dict(hero=hero, mk=mk, m1=m1, bg2=bg2, doomed=bpy.data.objects["doomed"])


sc, H = build()
rowsA = readback.describe(sc)
check(len(rowsA) == 10 and any("members" in r for r in rowsA), f"scene built: {[r['name'] for r in rowsA]}")
a_blend = OUT / "a.blend"
core.save(a_blend)
script = readback.to_script(sc)                       # taken before anything is modified
(OUT / "rebuild.py").write_text(script, encoding="utf-8")

# ---------------------------------------------------------------- identical scenes
check(readback.diff(rowsA, rowsA) == [], "diff of identical rows is empty")
check(readback.diff(sc, sc) == [], "diff of a scene with itself is empty")
check(readback.diff(json.dumps(rowsA), rowsA) == [], "diff takes JSON text")
(OUT / "a.json").write_text(json.dumps(rowsA))
check(readback.diff(OUT / "a.json", sc) == [], "diff takes a .json path")
check(readback.diff(a_blend, sc) == [], "diff of the saved .blend (background Blender) against the live scene is empty")
check(readback.diff_text(rowsA, rowsA) == "(no differences)", "diff_text of nothing")

# ---------------------------------------------------------------- hand-tuned copy
H["hero"].opacity_socket.default_value = 0.5                                   # opacity
hp = fx.of(H["hero"])[1].prop("angle")
H["hero"].obj[hp] = 35.0                                                       # an fx parameter
H["m1"].socket("Feather").default_value = 5.0                                  # a mask feather (inside a group)
core.key_blur(H["hero"], 5, 5, "LINEAR")                                       # a key added
anim.ease(H["bg2"].opacity_socket, "default_value", [(1, 0.0), (10, 1.0), (20, 0.5)], ["ease-in", "linear"])   # a curve
core.key_position(H["mk"], 360, 75, 20)                                        # a key value (3rd position key)
core.color_layer("extra", (60, 60, 10, 10), "#abcdef", z=10)                   # a layer added
bpy.data.objects.remove(H["doomed"])                                           # a layer removed
b_blend = OUT / "b.blend"
core.save(b_blend)
expect = sorted([("hero", "opacity"), ("hero", "effects[1].params.angle"), ("mk", "masks[0].params.Feather"),
                 ("hero", "blur"), ("bg2", "opacity.curves[0]"), ("mk", "keys[position].values[2]"), ("extra", ""), ("doomed", "")])
d = readback.diff(rowsA, sc)
check(keys(d) == expect, f"diff finds exactly the 8 edits: {keys(d)}")
by = {(c["layer"], c["path"]): c for c in d}
check(by[("hero", "opacity")]["before"] == 0.8 and by[("hero", "opacity")]["after"] == 0.5, "opacity before / after")
c = by[("hero", "effects[1].params.angle")]
check((c["before"], c["after"]) == (20.0, 35.0), f"fx param {c['before']} -> {c['after']}")
c = by[("mk", "masks[0].params.Feather")]
check((c["before"], c["after"]) == (2.0, 5.0), "mask feather")
c = by[("hero", "blur")]
check(c["before"]["frames"] == [1, 10] and c["after"]["frames"] == [1, 5, 10] and "5" in c["note"], f"key added: {c['note']}")
c = by[("bg2", "opacity.curves[0]")]
check((c["before"], c["after"]) == ("ease", "ease-in"), f"curve {c['before']} -> {c['after']}")
c = by[("mk", "keys[position].values[2]")]
check(c["before"] == [340, 70] and c["after"] == [360, 75], f"key value {c['before']} -> {c['after']}")
check(by[("extra", "")]["op"] == "added" and by[("extra", "")]["after"]["kind"] == "color", "added layer")
check(by[("doomed", "")]["op"] == "removed" and by[("doomed", "")]["before"]["kind"] == "color", "removed layer")
check(all(c["op"] == "changed" for k, c in by.items() if k[1]), "field changes have op 'changed'")
json.dumps(d)
d2 = readback.diff(a_blend, b_blend)
check(keys(d2) == expect, "diff(a.blend, b.blend) (two background Blenders) finds the same edits")
check(json.dumps(d2, sort_keys=True) == json.dumps(d, sort_keys=True), "... with identical before / after values")
d3 = readback.diff(a_blend)
check(keys(d3) == expect, "diff(a.blend) compares with the current scene")
txt = readback.diff_text(rowsA, sc)
check(txt.count("\n") == 1 + len(expect) and "effects[1].params.angle | 20 | 35" in txt and "(added layer)" in txt
      and "(removed layer)" in txt and "keys[position].values[2] | [340,70] | [360,75]" in txt, "diff_text table")
print(txt)
check(readback.diff_text(d) == txt, "diff_text accepts the change list")

# a moved group member moves nothing else
core.key_position(H["mk"], 300, 40, 1)
check(readback.diff(rowsA, sc) != [], "still different (sanity)")

# ---------------------------------------------------------------- to_script round trip (the script was taken from scene A)
check("# TODO" not in script, "no TODO in the script of a fully supported scene")
ex_before = readback._scene_extras(bpy.context.scene)
ns = {}
exec(compile(script, "rebuild.py", "exec"), ns)       # resets Blender (core.new_scene) and rebuilds scene A
rowsC = readback.describe(bpy.context.scene)
dd = readback.diff(rowsA, rowsC)
check(dd == [], f"script rebuilt from the scene: describe rows match {readback.diff_text(dd)[:600] if dd else ''}")
check(json.dumps(rowsC, sort_keys=True) == json.dumps(rowsA, sort_keys=True), "... and are identical as JSON")
ex_after = readback._scene_extras(bpy.context.scene)
common = [n for n in ex_after if n in ex_before]
check(len(common) >= 10 and all(ex_before[n] == ex_after[n] for n in common),
      f"colours and the image path come back from the scene ({len(common)} layers)")
for part in ("core.color_layer", "core.image_layer", "core.group", "mask.add_mask", "anim.ease", "anim.key_scale", "anim.key_rotation",
             "anim.parallax", "core.matte", "core.show", "fx.of(", "core.key_blur", "core.key_position", "core.key_opacity"):
    check(part in script, f"script uses {part}")

# the same from rows only: colours and the image path become placeholders (marked TODO), the rows still match
script2 = readback.to_script(rowsA)
check("# TODO: color (not in the rows)" in script2 and "# TODO: image path" in script2 and "# TODO: name, frame range" in script2,
      "rows-only script marks colour, image path and scene setup as TODO")
exec(compile(script2, "rebuild2.py", "exec"), {})
rowsD = readback.describe(bpy.context.scene)
check(readback.diff(rowsA, rowsD) == [], "rows-only script: describe rows match too")

# ---------------------------------------------------------------- unsupported parts -> TODO comments
sc = core.new_scene("un", 1, 20, width=320, height=180)
core.color_layer("ok", (0, 0, 100, 50), "#445566", z=1, opacity=0.6)
core.ring_layer("ring", 100, 100, 40, 6, "#ffcc00", z=2)
core.gradient_layer("grad", (10, 10, 100, 60), [(0, "#ff0000", 1), (1, "#0000ff", 1)], (10, 10, 110, 10), z=3)
core.poly_layer("tri", [(200, 100), (260, 120), (230, 170)], "#00ff88", z=4)
pm = core.color_layer("pm", (150, 10, 100, 100), "#ffffff", z=5)
mask.add_mask(pm, "polygon", points=[(150, 10), (250, 20), (200, 110)])
mask.add_mask(pm, "rect", rect=(160, 20, 50, 50))
core.key(pm.obj, "rotation_euler", (0.0, 0.0, 1.0), 5, "BEZIER")
core.key(pm.obj, "rotation_euler", (0.0, 0.0, 2.0), 15, "BEZIER")
core.group("only_ring", [core.ring_layer("ring2", 50, 50, 10, 2, "#ffffff", z=6)], z=6)
rowsU = readback.describe(sc)
su = readback.to_script(sc)
(OUT / "unsupported.py").write_text(su, encoding="utf-8")
todo = [ln for ln in su.splitlines() if ln.startswith("# TODO")]
print("\n".join(todo))
check(any("layer 'ring'" in t and "kind ring" in t and "no public setter" not in t and '"rect"' in t for t in todo), "TODO for the ring layer carries its row")
check(any("layer 'grad'" in t for t in todo) and any("layer 'tri'" in t for t in todo), "TODO for the gradient and poly layers")
check(any("masks[0] (polygon)" in t for t in todo), "TODO for the polygon mask")
check(any(t.startswith("# TODO: pm.keys[rotation_euler]") and "no public setter" in t for t in todo), "TODO for a raw Blender key, with (no public setter)")
check(any("group 'only_ring'" in t for t in todo), "TODO for a group with no rebuildable member")
check(not any("core.ring_layer" in ln or "core.gradient_layer" in ln or "core.poly_layer" in ln for ln in su.splitlines()), "nothing is guessed for unsupported layers")
check("core.color_layer('ok'" in su and "core.color_layer('pm'" in su and "mask.add_mask(pm, 'rect'" in su, "supported layers and masks are still emitted")
check("# TODO: color" not in su, "scene source: colours read from the scene, no colour TODO")
exec(compile(su, "unsupported.py", "exec"), {})
back = {r["name"]: r for r in readback.describe(bpy.context.scene)}
want = {r["name"]: r for r in rowsU if r["name"] in ("ok", "pm")}
check(set(back) == {"ok", "pm"}, f"only the supported layers come back {sorted(back)}")
dd = readback.diff([want["ok"]], [back["ok"]])
check(dd == [], "the supported layer 'ok' comes back identical")
dd = readback.diff([want["pm"]], [back["pm"]])
paths = {c["path"].split(".")[0].split("[")[0] for c in dd}
check(paths == {"keys", "masks"} and not any(c["path"].startswith(("opacity", "blend", "rect")) for c in dd),
      f"'pm' differs only in what was marked TODO (the raw key, the skipped polygon mask) {keys(dd)}")
try:
    readback.to_script(rowsA, style="json")
    check(False, "unknown style raises")
except ValueError:
    check(True, "unknown style raises ValueError")

print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
