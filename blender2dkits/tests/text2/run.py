"""blender2dkits.text round 2 test: ink anchoring, per-frame body table, type-on, save / reopen.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/text2/run.py
Prints numbers, writes PNGs / the .blend to blender2dkits/tests/text2/out/, exits non-zero on failure.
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
from blender2dkits import core, text
from blender2dkits.tools.run import python_exe

# font aliases (pure python, no font file needed): "Barlow Bold" = "Barlow"; the added Chinese display aliases are not on the banned list
from blender2dkits import check as _kcheck
assert text.FONT_ALIASES["Barlow Bold"] == text.FONT_ALIASES["Barlow"] == "Barlow-Bold.ttf"
_new = ["Noto Sans SC", "OPlus Sans", "OPlus Sans Bold", "OPlus Sans Medium", "OPlus Sans Regular", "DINish Expanded", "Inter", "Inter Bold"]
assert all(n in text.FONT_ALIASES for n in _new), "new Chinese / display aliases registered"
_bad = [n for n in _new if not _kcheck.check_font_compliance([text.FONT_ALIASES[n]])["ok"]]
assert not _bad, f"aliases that hit the banned-font list: {_bad}"
_found = [n for n in _new if any(os.path.isfile(os.path.join(d, text.FONT_ALIASES[n])) for d in text._font_dirs())]
print(f"PASS font aliases: Barlow Bold = Barlow; {len(_new)} display aliases registered, none on the banned list; installed here: {_found}")
if "Noto Sans SC" in _found:
    assert os.path.basename(text.resolve_font("Noto Sans SC")["path"]) == "NotoSansSC-VF.ttf"
    print("PASS resolve_font('Noto Sans SC') finds NotoSansSC-VF.ttf")
else:
    print("INFO resolve_font('Noto Sans SC') not exercised: the file is not in this machine's font folders")

_MISS = text.missing_requirements(["Barlow", "Times New Roman", "Microsoft YaHei", "IBM Plex Mono"])
if _MISS:
    print("RESULT: SKIPPED (missing: " + ", ".join(_MISS) + "; fonts are not bundled, see docs/install.md)")
    sys.exit(0)

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
text.set_raster_dir(OUT / "raster")
W, H = 900, 520
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def scene(frames=1, name="t"):
    sc = core.new_scene(name, 1, frames, W, H)
    core.color_layer("bg", (0, 0, W, H), "#000000", z=1)
    return sc


def render(sc, frames, sub):
    """-> {frame: float array (H, W) of the red channel (0..255)}; the text is white on black."""
    paths = core.render(sc, frames, OUT / sub)
    return {f: core._pixels(p)[:, :, 0] for f, p in zip(frames, paths)}


def plane_rect(obj, pad=3):
    xs = [obj.location.x + v.co.x for v in obj.data.vertices]
    ys = [-(obj.location.y + v.co.y) for v in obj.data.vertices]
    return (int(round(min(xs) / .01)) - pad, int(round(min(ys) / .01)) - pad,
            int(round(max(xs) / .01)) + pad, int(round(max(ys) / .01)) + pad)


def measured_ref(img, rect, anchor):
    """Rendered ink box (text.ink_box on the crop) -> the anchor's reference point in output px."""
    x0, y0, x1, y1 = rect
    x0, y0 = max(x0, 0), max(y0, 0)
    b = text.ink_box(img[y0:y1, x0:x1])
    l, t, r, bt = b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0
    _, h, v = text.parse_anchor(anchor)
    return ({"l": l, "c": (l + r) / 2, "r": r}[h], {"t": t, "m": (t + bt) / 2, "b": bt}[v])


# ------------------------------------------------------------------------------------------ 1. ink anchoring
print("== ink anchoring")
ink_cases = [
    # name, text, font, size, x, y, anchor, extra
    ("barlow", "Hello GEMINI 0123", "Barlow", 40, 200.37, 60.81, "ink-center", {}),
    ("times", "Typography jgq", "Times New Roman", 36, 640.62, 70.25, "ink-center", {}),
    ("yahei", "喵喵喵，喵喵喵", "Microsoft YaHei", 44, 200.5, 160.0, "ink-center", {}),
    ("yahei2", "喵喵喵，喵喵喵", "Microsoft YaHei", 44, 600.13, 160.9, "ink-center", {}),
    ("multi", "LINE ONE\nline two", "Barlow", 34, 200.7, 270.3, "ink-center", {"align": "center"}),
    ("left", "Left edge Q", "Barlow", 30, 400.3, 260.7, "ink-left", {}),
    ("topleft", "Top left Typo", "Times New Roman", 32, 640.2, 250.4, "ink-top-left", {}),
    ("botright", "Bottom right gy", "Barlow", 30, 300.0, 400.0, "ink-bottom-right", {}),
    ("mono", "x1 y2 {}", "IBM Plex Mono", 28, 620.45, 340.55, "ink-top-center", {"tracking": 2}),
    ("curve", "ON A CURVE", "Barlow", 26, 750.0, 450.0, "ink-center", {"curve": text.arc_curve(0, 60, 60, 215, 325)}),
]
sc = scene(1, "ink")
layers = {}
for name, s, font, size, x, y, anc, extra in ink_cases:
    layers[name] = text.text_layer(name, s, font, size, x=x, y=y, color="#ffffff", z=5, anchor=anc, **extra)
img = render(sc, [1], "ink")[1]
tol = 0.5
worst = 0.0


def ink_errors(img, tag):
    global worst
    res = {}
    for name, s, font, size, x, y, anc, extra in ink_cases:
        o = layers[name]
        x, y = o.location.x / .01, -o.location.y / .01       # follows the object (may have been edited)
        ref = measured_ref(img, plane_rect(o), anc)
        e = (ref[0] - x, ref[1] - y)
        res[name] = e
        ok = abs(e[0]) <= tol and abs(e[1]) <= tol
        worst = max(worst, abs(e[0]), abs(e[1]))
        check(ok, f"{tag} {name:8s} {anc:17s} target ({x:.2f}, {y:.2f}) rendered ref ({ref[0]:.3f}, {ref[1]:.3f}) "
                  f"err ({e[0]:+.3f}, {e[1]:+.3f}) px <= {tol}")
    return res


e0 = ink_errors(img, "render:")
# the sharp edge sanity: three required fonts really are in the set
check({"barlow", "times", "yahei"} <= set(layers), "Barlow, Times New Roman, Microsoft YaHei (incl. the cat string) covered")

# refresh_all: nothing changes (cached), then the same pixels
changed = text.refresh_all(sc)
img2 = render(sc, [1], "ink_refresh")[1]
check(not changed and np.array_equal(img, img2), f"refresh_all keeps the layers: rebuilt {len(changed)}, pixel diff "
      f"{np.abs(img - img2).max():.0f}")
e1 = ink_errors(img2, "after refresh_all:")

# edit through properties (text, size, position) then refresh_all: still centred on the (new) point
layers["barlow"]["k2d_text_text"] = "Edited text 77"
layers["barlow"]["k2d_text_size_px"] = 52.0
layers["barlow"]["k2d_text_x"] = 210.61
layers["barlow"]["k2d_text_y"] = 58.19
layers["yahei"]["k2d_text_text"] = "喵喵喵"
ch = text.refresh_all(sc)
img3 = render(sc, [1], "ink_edit")[1]
check(len(ch) == 2, f"two edited layers rebuilt ({len(ch)})")
e2 = ink_errors(img3, "after edit+refresh_all:")
print(f"ink anchor worst error over all checks: {worst:.3f} px (limit {tol})")
# recorded meta agrees with the rendering
ib = text.ink_bounds(layers["multi"])
r = measured_ref(img3, plane_rect(layers["multi"]), "ink-top-left")
check(abs(ib[0] - r[0]) < 0.02 and abs(ib[1] - r[1]) < 0.02,
      f"ink_bounds() = rendered ink box: ({ib[0]:.3f}, {ib[1]:.3f}) vs ({r[0]:.3f}, {r[1]:.3f})")

# native engine: ink anchor from the evaluated outlines
sc = scene(1, "ink_native")
nat = text.text_layer("nat", "Native ink", "Barlow", 48, x=300.0, y=200.0, anchor="ink-center", engine="native", z=5)
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
ev = nat.evaluated_get(dg)
me = ev.to_mesh()
xs = [v.co.x for v in me.vertices]
ys = [v.co.y for v in me.vertices]
ev.to_mesh_clear()
cxn, cyn = (min(xs) + max(xs)) / 2 / .01 + nat.location.x / .01, -((min(ys) + max(ys)) / 2 / .01) - nat.location.y / .01 * 1
# object location is (300, -200) BU/100; the glyph bbox centre in world px:
wx = (nat.location.x + (min(xs) + max(xs)) / 2) / .01
wy = -(nat.location.y + (min(ys) + max(ys)) / 2) / .01
check(abs(wx - 300) < 0.05 and abs(wy - 200) < 0.05, f"native ink-center: outline bbox centre ({wx:.3f}, {wy:.3f}) vs (300, 200)")

# ------------------------------------------------------------------------------------------ 2. body table
print("== body table")
STR = ["aB3", "{x}", "0xFF", "if(i<n)", "喵喵", "WWW", "m", "7_?"]    # 8 distinct strings (frame 1 = base text)
BODY = {2: STR[1], 3: STR[2], 4: STR[3], 5: STR[4], 6: STR[5], 7: STR[6], 8: STR[7]}
FR = list(range(1, 9)) + [9, 10]
sc = scene(10, "body")
body = text.text_layer("code", STR[0], "IBM Plex Mono", 40, x=100, y=120, color="#ffffff", z=5, body=BODY)
texts_objs = [o for o in bpy.data.objects if o.get("k2d_kind") == "text"]
check(len(texts_objs) == 1 and body.type == "MESH", f"one object for the whole table ({len(texts_objs)} text object, "
      f"{len(body.data.vertices)} vertices)")
tex_nodes = [n for n in body.data.materials[0].node_tree.nodes if n.bl_idname == "ShaderNodeTexImage" and n.image]
check(len(tex_nodes) == 1, f"one texture slot used (atlas) - {len(tex_nodes)} image texture node with an image")
imgs = render(sc, FR, "body")
shown = {f: STR[0] for f in range(1, 2)}
want = {}
for f in FR:
    k = max([0] + [kf for kf in BODY if kf <= f])
    want[f] = BODY[k] if k else STR[0]
ref_imgs = {}
for s in STR:
    scene(1, "ref")
    text.text_layer("code", s, "IBM Plex Mono", 40, x=100, y=120, color="#ffffff", z=5)
    ref_imgs[s] = render(bpy.context.scene, [1], "bodyref")[1]
worst_b = 0
for f in FR:
    d = np.abs(imgs[f] - ref_imgs[want[f]]).max()
    worst_b = max(worst_b, d)
    others = [s for s in STR if s != want[f]]
    dm = min(np.abs(imgs[f] - ref_imgs[s]).max() for s in others)
    check(d == 0 and dm > 0, f"body frame {f:2d} shows {want[f]!r:10}: max pixel diff to its own single render {d:.0f}, "
          f"closest other string differs by {dm:.0f}")
print(f"body table worst pixel difference: {worst_b:.0f} levels over {len(FR)} frames, {len(STR)} strings")

# ---- 2b. body + ink anchor, and a big table (one-character code cells, ~100 distinct strings)
print("== body table with ink anchor, ~100 strings")
import random
random.seed(7)
CH = [chr(c) for c in range(33, 127)] + list("喵猫")
BIG = [CH[i % len(CH)] + (CH[(i * 7 + 1) % len(CH)] if i % 3 == 0 else "") for i in range(130)]
BIG = list(dict.fromkeys(BIG))
bt = {i + 1: BIG[i] for i in range(1, len(BIG))}      # frame f shows BIG[f-1]; base text BIG[0] on frame 1
sc = scene(len(BIG) + 1, "big")
big = text.text_layer("cell", BIG[0], "Times New Roman", 30, x=300.37, y=200.81, color="#ffffff", z=5, body=bt,
                      anchor="ink-center")
check(len([o for o in bpy.data.objects if o.get("k2d_kind") == "text"]) == 1, f"{len(BIG)} distinct strings, one object")
meta = json.loads(next((OUT / "raster").glob("cell_*.json")).read_text())
print(f"atlas: {meta['cols']} x {meta['rows']} cells of {meta['cw']} x {meta['ch']} px = {meta['cols'] * meta['cw']} x "
      f"{meta['rows'] * meta['ch']} px, {meta['n']} strings")
check(meta["n"] == len(BIG) and meta["cols"] * meta["cw"] <= text.ATLAS_MAX and meta["rows"] * meta["ch"] <= text.ATLAS_MAX,
      "atlas inside the texture limit")
picks = [1, 2, 3, 50, 77, len(BIG)]
bimgs = render(sc, picks, "big")
worst_c, worst_e = 0, 0
for f in picks:
    s = BIG[f - 1]
    scene(1, "ref")
    r = text.text_layer("cell", s, "Times New Roman", 30, x=300.37, y=200.81, color="#ffffff", z=5, anchor="ink-center")
    ri = render(bpy.context.scene, [1], "bigref")[1]
    d = np.abs(bimgs[f] - ri).max()
    ref = measured_ref(ri, plane_rect(r), "ink-center")
    e = max(abs(ref[0] - 300.37), abs(ref[1] - 200.81))
    worst_c, worst_e = max(worst_c, d), max(worst_e, e)
    check(d == 0 and e <= 0.5, f"big table frame {f:3d} {s!r}: diff to the single render {d:.0f}, ink centre error {e:.3f} px")
print(f"big table: worst pixel diff {worst_c:.0f}, worst ink-centre error {worst_e:.3f} px")

# ------------------------------------------------------------------------------------------ 3. type-on
print("== type-on")
sc = scene(10, "typing")
T1 = "const a=0x7F; // go"
T2 = "ALPHA\nBETA7 q"
l1 = text.text_layer("t1", T1, "IBM Plex Mono", 30, x=60, y=110, color="#ffffff", z=5, tracking=1)
l2 = text.text_layer("t2", T2, "Barlow", 44, x=120.4, y=250.6, color="#ffffff", z=6, anchor="ink-top-left")
tab1 = text.type_on(l1, 1, 2.0)
tab2 = text.type_on(l2, 1, 1.5)
check(len([o for o in bpy.data.objects if o.get("k2d_kind") == "text"]) == 2, "one object per typed string")
print("type_on tables:", tab1, tab2)
imgs = render(sc, list(range(1, 11)), "typing")
b1, b2 = text.glyph_boxes(l1), text.glyph_boxes(l2)


def masked(full, boxes, n, rect):
    """Full render restricted to the pixels owned by the first n glyph boxes (documented ownership rule)."""
    x0, y0, x1, y1 = rect
    out = np.zeros_like(full)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    xc, yc = xs + 0.5, ys + 0.5
    # per-line: the boxes of that line, pixel -> nearest box by x (outside the line: first / last box)
    lines = {}
    for i, ch, bx0, bx1, by0, by1 in boxes:
        lines.setdefault((by0, by1), []).append((i, bx0, bx1))
    idx = np.zeros(xs.shape, int)
    for (by0, by1), bl in lines.items():
        sel = (yc >= by0) & (yc < by1)
        starts = np.array([b[1] for b in bl])
        ids = np.array([b[0] for b in bl])
        k = np.clip(np.searchsorted(starts, xc, side="right") - 1, 0, len(bl) - 1)
        idx[sel] = ids[k][sel]
    keep = idx <= n
    out[y0:y1, x0:x1] = np.where(keep, full[y0:y1, x0:x1], 0)
    return out


worst_t = 0
for lay, boxes, tab, tag in ((l1, b1, tab1, "t1"), (l2, b2, tab2, "t2")):
    rect = plane_rect(lay, 2)
    rect = (max(rect[0], 0), max(rect[1], 0), min(rect[2], W), min(rect[3], H))
    N = len(lay["k2d_text_text"])
    full = imgs[10]
    for f in range(1, 11):
        n = tab.get(max([k for k in tab if k <= f]), 0) if f >= min(tab) else 0
        exp = masked(full, boxes, n, rect)
        got = np.zeros_like(full)
        got[rect[1]:rect[3], rect[0]:rect[2]] = imgs[f][rect[1]:rect[3], rect[0]:rect[2]]
        d = np.abs(got - exp).max()
        worst_t = max(worst_t, d)
        ink_px = (got > 0).sum()
        check(d <= 1 and (n == 0 or ink_px > 0), f"type-on {tag} frame {f:2d}: {n:2d}/{N} chars, max diff to masked full "
              f"render {d:.0f} (<= 1), {ink_px} lit px")
print(f"type-on worst difference: {worst_t:.0f} levels")
# glyph positions do not move: ink of the first k glyphs is identical in every later frame where they are shown
boxes = b1
k_prev = None
a, b = imgs[2], imgs[6]
n_a, n_b = tab1[2], tab1[6]
x_cut = [bx1 for i, ch, bx0, bx1, y0, y1 in boxes if i == n_a][0]
cut = int(np.floor(x_cut - 0.5))
rect1 = plane_rect(l1, 2)
reg = (slice(max(rect1[1], 0), rect1[3]), slice(max(rect1[0], 0), max(cut, 0)))
check(np.abs(a[reg] - b[reg]).max() <= 0 and (a[reg] > 0).any(),
      f"glyph positions fixed: first {n_a} chars identical in frames 2 and 6 (diff {np.abs(a[reg] - b[reg]).max():.0f})")

# ------------------------------------------------------------------------------------------ 4. save, reopen
print("== save / reopen")
sc = scene(10, "persist")
text.set_raster_dir(OUT / "raster")
pb = text.text_layer("body", STR[0], "IBM Plex Mono", 40, x=100.5, y=120, color="#ffffff", z=5, body=BODY, anchor="ink-center")
pt = text.text_layer("typed", T1, "IBM Plex Mono", 30, x=60, y=260, color="#ffffff", z=6, tracking=1)
text.type_on(pt, 2, 2.0)
orig = render(sc, [3, 7], "persist")
blend = OUT / "persist.blend"
core.save(blend)
RE = OUT / "persist_reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend), str(HERE / "reopen.py"), "--", str(RE), "3", "7"]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"fresh Blender reopen+render exit code {r.returncode}"
      + ("" if r.returncode == 0 else "\n" + (r.stdout or "")[-900:] + (r.stderr or "")[-400:]))
if r.returncode == 0:
    for f in (3, 7):
        again = core._pixels(RE / f"F{f:04d}.png")[:, :, 0]
        d = np.abs(again - orig[f]).max()
        check(d == 0 and orig[f].max() > 0, f"reopened frame {f} identical to the original render (max diff {d:.0f})")
rel_bad = [i.filepath for i in bpy.data.images if i.source in ("FILE", "SEQUENCE") and i.filepath
           and not i.filepath.startswith("//")]
check(not rel_bad, f"all image paths relative in the saved file {rel_bad}")

print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
