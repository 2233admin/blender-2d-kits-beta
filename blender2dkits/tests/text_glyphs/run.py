"""blender2dkits.text per-glyph layers test: glyph_layers (char / word / line), key_glyphs stagger, text stroke.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/text_glyphs/run.py
Prints PASS / FAIL lines and numbers, writes PNGs / the .blend to blender2dkits/tests/text_glyphs/out/, exits 1 on failure.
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
from blender2dkits import anim, core, readback, text
from blender2dkits.tools.run import python_exe

_MISS = text.missing_requirements(["Barlow", "Times New Roman", "Microsoft YaHei", "IBM Plex Mono"])
if _MISS:
    print("RESULT: SKIPPED (missing: " + ", ".join(_MISS) + "; fonts are not bundled, see docs/install.md)")
    sys.exit(0)

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
text.set_raster_dir(OUT / "raster")
W, H, DY = 900, 400, 200
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def scene(name, frames=1):
    sc = core.new_scene(name, 1, frames, W, H)
    core.color_layer("bg", (0, 0, W, H), "#000000", z=1)
    return sc


def render(sc, frames, sub, chan=None):
    paths = core.render(sc, frames, OUT / sub)
    out = {f: core.pixels(p) for f, p in zip(frames, paths)}
    return {f: (a if chan is None else a[:, :, chan]) for f, a in out.items()}


# ------------------------------------------------------------------------------ 1. glyphs composite = text_layer
# The same text twice in one frame: text_layer at (x, y), glyph_layers at (x, y + DY) (whole-pixel offset, so both are
# rasterised at the same sub-pixel phase). Positions are exact (kerning + tracking from the font tables); what is left
# is librsvg/cairo rasterising a glyph alone vs inside a run (a few levels on some edge pixels) and, where the ink of two
# neighbours overlaps (kerned AV, negative tracking), OVER compositing of the two layers instead of one coverage sum.
print("== composite of the glyph layers vs the text_layer")
CASES = [
    # name, text, font, size, x, y, kwargs, (max-diff limit, mean limit)
    ("barlow", "AVATAR Wy To. Kerning", "Barlow", 40, 30.37, 70.6, {}, (12, 0.15)),
    ("times", "Typography, Wavy To", "Times New Roman", 40, 30.5, 70.0, {}, (12, 0.15)),
    ("times_av", "AVATAR AWAY", "Times New Roman", 40, 30.5, 70.0, {}, (40, 0.15)),         # overlapping kerned ink
    ("yahei", "喵喵喵，喵喵喵 AV", "Microsoft YaHei", 40, 30.2, 70.3, {}, (12, 0.6)),
    ("track_c", "TRACK Ty\nline two", "Barlow", 34, 450.3, 60.0, {"tracking": 3, "align": "center"}, (12, 0.15)),
    ("right_neg", "Right AWAY", "Times New Roman", 36, 800.0, 80.0, {"align": "right", "tracking": -1}, (40, 0.25)),
    ("ink", "Ink Wave", "Barlow", 44, 400.43, 80.77, {"anchor": "ink-center"}, (12, 0.15)),
    ("mono", "x1 y2 {}", "IBM Plex Mono", 32, 620.45, 140.55, {"tracking": 2, "anchor": "ink-top-left"}, (12, 0.15)),
    ("word", "word split AV To", "Barlow", 40, 30.0, 150.0, {"split": "word", "tracking": 2}, (12, 0.15)),
    ("line", "first line\n  second Line", "Barlow", 30, 450.0, 120.0, {"split": "line", "align": "right"}, (12, 0.15)),
    ("stroke", "Stroke Ok", "Barlow", 48, 30.6, 80.2, {"stroke": (3, "#ff3366"), "paint_order": "stroke"}, (40, 0.15)),
]
for nm, s, font, size, x, y, kw, (lim, lim_mean) in CASES:
    sc = scene(nm)
    tkw = {k: v for k, v in kw.items() if k != "split"}
    text.text_layer(nm + "_line", s, font, size, x=x, y=y, z=5, **tkw)
    g = text.glyph_layers(nm + "_gl", s, font, size, x=x, y=y + DY, z=5, **kw)
    img = render(sc, [1], nm)[1]
    top, bot = img[:DY], img[DY:2 * DY]
    d = np.abs(top - bot)
    ink = (top.max(axis=2) > 0) | (bot.max(axis=2) > 0)
    ys, xs = np.nonzero(ink)
    box = d[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    vis = sum(1 for c in s if not c.isspace()) if kw.get("split", "char") == "char" else len(g)
    sa, sb = top.sum(), bot.sum()
    print(f"   {nm}: {len(g)} layers, max {d.max():.0f}, mean over the text box {box.mean():.3f}, "
          f"pixels > 2: {(d > 2).sum()} of {ink.sum()}, ink sum ratio {sb / sa:.5f}")
    check(len(g) == vis and abs(sb / sa - 1) < 0.002 and box.mean() < lim_mean and d.max() <= lim,
          f"{nm}: {len(g)} pieces composite like the text_layer (max {d.max():.0f} <= {lim}, mean {box.mean():.3f} < {lim_mean}, "
          f"ink sum within 0.2 %)")

# positions are the line's own positions: shifting one glyph by 0.05 px makes the match clearly worse
print("== kerned positions")
fnt = text.resolve_font("Barlow")
xs_k, wid = text.pen_positions(fnt, "AV", 100)
xs_n, wid_n = text.pen_positions(fnt, "AH", 100)
ft = text._FontTables.get(fnt["path"])
adv_a = ft.advance(ft.gid("A")) * 100 / ft.upem
print(f"   Barlow 100 px: 'AV' V at {xs_k[1]:.2f} px, 'AH' H at {xs_n[1]:.2f} px, advance of A {adv_a:.2f} px")
check(abs(xs_n[1] - adv_a) < 1e-9 and xs_k[1] < adv_a - 1, "GPOS pair kerning read (AV tighter than A's advance, AH not kerned)")
fnt_t = text.resolve_font("Times New Roman")
xs_t, _ = text.pen_positions(fnt_t, "AV", 100)
ft_t = text._FontTables.get(fnt_t["path"])
check(xs_t[1] < ft_t.advance(ft_t.gid("A")) * 100 / ft_t.upem - 1, "Times New Roman 'AV' kerned too")
xs_tr, w_tr = text.pen_positions(fnt, "ABC", 50, tracking=4)
xs_0, w_0 = text.pen_positions(fnt, "ABC", 50)
check(abs(xs_tr[2] - xs_0[2] - 8) < 1e-9 and abs(w_tr - w_0 - 8) < 1e-9,
      "tracking goes between characters (2 gaps = +8 px), not after the last one")

# ------------------------------------------------------------------------------ 2. readback / properties
print("== readback")
sc = scene("rb")
g = text.glyph_layers("hello", "Hi yo\nAB", "Barlow", 40, x=100, y=100, z=5, opacity=0.8)
src = [text.glyph_info(o) for o in g]
check([(d["index"], d["char"], d["line"], d["rank"]) for d in src] ==
      [(1, "H", 0, 0), (2, "i", 0, 1), (4, "y", 0, 2), (5, "o", 0, 3), (7, "A", 1, 4), (8, "B", 1, 5)],
      f"k2d_source index / char / line / rank of every glyph {[(d['index'], d['char']) for d in src]}")
check(all(o.get("k2d_kind") == "text" and text.is_text_layer(o) for o in g) and
      [o.name for o in g] == ["hello.g1", "hello.g2", "hello.g4", "hello.g5", "hello.g7", "hello.g8"],
      "glyphs are ordinary text layers named <name>.g<index>")
rows = readback.describe(sc)
grp = next(r for r in rows if r.get("kind") == "group" and r.get("name") == "hello")
mem = grp.get("members", [])
check(grp.get("source", {}).get("builder") == "text.glyph_layers" and grp["source"].get("text") == "Hi yo\nAB"
      and len(mem) == 6 and all(m.get("kind") == "text" and m.get("source", {}).get("char") == m.get("text", {}).get("text")
                                for m in mem),
      "readback.describe: group row with the builder source, 6 text member rows with source.char = text")
check(abs(g.obj[core.OPACITY_PROP] - 0.8) < 1e-9, "opacity goes on the group")
check(isinstance(g, core.Group) and len(g) == 6 and g[0].name == "hello.g1", "Glyphs is a core.Group, indexable")
try:
    text.glyph_layers("bad", "x", "Barlow", 20, split="syllable")
    check(False, "bad split raises")
except ValueError:
    check(True, "bad split raises ValueError")
try:
    text.text_layer("badn", "x", "Barlow", 20, engine="native", stroke=(2, "red"))
    check(False, "stroke on native raises")
except ValueError:
    check(True, "stroke with engine='native' raises ValueError")
plain = text.text_layer("plain", "no stroke", "Barlow", 20, x=10, y=300)
check("k2d_text_stroke" not in plain, "a layer without stroke gets no k2d_text_stroke property (cache hashes unchanged)")

# ------------------------------------------------------------------------------ 3. key_glyphs stagger
print("== key_glyphs")
check(text._order_steps(5, "forward", 0) == [0, 1, 2, 3, 4] and text._order_steps(5, "reverse", 0) == [4, 3, 2, 1, 0]
      and text._order_steps(5, "center", 0) == [2, 1, 0, 1, 2] and text._order_steps(4, "center", 0) == [1, 0, 0, 1]
      and text._order_steps(5, "edges", 0) == [0, 1, 2, 1, 0] and text._order_steps(3, [2, 0, 1], 0) == [1, 2, 0]
      and sorted(text._order_steps(6, "random", 3)) == list(range(6))
      and text._order_steps(6, "random", 3) == text._order_steps(6, "random", 3),
      "order steps: forward, reverse, center, edges, permutation, random (seeded)")
sc = scene("stagger", 12)
TXT = "A B C D E"
g = text.glyph_layers("stag", TXT, "IBM Plex Mono", 40, x=100, y=100, z=5)
fr = []


def fade(o, f, k):
    core.key_opacity(o, 0.0, f - 1)
    core.key_opacity(o, 1.0, f)


res = text.key_glyphs(g, fade, start=3, every=2)
check([f for _, f in res] == [3, 5, 7, 9, 11], f"frames {[f for _, f in res]}")
res2 = [f for _, f in text.key_glyphs(list(g), lambda o, f, k: None, start=0, every=0.5)]
check(res2 == [0, 0, 1, 1, 2], f"every=0.5: two per frame {res2}")
ref_sc = render(sc, [12], "stagger_ref", 0)[12]        # everything visible
imgs = render(sc, [2, 3, 6, 9], "stagger", 0)
boxes = []
for o in g:
    b = text.ink_bounds(o)
    boxes.append((int(b[0]) - 2, int(b[1]) - 2, int(b[2]) + 3, int(b[3]) + 3))
ok = True
for f, im in imgs.items():
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        want = ref_sc[y0:y1, x0:x1] if 3 + 2 * k <= f else 0
        if np.abs(im[y0:y1, x0:x1] - want).max() > 0:
            ok = False
            print(f"   frame {f} glyph {k}: diff {np.abs(im[y0:y1, x0:x1] - want).max():.0f}")
    print(f"   frame {f}: {sum(1 for k in range(5) if 3 + 2 * k <= f)} glyphs shown")
check(ok, "stagger fade: at frames 2, 3, 6, 9 exactly the glyphs whose start frame has passed are shown (diff 0)")

# ordinary layer animation: offset one glyph by whole pixels, scale another about its ink centre
sc = scene("anim", 3)
g = text.glyph_layers("an", "M N", "IBM Plex Mono", 60, x=100, y=150, z=5)
core.key_offset(g[0], 0, 0, 1)
core.key_offset(g[0], 30, -40, 2)
core.key_offset(g[0], 0, 0, 3)
anim.key_scale(g[1], 1, 1, 1, curve="step")
anim.key_scale(g[1], 2, 2, 3)
im = render(sc, [1, 2, 3], "anim", 0)
b0 = [int(v) for v in text.ink_bounds(g[0])]
x0, y0, x1, y1 = b0[0] - 2, b0[1] - 2, b0[2] + 3, b0[3] + 3
moved = im[2][y0 - 40:y1 - 40, x0 + 30:x1 + 30]
check(np.abs(moved - im[1][y0:y1, x0:x1]).max() == 0 and im[1][y0:y1, x0:x1].max() > 200,
      "key_offset on a glyph layer moves its pixels by exactly (30, -40)")
b1 = text.ink_bounds(g[1])
r3 = text.ink_box(im[3][:, 145:])
w1, w3 = b1[2] - b1[0], r3[2] - r3[0]
c1, c3 = (b1[0] + b1[2]) / 2, (r3[0] + r3[2]) / 2 + 145
print(f"   scaled glyph: width {w1:.2f} -> {w3:.2f} px, centre x {c1:.2f} -> {c3:.2f}")
check(abs(w3 - 2 * w1) < 2 and abs(c3 - c1) < 0.6, "anim.key_scale on a glyph scales it about its ink centre (x2)")

# ------------------------------------------------------------------------------ 4. stroke
print("== stroke")
sc = scene("stroke")
SW = [(4, "normal"), (4, "stroke"), (8, "normal"), (8, "stroke")]
base = text.text_layer("I0", "I", "Barlow", 120, x=40, y=160, color="#ffffff", z=5)
lays = [text.text_layer(f"I{i + 1}", "I", "Barlow", 120, x=40 + 140 * (i + 1), y=160, color="#ffffff", z=5,
                        stroke=(w, "#ff0000"), paint_order=o) for i, (w, o) in enumerate(SW)]
img = render(sc, [1], "stroke")[1]
R, G = img[:, :, 0], img[:, :, 1]


def box(ch, i):
    x0 = 40 + 140 * i - 30
    b = text.ink_box(ch[:, x0:x0 + 140])
    return b[0] + x0, b[1], b[2] + x0, b[3]


b0 = box(R, 0)
w0, h0 = b0[2] - b0[0], b0[3] - b0[1]
print(f"   plain I: ink {w0:.2f} x {h0:.2f} px")
for i, (w, o) in enumerate(SW):
    bo, bi = box(R, i + 1), box(G, i + 1)
    gw, gh = (bo[2] - bo[0]) - w0, (bo[3] - bo[1]) - h0
    fw, fh = (bi[2] - bi[0]) - w0, (bi[3] - bi[1]) - h0
    want_f = 0.0 if o == "stroke" else -w
    print(f"   width {w} order {o}: outer +{gw:.2f} x +{gh:.2f} px (want +{w}), fill {fw:+.2f} x {fh:+.2f} (want {want_f:+g})")
    check(abs(gw - w) < 0.15 and abs(gh - w) < 0.15 and abs(fw - want_f) < 0.15 and abs(fh - want_f) < 0.15,
          f"stroke {w} px paint-order {o}: outline grows the ink by {w} px, fill shows {'fully' if o == 'stroke' else 'minus the inner half'}")
    yc = int((bo[1] + bo[3]) / 2)
    xs_ = np.nonzero(R[yc] > 250)[0]
    xs_ = xs_[(xs_ > 40 + 140 * (i + 1) - 30) & (xs_ < 40 + 140 * (i + 1) + 110)]
    ring = img[yc, xs_[0]]
    check(abs(ring[0] - 255) <= 1 and ring[1] <= 1 and ring[2] <= 1, f"stroke pixels are the stroke colour {ring.tolist()}")
st = json.loads(lays[0]["k2d_text_stroke"])
check(st == {"width": 4.0, "color": "#ff0000ff", "order": "normal"}, f"k2d_text_stroke stored {st}")
lays[0]["k2d_text_stroke"] = json.dumps({"width": 6, "color": "#00ff00", "order": "stroke"})
text.refresh_text(lays[0])
img2 = render(sc, [1], "stroke_edit")[1]
bo = text.ink_box(img2[:, :, 1][:, 40 + 140 - 30:40 + 140 + 110])
check(abs((bo[2] - bo[0]) - w0 - 6) < 0.15, f"stroke edited through the property + refresh: width now 6 ({bo[2] - bo[0] - w0:.2f})")

# ------------------------------------------------------------------------------ 5. save / reopen
print("== save / reopen")
sc = scene("persist", 6)
g = text.glyph_layers("pg", "Save Me", "Barlow", 44, x=100.3, y=120.6, z=5, stroke=(2, "#3366ff"))
text.key_glyphs(g, fade, start=2, every=1)
orig = render(sc, [3, 6], "persist", None)
blend = OUT / "persist.blend"
core.save(blend)
RE = OUT / "persist_reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend), str(HERE / "reopen.py"), "--",
       str(RE), "3", "6"]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"fresh Blender reopen + refresh_all + render exit code {r.returncode}"
      + ("" if r.returncode == 0 else "\n" + (r.stdout or "")[-900:] + (r.stderr or "")[-400:]))
if r.returncode == 0:
    info = json.loads((RE / "info.json").read_text(encoding="utf8"))
    check(info["sources"] == [text.glyph_info(o) for o in g] and info["stroke"] == g[0]["k2d_text_stroke"]
          and info["rebuilt"] == [], f"reopened: glyph sources, stroke kept; refresh_all rebuilt {info['rebuilt']}")
    for f in (3, 6):
        again = core.pixels(RE / f"F{f:04d}.png")
        d = np.abs(again - orig[f]).max()
        check(d == 0 and orig[f].max() > 0, f"reopened frame {f} identical to the original render (max diff {d:.0f})")

print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
