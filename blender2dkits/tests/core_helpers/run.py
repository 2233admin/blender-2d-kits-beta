"""blender2dkits.core helpers test: write_png, image_layer(array=), CSS colours in core.rgba, image_layer fit / position.

Run (from the repo root):  python tools/run.py tests/core_helpers/run.py
Prints PASS / FAIL lines and the measured numbers; exits non-zero on any failure.

1. write_png round trip: the bytes are decoded by an independent pure-Python PNG reader in this file (exact), and loaded back
   by Blender (core.pixels).
2. image_layer(array=...) rendered 1:1 equals the array (uint8 and float input, with alpha over black).
3. core.rgba on a table of CSS colours (hand-written expected values; the hsl() branch against colorsys; the 148 names against a
   checksum taken from matplotlib's CSS4 table and 20 hand-checked names); error cases.
4. image_layer fit = fill / contain / cover / none / scale-down (+ positions) against a numpy reference written from the CSS
   rules (not from core.fit_box), for two image aspect ratios in two rect aspect ratios, plus a down-scaling case.
"""
import colorsys
import hashlib
import math
import os
import shutil
import struct
import sys
import tempfile
import warnings
import zlib
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import bake, core, fx, readback

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
bake.set_cache_dir(OUT / "cache")
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    except Exception as e:      # noqa: BLE001
        print("   (raised", type(e).__name__, e, ")")
        return False
    return False


# ---------------------------------------------------------------- 1. write_png
print("== write_png")


def read_png(path):
    """Minimal PNG reader (8-bit, no interlace, any filter) -> (array (H, W, C), colour type)."""
    b = Path(path).read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, ihdr = 8, b"", None
    while pos < len(b):
        n, tag = struct.unpack(">I4s", b[pos:pos + 8])
        data = b[pos + 8:pos + 8 + n]
        crc = struct.unpack(">I", b[pos + 8 + n:pos + 12 + n])[0]
        assert crc == zlib.crc32(tag + data) & 0xffffffff, "bad CRC"
        if tag == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", data)
        elif tag == b"IDAT":
            idat += data
        pos += 12 + n
    w, h, depth, ctype = ihdr[:4]
    assert depth == 8 and ihdr[5:] == (0, 0)
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    raw = zlib.decompress(idat)
    stride = w * ch
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    for y in range(h):
        ft = raw[y * (stride + 1)]
        line = np.frombuffer(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)], np.uint8).astype(np.int32)
        if ft == 0:
            cur = line
        else:
            cur = np.zeros(stride, np.int32)
            for i in range(stride):
                a = cur[i - ch] if i >= ch else 0
                bb = prev[i]
                c = prev[i - ch] if i >= ch else 0
                if ft == 1:
                    p = a
                elif ft == 2:
                    p = bb
                elif ft == 3:
                    p = (a + bb) // 2
                else:
                    pa, pb, pc = abs(bb - c), abs(a - c), abs(a + bb - 2 * c)
                    p = a if pa <= pb and pa <= pc else (bb if pb <= pc else c)
                cur[i] = (line[i] + p) & 255
        out[y] = cur
        prev = cur
    return out.reshape(h, w, ch), ctype


rng = np.random.default_rng(11)
for ch, ctype in ((4, 6), (3, 2), (2, 4), (1, 0)):
    a = rng.integers(0, 256, (5, 7, ch), dtype=np.uint8)
    p = core.write_png(OUT / f"rt{ch}.png", a)
    back, ct = read_png(p)
    check(ct == ctype and np.array_equal(back, a), f"write_png uint8 {ch} channel(s): independent decoder reads the same bytes (colour type {ct})")
g = rng.integers(0, 256, (5, 7), dtype=np.uint8)
back, ct = read_png(core.write_png(OUT / "rt2d.png", g))
check(ct == 0 and np.array_equal(back[..., 0], g), "write_png (H, W) array = grey PNG")
# Blender reads them back (straight alpha, raw)
a = rng.integers(0, 256, (6, 9, 4), dtype=np.uint8)
a[0, 0] = (200, 100, 50, 0)                 # transparent pixel keeps its colour
a[0, 1] = (200, 100, 50, 1)
core.write_png(OUT / "bl4.png", a)
check(np.array_equal(core.pixels(OUT / "bl4.png", alpha=True), a.astype(np.float64)), "Blender reads an RGBA PNG back unchanged (alpha 0 and 1 pixels included)")
core.write_png(OUT / "bl3.png", a[..., :3])
check(np.array_equal(core.pixels(OUT / "bl3.png"), a[..., :3].astype(np.float64)), "Blender reads an RGB PNG back unchanged")
# float input
f = np.array([[[0.0, 0.5 / 255, 1.0, 1.5 / 255], [2.5 / 255, 127.5 / 255, 1.7, -0.3]]], np.float32)
exp = np.rint(np.clip(f, 0, 1) * 255).astype(np.uint8)
back, _ = read_png(core.write_png(OUT / "rtf.png", f))
check(np.array_equal(back, exp), f"float input: clip and np.rint, got {back.tolist()} expected {exp.tolist()}")
back, _ = read_png(core.write_png(OUT / "rtf64.png", f.astype(np.float64)))
check(np.array_equal(back, np.rint(np.clip(f.astype(np.float64), 0, 1) * 255).astype(np.uint8)), "float64 input accepted")
check(raises(lambda: core.write_png(OUT / "bad.png", np.array([[[np.nan, 0, 0]]]))), "NaN raises ValueError")
check(raises(lambda: core.write_png(OUT / "bad.png", np.zeros((2, 2, 3), np.int16))), "int16 raises ValueError")
check(raises(lambda: core.write_png(OUT / "bad.png", np.zeros((2, 2, 5), np.uint8))), "5 channels raises ValueError")
check(raises(lambda: core.write_png(OUT / "bad.png", np.zeros((2, 2, 2, 2), np.uint8))), "4-D array raises ValueError")
check(not any(OUT.glob("*.tmp")), "no temp files left behind")
check(core.write_png(OUT / "sub" / "dir" / "x.png", g).is_file(), "write_png creates missing folders")

# ---------------------------------------------------------------- 2. image_layer(array=)
print("== image_layer(array=)")
W, H = 40, 30
yy, xx = np.mgrid[0:H, 0:W]
arr = np.stack([xx * 6 % 256, yy * 8 % 256, (xx * 3 + yy * 5) % 256, np.full((H, W), 255)], axis=-1).astype(np.uint8)
sc = core.new_scene("arr", 1, 1, width=W, height=H)
core.color_layer("bg", (0, 0, W, H), (0, 0, 0, 1), z=1)
core.image_layer("A", array=arr, rect=(0, 0, W, H), z=2, interpolation="Closest")
r = core.render(sc, [1], OUT / "arr")
d = np.abs(core.pixels(r[0]) - arr[..., :3]).max()
check(d <= 1, f"image_layer(array=uint8) rendered 1:1 equals the array (max diff {d:.0f})")
farr = arr.astype(np.float32) / 255.0
check(core.array_png(farr) == core.array_png(arr), "the same pixels as float and as uint8 share one cache file")
check(Path(core.array_png(arr)).parent == bake.cache_dir() / "images", "array images live in bake.cache_dir()/images")
sc = core.new_scene("arr2", 1, 1, width=W, height=H)
core.color_layer("bg", (0, 0, W, H), (0, 0, 0, 1), z=1)
al = arr.copy()
al[..., 3] = (xx * 6) % 256                 # alpha ramp
core.image_layer("B", array=al.astype(np.float32) / 255.0, z=2, interpolation="Closest")      # rect=None: the array's own size
r = core.render(sc, [1], OUT / "arr2")
exp = np.rint(al[..., :3] * (al[..., 3:] / 255.0))
d = np.abs(core.pixels(r[0]) - exp).max()
check(d <= 1.5, f"float RGBA array with an alpha ramp, rect=None, over black = colour * alpha (max diff {d:.2f})")
check(raises(lambda: core.image_layer("X", OUT / "arr" / "x.png", array=arr)), "path and array together raise ValueError")
check(raises(lambda: core.image_layer("X")), "neither path nor array raises ValueError")
check(raises(lambda: core.image_layer("X", array=np.zeros((4, 4, 3), np.int32))), "int array raises ValueError")
check(raises(lambda: core.image_layer("X", array=arr, fit="squash")), "unknown fit raises ValueError")

# ---------------------------------------------------------------- 3. CSS colours
print("== core.rgba")
B = 255.0
T = []          # (input, expected (r, g, b, a)) with alpha param left at its default 1.0


def c8(r, g, b, a=1.0):
    return (r / B, g / B, b / B, a)


T += [("#ff8000", c8(255, 128, 0)), ("#FF8000", c8(255, 128, 0)), ("ff8000", c8(255, 128, 0)), ("#000000", c8(0, 0, 0)),
      ("#abc", c8(0xaa, 0xbb, 0xcc)), ("#ABC", c8(0xaa, 0xbb, 0xcc)), ("#fff", c8(255, 255, 255)),
      ("#abcd", c8(0xaa, 0xbb, 0xcc, 0xdd / B)), ("#0000", c8(0, 0, 0, 0.0)),
      ("#11223344", c8(0x11, 0x22, 0x33, 0x44 / B)), ("#ff000080", c8(255, 0, 0, 128 / B)), ("#FFFFFF00", c8(255, 255, 255, 0.0)),
      ("  #fff  ", c8(255, 255, 255)),
      ("rgb(255, 128, 0)", c8(255, 128, 0)), ("RGB(255,128,0)", c8(255, 128, 0)), ("rgba(255, 128, 0, 0.5)", c8(255, 128, 0, 0.5)),
      ("rgba(255,128,0,.25)", c8(255, 128, 0, 0.25)), ("rgb(255 128 0)", c8(255, 128, 0)), ("rgb(255 128 0 / 50%)", c8(255, 128, 0, 0.5)),
      ("rgb(255 128 0/0.5)", c8(255, 128, 0, 0.5)), ("rgb(100%, 50%, 0%)", (1.0, 0.5, 0.0, 1.0)),
      ("rgb(10% 128 20%)", (0.1, 128 / B, 0.2, 1.0)), ("rgba(100%,0%,0%,100%)", (1, 0, 0, 1.0)),
      ("rgb(300, -20, 0)", (1.0, 0.0, 0.0, 1.0)), ("rgb(150%, 0, -5%)", (1.0, 0.0, 0.0, 1.0)), ("rgba(0,0,0,2)", (0, 0, 0, 1.0)),
      ("rgba(0,0,0,-1)", (0, 0, 0, 0.0)), ("rgb(127.5, 0, 0)", (0.5, 0, 0, 1.0)), ("rgb(1e2, 0, 0)", (100 / B, 0, 0, 1.0)),
      ("rgb(none 0 0)", (0, 0, 0, 1.0)), ("rgb(0 0 0 / none)", (0, 0, 0, 0.0)),
      ("hsl(0, 100%, 50%)", (1, 0, 0, 1.0)), ("hsl(120, 100%, 50%)", (0, 1, 0, 1.0)), ("hsl(240deg 100% 50%)", (0, 0, 1, 1.0)),
      ("hsl(0.5turn, 100%, 50%)", (0, 1, 1, 1.0)), ("hsl(200grad 100% 50%)", (0, 1, 1, 1.0)),
      ("hsl(-120, 100%, 50%)", (0, 0, 1, 1.0)), ("hsl(480, 100%, 50%)", (0, 1, 0, 1.0)), ("hsl(0, 0%, 50%)", (0.5, 0.5, 0.5, 1.0)),
      ("hsl(0 0% 100%)", (1, 1, 1, 1.0)), ("hsl(0 0% 0%)", (0, 0, 0, 1.0)), ("hsl(60 100% 25%)", (0.5, 0.5, 0, 1.0)),
      ("hsl(120 50 25)", (0.125, 0.375, 0.125, 1.0)), ("hsla(120, 50%, 25%, 0.4)", (0.125, 0.375, 0.125, 0.4)),
      ("hsl(120 50% 25% / 40%)", (0.125, 0.375, 0.125, 0.4)), ("hsl(0, 250%, 50%)", (1, 0, 0, 1.0)), ("hsl(0, 100%, 150%)", (1, 1, 1, 1.0)),
      ("transparent", (0, 0, 0, 0.0)), ("TRANSPARENT", (0, 0, 0, 0.0)),
      ("red", c8(255, 0, 0)), ("Red", c8(255, 0, 0)), ("  BLUE ", c8(0, 0, 255)), ("rebeccapurple", c8(0x66, 0x33, 0x99)),
      ("grey", c8(128, 128, 128)), ("gray", c8(128, 128, 128)), ("lightgoldenrodyellow", c8(0xfa, 0xfa, 0xd2)),
      ("cornflowerblue", c8(0x64, 0x95, 0xed)), ("mediumvioletred", c8(0xc7, 0x15, 0x85)), ("whitesmoke", c8(0xf5, 0xf5, 0xf5)),
      # inputs the old function already took: tuples, 'color(xyz-d65 ...)'
      ((0.1, 0.2, 0.3), (0.1, 0.2, 0.3, 1.0)), ((0.1, 0.2, 0.3, 0.4), (0.1, 0.2, 0.3, 0.4)), ([1, 0, 0], (1, 0, 0, 1.0))]
worst = 0.0
bad = []
for s, e in T:
    got = core.rgba(s)
    d = max(abs(a - b) for a, b in zip(got, e))
    worst = max(worst, d)
    if len(got) != 4 or d > 1e-9:
        bad.append((s, got, e))
check(not bad, f"core.rgba table of {len(T)} CSS colours (max error {worst:.1e})" + ("" if not bad else "\n   " + "\n   ".join(map(str, bad))))
check(core.rgba("#ff8000", 0.5)[3] == 0.5 and core.rgba("red", 0.5)[3] == 0.5 and core.rgba((1, 0, 0), 0.5)[3] == 0.5,
      "the alpha argument still sets the alpha of colours that carry none")
check(core.rgba("#ff000080", 0.3)[3] == 128 / B and core.rgba("rgba(1,2,3,0.7)", 0.3)[3] == 0.7 and core.rgba((1, 0, 0, 0.9), 0.3)[3] == 0.9
      and core.rgba("transparent", 0.5)[3] == 0.0, "an alpha the colour carries wins over the alpha argument")
x = core.rgba("color(xyz-d65 0.4124 0.2126 0.0193)")
check(abs(x[0] - 1) < 2e-3 and x[1] < 2e-3 and x[2] < 2e-3, f"color(xyz-d65 ...) unchanged: sRGB red primary -> {tuple(round(v, 4) for v in x)}")
# hsl against colorsys over a grid
worst = 0.0
for h in range(0, 360, 15):
    for s in (0, 20, 50, 80, 100):
        for l in (0, 10, 33, 50, 75, 100):
            got = core.rgba(f"hsl({h}, {s}%, {l}%)")[:3]
            ref = colorsys.hls_to_rgb(h / 360.0, l / 100.0, s / 100.0)
            worst = max(worst, max(abs(a - b) for a, b in zip(got, ref)))
check(worst < 1e-12, f"hsl() against colorsys.hls_to_rgb on a {24 * 5 * 6}-point grid (max diff {worst:.1e})")
# names
names = core.NAMED_COLORS
check(len(names) == 148, f"{len(names)} named colours")
digest = hashlib.md5("\n".join(f"{k}:#{v:06x}" for k, v in sorted(names.items())).encode()).hexdigest()
check(digest == "178747c8ff16c6dca8c745fb8979d6aa", f"named colour table matches the checksum of matplotlib's CSS4 table ({digest})")
check(all(core.rgba(k)[:3] == ((v >> 16) / B, (v >> 8 & 255) / B, (v & 255) / B) for k, v in names.items()), "every name parses to its table value")
for bad_in in ("", "#12", "#12345", "#1234567", "#gg0000", "rgb(1,2)", "rgb(1,2,3,4,5)", "rgb(a,b,c)", "rgb(1,2,3", "rgb(nan, 0, 0)",
               "rgb(inf, 0, 0)", "hsl(10px, 50%, 50%)", "hsl(0, 50%)", "banana", "red blue", "bed", None, 5, "color(srgb 1 0 0)"):
    check(raises(lambda b=bad_in: core.rgba(b)), f"core.rgba({bad_in!r}) raises ValueError")
check(fx.parse_color("#fff") == (1.0, 1.0, 1.0, 1.0) and fx.parse_color("rgba(255, 0, 0, 0.5)") == (1.0, 0.0, 0.0, 0.5),
      "fx.parse_color keeps parsing the old spellings")
check(fx.parse_color("red") == (1.0, 0.0, 0.0, 1.0) and fx.parse_color("rebeccapurple") == core.rgba("rebeccapurple")
      and fx.parse_color("hsl(120, 100%, 50%)") == core.rgba("hsl(120, 100%, 50%)") and fx.parse_color("#f008") == core.rgba("#f008"),
      "fx.parse_color takes the same CSS syntax as core.rgba (names, hsl, #rgba)")
check(raises(lambda: fx.parse_color("banana")) and raises(lambda: fx.parse_color((2, 0, 0))), "fx.parse_color rejects unknown names and out-of-range tuples")
# text colours: the old spellings give the same strings as before, the CSS ones go through core.rgba (8-bit rounded)
from blender2dkits import text as ktext
OLD = {"#fff": "#ffffffff", "#FFD166": "#ffd166ff", "ffd166": "#ffd166ff", "#11223380": "#11223380", (1.0, 0.5, 0.0): "#ff8000ff",
       (255, 128, 0, 64): "#ff800040", "color(xyz-d65 0.4124 0.2126 0.0193)": ktext._hex(core.rgba("color(xyz-d65 0.4124 0.2126 0.0193)"))}
check(all(ktext._hex(k) == v for k, v in OLD.items()), "text colour: hex strings and tuples give the same '#rrggbbaa' as before "
      + str({str(k): ktext._hex(k) for k in OLD}))


def hex8(c):
    return "#" + "".join(f"{int(round(max(0, min(1, v)) * 255)):02x}" for v in c)


NEW = ["red", "RebeccaPurple", "transparent", "rgb(54, 52, 57)", "rgba(54,52,57,.52)", "rgb(100% 0% 50% / 25%)", "hsl(120, 100%, 25%)",
       "hsla(0.5turn 50% 50% / 0.5)", "#f008"]
check(all(ktext._hex(s) == hex8(core.rgba(s)) for s in NEW), "text colour accepts CSS names, rgb()/rgba(), hsl()/hsla(), #rgba "
      + str({s: ktext._hex(s) for s in NEW}))
check(raises(lambda: ktext._hex("banana")) and raises(lambda: ktext._hex("#12345")), "text colour rejects unknown names and bad hex")

# ---------------------------------------------------------------- 4. object-fit
print("== image_layer fit / position")
FW, FH = 120, 90


def gradient_image(w, h):
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.zeros((h, w, 4), np.uint8)
    a[..., 0] = np.rint(xx / max(w - 1, 1) * 255)
    a[..., 1] = np.rint(yy / max(h - 1, 1) * 255)
    a[..., 2] = (xx * 37 + yy * 91) % 256
    a[..., 3] = 255
    a[0, :, :3] = (255, 255, 255)           # white top row, black left column: they show where an edge went
    a[:, 0, :3] = (0, 0, 0)
    return a


def css_box(iw, ih, w, h, fit, pos):
    """The CSS rule, written out here: (dx, dy, dw, dh)."""
    if fit == "fill":
        dw, dh = w, h
    else:
        k = {"none": 1.0, "contain": min(w / iw, h / ih), "cover": max(w / iw, h / ih), "scale-down": min(1.0, w / iw, h / ih)}[fit]
        dw, dh = iw * k, ih * k
    px, py = pos
    return (w - dw) * px, (h - dh) * py, dw, dh


def sample(img, fx_, fy_):
    """Bilinear at fractional texel coordinates (texel centres at integers), clamped at the borders. img (h, w, 3) float."""
    h, w = img.shape[:2]
    x = np.clip(fx_, 0, w - 1)
    y = np.clip(fy_, 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    tx, ty = (x - x0)[..., None], (y - y0)[..., None]
    return ((img[y0, x0] * (1 - tx) + img[y0, x1] * tx) * (1 - ty) + (img[y1, x0] * (1 - tx) + img[y1, x1] * tx) * ty)


def reference(img8, rect, fit, pos):
    """numpy picture of the frame: pixels whose centre is inside the drawn image and the rect show the bilinear sample."""
    ih, iw = img8.shape[:2]
    rx, ry, rw, rh = rect
    dx, dy, dw, dh = css_box(iw, ih, rw, rh, fit, pos)
    out = np.zeros((FH, FW, 3))
    inside = np.zeros((FH, FW), bool)
    near = np.zeros((FH, FW), bool)            # within 0.6 px of the visible box's edge (coverage may differ there)
    ys, xs = np.mgrid[0:FH, 0:FW]
    cx, cy = xs + 0.5 - rx, ys + 0.5 - ry
    ex0, ex1 = max(0.0, dx), min(float(rw), dx + dw)
    ey0, ey1 = max(0.0, dy), min(float(rh), dy + dh)
    inside = (cx >= ex0) & (cx < ex1) & (cy >= ey0) & (cy < ey1)
    dist = np.minimum.reduce([np.abs(cx - ex0), np.abs(cx - ex1), np.abs(cy - ey0), np.abs(cy - ey1)])
    # fit='fill' is the old path (extension CLIP): Blender fades the outermost half texel into transparency, so the band
    # in which coverage is not judged is that half texel (in px) wider
    near = dist < 0.6 + (0.5 * max(dw / iw, dh / ih) if fit == "fill" else 0.0)
    u = (cx - dx) / dw * iw - 0.5
    v = (cy - dy) / dh * ih - 0.5
    s = sample(img8[..., :3].astype(np.float64), u, v)
    out[inside] = s[inside]
    return out, inside, near, (rx + ex0, ry + ey0, ex1 - ex0, ey1 - ey0)


POS = {"center": (0.5, 0.5), "tl": (0.0, 0.0), "br": (1.0, 1.0), "p25_75": (0.25, 0.75)}
POS_ARG = {"center": ("50%", "50%"), "tl": ("left", "top"), "br": ("100%", "100%"), "p25_75": ("25%", "75%")}
images = {"wide": gradient_image(37, 19), "tall": gradient_image(19, 41)}
rects = {"wideR": (8, 6, 103, 71), "tallR": (30, 4, 57, 83)}
worst_all, worst_edge_px, ncase = 0.0, 0, 0
for iname, img8 in images.items():
    for rname, rect in rects.items():
        for fit in ("fill", "contain", "cover", "none", "scale-down"):
            for pname in ("center", "tl", "br", "p25_75"):
                if fit == "fill" and pname != "center":
                    continue
                sc = core.new_scene("fit", 1, 1, width=FW, height=FH)
                core.color_layer("bg", (0, 0, FW, FH), (0, 0, 0, 1), z=1)
                L = core.image_layer("I", array=img8, rect=rect, z=2, fit=fit, position=POS_ARG[pname])
                rp = core.render(sc, [1], OUT / f"fit_{iname}_{rname}_{fit}_{pname}")
                got = core.pixels(rp[0])
                ref, inside, near, vis = reference(img8, rect, fit, POS[pname])
                dx_, dy_, dw_, dh_ = css_box(img8.shape[1], img8.shape[0], rect[2], rect[3], fit, POS[pname])
                ys_, xs_ = np.mgrid[0:FH, 0:FW]
                cx_, cy_ = xs_ + 0.5 - rect[0], ys_ + 0.5 - rect[1]
                ex0_, ex1_, ey0_, ey1_ = max(0.0, dx_), min(float(rect[2]), dx_ + dw_), max(0.0, dy_), min(float(rect[3]), dy_ + dh_)
                core_ok = ~near
                d = np.abs(got - ref)[core_ok].max()
                # a pixel centre exactly on an edge (a tie) is in or out by the rasteriser's rule, so it is not counted
                tie = (np.minimum.reduce([np.abs(cx_ - ex0_), np.abs(cx_ - ex1_), np.abs(cy_ - ey0_), np.abs(cy_ - ey1_)]) < 1e-9)
                edge_bad = 0 if fit == "fill" else int(((np.abs(got - ref).max(axis=2) > 8) & near & ~tie).sum())   # fill keeps the soft CLIP edge
                rr = [r for r in readback.describe(sc) if r["name"] == "I"][0]["rect"]
                rect_ok = max(abs(a - b) for a, b in zip(rr, vis)) < 2e-3
                ncase += 1
                worst_all = max(worst_all, d)
                worst_edge_px = max(worst_edge_px, edge_bad)
                if edge_bad:
                    print(f"   (edge pixels off: {edge_bad} for fit={fit} pos={pname} {iname} in {rname}, visible box {[round(v, 3) for v in vis]})")
                ok = d <= 3.0 and rect_ok and edge_bad <= 2 * (rect[2] + rect[3])
                if not ok or (iname, rname, pname) == ("wide", "wideR", "center"):
                    check(ok, f"fit={fit:10s} pos={pname:7s} {iname} image in {rname}: interior max diff {d:.2f}, edge pixels off {edge_bad}, "
                              f"layer rect {[round(v, 3) for v in rr]} vs {[round(v, 3) for v in vis]}")
check(worst_all <= 3.0, f"{ncase} fit / position / aspect combinations: worst interior difference {worst_all:.2f} code values "
                        f"(edge pixels within 0.6 px of the box edge are judged by count: worst {worst_edge_px})")

# default behaviour unchanged: no fit = fill = stretched over the rect
sc = core.new_scene("fitdef", 1, 1, width=FW, height=FH)
core.color_layer("bg", (0, 0, FW, FH), (0, 0, 0, 1), z=1)
core.image_layer("I", array=images["wide"], rect=(8, 6, 103, 71), z=2)
rp = core.render(sc, [1], OUT / "fit_default")
sc = core.new_scene("fitdef2", 1, 1, width=FW, height=FH)
core.color_layer("bg", (0, 0, FW, FH), (0, 0, 0, 1), z=1)
core.image_layer("I", array=images["wide"], rect=(8, 6, 103, 71), z=2, fit="fill", position=("0%", "0%"))
rp2 = core.render(sc, [1], OUT / "fit_default2")
check(np.array_equal(core.pixels(rp[0]), core.pixels(rp2[0])), "no fit argument = fit='fill' (position ignored): identical pixels")
sc = core.new_scene("fitdef3", 1, 1, width=FW, height=FH)
core.color_layer("bg", (0, 0, FW, FH), (0, 0, 0, 1), z=1)
core.image_layer("I", array=images["wide"], rect=(8, 6, 103, 71), z=2, fit="stretch")
rp3 = core.render(sc, [1], OUT / "fit_default3")
check(np.array_equal(core.pixels(rp[0]), core.pixels(rp3[0])) and core.fit_box((40, 20), (100, 50), "stretch") == (0.0, 0.0, 100.0, 50.0),
      "fit='stretch' (video_layer's name) is an alias of 'fill': identical pixels, fit_box agrees")

# a down-scaling case: Exact interpolation against the numpy bilinear (Linear may use mip levels, only measured)
big = gradient_image(200, 150)
res = {}
for interp in ("Exact", "Linear"):
    sc = core.new_scene("fitdown", 1, 1, width=FW, height=FH)
    core.color_layer("bg", (0, 0, FW, FH), (0, 0, 0, 1), z=1)
    core.image_layer("I", array=big, rect=(8, 6, 103, 71), z=2, fit="contain", interpolation=interp)
    rp = core.render(sc, [1], OUT / f"fit_down_{interp}")
    ref, inside, near, vis = reference(big, (8, 6, 103, 71), "contain", (0.5, 0.5))
    res[interp] = np.abs(core.pixels(rp[0]) - ref)[~near].max()
check(res["Exact"] <= 3.0, f"contain, 200x150 image shrunk into 103x71, interpolation='Exact': interior max diff {res['Exact']:.2f}"
                           f" (the default 'Linear' measured {res['Linear']:.1f}: it may pick mip levels when shrinking)")

# the image does not overlap the rect
check(raises(lambda: core.image_layer("X", array=images["wide"], rect=(0, 0, 50, 50), fit="none", position=(500, 0))),
      "fit='none' with a position that pushes the image out of the rect raises ValueError")
check(raises(lambda: core.image_layer("X", array=images["wide"], rect=(0, 0, 50, 50), fit="cover", position=("left", "bogus"))),
      "bad position keyword raises ValueError")
check(core.fit_box((40, 20), (100, 100), "contain", "top") == (0.0, 0.0, 100.0, 50.0)
      and core.fit_box((40, 20), (100, 100), "contain", "bottom right") == (0.0, 50.0, 100.0, 50.0)
      and core.fit_box((20, 40), (100, 100), "contain", "left") == (0.0, 0.0, 50.0, 100.0)
      and core.fit_box((20, 40), (100, 100), "contain", "right") == (50.0, 0.0, 50.0, 100.0),
      "fit_box accepts one keyword, or two in either order")

sc = core.new_scene("Group schedules", 1, 10, 32, 32)
stops = [(0, "#000", 1), (1, "#fff", 1)]
child = core.gradient_layer("Strobe", (4, 5, 12, 12), stops, endpoints=((0, 0), (12, 0)))
line = core.line_layer("Line", (4, 5, 16, 5), width=2, color="#fff")
core.key_line(line, endpoints=((5, 6), (17, 6)), frame=2)
sc.frame_set(2)
check([line.stroke.inputs[k].default_value for k in ('X1', 'Y1', 'X2', 'Y2')] == [5, 6, 17, 6],
      "key_line accepts packed endpoints in frame pixels")
group = core.group("Outer", [core.group("Inner", [child]), line])
check(core.as_object(child) == child.obj and core.as_object(group) == group.obj
      and core.as_object(line.obj) == line.obj, "as_object accepts layers, groups and raw objects")
core.show(child, [4, 5])
core.show(group, [(2, 4), 7], children="intersect")
core.visible(group, 3, 7, children="intersect")
for frame in range(1, 11):
    sc.frame_set(frame)
    check(child.obj.hide_render == (frame != 4) and line.obj.hide_viewport == (frame not in (3, 4, 7)),
          f"group intersection on frame {frame}")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    core.show(group, [6])
    core.show(group, [7])
    core.visible(group, 1, 8)
check(not any("children='intersect'" in str(w.message) for w in caught),
      "repeated group show and visible keep ownership without an overwrite warning")
core.show(child, [4, 5])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    core.show(group, [8])
overwrite_warnings = [str(w.message) for w in caught if "children='intersect'" in str(w.message)]
check(len(overwrite_warnings) == 1 and child.obj.name in overwrite_warnings[0],
      "group replacement warns only for the directly re-keyed child")
sc.frame_set(8)
check(not child.obj.hide_render, "default replacement shows the former strobe")
tree = line.obj.active_material.node_tree
socket = tree.nodes.new('ShaderNodeValue').outputs[0]
path = socket.path_from_id('default_value')
fc = core.ensure_fcurve(tree, path)
fc.keyframe_points.insert(3, 0.25)
check(core.ensure_fcurve(tree, path) == fc and fc.evaluate(3) == 0.25, "create and reuse shader socket F-curve")
comp = bpy.data.node_groups.new("Glare sockets", "CompositorNodeTree")
source = comp.nodes.new("CompositorNodeRLayers")
node = core.Graph(comp).glare(source.outputs["Image"], "Bloom", Quality="High", Threshold=2, Strength=0.5, Size=0.25)
check(node.inputs["Image"].is_linked and [node.inputs[k].default_value for k in
      ("Quality", "Threshold", "Strength", "Size")] == ["High", 2, 0.5, 0.25]
      and node.inputs["Type"].default_value.lower() == "bloom", "Glare sockets")

print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
