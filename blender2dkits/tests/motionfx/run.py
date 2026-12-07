"""blender2dkits motionfx test: directional_blur, radial_blur (spin / zoom), layer motion blur and posterize_time.

Run from the package folder:  python tools/run.py tests/motionfx/run.py   (outputs in tests/motionfx/out/, exit 1 on any FAIL)

Layers are drawn 1:1 on an empty (black) frame, so a PNG value is the premultiplied composite * 255.

Blurs. Reference = numpy, written from the formula of the effect (not from the code under test): the mean of 2n - 1 equally
weighted copies of the premultiplied source, sampled bilinearly (zero outside) at p - k * step * u (directional), at the
point rotated by k * step about the centre (spin) or scaled by z_k about the centre (zoom), k = -(n - 1) .. n - 1. Plus the
defining properties on single dots: streak length and direction, two-sided symmetry, centre stays sharp, spin arc length
proportional to the radius, zoom streak pointing at the centre.

Motion blur. A bar moving 40 px / frame: the edge ramp is speed * shutter fraction wide, centred for phase -angle / 2.
Posterize time. Every keyed F-curve equals the unmodified curve sampled at offset + floor((f - offset) / step) * step.
"""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import warnings
import zlib
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy                                                 # noqa: E402
import numpy as np                                         # noqa: E402
from blender2dkits import anim, check as kcheck, core, fx, motionfx, readback   # noqa: E402
from blender2dkits.tools.run import python_exe             # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
STATS = {}


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    except Exception as e:                                 # noqa: BLE001
        print("  unexpected", type(e).__name__, e)
    return False


def write_png_rgba(path, arr):
    arr = np.ascontiguousarray(np.clip(arr, 0, 255), dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def render(sc, tag, frames=(1,)):
    paths = core.render(sc, list(frames), OUT / tag)
    out = {f: core.pixels(p) for f, p in zip(frames, paths)}
    return out[frames[0]] if len(frames) == 1 else out


def cmp(label, got, exp, tol, mean_tol=None):
    d = np.abs(got - exp)
    err, mean = float(d.max()), float(d.mean())
    ok = err <= tol + 1e-6 and (mean_tol is None or mean <= mean_tol)
    check(ok, f"{label}: max err {err:.2f} (tol {tol}), mean {mean:.3f}" + (f" (tol {mean_tol})" if mean_tol else ""))
    STATS[label] = round(err, 3)
    return err


# ============================================================================ numpy references
def sample(P, X, Y):
    """Bilinear sample of P (H, W, C) at continuous screen coords (pixel centres at i + 0.5, y down), zero outside."""
    H, W = P.shape[:2]
    x, y = X - 0.5, Y - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    tx, ty = x - x0, y - y0
    out = np.zeros(X.shape + (P.shape[2],))
    for dx, wx in ((0, 1 - tx), (1, tx)):
        for dy, wy in ((0, 1 - ty), (1, ty)):
            xi, yi = (x0 + dx).astype(int), (y0 + dy).astype(int)
            ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            v = P[np.clip(yi, 0, H - 1), np.clip(xi, 0, W - 1)] * ok[..., None]
            out += v * (wx * wy)[..., None]
    return out


def grid(H, W):
    ys, xs = np.mgrid[0:H, 0:W].astype(float)
    return xs + 0.5, ys + 0.5


def exponent(length, W, H, drop=0):
    """The kit's rule (docs/motionfx.md): s = ceil(log2(2 * pass length)), 1 .. floor(log2(ceil(diag)))."""
    smax = max(1, int(math.floor(math.log2(math.ceil(math.hypot(W, H))))))
    s = math.ceil(math.log2(max(2.0 * length, 2.0)) - 1e-4) - drop
    return int(min(max(s, 1), smax))


def ref_directional(P, length, direction, side="both"):
    H, W = P.shape[:2]
    X, Y = grid(H, W)
    t = math.radians(direction)
    ux, uy = math.sin(t), -math.cos(t)                    # AE: 0 deg = up (vertical streak), clockwise
    if side == "one":
        it = 2 ** exponent(length, W, H)
        ks, d = range(0, it + 1), length / it
    else:
        it = 2 ** exponent(length / 2, W, H)
        ks, d = range(-it, it + 1), (length / 2) / it
    acc = sum(sample(P, X - k * d * ux, Y - k * d * uy) for k in ks)
    return acc / len(ks) * 255


def ref_spin(P, amount, cx, cy, side="both", sign=1.0):
    H, W = P.shape[:2]
    X, Y = grid(H, W)
    c = (cx * W, cy * H)
    rmax = max(math.hypot(c[0] - a, c[1] - b) for a in (0, W) for b in (0, H))
    th = math.radians(amount)
    rot = th if side == "one" else th / 2
    it = 2 ** exponent(rot * rmax, W, H)
    ks = range(0, it + 1) if side == "one" else range(-it, it + 1)
    acc = 0
    for k in ks:
        a = sign * k * rot / it
        ca, sa = math.cos(a), math.sin(a)
        dx, dy = X - c[0], Y - c[1]
        acc = acc + sample(P, c[0] + ca * dx - sa * dy, c[1] + sa * dx + ca * dy)
    return acc / len(ks) * 255


def ref_zoom(P, amount, cx, cy, mode):
    H, W = P.shape[:2]
    X, Y = grid(H, W)
    c = (cx * W, cy * H)
    rmax = max(math.hypot(c[0] - a, c[1] - b) for a in (0, W) for b in (0, H))
    sa = math.sqrt(1 + amount / 100)
    it = 2 ** exponent((sa - 1) * rmax, W, H)
    acc = 0
    for k in range(-it, it + 1):
        if mode == "geometric":
            z = sa ** (k / it)
        else:                                              # linear per pass: 1 + k (S - 1) / n, inward 1 + k (1/S - 1) / n
            z = 1 + k * (sa - 1) / it if k >= 0 else 1 + (-k) * (1 / sa - 1) / it
        acc = acc + sample(P, c[0] + (X - c[0]) / z, c[1] + (Y - c[1]) / z)
    return acc / (2 * it + 1) * 255


# ============================================================================ sources
W, H = 200, 160
src = np.zeros((H, W, 4), np.uint8)
src[50:100, 60:110] = (230, 120, 30, 255)                  # opaque orange square
src[60:80, 140:150] = (40, 200, 90, 128)                   # half transparent green bar
src[120, 40] = (255, 255, 255, 255)                        # single white pixels
src[130:132, 150:152] = (255, 255, 255, 255)
write_png_rgba(OUT / "src.png", src)
P4 = src.astype(float) / 255
P4[..., :3] *= P4[..., 3:4]                                # premultiplied RGBA

DW, DH = 160, 160                                          # a lone white dot for the direction / length checks
dot = np.zeros((DH, DW, 4), np.uint8)
dot[80, 80] = 255
write_png_rgba(OUT / "dot.png", dot)

RW, RH = 240, 240                                          # radial: dots at radii 30 / 60 / 90 and a centre block
rad = np.zeros((RH, RW, 4), np.uint8)
for r_ in (30, 60, 90):
    rad[119:122, 119 + r_:122 + r_] = (255, 255, 255, 255)        # right of the centre (120, 120), 3 x 3
for r_ in (40, 80):
    a_ = math.radians(-30)
    x_, y_ = 120 + r_ * math.cos(a_), 120 + r_ * math.sin(a_)
    rad[int(y_) - 1:int(y_) + 2, int(x_) - 1:int(x_) + 2] = (255, 220, 120, 255)
rad[118:123, 118:123] = (60, 140, 250, 255)                # centre block (5 x 5 around pixel 120)
write_png_rgba(OUT / "rad.png", rad)
PR = rad.astype(float) / 255
PR[..., :3] *= PR[..., 3:4]


def scene(name, w, h, frames=1):
    return core.new_scene(name, 1, frames, width=w, height=h)


def blurred(png, w, h, effects, tag, frames=(1,)):
    sc = scene(tag, w, h, max(frames))
    L = core.image_layer("src", OUT / png, (0, 0, w, h), z=1, interpolation="Closest", effects=effects)
    return sc, L


# ============================================================================ registry
print("== registry")
cat = {r["id"]: r for r in fx.catalog()}
for k in motionfx.EFFECT_IDS:
    check(k in cat and cat[k]["stage"] == "comp", f"{k} registered, comp stage")
pd = {p["name"]: p for p in cat["directional_blur"]["params"]}
check(pd["length"]["keyable"] and pd["direction"]["keyable"] and not pd["side"]["keyable"], "directional_blur: length / direction keyable")
pr = {p["name"]: p for p in cat["radial_blur"]["params"]}
check(all(pr[n]["keyable"] for n in ("amount", "center_x", "center_y")) and not pr["type"]["keyable"], "radial_blur: amount / centre keyable")
e = fx.radial_blur(10, center=(0.25, 0.75), type="zoom")
check(e.params["center_x"] == 0.25 and e.params["center_y"] == 0.75 and e.params["type"] == "zoom", f"radial_blur factory {e.params}")
check(raises(lambda: fx.directional_blur(-1)), "negative length rejected")
check(raises(lambda: fx.directional_blur(5, 0, "left")), "bad side rejected")
check(raises(lambda: fx.radial_blur(5, type="swirl")), "bad radial type rejected")

# ============================================================================ directional blur
print("== directional_blur")
sc, _ = blurred("src.png", W, H, [], "plain")
plain = render(sc, "plain")
sc, _ = blurred("src.png", W, H, [fx.directional_blur(0, 30)], "len0")
check(float(np.abs(render(sc, "len0") - plain).max()) == 0, "length 0 = untouched layer")

DIR_CASES = [("d24_h", 24, 90, "both"), ("d17_v", 17, 0, "both"), ("d30_o", 30, 30, "both"), ("d20_one", 20, 90, "one"),
             ("d11_o", 11, -60, "both")]
REND = {}
for tag, L_, d_, side in DIR_CASES:
    sc, _ = blurred("src.png", W, H, [fx.directional_blur(L_, d_, side)], tag)
    got = render(sc, tag)
    REND[tag] = got
    exp = ref_directional(P4, L_, d_, side)[..., :3]
    cmp(f"directional_blur({L_}, {d_}, {side!r}) vs numpy", got, exp, 1.5, 0.05)
sim = kcheck.similarity(ref_directional(P4, 30, 30)[..., :3].round(), REND["d30_o"], scale=1)
check(sim["score"] >= 99.0, f"check.similarity directional_blur(30, 30) vs numpy: {sim['score']:.2f}")
STATS["similarity_directional"] = round(sim["score"], 2)

# edge ramp of the orange square (horizontal, L = 24): 0 < v < 230 over L px on each side, centred on the edge
row = REND["d24_h"][75, :, 0]
ramp = np.nonzero((row > 0) & (row < 229.5))[0]
left = ramp[ramp < 85]
check(abs(len(left) - 24) <= 1 and abs((left[0] + left[-1]) / 2 + 0.5 - 60) <= 0.6,
      f"edge ramp: {len(left)} px wide (L = 24), centred at {(left[0] + left[-1]) / 2 + 0.5:.1f} (edge at 60)")

# a lone dot: streak along the AE direction, symmetric, total length L
for L_, d_ in ((40, 30), (40, 90), (30, 0), (36, 135)):
    sc, _ = blurred("dot.png", DW, DH, [fx.directional_blur(L_, d_)], f"dot_{L_}_{d_}")
    a = render(sc, f"dot_{L_}_{d_}")[..., 0]
    ys, xs = np.nonzero(a > 0)
    wts = a[ys, xs]
    mx, my = (xs * wts).sum() / wts.sum(), (ys * wts).sum() / wts.sum()
    cov = np.cov(np.stack([xs - mx, ys - my]), aweights=wts)
    ev, vec = np.linalg.eigh(cov)
    v = vec[:, 1]
    t = math.radians(d_)
    ang = math.degrees(math.acos(min(1.0, abs(v[0] * math.sin(t) - v[1] * math.cos(t)))))
    proj = (xs - 80) * math.sin(t) - (ys - 80) * math.cos(t)
    ext = proj.max() - proj.min()
    mass = a.sum() / 255
    check(ang < 1.0 and abs(mx - 80) < 0.15 and abs(my - 80) < 0.15 and abs(ext - L_) <= 2.0 and abs(mass - 1) < 0.15,
          f"dot directional_blur({L_}, {d_}): axis off by {ang:.2f} deg, centroid ({mx:.2f}, {my:.2f}) (80, 80), "
          f"extent {ext:.1f} px (L {L_}), mass {mass:.3f} (8-bit rounding of ~255 / L per px)")

# one side: the streak runs from the dot along the direction vector (0 deg = up)
sc, _ = blurred("dot.png", DW, DH, [fx.directional_blur(30, 0, "one")], "dot_one")
a = render(sc, "dot_one")[..., 0]
ys, xs = np.nonzero(a > 0)
check(ys.min() >= 49 and ys.max() == 80 and set(xs) == {80}, f"side='one' direction 0: rows {ys.min()}..{ys.max()} (streak upwards from row 80)")

# keyed length / direction = static at the same value
sc, L = blurred("src.png", W, H, [fx.directional_blur(0, 90)], "dkey", frames=(1, 2, 3))
sc.frame_end = 3
h = fx.of(L)[0]
h.key("length", 0, 1, curve="linear")
h.key("length", 24, 3)
kd = render(sc, "dkey", (1, 2, 3))
sc2, _ = blurred("src.png", W, H, [fx.directional_blur(12, 90)], "d12")
cmp("keyed length frame 2 (12) = static 12", kd[2], render(sc2, "d12"), 0)
cmp("keyed length frame 3 (24) = static 24", kd[3], REND["d24_h"], 0)
cmp("keyed length frame 1 (0) = untouched", kd[1], plain, 0)
sc, L = blurred("src.png", W, H, [fx.directional_blur(24, 0)], "dkey2", frames=(1, 2))
sc.frame_end = 2
fx.of(L)[0].key("direction", 0, 1, curve="linear")
fx.of(L)[0].key("direction", 90, 3)
kd = render(sc, "dkey2", (2,))
sc2, _ = blurred("src.png", W, H, [fx.directional_blur(24, 45)], "d45")
cmp("keyed direction frame 2 (45) = static 45", kd, render(sc2, "d45"), 1.0)

# on a group: the blur of the members' composite
sc = scene("dgroup", W, H)
a1 = core.color_layer("a1", (40, 40, 40, 40), "#e07020", z=1)
a2 = core.color_layer("a2", (100, 70, 50, 30), "#2080e0", z=2)
core.group("G", [a1, a2], effects=[fx.directional_blur(20, 60)])
comp = np.zeros((H, W, 4))
comp[40:80, 40:80] = (224 / 255, 112 / 255, 32 / 255, 1)
comp[70:100, 100:150] = (32 / 255, 128 / 255, 224 / 255, 1)
cmp("group directional_blur(20, 60) vs numpy on the composite", render(sc, "dgroup"), ref_directional(comp, 20, 60)[..., :3], 1.5, 0.05)

# ============================================================================ radial blur
print("== radial_blur")
sc, _ = blurred("rad.png", RW, RH, [fx.radial_blur(20, type="spin")], "spin20")
sp = render(sc, "spin20")
check(np.abs(sp[120, 120] - rad[120, 120, :3]).max() <= 1, f"spin: centre pixel unchanged {sp[120, 120]} vs {rad[120, 120, :3]}")
exp = ref_spin(PR, 20, 0.5, 0.5)[..., :3]
cmp("spin 20 deg vs numpy", sp, exp, 3.0, 0.1)
sim = kcheck.similarity(exp.round(), sp, scale=1)
check(sim["score"] >= 98.0, f"check.similarity spin vs numpy: {sim['score']:.2f}")
STATS["similarity_spin"] = round(sim["score"], 2)
arcs = []
for r_ in (30, 60, 90):
    ys, xs = np.nonzero(sp[..., 0] > 2)
    rr = np.hypot(xs + 0.5 - 120, ys + 0.5 - 120)
    sel = np.abs(rr - (r_ + 1)) < 3
    angs = np.degrees(np.arctan2(ys[sel] + 0.5 - 120, xs[sel] + 0.5 - 120))
    w_ = sp[ys[sel], xs[sel], 0]
    span = angs.max() - angs.min()
    arcs.append(math.radians(span) * (r_ + 1))
    mean = (angs * w_).sum() / w_.sum()
    dot_deg = math.degrees(3 / (r_ + 0.5))                  # the 3 px dot's own angular size
    at = math.degrees(math.atan2(0.5, r_ + 0.5))            # the dot's centre is (r + 0.5, 0.5) px from the frame centre
    check(20 - 0.5 <= span <= 20 + dot_deg + 0.5 and abs(mean - at) < 0.3,
          f"spin arc at r {r_}: {span:.1f} deg (20 .. 20 + dot {dot_deg:.1f}), centred at {mean:.2f} deg (dot at {at:.2f})")
lin = [a_ / arcs[0] for a_ in arcs]
check(abs(lin[1] - 60 / 30) < 0.25 and abs(lin[2] - 90 / 30) < 0.35,
      f"spin arc length grows with the radius: ratios {lin[1]:.2f}, {lin[2]:.2f} (2, 3; the dot size adds a little)")

sc, _ = blurred("rad.png", RW, RH, [fx.radial_blur(20, type="spin", side="one")], "spin_one")
so = render(sc, "spin_one")
best = min((float(np.abs(so - ref_spin(PR, 20, .5, .5, "one", sg)[..., :3]).mean()), sg) for sg in (1.0, -1.0))
exp1 = ref_spin(PR, 20, .5, .5, "one", best[1])[..., :3]
cmp(f"spin side='one' vs numpy (sense {'+' if best[1] > 0 else '-'} in screen coords)", so, exp1, 3.0, 0.1)
STATS["spin_one_sense"] = best[1]

sc, _ = blurred("rad.png", RW, RH, [fx.radial_blur(40, type="zoom")], "zoom40")
zo = render(sc, "zoom40")
check(np.abs(zo[120, 120] - rad[120, 120, :3]).max() <= 1, f"zoom: centre pixel unchanged {zo[120, 120]}")
errs = {m: float(np.abs(zo - ref_zoom(PR, 40, .5, .5, m)[..., :3]).mean()) for m in ("geometric", "linear")}
mode = min(errs, key=errs.get)
print(f"  zoom step law: mean err geometric {errs['geometric']:.3f}, linear {errs['linear']:.3f} -> {mode}")
cmp(f"zoom 40 vs numpy ({mode} steps)", zo, ref_zoom(PR, 40, .5, .5, mode)[..., :3], 6.0, 0.15)
STATS["zoom_law"] = mode
sa = math.sqrt(1.4)
for r_ in (40, 80):
    a_ = math.radians(-30)
    x0, y0 = 120 + r_ * math.cos(a_), 120 + r_ * math.sin(a_)
    ys, xs = np.nonzero(zo[..., 2] > 3)                     # the yellow dots (blue 120)
    dd = np.hypot(xs + 0.5 - x0, ys + 0.5 - y0)
    sel = (dd < r_ * 0.3) & (np.abs(np.degrees(np.arctan2(ys + 0.5 - 120, xs + 0.5 - 120)) + 30) < 8)
    w_ = zo[ys[sel], xs[sel], 2]
    px_, py_ = xs[sel] + 0.5 - 120, ys[sel] + 0.5 - 120
    cov = np.cov(np.stack([px_, py_]), aweights=w_)
    v = np.linalg.eigh(cov)[1][:, 1]
    off = math.degrees(math.acos(min(1, abs(v[0] * math.cos(a_) + v[1] * math.sin(a_)))))
    rr = np.hypot(px_, py_)
    check(off < 2.0 and abs(rr.min() - r_ / sa) <= 2.5 and abs(rr.max() - r_ * sa) <= 2.5,
          f"zoom streak at r {r_}: axis {off:.2f} deg off the line to the centre, spans r {rr.min():.1f}..{rr.max():.1f} "
          f"(r/sqrt(S) {r_ / sa:.1f} .. r*sqrt(S) {r_ * sa:.1f})")

# keyed amount / centre = static at the same value
sc, L = blurred("rad.png", RW, RH, [fx.radial_blur(0, type="spin")], "rkey", frames=(1, 2))
sc.frame_end = 2
fx.of(L)[0].key("amount", 0, 1, curve="linear")
fx.of(L)[0].key("amount", 40, 3)
kr = render(sc, "rkey", (1, 2))
check(float(np.abs(kr[1] - render(blurred("rad.png", RW, RH, [], "radplain")[0], "radplain")).max()) == 0,
      "keyed spin amount 0 at frame 1 = untouched")
sc2, _ = blurred("rad.png", RW, RH, [fx.radial_blur(20, type="spin", center=(0.5, 0.5))], "spin20b")
st = render(sc2, "spin20b")
# a keyed amount uses the frame diagonal as the farthest radius only when the centre is keyed; here rmax is the same
cmp("keyed spin amount frame 2 (20) = static 20", kr[2], st, 1.0)
sc, L = blurred("rad.png", RW, RH, [fx.radial_blur(30, type="zoom", center=(0.5, 0.5))], "ckey", frames=(1, 2))
sc.frame_end = 2
fx.of(L)[0].key("center_x", 0.3, 1, curve="linear")
fx.of(L)[0].key("center_x", 0.5, 3)
kc = render(sc, "ckey", (2,))
sc2, _ = blurred("rad.png", RW, RH, [fx.radial_blur(30, type="zoom", center=(0.4, 0.5))], "c04")
c04 = render(sc2, "c04")
cmp("keyed centre_x frame 2 (0.4) ~ static 0.4 (keyed: more samples, rmax = diagonal)", kc, c04, 6.0, 0.15)
sc, _ = blurred("rad.png", RW, RH, [fx.radial_blur(20, type="spin", quality="low")], "spinlow")
lo = render(sc, "spinlow")
d_lo = float(np.abs(lo - sp).mean())
check(0 < d_lo < 1.0, f"quality='low' renders, close to 'high' (mean diff {d_lo:.3f})")

# ============================================================================ posterize time
print("== posterize_time")
PW, PH = 200, 100
sc = scene("post", PW, PH, 30)
m1 = core.color_layer("m1", (0, 20, 20, 20), "#ffffff", z=1, effects=[fx.brightness(1.0)])
core.key_position(m1, 0, 20, 1, curve="linear")
core.key_position(m1, 145, 20, 30)                         # 5 px / frame
fx.of(m1)[0].key("amount", 0.2, 1, curve="linear")
fx.of(m1)[0].key("amount", 1.0, 30)
core.key_opacity(m1, 0.5, 1, curve="linear")
core.key_opacity(m1, 1.0, 30)
core.visible(m1, 1, 30)
m2 = core.color_layer("m2", (100, 60, 30, 20), "#ff0000", z=2)
anim.key_rotation(m2, 0, 1)
anim.key_rotation(m2, 87, 30)


def fcurves(o):
    roles = anim._roles(o)
    out = []
    for idb in roles[:3]:
        if idb is not None:
            out += [fc for fc, _, drv in anim._action_fcurves(idb) if not drv]
    return out


def raw_eval(fc, t):
    ms = [m for m in fc.modifiers if m.type == "STEPPED"]
    for m in ms:
        m.mute = True
    v = fc.evaluate(t)
    for m in ms:
        m.mute = False
    return v


rows = motionfx.posterize_time(m1, 10)                     # 30 fps -> step 3, offset 1
rows2 = motionfx.posterize_time(m2, 12)                    # step 2.5
paths = sorted({r_["path"] for r_ in rows})
check({"position", "Opacity", '["k2d_fx_0_amount"]'} <= set(paths) and all(r_["step"] == 3 for r_ in rows),
      f"posterize_time(m1, 10): step 3 on {paths}")
check(rows2 and all(r_["path"] == "rig.rotation" and abs(r_["step"] - 2.5) < 1e-9 for r_ in rows2), f"posterize_time(m2, 12) on the pivot: {[r_['path'] for r_ in rows2]}")
hide = [fc for fc in fcurves(m1) if fc.data_path == "hide_render"]
check(hide and not any(m.type == "STEPPED" for fc in hide for m in fc.modifiers), "visibility keys are not posterized")
worst = 0.0
n_fc = 0
for o, step in ((m1, 3.0), (m2, 2.5)):
    for fc in fcurves(o):
        if fc.data_path in ("hide_render", "hide_viewport"):
            continue
        n_fc += 1
        for f in range(1, 31):
            t = 1 + math.floor((f - 1) / step) * step
            worst = max(worst, abs(fc.evaluate(f) - raw_eval(fc, t)))
check(n_fc >= 6 and worst < 1e-5, f"{n_fc} F-curves: value(f) = unmodified curve at 1 + floor((f - 1) / step) * step, frames 1..30 (max diff {worst:.2e})")
fcx = next(fc for fc in fcurves(m1) if fc.data_path == "location" and fc.array_index == 0)
vals = [round(fcx.evaluate(f), 6) for f in range(1, 11)]
changes = [f for f in range(2, 11) if vals[f - 1] != vals[f - 2]]
check(changes == [4, 7, 10], f"x changes only on frames {changes} (expect 4, 7, 10)")
pp = render(sc, "post", (1, 2, 3, 4, 5, 7))
lefts = {f: int(np.nonzero(pp[f][30, :, 0] > 0)[0][0]) for f in pp}
check(lefts == {1: 0, 2: 0, 3: 0, 4: 15, 5: 15, 7: 30}, f"rendered left edge per frame {lefts} (5 px / frame, held 3 frames)")
check(float(np.abs(pp[2] - pp[1]).max()) == 0 and float(np.abs(pp[3] - pp[1]).max()) == 0, "frames 2, 3 identical to frame 1 (all keyed values held)")
desc = {r_["name"]: r_ for r_ in readback.describe(sc)}
k_pos = next(k for k in desc["m1"]["keys"] if k["path"] == "position")
mods = k_pos.get("modifiers", [])
check(mods and all(m["type"] == "STEPPED" and abs(m["frame_step"] - 3) < 1e-6 and m["frame_offset"] == 1 for m in mods),
      f"readback position key row reports the modifier: {mods[:1]}")
amt = desc["m1"]["effects"][0]["params"]["amount"]
check(isinstance(amt, dict) and any(m["type"] == "STEPPED" for m in amt.get("modifiers", [])), "readback effect parameter keys report the modifier")
op_ = desc["m1"]["opacity"]
check(isinstance(op_, dict) and any(m["type"] == "STEPPED" for m in op_.get("modifiers", [])), "readback opacity keys report the modifier")
print(f"  INFO readback position values at the keys: {k_pos['values']} (keys were [0, 20] and [145, 20]; describe evaluates "
      "the curve WITH modifiers, so a key off the step grid reads as the stepped value)")
info = motionfx.posterize_info(m1)
check(info and all(i_["kit"] and abs(i_["fps"] - 10) < 1e-6 for i_ in info), f"posterize_info: {len(info)} rows at 10 fps")
x5 = raw_eval(fcx, 5)
n_rm = motionfx.clear_posterize_time(m1)
left = [m for fc in fcurves(m1) for m in fc.modifiers if m.type == "STEPPED"]
check(n_rm >= 4 and not left and abs(fcx.evaluate(5) - x5) < 1e-7 and abs(fcx.evaluate(5) - fcx.evaluate(4)) > 1e-3,
      f"clear_posterize_time removed {n_rm}; x moves every frame again")
motionfx.posterize_time(m2, None)
check(not motionfx.posterize_info(m2), "posterize_time(target, None) removes it")
g1 = core.color_layer("g1", (0, 70, 10, 10), "#00ff00", z=3)
g2 = core.color_layer("g2", (20, 70, 10, 10), "#0000ff", z=4)
for gl in (g1, g2):
    core.key_offset(gl, 0, 0, 1, curve="linear")
    core.key_offset(gl, 58, 0, 30)
G = core.group("Gp", [g1, g2])
rows = motionfx.posterize_time(G, 15)
check({r_["layer"] for r_ in rows} == {"g1", "g2"} and all(r_["step"] == 2 for r_ in rows), f"group: members posterized {sorted({r_['layer'] for r_ in rows})}")
check(raises(lambda: motionfx.posterize_time(m1, -3)), "negative fps rejected")

# ============================================================================ motion blur
print("== motion_blur")
MW, MH = 240, 100


def mb_scene(name, group=False, static=False):
    sc = scene(name, MW, MH, 3)
    b1 = core.color_layer("b1", (40, 10, 60, 30), "#ffffff", z=1)
    b2 = core.color_layer("b2", (40, 60, 60, 30), "#ffffff", z=2)
    for b, y in ((b1, 10), (b2, 60)):
        core.key_position(b, 40, y, 1, curve="linear")
        core.key_position(b, 120, y, 3)                    # 40 px / frame
    if static:
        core.color_layer("s1", (180.3, 45.6, 30.5, 10.2), "#36c5f0", z=3)
        core.ring_layer("s2", 200, 80, 12, 3, "#ffcc00", z=4)
    g = core.group("Gm", [b1, b2]) if group else None
    return sc, b1, b2, g


def ramp_of(rowv):
    part = np.nonzero((rowv > 0) & (rowv < 255))[0]
    left = part[part < 110]
    return left


def ramp_err(rowv, x_edge, width):
    xs = np.arange(len(rowv))
    exp = np.clip((xs + 0.5 - (x_edge - width / 2)) / width, 0, 1) * 255
    sel = slice(int(x_edge - width), int(x_edge + width))
    d = np.abs(rowv[sel] - exp[sel])
    return float(d.max()), float(d.mean())


sc, b1, b2, _ = mb_scene("mb_off", static=True)
off = render(sc, "mb_off", (2,))
check(len(ramp_of(off[25, :, 0])) == 0, "no motion blur: hard edges")
sc, b1, b2, _ = mb_scene("mb_frame", static=True)
info = motionfx.motion_blur(sc, 180, samples=16)
check(info["on"] and info["mode"] == "frame" and info["shutter_angle"] == 180 and info["position"] == "CENTER", f"motion_blur(scene) info {info}")
fr = render(sc, "mb_frame", (2,))
for y_ in (25, 75):
    lr = ramp_of(fr[y_, :, 0])
    mx_, mn_ = ramp_err(fr[y_, :, 0], 80, 20)
    check(abs(len(lr) - 20) <= 1 and mx_ <= 12 and mn_ <= 4,
          f"whole frame, 180 deg, row {y_}: ramp {len(lr)} px (40 px/frame * 0.5 = 20), vs linear ramp max {mx_:.1f} mean {mn_:.2f}")
STATS["mb_ramp_max_err"] = round(ramp_err(fr[25, :, 0], 80, 20)[0], 2)
st_in = (slice(48, 54), slice(183, 208))                  # inside the static rect, away from its edges
d_edge = float(np.abs(fr[40:100, 170:220] - off[40:100, 170:220]).max())
check(float(np.abs(fr[st_in] - off[st_in]).max()) == 0 and d_edge <= 24,
      f"whole frame: static layers sharing the moving layers' view layer: interior unchanged, edges within {d_edge:.0f} "
      "(Eevee's tile-based velocity gather reaches static edges near motion)")
STATS["mb_static_edge_whole_frame"] = d_edge
motionfx.motion_blur(sc, 90, samples=16)
q = render(sc, "mb_90", (2,))
check(abs(len(ramp_of(q[25, :, 0])) - 10) <= 1, f"90 deg: ramp {len(ramp_of(q[25, :, 0]))} px (expect 10)")
with warnings.catch_warnings(record=True) as w_:
    warnings.simplefilter("always")
    motionfx.motion_blur(sc, 180, shutter_phase=0, samples=16)
check(not w_ and sc.render.motion_blur_position == "START", "phase 0 -> START, no warning")
st = render(sc, "mb_start", (2,))
mid_c = np.interp(127.5, fr[25, 60:100, 0], np.arange(60, 100) + 0.5)
mid_s = np.interp(127.5, st[25, 70:110, 0], np.arange(70, 110) + 0.5)
check(abs((mid_s - mid_c) - 10) <= 1.5, f"phase 0 (START) moves the ramp by {mid_s - mid_c:.1f} px (expect +10: shutter [f, f + 0.5])")
with warnings.catch_warnings(record=True) as w_:
    warnings.simplefilter("always")
    motionfx.motion_blur(sc, 180, shutter_phase=-30)
check(len(w_) == 1 and "not native" in str(w_[0].message), "a non-native phase warns")
motionfx.clear_motion_blur(sc)
cl = render(sc, "mb_cleared", (2,))
check(float(np.abs(cl - off).max()) == 0 and not motionfx.motion_blur_info(sc)["on"] and sc.eevee.taa_render_samples == 1,
      "clear_motion_blur(scene): identical to the unblurred render, samples back to 1")

sc_s = scene("mb_static_only", MW, MH, 1)
core.color_layer("s1", (180.3, 45.6, 30.5, 10.2), "#36c5f0", z=3)
core.ring_layer("s2", 200, 80, 12, 3, "#ffcc00", z=4)
s_off = render(sc_s, "mb_static_off")
motionfx.motion_blur(sc_s, 180, samples=16)
check(float(np.abs(render(sc_s, "mb_static_on") - s_off).max()) == 0, "a scene without motion: identical with motion blur on (16 samples, filter 0)")

sc, b1, b2, _ = mb_scene("mb_layer", static=True)
motionfx.motion_blur(b1, 180, samples=16)
ly = render(sc, "mb_layer", (2,))
check(abs(len(ramp_of(ly[25, :, 0])) - 20) <= 1 and len(ramp_of(ly[75, :, 0])) == 0
      and float(np.abs(ly[50:100] - off[50:100]).max()) == 0,
      f"per layer: b1 ramp {len(ramp_of(ly[25, :, 0]))} px, b2 ramp {len(ramp_of(ly[75, :, 0]))} px; b2 and the static layers "
      "pixel-identical to the unblurred render")
check([e_["id"] for e_ in readback.describe(sc)[0]["effects"]] == ["motion_blur"], "the switch shows in readback.describe as effect 'motion_blur'")
fl = {vl.name: vl.use_motion_blur for vl in sc.view_layers}
check(sum(fl.values()) == 1, f"one view layer flagged {fl}")
inf = motionfx.motion_blur_info(sc)
check(inf["mode"] == "layers" and inf["layers"] == ["b1"], f"info {inf}")
motionfx.clear_motion_blur(b1)
check(float(np.abs(render(sc, "mb_layer_cleared", (2,)) - off).max()) == 0 and "k2d_fx" not in b1.obj,
      "clear_motion_blur(layer): back to the unblurred render, stack removed")
# switch removal keeps the keys of later effects
sc, b1, b2, _ = mb_scene("mb_keep")
motionfx.motion_blur(b1)
fx.add(b1, fx.brightness(1.0))
fx.of(b1)[1].key("amount", 0.5, 1)
fx.of(b1)[1].key("amount", 1.0, 3)
motionfx.clear_motion_blur(b1)
hs = fx.of(b1)
check(len(hs) == 1 and hs[0].id == "brightness" and core._prop_animated(b1.obj, "k2d_fx_0_amount"),
      "removing the switch keeps the later effect and its keys (renamed to index 0)")

sc, b1, b2, G = mb_scene("mb_group", group=True)
motionfx.motion_blur(G, 180, samples=16)
gr = render(sc, "mb_group", (2,))
check(abs(len(ramp_of(gr[25, :, 0])) - 20) <= 1 and abs(len(ramp_of(gr[75, :, 0])) - 20) <= 1, "group switch: every member blurred")

for steps in (1, 8):
    sc = scene(f"mb_ring{steps}", MW, MH, 3)
    R = core.ring_layer("r", 40, 50, 10, 6, "#ffffff", z=1)
    core.key_ring(R, cx=40, frame=1, curve="linear")
    core.key_ring(R, cx=120, frame=3)
    motionfx.motion_blur(R, 180, samples=16, steps=steps)
    rg = render(sc, f"mb_ring{steps}", (2,))[50, :, 0]
    mid = int(((rg > 20) & (rg < 200)).sum())
    if steps == 1:
        check(mid <= 2, f"keyed ring centre (material key), steps 1: not blurred ({mid} mid-grey px)")
    else:
        check(mid >= 30, f"keyed ring centre, steps 8: blurred over sub-frames ({mid} mid-grey px)")
check(raises(lambda: motionfx.motion_blur(sc, 0)), "shutter angle 0 rejected")

# ============================================================================ save + reopen
print("== save / reopen")
sc = scene("persist", RW, RH, 3)
A = core.image_layer("A", OUT / "rad.png", (0, 0, RW, RH), z=1, interpolation="Closest",
                     effects=[fx.directional_blur(0, 30), fx.radial_blur(12, type="spin")])
fx.of(A)[0].key("length", 0, 1, curve="linear")
fx.of(A)[0].key("length", 20, 3)
B = core.color_layer("B", (20, 180, 40, 30), "#ff8800", z=2, effects=[fx.radial_blur(0, center=(0.2, 0.8), type="zoom")])
fx.of(B)[0].key("amount", 0, 1, curve="ease-out")
fx.of(B)[0].key("amount", 50, 3)
C = core.color_layer("C", (10, 10, 40, 20), "#ffffff", z=3)
core.key_position(C, 10, 10, 1, curve="linear")
core.key_position(C, 90, 10, 3)
motionfx.motion_blur(C, 180, samples=8)
D = core.color_layer("D", (10, 200, 20, 20), "#00ffcc", z=4)
core.key_position(D, 10, 200, 1, curve="linear")
core.key_position(D, 200, 200, 3)
motionfx.posterize_time(D, 15)
FR = [1, 2, 3]
orig = render(sc, "persist", FR)
desc = json.loads(json.dumps(readback.describe(sc), sort_keys=True))
blend = OUT / "persist.blend"
core.save(blend)
RE = OUT / "persist_reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend),
       str(HERE / "reopen.py"), "--", str(RE)] + [str(f) for f in FR]
res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(res.returncode == 0, f"fresh Blender reopen+render exit code {res.returncode}"
      + ("" if res.returncode == 0 else "\n" + (res.stdout or "")[-1200:] + (res.stderr or "")[-400:]))
if res.returncode == 0:
    note = [ln for ln in (res.stdout or "").splitlines() if ln.startswith("[reopen]")]
    for ln in note:
        print("  " + ln)
    for f in FR:
        again = core.pixels(RE / f"F{f:04d}.png")
        d = float(np.abs(again - orig[f]).max())
        check(d == 0 and orig[f].max() > 0, f"reopened frame {f} identical to the original render (max diff {d:.0f})")
    d2 = json.loads((RE / "describe.json").read_text())
    check(d2 == desc, "readback.describe rows identical after reopen")
    mb2 = json.loads((RE / "mb.json").read_text())
    check(mb2["on"] and mb2["layers"] == ["C"] and mb2["samples"] == 8, f"motion_blur_info after reopen {mb2}")

(OUT / "stats.json").write_text(json.dumps(STATS, indent=1))
print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
