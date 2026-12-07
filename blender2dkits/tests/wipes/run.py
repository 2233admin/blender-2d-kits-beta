"""blender2dkits wipes test: AE Transition effects (blender2dkits.wipes) vs numpy references of their formulas.

Run from the package folder:  python tools/run.py tests/wipes/run.py   (or python local_env.py run tests/wipes/run.py)

A white opaque frame-sized layer on the black backdrop: a PNG value is 255 * coverage. References are the docstring
formulas in float64 numpy; exact parts must agree within TOL code values (GPU math: approximate division / atan). Plus the
defining properties: half-alpha line position vs completion, ramp width = feather, 0 % untouched, 100 % gone (through the
keyed path too), radial sector angle, stripe period and visible fraction, iris radius, block dissolve fraction / monotone /
seed, gradient threshold; keyed parameters across frames; groups, adjustment layer, layer gradient; save + reopen.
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
from blender2dkits import check as kcheck, comp, core, fx, readback, wipes
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
W, H = 200, 120
TOL = 1.0
XS = np.arange(W) + 0.5
YS = np.arange(H) + 0.5
X, Y = np.meshgrid(XS, YS)
STATS = {}


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def write_png_rgba(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


white = np.full((H, W, 4), 255, np.uint8)
write_png_rgba(OUT / "white.png", white)
colsrc = np.zeros((H, W, 4), np.uint8)
colsrc[..., 0] = (np.arange(W) * 255 // (W - 1))[None, :]
colsrc[..., 1] = (np.arange(H) * 255 // (H - 1))[:, None]
colsrc[..., 2] = 90
colsrc[..., 3] = 255
colsrc[30:70, 40:120, 3] = 128                          # a half-transparent patch
write_png_rgba(OUT / "col.png", colsrc)

_n = [0]


def render(effects, frames=(1,), src="white.png", keys=None, setup=None):
    """Render a frame-sized layer with `effects`; keys = [(effect index, param, value, frame), ...]. Returns {frame: RGB}."""
    _n[0] += 1
    tag = f"r{_n[0]:03d}"
    sc = core.new_scene(tag, 1, max(frames), width=W, height=H)
    L = core.image_layer("src", OUT / src, (0, 0, W, H), z=1, interpolation="Closest", effects=effects)
    for i, prm, v, f in keys or ():
        fx.of(L)[i].key(prm, v, f)
    if setup:
        setup(sc, L)
    paths = core.render(sc, list(frames), OUT / tag)
    return {f: core.pixels(p) for f, p in zip(frames, paths)}


def r1(effects, **kw):
    return render(effects, **kw)[1]


def cmp(label, got, exp, tol=TOL, key=None):
    err = float(np.abs(got - exp).max())
    check(err <= tol + 1e-6, f"{label}: max err {err:.3f} (tol {tol})")
    if key:
        STATS[key] = max(STATS.get(key, 0.0), err)
    return err


def cov_of(rgb):
    return rgb[..., 1] / 255.0


def ramp(d, w):
    return np.clip(d / w + 0.5, 0, 1)


# ---------------------------------------------------------------- numpy references (the docstring formulas)
def ref_linear(c, angle, feather, box=(0, 0, W, H)):
    a = np.radians(angle)
    ux, uy = np.sin(a), -np.cos(a)
    bx, by, bw, bh = box
    d = abs(ux * bw) + abs(uy * bh)
    smin = (bx + bw / 2) * ux + (by + bh / 2) * uy - d / 2
    w = max(feather, 1.0)
    e = smin + c * (d + w) - w / 2
    return ramp(X * ux + Y * uy - e, w)


def ref_radial(c, start, center, mode, feather):
    cx, cy = center
    k = {"clockwise": 1, "counterclockwise": -1, "both": 0}[mode]
    m = np.radians(start) + k * c * np.pi
    vx, vy = X - cx, cy - Y
    rx = vx * np.cos(m) - vy * np.sin(m)
    ry = vy * np.cos(m) + vx * np.sin(m)
    rel = np.abs(np.arctan2(rx, ry))
    r = np.hypot(vx, vy)
    w = max(feather, 1.0)
    e = c * (np.pi * r + w) - w / 2
    return ramp(rel * r - e, w)


def ref_blinds(c, direction, width, feather):
    a = np.radians(direction)
    ux, uy = np.sin(a), -np.cos(a)
    d = abs(ux * W) + abs(uy * H)
    smin = (W / 2) * ux + (H / 2) * uy - d / 2
    w = max(feather, 1.0)
    half = width / 2
    s = X * ux + Y * uy - smin
    q = np.mod(s - c * half + half, width) - half
    h = c * (half + w) - w / 2
    return ramp(np.abs(q) - h, w)


def rho_of(px_, py_, center, points, rotation):
    cx, cy = center
    vx, vy = px_ - cx, cy - py_
    r = np.hypot(vx, vy)
    if not points:
        return r
    seg = 2 * np.pi / points
    th = np.arctan2(vx, vy) - np.radians(rotation)
    t = np.mod(th, seg) - seg / 2
    return r * np.cos(t) / np.cos(np.pi / points)


def ref_iris(c, center, feather, points=0, rotation=0.0, invert=False, box=(0, 0, W, H)):
    bx, by, bw, bh = box
    far = max(float(rho_of(np.array(qx), np.array(qy), center, points, rotation))
              for qx, qy in ((bx, by), (bx + bw, by), (bx, by + bh), (bx + bw, by + bh)))
    w = max(feather, 1.0)
    d = rho_of(X, Y, center, points, rotation)
    if invert:
        e = (1 - c) * (far + w) - w / 2
        return ramp(e - d, w), far
    e = c * (far + w) - w / 2
    return ramp(d - e, w), far


def soft_thr(lum, c, softness):
    s = max(softness / 100, 1e-4)
    return np.clip((lum - c * (1 + s) + s) / s, 0, 1)


def crossing(profile, coords):
    """First position where a 0..1 profile crosses 0.5 (linear interpolation), or None."""
    for i in range(len(profile) - 1):
        a, b = profile[i], profile[i + 1]
        if (a - 0.5) * (b - 0.5) <= 0 and a != b:
            return coords[i] + (0.5 - a) / (b - a) * (coords[i + 1] - coords[i])
    return None


# ================================================================ registry
print("== registry")
cat = {r["id"]: r for r in fx.catalog()}
for k in wipes.IDS:
    st = "shader" if k == "gradient_wipe_matte" else "comp"
    check(k in cat and cat[k]["stage"] == st, f"{k} registered, {st} stage")
check(fx.linear_wipe(30, 45, 8).params["angle"] == 45.0 and fx.linear_wipe(box=(1, 2, 3, 4)).params["box_w"] == 3.0,
      "linear_wipe positional args and box=")
check(fx.radial_wipe(wipe="CCW").params["wipe"] == "counterclockwise" and fx.radial_wipe().params["center_auto"] == 1
      and fx.radial_wipe(center=(10, 20)).params["center_auto"] == 0, "radial_wipe wipe aliases and center=")
check(fx.block_dissolve(block_width=7).params["block_height"] == 7.0, "block_dissolve block_height defaults to block_width")
for bad in (lambda: fx.linear_wipe(120), lambda: fx.radial_wipe(wipe="sideways"), lambda: fx.venetian_blinds(width=0),
            lambda: fx.linear_wipe(box=(0, 0, 0, 5)), lambda: fx.iris_wipe(center=5), lambda: fx.gradient_wipe(gradient=3)):
    try:
        bad()
        check(False, "bad argument rejected")
    except ValueError as e:
        check(True, f"bad argument rejected: {e}")

base = r1([])
check(float(base.min()) == 255, "white layer renders 255 everywhere")

# ================================================================ linear wipe
print("== linear_wipe")
for c, ang, fe in ((0.3, 90, 0), (0.5, 90, 20), (0.4, 0, 10), (0.6, 180, 0), (0.25, 270, 6), (0.45, 45, 12), (0.7, 200, 30)):
    got = r1([fx.linear_wipe(c * 100, ang, fe)])
    cmp(f"linear c={c} angle={ang} feather={fe} vs reference", got[..., 1], 255 * ref_linear(c, ang, fe), key="linear")
# edge position and ramp width (angle 90: the wipe travels left -> right, the left part goes first)
for c, fe in ((0.3, 0), (0.5, 20), (0.8, 8)):
    got = cov_of(r1([fx.linear_wipe(c * 100, 90, fe)]))
    w = max(fe, 1)
    exp = c * (W + w) - w / 2
    xc = crossing(got[H // 2], XS)
    check(xc is not None and abs(xc - exp) <= 0.5, f"linear angle 90 c={c} feather={fe}: half-alpha x {xc} vs {exp:.2f} (<= 0.5 px)")
    if fe >= 8:
        row = got[H // 2]
        lo, hi = crossing(row - 0.1 + 0.5, XS), crossing(row - 0.9 + 0.5, XS)       # where the ramp passes 10 % and 90 %
        check(lo is not None and hi is not None and abs((hi - lo) - 0.8 * fe) <= 1.0,
              f"linear feather {fe}: 10-90 % ramp width {hi - lo:.2f} vs 0.8 * feather = {0.8 * fe:.2f}")
    check(got[H // 2, 0] < 0.01 and got[H // 2, -1] > 0.99, f"linear angle 90 c={c}: left gone, right kept (AE: 90 deg wipes left -> right)")
got = cov_of(r1([fx.linear_wipe(40, 0, 0)]))
check(got[-1, W // 2] < 0.01 and got[0, W // 2] > 0.99, "linear angle 0: bottom gone first (wipes bottom -> top)")
cmp("linear 0 % = untouched", r1([fx.linear_wipe(0, 90, 50)]), base)
cmp("linear 100 % = fully transparent", r1([fx.linear_wipe(100, 90, 50)]), 0 * base)
bx = (40, 20, 100, 60)
cmp("linear with box=(40, 20, 100, 60)", r1([fx.linear_wipe(50, 120, 10, box=bx)])[..., 1], 255 * ref_linear(0.5, 120, 10, bx), key="linear")
# coloured, half-transparent source: all four premultiplied channels scale by the coverage
cs = colsrc.astype(float)
pre = cs[..., :3] * (cs[..., 3:] / 255)
got = r1([fx.linear_wipe(45, 60, 25)], src="col.png")
cmp("linear on a coloured, half-transparent layer = premultiplied colour * coverage", got, pre * ref_linear(0.45, 60, 25)[..., None], tol=1.5,
    key="linear")
# keyed completion (hard cuts) through the socket path, 0 and 100 included, keyed angle and feather
KF = [(1, 0.0), (2, 35.0), (3, 80.0), (4, 100.0)]
fr = render([fx.linear_wipe(0, 90, 10)], frames=(1, 2, 3, 4),
            keys=[(0, "completion", v, f) for f, v in KF] + [(0, "angle", 90, 1), (0, "angle", 135, 3), (0, "feather", 10, 1),
                                                             (0, "feather", 3, 2)])
for f, v in KF:
    ang = 135 if f >= 3 else 90
    fe = 3 if f >= 2 else 10
    cmp(f"linear keyed frame {f} (completion {v}, angle {ang}, feather {fe})", fr[f][..., 1], 255 * ref_linear(v / 100, ang, fe),
        key="linear")

# ================================================================ radial wipe
print("== radial_wipe")
for c, st, cen, mode, fe in ((0.3, 0, None, "clockwise", 0), (0.55, 45, (70.5, 50.5), "clockwise", 8),
                             (0.4, 0, None, "counterclockwise", 4), (0.35, 90, (120.5, 70.5), "both", 0),
                             (0.8, 200, (30, 100), "clockwise", 15)):
    eff = fx.radial_wipe(c * 100, st, center=cen, wipe=mode, feather=fe)
    cc = cen or (W / 2, H / 2)
    got = r1([eff])
    cmp(f"radial c={c} start={st} centre={cc} {mode} feather={fe} vs reference", got[..., 1], 255 * ref_radial(c, st, cc, mode, fe),
        tol=1.5, key="radial")
    check(np.isfinite(got).all(), f"radial {mode}: finite everywhere (centre pixel included)")
# visible sector angle = 360 (1 - c), measured on an annulus far from the centre (feather 0)
cen = (100.5, 60.5)
for c, mode in ((0.25, "clockwise"), (0.6, "counterclockwise"), (0.5, "both")):
    got = cov_of(r1([fx.radial_wipe(c * 100, 30, center=cen, wipe=mode)]))
    r = np.hypot(X - cen[0], Y - cen[1])
    ring = (r > 40) & (r < 58)
    frac = float(got[ring].mean())
    check(abs(frac - (1 - c)) <= 0.012, f"radial {mode} c={c}: visible fraction of an annulus {frac:.4f} vs 1 - c = {1 - c:.3f}")
# clockwise: the first pixels to go are just clockwise of 12 o'clock
got = cov_of(r1([fx.radial_wipe(10, 0, center=cen)]))
check(got[10, 110] < 0.01 and got[10, 90] > 0.99, "radial clockwise from 12 o'clock: right of the top gone, left of the top kept")
got = cov_of(r1([fx.radial_wipe(10, 0, center=cen, wipe="counterclockwise")]))
check(got[10, 90] < 0.01 and got[10, 110] > 0.99, "radial counterclockwise: left of the top gone first")
cmp("radial 0 % = untouched (feather 30)", r1([fx.radial_wipe(0, 0, feather=30)]), base)
fr = render([fx.radial_wipe(0, 20, center=cen, feather=12)], frames=(1, 2, 3),
            keys=[(0, "completion", 0, 1), (0, "completion", 50, 2), (0, "completion", 100, 3)])
cmp("radial keyed 0 % (socket path) = untouched", fr[1], base)
cmp("radial keyed 50 %", fr[2][..., 1], 255 * ref_radial(0.5, 20, cen, "clockwise", 12), tol=1.5, key="radial")
cmp("radial keyed 100 % (socket path) = fully transparent", fr[3], 0 * base)

# ================================================================ venetian blinds
print("== venetian_blinds")
for c, d, wd, fe in ((0.3, 0, 20, 0), (0.5, 90, 16, 0), (0.6, 0, 24, 6), (0.45, 30, 18, 3), (0.2, 270, 33, 0)):
    got = r1([fx.venetian_blinds(c * 100, d, wd, fe)])
    cmp(f"blinds c={c} direction={d} width={wd} feather={fe} vs reference", got[..., 1], 255 * ref_blinds(c, d, wd, fe), key="blinds")
# period = width and visible fraction = 1 - c (direction 90: vertical stripes)
for c, wd in ((0.3, 20), (0.7, 25), (0.5, 33)):
    got = cov_of(r1([fx.venetian_blinds(c * 100, 90, wd)]))
    row = got[H // 2]
    ups = [XS[i] + (0.5 - row[i]) / (row[i + 1] - row[i]) for i in range(W - 1) if row[i] < 0.5 <= row[i + 1]]
    per = np.diff(ups)
    check(len(per) >= 3 and float(np.abs(per - wd).max()) <= 0.5, f"blinds width {wd}: stripe period {np.round(per, 2).tolist()}")
    nfull = int(W // wd) * wd
    frac = float(row[:nfull].mean())
    check(abs(frac - (1 - c)) <= 1.0 / wd + 1e-3, f"blinds c={c} width={wd}: visible fraction {frac:.4f} vs 1 - c = {1 - c:.2f} (+-1 px per stripe)")
got = cov_of(r1([fx.venetian_blinds(30, 0, 20)]))
check(got[-3, 50] < 0.01 and got[-15, 50] > 0.99 and float(np.abs(got - got[:, :1]).max()) == 0,
      "blinds direction 0: horizontal stripes, each erased from its lower side upwards")
fr = render([fx.venetian_blinds(0, 90, 20, 8)], frames=(1, 2, 3),
            keys=[(0, "completion", 0, 1), (0, "completion", 40, 2), (0, "completion", 100, 3), (0, "width", 20, 1), (0, "width", 30, 2)])
cmp("blinds keyed 0 % = untouched (feather 8)", fr[1], base)
cmp("blinds keyed 40 % with keyed width 30", fr[2][..., 1], 255 * ref_blinds(0.4, 90, 30, 8), key="blinds")
cmp("blinds keyed 100 % = fully transparent", fr[3], 0 * base)

# ================================================================ iris wipe
print("== iris_wipe")
for c, cen, fe, pts, rot, inv in ((0.4, None, 0, 0, 0, False), (0.6, (60.5, 40.5), 10, 0, 0, False),
                                  (0.5, None, 0, 5, 0, False), (0.35, (120, 70), 6, 6, 15, False),
                                  (0.3, None, 8, 0, 0, True), (0.55, (80, 60), 0, 4, 45, True)):
    cc = cen or (W / 2, H / 2)
    got = r1([fx.iris_wipe(c * 100, center=cen, feather=fe, points=pts, rotation=rot, invert=inv)])
    ref, far = ref_iris(c, cc, fe, pts, rot, inv)
    cmp(f"iris c={c} centre={cc} feather={fe} points={pts} rotation={rot} invert={inv} vs reference (R = {far:.2f})",
        got[..., 1], 255 * ref, tol=1.5, key="iris")
# radius vs completion along the row through the centre: hole edge at c (R + w) - w / 2, R = farthest corner
cen = (60.5, 60.5)
R = float(np.hypot(W - cen[0], cen[1]))
for c in (0.2, 0.5):
    got = cov_of(r1([fx.iris_wipe(c * 100, center=cen)]))
    row = got[60, 61:]
    xc = crossing(row, XS[61:])
    exp = cen[0] + c * (R + 1) - 0.5
    check(xc is not None and abs(xc - exp) <= 0.5, f"iris c={c}: hole edge x {xc} vs {exp:.2f} (R = {R:.2f}, farthest corner)")
fr = render([fx.iris_wipe(0, center=cen, feather=20)], frames=(1, 2, 3),
            keys=[(0, "completion", 0, 1), (0, "completion", 99, 2), (0, "completion", 100, 3), (0, "center_x", 60.5, 1)])
cmp("iris keyed 0 % = untouched", fr[1], base)
corner = cov_of(fr[2])[0, -1]
check(0 < corner < 1, f"iris keyed 99 %: only the farthest corner is still partly there ({corner:.3f})")
cmp("iris keyed 100 % = fully transparent (reaches the farthest corner)", fr[3], 0 * base)
cmp("iris invert 0 % = untouched", r1([fx.iris_wipe(0, invert=True, feather=10)]), base)
cmp("iris invert 100 % = gone", r1([fx.iris_wipe(100, invert=True, feather=10)]), 0 * base)

# ================================================================ block dissolve
print("== block_dissolve")
BW, BH = 10, 8
nbx, nby = W // BW, H // BH


def blocks(rgb):
    """Per-block coverage (top-left pixel of each block) and whether every block is uniform."""
    cv = cov_of(rgb)
    cells = cv[:nby * BH, :nbx * BW].reshape(nby, BH, nbx, BW)
    uniform = float((cells.max(axis=(1, 3)) - cells.min(axis=(1, 3))).max()) <= 1 / 255 + 1e-9
    return cells[:, 0, :, 0], uniform


gone_prev = np.zeros((nby, nbx), bool)
fr = render([fx.block_dissolve(0, BW, BH, seed=3)], frames=(1, 2, 3, 4, 5),
            keys=[(0, "completion", v, f) for f, v in ((1, 0), (2, 25), (3, 50), (4, 75), (5, 100))])
N = nbx * nby
for f, v in ((1, 0), (2, 25), (3, 50), (4, 75), (5, 100)):
    b, uni = blocks(fr[f])
    gone = b < 0.5
    frac = float(gone.mean())
    tol = 3 * np.sqrt(N * (v / 100) * (1 - v / 100)) / N + 1 / N
    check(uni and abs(frac - v / 100) <= tol, f"block dissolve {v} %: {gone.sum()} of {N} blocks gone ({frac:.3f}, tol {tol:.3f}), blocks uniform {uni}")
    check(bool((gone | ~gone_prev).all()), f"block dissolve {v} %: no block comes back (monotone)")
    gone_prev = gone
cmp("block dissolve keyed 0 % = untouched", fr[1], base)
cmp("block dissolve keyed 100 % = fully transparent", fr[5], 0 * base)
a = r1([fx.block_dissolve(50, BW, BH, seed=3)])
b2 = r1([fx.block_dissolve(50, BW, BH, seed=4)])
cmp("block dissolve: static 50 % = keyed 50 % (same seed, deterministic)", a, fr[3], tol=0)
check(float(np.abs(a - b2).max()) > 0, "block dissolve: another seed gives another order")
soft = render([fx.block_dissolve(0, BW, BH, feather=6, seed=3)], frames=(1, 2),
              keys=[(0, "completion", 0, 1), (0, "completion", 50, 2)])
cmp("block dissolve feather 6, keyed 0 %: untouched up to the frame border (normalised blur)", soft[1], base)
hard_b, _ = blocks(fr[3])
sv = cov_of(soft[2])
inner = sv[:nby * BH, :nbx * BW].reshape(nby, BH, nbx, BW)[:, BH // 2, :, BW // 2]
mid = ((sv > 0.05) & (sv < 0.95)).mean()
check(float(np.abs(inner - hard_b).max()) < 0.35 and mid > 0.05,
      f"block dissolve feather 6: block centres follow the hard mask (max dev {np.abs(inner - hard_b).max():.3f}), soft edges {mid:.3f} of the frame")
check(blocks(r1([fx.block_dissolve(50, BW, BH, feather=6, soft_edges=False, seed=3)]))[1], "block dissolve soft_edges=False: hard blocks")

# ================================================================ gradient wipe
print("== gradient_wipe")
for c, s, ang in ((0.4, 0, 90), (0.5, 20, 90), (0.3, 50, 30)):
    got = r1([fx.gradient_wipe(c * 100, s, "linear", ang)])
    a_ = np.radians(ang)
    ux, uy = np.sin(a_), -np.cos(a_)
    d = abs(ux * W) + abs(uy * H)
    smin = (W / 2) * ux + (H / 2) * uy - d / 2
    lum = np.clip((X * ux + Y * uy - smin) / d, 0, 1)
    cmp(f"gradient linear c={c} softness={s} angle={ang} vs reference", got[..., 1], 255 * soft_thr(lum, c, s), key="gradient")
cen = (80.5, 50.5)
far = max(np.hypot(qx - cen[0], qy - cen[1]) for qx, qy in ((0, 0), (W, 0), (0, H), (W, H)))
lum_r = np.clip(np.hypot(X - cen[0], Y - cen[1]) / far, 0, 1)
cmp("gradient radial c=0.45 softness 10 vs reference", r1([fx.gradient_wipe(45, 10, "radial", center=cen)])[..., 1],
    255 * soft_thr(lum_r, 0.45, 10), key="gradient")
cmp("gradient radial inverted", r1([fx.gradient_wipe(45, 10, "radial", center=cen, invert=True)])[..., 1],
    255 * soft_thr(1 - lum_r, 0.45, 10), key="gradient")
rng = np.random.default_rng(7)
field = rng.random((H // 4, W // 4))
field = np.kron(field, np.ones((4, 4)))                     # 4 px cells of random luminance, frame-sized
gmap = np.stack([field, field, field, np.ones_like(field)], -1).astype(np.float32)
for c in (0.3, 0.7):
    got = cov_of(r1([fx.gradient_wipe(c * 100, 0, gmap)]))
    ok = np.abs(field - c) > 2e-4
    err = float(np.abs(got - (field > c))[ok].max())
    check(err <= 1 / 255 + 1e-9, f"gradient array map c={c}, softness 0: pixels with luminance < c gone, the rest kept (max err {err * 255:.2f})")
got = r1([fx.gradient_wipe(50, 30, gmap)])
cmp("gradient array map softness 30 vs reference", got[..., 1], 255 * soft_thr(field, 0.5, 30), key="gradient")
fr = render([fx.gradient_wipe(0, 25, gmap)], frames=(1, 2, 3),
            keys=[(0, "completion", 0, 1), (0, "completion", 60, 2), (0, "completion", 100, 3), (0, "softness", 25, 1)])
cmp("gradient keyed 0 % = untouched", fr[1], base)
cmp("gradient keyed 60 %", fr[2][..., 1], 255 * soft_thr(field, 0.6, 25), key="gradient")
cmp("gradient keyed 100 % = gone", fr[3], 0 * base)
# a PNG gradient of another size (stretched bilinear): monotone, ends exact
small = np.zeros((12, 20, 4), np.uint8)
small[..., :3] = (np.arange(20) * 255 // 19)[None, :, None]
small[..., 3] = 255
write_png_rgba(OUT / "grad_small.png", small)
got = cov_of(r1([fx.gradient_wipe(50, 0, str(OUT / "grad_small.png"))]))
row = got[H // 2]
check(row[0] < 0.01 and row[-1] > 0.99 and bool(np.all(np.diff(row) >= -1e-9)) and float(np.abs(got - row[None]).max()) == 0,
      "gradient PNG map of another size: stretched to the frame (border rows too), dark side gone at 50 %, monotone row")

# gradient from a layer (shader matte + core.matte luma)
print("== gradient_wipe_layer")
gl = np.zeros((H, W, 4), np.uint8)
gl[..., :3] = np.clip(np.rint(255 * (0.6 * X / W + 0.4 * Y / H)), 0, 255).astype(np.uint8)[..., None]
gl[..., 3] = 255
write_png_rgba(OUT / "grad_layer.png", gl)
LUM = gl[..., 0] / 255.0


def setup_gl(sc, L):
    G = core.image_layer("grad", OUT / "grad_layer.png", (0, 0, W, H), z=5, interpolation="Closest")
    h = wipes.gradient_wipe_layer(L, G, 0, 20, invert=INV[0])
    h.key("completion", 0, 1)
    h.key("completion", 40, 2)
    h.key("completion", 100, 3)


INV = [False]
fr = render([], frames=(1, 2, 3), setup=setup_gl)
cmp("gradient_wipe_layer keyed 0 % = untouched (gradient layer not drawn)", fr[1], base)
cmp("gradient_wipe_layer 40 % softness 20 vs reference", fr[2][..., 1], 255 * soft_thr(LUM, 0.4, 20), tol=1.5, key="gradient")
cmp("gradient_wipe_layer 100 % = gone", fr[3], 0 * base)
INV[0] = True
fr = render([], frames=(2,), setup=setup_gl)
cmp("gradient_wipe_layer inverted 40 % vs reference", fr[2][..., 1], 255 * soft_thr(1 - LUM, 0.4, 20), tol=1.5, key="gradient")

# ================================================================ groups, adjustment layer
print("== group / adjustment layer")


def setup_group(sc, L):
    B = core.color_layer("b", (20, 20, 80, 50), (1, 0, 0, 1), z=2)
    core.group("G", [L, B], effects=[fx.venetian_blinds(40, 90, 20, 4)])


got = r1([], setup=setup_group)
comp_ = np.full((H, W, 3), 255.0)
comp_[20:70, 20:100] = (255, 0, 0)
cmp("venetian_blinds on a group = blinds * the group's composite", got, comp_ * ref_blinds(0.4, 90, 20, 4)[..., None], key="group")


def setup_adj(sc, L):
    core.color_layer("b", (20, 20, 80, 50), (0, 0, 1, 1), z=2)
    comp.adjustment_layer("adj", z=5, effects=[fx.iris_wipe(50, feather=10)])


got = r1([], setup=setup_adj)
comp_ = np.full((H, W, 3), 255.0)
comp_[20:70, 20:100] = (0, 0, 255)
cmp("iris_wipe on comp.adjustment_layer wipes the composite below", got, comp_ * ref_iris(0.5, (W / 2, H / 2), 10)[0][..., None], tol=1.5,
    key="group")

# ================================================================ similarity report (look-alike yardstick)
ref_png = OUT / "sim_ref.png"
a8 = np.clip(np.rint(255 * ref_radial(0.4, 30, (90.5, 50.5), "clockwise", 10)), 0, 255).astype(np.uint8)
write_png_rgba(ref_png, np.dstack([a8, a8, a8, np.full_like(a8, 255)]))
sc_paths = r1([fx.radial_wipe(40, 30, center=(90.5, 50.5), feather=10)])
write_png_rgba(OUT / "sim_got.png", np.dstack([sc_paths.astype(np.uint8), np.full((H, W), 255, np.uint8)]))
try:
    sim = kcheck.similarity(str(ref_png), str(OUT / "sim_got.png"))
    score = sim["score"] if isinstance(sim, dict) else float(sim)
    check(score >= 99.0, f"check.similarity(radial reference, render) = {score:.2f} %")
except Exception as e:                                      # report only
    print(f"INFO similarity not computed: {e!r}")

# ================================================================ save + reopen
print("== save / reopen")
sc = core.new_scene("persist", 1, 4, width=W, height=H)
L = core.image_layer("A", OUT / "col.png", (0, 0, W, H), z=1, interpolation="Closest",
                     effects=[fx.linear_wipe(0, 60, 12), fx.radial_wipe(20, 45, wipe="both", feather=5)])
fx.of(L)[0].key("completion", 0, 1)
fx.of(L)[0].key("completion", 60, 3, curve="ease-out")
fx.of(L)[0].key("completion", 100, 4)
B = core.image_layer("B", OUT / "white.png", (0, 0, W, H), z=2, interpolation="Closest",
                     effects=[fx.block_dissolve(30, 12, seed=9, feather=3), fx.gradient_wipe(10, 20, gmap)])
fx.of(B)[0].key("completion", 10, 1)
fx.of(B)[0].key("completion", 70, 4)
c1 = core.color_layer("C", (10, 10, 60, 40), (0.2, 0.8, 0.5, 1), z=3)
core.group("G", [c1], effects=[fx.iris_wipe(30, points=5, center=(40, 30)), fx.venetian_blinds(25, 45, 9)])
FR = [1, 2, 3, 4]
paths = core.render(sc, FR, OUT / "persist")
orig = {f: core.pixels(p) for f, p in zip(FR, paths)}
desc = json.loads(json.dumps(readback.describe(sc), sort_keys=True))
effs = [r_["effects"] for r_ in desc if r_["name"] == "A"][0]
check([e["id"] for e in effs] == ["linear_wipe", "radial_wipe"] and isinstance(effs[0]["params"]["completion"], dict)
      and effs[1]["params"]["wipe"] == "both", f"describe reports the stack with keyed completion: {effs[0]['params']['completion']}")
blend = OUT / "persist.blend"
core.save(blend)
RE = OUT / "persist_reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend),
       str(HERE / "reopen.py"), "--", str(RE)] + [str(f) for f in FR]
res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(res.returncode == 0, f"fresh Blender reopen+render exit code {res.returncode}"
      + ("" if res.returncode == 0 else "\n" + (res.stdout or "")[-900:] + (res.stderr or "")[-400:]))
if res.returncode == 0:
    for f in FR:
        again = core.pixels(RE / f"F{f:04d}.png")
        d = float(np.abs(again - orig[f]).max())
        check(d == 0 and orig[f].max() > 0, f"reopened frame {f} identical to the original render (max diff {d:.0f})")
    d2 = json.loads((RE / "describe.json").read_text())
    check(d2 == desc, "readback.describe rows identical after reopen")

print("\nmax errors (code values): " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(STATS.items())))
print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
