"""blender2dkits distortfx test: turbulent_displace, corner_pin, optics_compensation, lens_distortion, wave_warp, bulge.

Run from the package folder:  python tools/run.py tests/distortfx/run.py

Most checks use a COORDINATE image: R = x, G = y code values (B = 100, opaque), drawn 1:1. Bilinear sampling of a linear
ramp is exact, so a rendered pixel's (R, G) is the source position the warp sampled there. Each warp is compared with its
formula (numpy) on every pixel whose expected source lies inside the frame (tolerance 1 code value = 1 px of sampling
position: 8-bit rounding 0.5 + half-float pass ~0.13). A textured source vs a numpy bilinear reference gives
`check.similarity` scores. Keyed parameters, a group and save + reopen in a fresh Blender are tested too.
"""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy  # noqa: F401
import numpy as np
from blender2dkits import check as kcheck
from blender2dkits import core, fx, readback, distortfx
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
W, H, FPS = 240, 180, 30
TOL = 1.0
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


def coord_png(path, w, h):
    a = np.zeros((h, w, 4), np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    a[..., 0], a[..., 1], a[..., 2], a[..., 3] = xx, yy, 100, 255
    write_png_rgba(path, a)


coord_png(OUT / "coord.png", W, H)
coord_png(OUT / "coord_small.png", 120, 90)
# textured source (for similarity): colour checker + gradients, opaque
yy, xx = np.mgrid[0:H, 0:W]
tex = np.zeros((H, W, 4), np.uint8)
chk = ((xx // 12 + yy // 12) % 2).astype(float)
tex[..., 0] = np.clip(40 + 180 * chk * (xx / W) + 30 * (1 - chk), 0, 255)
tex[..., 1] = np.clip(60 + 150 * (yy / H) * (1 - chk) + 40 * chk, 0, 255)
tex[..., 2] = np.clip(200 - 160 * chk * (yy / H) + 20, 0, 255)
tex[..., 3] = 255
write_png_rgba(OUT / "tex.png", tex)
TEX = tex[..., :3].astype(float)
line = np.zeros((H, W, 4), np.uint8)
line[..., 3] = 255
line[89:91, :, :3] = 255
write_png_rgba(OUT / "line.png", line)

XC, YC = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)        # pixel centres, screen px (y down)


def build(effects, frames=1, name="t", src="coord.png", group=False):
    sc = core.new_scene(name, 1, frames, width=W, height=H, fps=FPS)
    if group:
        L = core.image_layer("src", OUT / src, (0, 0, W, H), z=1, interpolation="Closest")
        core.group("G", [L], effects=effects)
    else:
        L = core.image_layer("src", OUT / src, (0, 0, W, H), z=1, interpolation="Closest", effects=effects)
    return sc, L


def px(sc, tag, frames=(1,)):
    paths = core.render(sc, list(frames), OUT / tag)
    out = {f: core._pixels(p) for f, p in zip(frames, paths)}
    return out[frames[0]] if len(frames) == 1 else out


def render1(effects, tag, src="coord.png", group=False):
    sc, _ = build(effects, name=tag, src=src, group=group)
    return px(sc, tag)


def cmp_map(label, r, sx, sy, extra=None, tol=TOL, margin=1.0):
    """r: rendered coordinate image; (sx, sy): expected source position (screen px) per pixel."""
    ix, iy = sx - 0.5, sy - 0.5
    ok = (ix >= margin) & (ix <= W - 1 - margin) & (iy >= margin) & (iy <= H - 1 - margin) & np.isfinite(ix) & np.isfinite(iy)
    if extra is not None:
        ok &= extra
    full = np.abs(r[..., 2] - 100) <= 0.5
    covered = int(ok.sum())
    err = max(float(np.abs(r[..., 0] - ix)[ok].max()), float(np.abs(r[..., 1] - iy)[ok].max())) if covered else float("nan")
    alpha_bad = int((ok & ~full).sum())
    check(covered > 1000 and err <= tol + 1e-6 and alpha_bad == 0,
          f"{label}: max sampling error {err:.3f} px over {covered} px (tol {tol}), opaque where expected ({alpha_bad} not)")
    STATS[label] = err
    return err


def bilinear(img, sx, sy):
    """img (H, W, C) premultiplied, sampled at screen position (sx, sy) (bilinear, zero outside)."""
    ix, iy = sx - 0.5, sy - 0.5
    x0, y0 = np.floor(ix).astype(int), np.floor(iy).astype(int)
    fx_, fy_ = ix - x0, iy - y0
    out = np.zeros(sx.shape + (img.shape[2],))
    for dx, wx in ((0, 1 - fx_), (1, fx_)):
        for dy, wy in ((0, 1 - fy_), (1, fy_)):
            xi, yi = x0 + dx, y0 + dy
            inb = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            v = np.zeros_like(out)
            v[inb] = img[yi[inb], xi[inb]]
            out += (wx * wy)[..., None] * v
    return out


def sim_check(label, effects, sx, sy, min_score=97.0):
    r = render1(effects, "sim_" + label, src="tex.png")
    ref = bilinear(TEX, sx, sy)
    inner = np.zeros((H, W), bool)
    inner[3:-3, 3:-3] = True
    ix, iy = sx - 0.5, sy - 0.5
    inner &= (ix >= 1) & (ix <= W - 2) & (iy >= 1) & (iy <= H - 2)
    err = float(np.abs(r - ref)[inner].max())
    s = kcheck.similarity(np.clip(ref, 0, 255).astype(np.uint8), np.clip(r, 0, 255).astype(np.uint8), scale=1)
    score = s["score"] if isinstance(s, dict) else s.score
    check(score >= min_score and err <= 2.0, f"{label} on a textured source vs numpy bilinear reference: similarity {score:.2f} "
          f"(min {min_score}), max interior error {err:.2f} code values")
    STATS["sim " + label] = (round(score, 2), round(err, 2))


BASE = render1([], "base")
check(float(np.abs(BASE[..., :2] - np.stack([XC - 0.5, YC - 0.5], -1)).max()) == 0, "coordinate image renders 1:1")

# ---------------------------------------------------------------- registry
print("== registry")
cat = {r["id"]: r for r in fx.catalog()}
for k in distortfx.IDS:
    check(k in cat and cat[k]["stage"] == "comp", f"{k} registered, comp stage")
for eid, static in (("turbulent_displace", {"displacement", "edge", "seed"}), ("corner_pin", {"edge"}),
                    ("optics_compensation", {"reverse", "orientation", "channels", "edge"}),
                    ("lens_distortion", {"fit"}), ("wave_warp", {"wave_type", "edge"}), ("bulge", {"edge"})):
    rows = cat[eid]["params"]
    check(all(r["keyable"] != (r["name"] in static) for r in rows), f"{eid}: every numeric param keyable, mode switches static {sorted(static)}")
e = fx.bulge(radius=(30, 20), height=0.5)
check(e.params["radius_x"] == 30 and e.params["radius_y"] == 20 and e.params["center_x"] == 120 and e.params["center_y"] == 90,
      f"fx.bulge(radius=(rx, ry)) and the default centre = scene frame centre: {e.params}")
e = fx.corner_pin(upper_left=(10, 5))
check(e.params["ul_x"] == 10 and e.params["ur_x"] == W and e.params["lr_y"] == H and e.params["src_w"] == W,
      "fx.corner_pin: omitted pins stay on the source (frame) corners")
check(fx.wave_warp("triangle").params["wave_type"] == 2 and fx.turbulent_displace(displacement="twist").params["displacement"] == 2
      and fx.optics_compensation(orientation="diagonal", reverse=True).params["orientation"] == 2, "mode names map to ints")
for bad in (lambda: fx.wave_warp("circle"), lambda: fx.turbulent_displace(displacement="smoother"), lambda: fx.bulge(height=5),
            lambda: fx.optics_compensation(fov=200), lambda: fx.lens_distortion(distortion=2)):
    try:
        bad()
        check(False, "bad value rejected")
    except ValueError as ex:
        check(True, f"bad value rejected ({str(ex)[:70]})")
sc, L = build([fx.wave_warp()], name="keystatic")
try:
    fx.of(L)[0].key("wave_type", 1, 1)
    check(False, "keying a mode switch raises")
except ValueError:
    check(True, "keying a mode switch raises")

# ---------------------------------------------------------------- corner_pin
print("== corner_pin")


def homography(src, dst):
    """3x3 H with dst ~ H src (8x8 linear solve), src / dst: 4 (x, y) points."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.append(h, 1).reshape(3, 3)


def apply_h(M, x, y):
    w = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    return (M[0, 0] * x + M[0, 1] * y + M[0, 2]) / w, (M[1, 0] * x + M[1, 1] * y + M[1, 2]) / w


# axis-aligned pins: the covered pixel box is exact
r = render1([fx.corner_pin((60, 40), (180, 40), (60, 130), (180, 130))], "cp_box")
cov = np.nonzero(r[..., 2] > 50)
check((cov[0].min(), cov[0].max(), cov[1].min(), cov[1].max()) == (40, 129, 60, 179),
      f"axis-aligned pins (60,40)-(180,130): covered rows {cov[0].min()}..{cov[0].max()}, cols {cov[1].min()}..{cov[1].max()} (expect 40..129, 60..179)")
PINS = [(30.0, 20.0), (200.0, 35.0), (50.0, 160.0), (225.0, 140.0)]           # ul, ur, ll, lr
SRCQ = [(0, 0), (W, 0), (0, H), (W, H)]
Minv = np.linalg.inv(homography(SRCQ, PINS))
r = render1([fx.corner_pin(*PINS)], "cp_persp")
sx, sy = apply_h(Minv, XC, YC)
cmp_map("perspective pins, frame source: sampled = inverse homography", r, sx, sy)
full = r[..., 2] >= 99.5                                      # fully covered pixels
for (px_, py_), (cx_, cy_), nm in zip(PINS, ((-0.5, -0.5), (W - 0.5, -0.5), (-0.5, H - 0.5), (W - 0.5, H - 0.5)), ("ul", "ur", "ll", "lr")):
    # where does the source corner (pixel-edge corner = sample index (cx_, cy_)) land? fit the rendered map near it (affine
    # over the fully covered pixels sampling within 10 px of it) and solve for the output position
    sel = full & (np.abs(r[..., 0] - cx_) < 10) & (np.abs(r[..., 1] - cy_) < 10)
    A_ = np.stack([XC[sel], YC[sel], np.ones(sel.sum())], 1)
    coef, *_ = np.linalg.lstsq(A_, np.stack([r[..., 0][sel], r[..., 1][sel]], 1), rcond=None)
    pos = np.linalg.solve(coef[:2].T, np.array([cx_, cy_]) - coef[2])
    off = math.hypot(pos[0] - px_, pos[1] - py_)
    check(sel.sum() >= 6 and off <= 1.0, f"corner {nm}: the source corner lands at ({pos[0]:.2f}, {pos[1]:.2f}), {off:.2f} px from the pin "
          f"({px_:.0f}, {py_:.0f}) (affine fit of {sel.sum()} rendered pixels next to it)")
    STATS[f"corner_pin {nm} offset px"] = round(off, 3)
sim_check("corner_pin", [fx.corner_pin(*PINS)], sx, sy)
# a smaller layer: pins move the LAYER rect's corners (AE semantics)
SR = (60, 40, 120, 90)
sc = core.new_scene("cp_src", 1, 1, width=W, height=H, fps=FPS)
P2 = [(20.0, 30.0), (150.0, 10.0), (70.0, 170.0), (230.0, 120.0)]
core.image_layer("s", OUT / "coord_small.png", SR, z=1, interpolation="Closest",
                 effects=[fx.corner_pin(*P2, source=SR)])
r = px(sc, "cp_src")
M2inv = np.linalg.inv(homography([(60, 40), (180, 40), (60, 130), (180, 130)], P2))
qx, qy = apply_h(M2inv, XC, YC)
lx, ly = qx - 60, qy - 40
okm = (lx >= 1.5) & (lx <= 118.5) & (ly >= 1.5) & (ly <= 88.5)
err = max(float(np.abs(r[..., 0] - (lx - 0.5))[okm].max()), float(np.abs(r[..., 1] - (ly - 0.5))[okm].max()))
check(okm.sum() > 3000 and err <= TOL, f"source=layer rect: layer corners land on the pins, max sampling error {err:.3f} px over {okm.sum()} px")
STATS["corner_pin source rect"] = err
# keyed pins
sc, L = build([fx.corner_pin(*PINS)], 3, "cp_key")
h = fx.of(L)[0]
h.key("ul_x", 0.0, 1, curve="linear"); h.key("ul_x", 30.0, 3)
h.key("lr_y", float(H), 1, curve="linear"); h.key("lr_y", 140.0, 3)
fr = px(sc, "cp_key", (1, 3))
stp = render1([fx.corner_pin(*PINS)], "cp_key_static")
inner = (fr[3][..., 2] >= 99.5) & (stp[..., 2] >= 99.5)
d1, de = float(np.abs(fr[3] - stp)[inner].max()), float(np.abs(fr[3] - stp).max())
check(d1 <= 1.0, f"keyed ul_x / lr_y at frame 3 = the static pins inside the quad (max diff {d1}; partly covered edge pixels differ "
      f"by up to {de:.0f}: the node's edge antialiasing reacts to the float32 corners computed in nodes)")
STATS["corner_pin keyed vs static edge diff"] = de
M1 = np.linalg.inv(homography(SRCQ, [(0.0, 20.0), PINS[1], PINS[2], (225.0, float(H))]))
cmp_map("keyed pins at frame 1 (ul_x 0, lr_y H)", fr[1], *apply_h(M1, XC, YC))

# ---------------------------------------------------------------- wave_warp
print("== wave_warp")


def wave_ref(kind, height, width, direction, speed, phase, frame):
    a = math.radians(direction)
    tx, ty, nx, ny = math.sin(a), -math.cos(a), math.cos(a), math.sin(a)
    u = (XC * tx + YC * ty) / width - speed * frame / FPS + phase / 360
    if kind == "sine":
        w = np.sin(2 * np.pi * u)
    elif kind == "square":
        w = np.sign(np.sin(2 * np.pi * u))
    elif kind == "triangle":
        w = 2 * np.abs(2 * ((u - 0.25) % 1) - 1) - 1
    else:
        w = 2 * ((u + 0.5) % 1) - 1
    d = height * w
    return XC - d * nx, YC - d * ny, u


for kind, hgt, wid, dirn, spd, ph, tag in (("sine", 12, 60, 90, 0, 0, "sine, direction 90"),
                                          ("sine", 8, 45, 30, 0, 40, "sine, direction 30, phase 40"),
                                          ("triangle", 10, 50, 0, 0, 0, "triangle, direction 0"),
                                          ("sawtooth", 9, 70, 135, 0, 0, "sawtooth, direction 135"),
                                          ("square", 6, 40, 90, 0, 0, "square, direction 90")):
    r = render1([fx.wave_warp(kind, hgt, wid, dirn, spd, ph)], f"ww_{kind}_{dirn}")
    sx, sy, u = wave_ref(kind, hgt, wid, dirn, spd, ph, 1)
    extra = None
    if kind == "square":
        extra = np.abs(np.sin(2 * np.pi * u)) > 2.5 / wid * 2 * np.pi      # away from the jumps
    elif kind == "sawtooth":
        f_ = (u + 0.5) % 1
        extra = (f_ > 2.0 / wid) & (f_ < 1 - 2.0 / wid)
    cmp_map(f"wave_warp {tag}", r, sx, sy, extra)
# moving: speed 1 cycle/s, frames 1 and 4 (seconds = frame / fps)
sc, L = build([fx.wave_warp("sine", 10, 60, 90, 1.0, 0)], 4, "ww_speed")
fr = px(sc, "ww_speed", (1, 4))
for f in (1, 4):
    cmp_map(f"wave_warp speed 1 at frame {f} (t = {f}/{FPS} s, Scene Time)", fr[f], *wave_ref("sine", 10, 60, 90, 1.0, 0, f)[:2])
check(float(np.abs(fr[1] - fr[4]).max()) > 5, "the wave moves between frames 1 and 4")
# a horizontal line, column centroids vs height * sin(...)
r = render1([fx.wave_warp("sine", 12, 60, 90, 0, 0)], "ww_line", src="line.png")
cols = list(range(10, 230, 11))
errs = []
for c in cols:
    col = r[:, c, 0]
    cy = float(((np.arange(H) + 0.5) * col).sum() / col.sum())
    exp = 90.0 + 12 * math.sin(2 * math.pi * (c + 0.5) / 60)
    errs.append(abs(cy - exp))
check(max(errs) <= 0.3, f"a horizontal line at y = 90 moves to 90 + 12 sin(2 pi x / 60): max centroid error {max(errs):.3f} px over {len(cols)} columns")
STATS["wave line centroid"] = max(errs)
sx, sy, _ = wave_ref("sine", 8, 45, 30, 0, 40, 1)
sim_check("wave_warp", [fx.wave_warp("sine", 8, 45, 30, 0, 40)], sx, sy)
# keyed height and direction
sc, L = build([fx.wave_warp("sine", 0.0, 60, 90, 0, 0)], 3, "ww_key")
h = fx.of(L)[0]
h.key("height", 0.0, 1); h.key("height", 12.0, 3)
h.key("direction", 90.0, 1); h.key("direction", 30.0, 3)
fr = px(sc, "ww_key", (1, 3))
check(float(np.abs(fr[1] - BASE).max()) <= 1.0, f"keyed height 0 at frame 1 = the plain layer (max diff {float(np.abs(fr[1] - BASE).max())})")
cmp_map("keyed height 12 / direction 30 at frame 3", fr[3], *wave_ref("sine", 12, 60, 30, 0, 0, 3)[:2])

# ---------------------------------------------------------------- bulge
print("== bulge")


def bulge_ref(cx, cy, rx, ry, hgt):
    a = min(max(hgt * distortfx.BULGE_GAIN, -1.2), 0.95)
    dx, dy = XC - cx, YC - cy
    f = np.maximum(0, 1 - (dx / rx) ** 2 - (dy / ry) ** 2) ** 2
    return XC - a * f * dx, YC - a * f * dy, f


for cx, cy, rx, ry, hgt, tag in ((120, 90, 60, 60, 1.0, "height 1, r 60"), (100, 80, 70, 40, -1.5, "pinch -1.5, ellipse 70 x 40"),
                                  (130.5, 95.5, 50, 50, 1.6, "height 1.6, centre on a pixel centre")):
    r = render1([fx.bulge((cx, cy), (rx, ry), hgt)], f"bulge_{hgt}")
    sx, sy, f = bulge_ref(cx, cy, rx, ry, hgt)
    cmp_map(f"bulge {tag}", r, sx, sy)
    outside = f == 0
    d = float(np.abs(r - BASE)[outside].max())
    check(d == 0, f"bulge {tag}: pixels outside the radius unchanged (max diff {d})")
r = render1([fx.bulge((130.5, 95.5), 50, 1.6)], "bulge_c")
check(abs(r[95, 130, 0] - 130) <= 0.5 and abs(r[95, 130, 1] - 95) <= 0.5, f"bulge centre pixel fixed: samples ({r[95, 130, 0]:.0f}, {r[95, 130, 1]:.0f}) = (130, 95)")
sx, sy, _ = bulge_ref(120, 90, 70, 70, 1.0)
sim_check("bulge", [fx.bulge((120, 90), 70, 1.0)], sx, sy)
sc, L = build([fx.bulge((120, 90), 60, 0.0)], 3, "bulge_key")
h = fx.of(L)[0]
h.key("height", 0.0, 1); h.key("height", 1.0, 3)
h.key("radius_x", 40.0, 1); h.key("radius_x", 60.0, 3)
fr = px(sc, "bulge_key", (1, 3))
check(float(np.abs(fr[1] - BASE).max()) == 0, "keyed height 0 at frame 1 = the plain layer")
cmp_map("keyed height 1 / radius_x 60 at frame 3", fr[3], *bulge_ref(120, 90, 60, 60, 1.0)[:2])
rg = render1([fx.bulge((120, 90), 60, 1.0)], "bulge_group", group=True)
check(float(np.abs(rg - render1([fx.bulge((120, 90), 60, 1.0)], "bulge_layer")).max()) <= 1.0, "bulge on a group = on the layer")

# ---------------------------------------------------------------- optics_compensation
print("== optics_compensation")


def optics_ref(fov, reverse, cx, cy, orientation=0, k=0.0):
    R0 = (W / 2, H / 2, math.hypot(W, H) / 2)[orientation]
    t = max(math.radians(fov) / 2, 1e-4)
    dx, dy = XC - cx, YC - cy
    rho = np.hypot(dx, dy) / R0
    if reverse:
        rs, valid = np.arctan(rho * math.tan(t)) / t, np.ones_like(rho, bool)
    else:
        rs, valid = np.tan(rho * t) / math.tan(t), rho * t < math.pi / 2 - 1e-3
    ratio = rs / np.maximum(rho, 1e-6) * (1 + k / R0)
    return cx + dx * ratio, cy + dy * ratio, valid


for fov, rev, c, ori, tag in ((90, 0, (120, 90), 0, "fov 90 barrel"), (90, 1, (120, 90), 0, "fov 90 reverse"),
                              (120, 0, (100, 70), 2, "fov 120, off-centre, diagonal"), (60, 1, (140, 100), 1, "fov 60 reverse, vertical, off-centre")):
    r = render1([fx.optics_compensation(fov, rev, c, ori)], f"opt_{fov}_{rev}_{ori}")
    sx, sy, valid = optics_ref(fov, rev, c[0], c[1], ori)
    cmp_map(f"optics {tag}", r, sx, sy, valid)
    i, j = int(c[0]), int(c[1])
    check(abs(r[j, i, 0] - (i)) <= 1.0 and abs(r[j, i, 1] - j) <= 1.0, f"optics {tag}: the centre pixel stays")
    probe = int(c[0] + 0.5 * (W / 2, H / 2, math.hypot(W, H) / 2)[ori]) if ori != 1 else int(c[0] + 0.5 * H / 2)
    moved = r[j, min(probe, W - 1), 0] - (min(probe, W - 1))
    check((moved < -1) if rev == 0 else (moved > 1),
          f"optics {tag}: at half radius the pixel samples {'closer to' if rev == 0 else 'further from'} the centre ({moved:+.1f} px)")
r = render1([fx.optics_compensation(170, 0)], "opt_170")
check(r[0, 0, 2] == 0 and r[90, 120, 2] == 100, "barrel fov 170: corners beyond 90 deg are transparent, centre opaque")
sc, L = build([fx.optics_compensation(0.0, 0, (120, 90))], 3, "opt_key")
h = fx.of(L)[0]
h.key("fov", 0.0, 1); h.key("fov", 90.0, 3)
fr = px(sc, "opt_key", (1, 3))
d0 = float(np.abs(fr[1] - BASE).max())
check(d0 <= 1.0, f"keyed fov 0 at frame 1 = the plain layer (max diff {d0})")
cmp_map("keyed fov 90 at frame 3", fr[3], *optics_ref(90, 0, 120, 90)[:2])
r = render1([fx.optics_compensation(80, 0, (120, 90), 0, 3.0)], "opt_chrom")
sxr, syr, vr = optics_ref(80, 0, 120, 90, 0, 3.0)
sxg, syg, vg = optics_ref(80, 0, 120, 90, 0, 0.0)
okc = vr & (sxr > 2) & (sxr < W - 2) & (syg > 2) & (syg < H - 2) & (syr > 2) & (syr < H - 2) & (sxg > 2) & (sxg < W - 2)
er = float(np.abs(r[..., 0] - (sxr - 0.5))[okc].max())
eg = float(np.abs(r[..., 1] - (syg - 0.5))[okc].max())
check(er <= TOL and eg <= TOL, f"chromatic 3 px: red from the red map (err {er:.3f}), green from the green map (err {eg:.3f})")
sx, sy, valid = optics_ref(90, 0, 120, 90)
sim_check("optics_compensation", [fx.optics_compensation(90, 0)], sx, sy)

# ---------------------------------------------------------------- lens_distortion
print("== lens_distortion")


def lens_ref(d, fit=False):
    cx, cy = W / 2, H / 2
    scale = 1 / (1 + 2 * d) if (fit and d > 0) else 1 / (1 + d)
    ux, uy = (XC - cx) / cx * scale, (YC - cy) / cy * scale
    r2 = ux ** 2 + uy ** 2
    valid = 4 * d * r2 < 1
    s = 2 / (1 + np.sqrt(np.maximum(0, 1 - 4 * d * r2)))
    return ux * s * cx + cx, uy * s * cy + cy, valid


for d, fit in ((0.25, 0), (-0.3, 0), (0.25, 1)):
    r = render1([fx.lens_distortion(d, 0, fit)], f"lens_{d}_{fit}")
    cmp_map(f"lens_distortion {d} fit {fit} vs the measured model", r, *lens_ref(d, bool(fit)))
r = render1([fx.lens_distortion(0.25, 0, 1)], "lens_fitc")
check(r[0, 0, 2] > 90 and render1([fx.lens_distortion(0.25)], "lens_nofit")[0, 0, 2] == 0, "fit 1 fills the corners, fit 0 leaves them transparent")
r = render1([fx.lens_distortion(0.15, 0.2)], "lens_disp")
r0 = render1([fx.lens_distortion(0.15)], "lens_disp0")
rd = float(np.abs(r[..., 0] - r0[..., 0]).max())
cd = float(np.abs(r - r0)[80:100, 108:132].max())
check(cd <= 1.0 and rd > 2, f"chromatic 0.2: the centre stays (max diff {cd} within 12 px of it), red moves at the edges (max {rd})")
sc, L = build([fx.lens_distortion(0.0)], 3, "lens_key")
h = fx.of(L)[0]
h.key("distortion", 0.0, 1); h.key("distortion", 0.25, 3)
fr = px(sc, "lens_key", (1, 3))
check(float(np.abs(fr[1] - BASE).max()) <= 1.0, "keyed distortion 0 at frame 1 = the plain layer")
cmp_map("keyed distortion 0.25 at frame 3", fr[3], *lens_ref(0.25))

# ---------------------------------------------------------------- turbulent_displace
print("== turbulent_displace")


def disp_of(r):
    ok = (np.abs(r[..., 2] - 100) <= 0.5) & (r[..., 0] >= 1) & (r[..., 0] <= W - 2) & (r[..., 1] >= 1) & (r[..., 1] <= H - 2)
    ok[:4], ok[-4:], ok[:, :4], ok[:, -4:] = False, False, False, False
    return XC - 0.5 - r[..., 0], YC - 0.5 - r[..., 1], ok


check(float(np.abs(render1([fx.turbulent_displace(0.0, 40)], "td_zero") - BASE).max()) == 0, "amount 0 = the plain layer")
for mode in ("turbulent", "bulge", "twist", "horizontal", "vertical"):
    r = render1([fx.turbulent_displace(12.0, 40.0, (0, 0), 2.0, 30.0, mode)], f"td_{mode}")
    dx, dy, ok = disp_of(r)
    mx, my = float(np.abs(dx[ok]).max()), float(np.abs(dy[ok]).max())
    near = float(np.mean(np.maximum(np.abs(dx[ok]), np.abs(dy[ok])) > 0.5 * 12))
    STATS[f"turbulent {mode}"] = (round(mx, 2), round(my, 2), round(near, 3))
    if mode == "horizontal":
        check(my <= 0.5 and mx > 3, f"horizontal: only x moves (max |dx| {mx:.2f}, |dy| {my:.2f})")
    elif mode == "vertical":
        check(mx <= 0.5 and my > 3, f"vertical: only y moves (max |dx| {mx:.2f}, |dy| {my:.2f})")
    else:
        check(mx <= 12 + 1 and my <= 12 + 1 and max(mx, my) > 4,
              f"{mode}: every displacement within amount 12 (max |dx| {mx:.2f}, |dy| {my:.2f}; {near:.1%} of pixels beyond half the amount)")
a = render1([fx.turbulent_displace(12.0, 40.0, (5, -3), 3.0, 45.0)], "td_det1")
b = render1([fx.turbulent_displace(12.0, 40.0, (5, -3), 3.0, 45.0)], "td_det2")
check(float(np.abs(a - b).max()) == 0, "same parameters = same frame (deterministic)")
c = render1([fx.turbulent_displace(12.0, 40.0, (5, -3), 3.0, 46.0)], "td_det3")
check(float(np.abs(a - c).max()) > 0.5, "a different evolution changes the frame")
# offset shifts the noise field: content displacement at p with offset o = displacement at p - o with offset 0
r0 = render1([fx.turbulent_displace(10.0, 40.0, (0, 0), 1.0, 0.0)], "td_off0")
r1 = render1([fx.turbulent_displace(10.0, 40.0, (20, 10), 1.0, 0.0)], "td_off1")
d0x, d0y, ok0 = disp_of(r0)
d1x, d1y, ok1 = disp_of(r1)
okk = ok1[10:, 20:] & ok0[:-10, :-20]
eo = max(float(np.abs(d1x[10:, 20:] - d0x[:-10, :-20])[okk].max()), float(np.abs(d1y[10:, 20:] - d0y[:-10, :-20])[okk].max()))
check(eo <= 1.0, f"offset (20, 10) moves the displacement field by (20, 10) px (max diff {eo:.3f})")
# keyed evolution: smooth change, frame k = the static evolution
sc, L = build([fx.turbulent_displace(12.0, 40.0, (0, 0), 2.0, 0.0)], 5, "td_key")
h = fx.of(L)[0]
h.key("evolution", 0.0, 1, curve="linear"); h.key("evolution", 40.0, 5)
fr = px(sc, "td_key", (1, 2, 3, 4, 5))
st = render1([fx.turbulent_displace(12.0, 40.0, (0, 0), 2.0, 20.0)], "td_key_static")
check(float(np.abs(fr[3] - st).max()) <= 1.0, f"keyed evolution at frame 3 = the static evolution 20 (max diff {float(np.abs(fr[3] - st).max())})")
steps = []
for f in (1, 2, 3, 4):
    ax, ay, oka = disp_of(fr[f])
    bx, by, okb = disp_of(fr[f + 1])
    m = oka & okb
    steps.append(float(np.mean(np.hypot(bx - ax, by - ay)[m])))
check(max(steps) < 0.25 * 12 and min(steps) > 0.05 and max(steps) / min(steps) < 2.0,
      f"keyed evolution changes smoothly: mean displacement change per frame {[round(s, 2) for s in steps]} px")
STATS["turbulent evolution steps"] = [round(s, 3) for s in steps]

# ---------------------------------------------------------------- scan_jitter
print("== scan_jitter")
sj_grp = distortfx.ensure_scan_jitter_group()
check(sj_grp.name == "blender2dkits.scan_jitter" and sj_grp.interface.items_tree[0].name == "Image"
      and getattr(sj_grp, "is_strip_modifier", True) and getattr(sj_grp, "allow_usage_in_scene_compositor_effect", True),
      f"scan_jitter reusable compositor node group registered ({sj_grp.name})")
BASE = render1([], "sj_base")
check(float(np.abs(render1([fx.scan_jitter(0.0, 4.0, 0.5, 0.0)], "sj_zero") - BASE).max()) == 0,
      "scan_jitter amount 0 & chromatic 0 = plain layer")
check(float(np.abs(render1([fx.scan_jitter(10.0, 4.0, 0.0, 4.0)], "sj_d0") - BASE).max()) == 0,
      "scan_jitter density 0 = plain layer")
check(float(np.abs(render1([fx.scan_jitter(10.0, 4.0, 0.5, 4.0, mix=0.0)], "sj_m0") - BASE).max()) == 0,
      "scan_jitter mix 0 = plain layer")

r_sj = render1([fx.scan_jitter(10.0, band_height=6.0, density=0.45, chromatic=0.0, seed=7, evolution=0.0)], "sj_main")
dx_sj, dy_sj, ok_sj = disp_of(r_sj)
max_dx = float(np.abs(dx_sj[ok_sj]).max())
max_dy = float(np.abs(dy_sj[ok_sj]).max())
# Check each 6px horizontal band is uniform horizontally across its middle rows (1..4 mod 6) and some bands stay 0 while some jump > 2
band_stds = [float(dx_sj[r0 + 1:r0 + 5, 20:-20].std()) for r0 in range(0, H - 6, 6)]
band_means = [float(np.abs(dx_sj[r0 + 1:r0 + 5, 20:-20]).mean()) for r0 in range(0, H - 6, 6)]
active_frac = sum(m > 1.0 for m in band_means) / len(band_means)
STATS["scan_jitter"] = {"max_dx": round(max_dx, 2), "max_dy": round(max_dy, 2),
                        "max_band_std": round(max(band_stds), 3), "active_frac": round(active_frac, 3)}
check(max_dy <= 0.5 and 2.0 < max_dx <= 11.0 and max(band_stds) <= 0.6 and 0.1 < active_frac < 0.85,
      f"scan_jitter horizontal-only banded shift (max |dx| {max_dx:.2f}, max |dy| {max_dy:.2f}, "
      f"within-band std {max(band_stds):.2f}, active bands {active_frac:.1%})")

r_sj_b = render1([fx.scan_jitter(8.0, band_height=6.0, density=1.0, chromatic=4.0, seed=7)], "sj_chroma_tex", src="tex.png")
r_sj_b0 = render1([fx.scan_jitter(8.0, band_height=6.0, density=1.0, chromatic=0.0, seed=7)], "sj_noch_tex", src="tex.png")
check(float(np.abs(r_sj_b[..., 0].astype(float) - r_sj_b0[..., 0].astype(float)).max()) > 20
      and float(np.abs(r_sj_b[..., 1].astype(float) - r_sj_b0[..., 1].astype(float)).max()) <= 1.0,
      "scan_jitter chromatic shifts R/B channels while keeping G identical")

sc_jg = core.new_scene("sj_grp_direct", 1, 1, width=W, height=H, fps=FPS)
core.image_layer("L", OUT / "coord.png", (0, 0, W, H), z=1, interpolation="Closest")
core.finalize(sc_jg)
tree_jg = core.comp_tree(sc_jg)
conv_j = next(n for n in tree_jg.nodes if n.bl_idname == "CompositorNodeConvertColorSpace")
src_j = conv_j.inputs[0].links[0].from_socket
gn_j = tree_jg.nodes.new("CompositorNodeGroup")
gn_j.node_tree = distortfx.ensure_scan_jitter_group()
gn_j.inputs["Amount"].default_value, gn_j.inputs["Band Height"].default_value = 10.0, 6.0
gn_j.inputs["Density"].default_value, gn_j.inputs["Chromatic"].default_value = 0.45, 0.0
gn_j.inputs["Seed"].default_value = 7.0
tree_jg.links.new(src_j, gn_j.inputs["Image"])
tree_jg.links.new(gn_j.outputs["Image"], conv_j.inputs[0])
(OUT / "sj_grp_direct").mkdir(parents=True, exist_ok=True)
sc_jg.render.filepath = str(OUT / "sj_grp_direct" / "F0001.png")
sc_jg.frame_set(1)
bpy.ops.render.render(write_still=True)
r_sj_grp = core._pixels(OUT / "sj_grp_direct" / "F0001.png")
check(float(np.abs(r_sj_grp - r_sj).max()) <= 1.0,
      f"standalone CompositorNodeGroup scan_jitter matches fx.scan_jitter (max diff {float(np.abs(r_sj_grp - r_sj).max()):.2f})")

r_sj2 = render1([fx.scan_jitter(10.0, band_height=6.0, density=0.45, chromatic=0.0, seed=7, evolution=0.0)], "sj_det")
r_sj_s = render1([fx.scan_jitter(10.0, band_height=6.0, density=0.45, chromatic=0.0, seed=99, evolution=0.0)], "sj_seed")
r_sj_e = render1([fx.scan_jitter(10.0, band_height=6.0, density=0.45, chromatic=0.0, seed=7, evolution=90.0)], "sj_evol")
check(float(np.abs(r_sj - r_sj2).max()) == 0 and float(np.abs(r_sj - r_sj_s).max()) > 1 and float(np.abs(r_sj - r_sj_e).max()) > 1,
      "scan_jitter deterministic for same seed/evolution, changes with seed and evolution")

# ---------------------------------------------------------------- new parameters: edge, seed / roughness / lacunarity, channels
print("== registry defaults follow the scene frame (not 1920 x 1080)")
sc_sz = core.new_scene("size_defaults", 1, 1, width=320, height=200, fps=FPS)
rows_ = {r_["id"]: {p_["name"]: p_["default"] for p_ in r_["params"]} for r_ in fx.catalog()}
check((rows_["bulge"]["center_x"], rows_["bulge"]["center_y"]) == (160, 100) and (rows_["optics_compensation"]["center_x"], rows_["optics_compensation"]["center_y"]) == (160, 100)
      and (rows_["corner_pin"]["src_w"], rows_["corner_pin"]["src_h"]) == (320, 200),
      f"catalog() defaults in a 320 x 200 scene: bulge centre {rows_['bulge']['center_x'], rows_['bulge']['center_y']}, corner_pin source {rows_['corner_pin']['src_w'], rows_['corner_pin']['src_h']}")
e_ = fx.bulge(height=0.5)
check((e_.params["center_x"], e_.params["center_y"]) == (160, 100), "fx.bulge() with no centre picks the 320 x 200 frame centre")
e_ = fx.optics_compensation(fov=60)
check((e_.params["center_x"], e_.params["center_y"]) == (160, 100), "fx.optics_compensation() with no centre picks the frame centre")
e_ = fx.corner_pin(upper_left=(10, 5))
check((e_.params["ur_x"], e_.params["lr_y"], e_.params["src_w"], e_.params["src_h"]) == (320, 200, 320, 200), "fx.corner_pin(): omitted pins and the source rect are the frame")
sc_sz = core.new_scene("size_defaults2", 1, 1, width=W, height=H, fps=FPS)

print("== edge / seed / roughness / lacunarity / channels")
check(all(fx.edge_mode(v) == i for i, v in enumerate(("clip", "extend", "repeat"))) and fx.edge_mode(1) == 1, "edge names map to 0 / 1 / 2")
try:
    fx.edge_mode("mirror")
    check(False, "edge='mirror' rejected")
except ValueError:
    check(True, "edge='mirror' rejected (Blender's Map UV has clip, extend, repeat only)")
# corner_pin with the layer shrunk to the middle: pixels outside the pinned quad sample outside the source
SHR = [(60.0, 45.0), (180.0, 45.0), (60.0, 135.0), (180.0, 135.0)]
row, col = 90, 10                                      # left of the quad: source x = (10.5 - 60) * 240 / 120 = -99, source y = 91
r_clip = render1([fx.corner_pin(*SHR)], "edge_cp_clip")
r_ext = render1([fx.corner_pin(*SHR, edge="extend")], "edge_cp_ext")
r_rep = render1([fx.corner_pin(*SHR, edge="repeat")], "edge_cp_rep")
check(r_clip[row, col, 2] < 5, "corner_pin edge='clip' (default): outside the quad is transparent")
check(abs(r_ext[row, col, 0] - 0.0) <= 1.5 and abs(r_ext[row, col, 1] - 90.5) <= 1.5 and abs(r_ext[row, col, 2] - 100) <= 1.0,
      f"corner_pin edge='extend': outside the quad repeats the source's edge pixel: {r_ext[row, col].round(1)} (expect R 0, G 90.5, B 100 = covered)")
check(abs(r_rep[row, col, 0] - ((-99 % W) - 0.5)) <= 1.5 and abs(r_rep[row, col, 2] - 100) <= 1.0,
      f"corner_pin edge='repeat': outside the quad tiles the source: R {r_rep[row, col, 0]:.1f} (expect {(-99 % W) - 0.5})")
check(float(np.abs(r_clip[50:130, 70:170] - r_ext[50:130, 70:170]).max()) <= 1.0, "corner_pin: edge only changes pixels outside the source")
# wave_warp / bulge / optics_compensation / turbulent_displace: count the transparent holes along the frame border
def holes(r):
    return int((r[..., 2] < 50).sum())


for nm, mk in (("bulge", lambda e: fx.bulge((10, 90), 60, -1.0, edge=e)),
               ("wave_warp", lambda e: fx.wave_warp("sine", 14, 50, 0, 0, 0, edge=e)),
               ("optics_compensation", lambda e: fx.optics_compensation(120, 1, edge=e)),
               ("turbulent_displace", lambda e: fx.turbulent_displace(14.0, 40.0, edge=e))):
    h = {e: holes(render1([mk(e)], f"edge_{nm}_{e}")) for e in ("clip", "extend", "repeat")}
    check(h["clip"] > 20 and h["extend"] == 0 and h["repeat"] == 0, f"{nm}: edge holes clip / extend / repeat = {h['clip']} / {h['extend']} / {h['repeat']} (expect >20 / 0 / 0)")
dm = fx.displace(map=np.zeros((4, 4, 2), np.float32), scale_x=3)
check(dm.params["edge"] == 0 and fx.displace(map=np.zeros((4, 4, 2), np.float32), scale_x=3, edge="extend").params["edge"] == 1,
      "fx.displace edge default 'clip' = 0; 'extend' = 1")
# turbulent_displace: seed
ta = render1([fx.turbulent_displace(12.0, 40.0, seed=0)], "td_seed0")
tb = render1([fx.turbulent_displace(12.0, 40.0, seed=3)], "td_seed3")
tb2 = render1([fx.turbulent_displace(12.0, 40.0, seed=3)], "td_seed3b")
tdef = render1([fx.turbulent_displace(12.0, 40.0)], "td_seed_default")
check(float(np.abs(ta - tdef).max()) == 0, "turbulent_displace seed=0 is the default field (frame identical to no seed)")
check(float(np.abs(tb - tb2).max()) == 0 and float(np.abs(ta - tb).max()) > 1.0, "turbulent_displace seed: same seed = same frame, another seed = another field")
# roughness / lacunarity only act with complexity > 1
c1a = render1([fx.turbulent_displace(12.0, 40.0, complexity=1.0, roughness=0.5)], "td_r_c1a")
c1b = render1([fx.turbulent_displace(12.0, 40.0, complexity=1.0, roughness=0.9, lacunarity=4.0)], "td_r_c1b")
check(float(np.abs(c1a - c1b).max()) == 0, "turbulent_displace roughness / lacunarity do nothing at complexity 1")
c4a = render1([fx.turbulent_displace(12.0, 40.0, complexity=4.0)], "td_r_c4a")
c4b = render1([fx.turbulent_displace(12.0, 40.0, complexity=4.0, roughness=0.9)], "td_r_c4b")
c4c = render1([fx.turbulent_displace(12.0, 40.0, complexity=4.0, lacunarity=3.5)], "td_r_c4c")
check(float(np.abs(c4a - c4b).max()) > 0.5 and float(np.abs(c4a - c4c).max()) > 0.5,
      "turbulent_displace roughness and lacunarity change the field at complexity 4")
check(float(np.abs(c4a - render1([fx.turbulent_displace(12.0, 40.0, complexity=4.0, roughness=0.5, lacunarity=2.0)], "td_r_c4d")).max()) == 0,
      "turbulent_displace roughness 0.5 / lacunarity 2 = the defaults (frame identical)")
# channels: optics_compensation chromatic and scan_jitter
base_c = render1([fx.optics_compensation(80, 0, (120, 90), 0, 3.0)], "opt_ch_rb")
for pair, fixed in (("rg", 2), ("gb", 0), ("br", 1)):
    rr = render1([fx.optics_compensation(80, 0, (120, 90), 0, 3.0, channels=pair)], f"opt_ch_{pair}")
    check(float(np.abs(rr[..., fixed] - render1([fx.optics_compensation(80, 0, (120, 90), 0, 0.0)], "opt_ch_none")[..., fixed]).max()) <= 1.0
          and float(np.abs(rr - base_c).max()) > 1.0,
          f"optics_compensation channels='{pair}': channel {'RGB'[fixed]} stays on the undistorted lens, the other two fringe")
r_sj_b = render1([fx.scan_jitter(10.0, band_height=6.0, density=0.45, chromatic=4.0, seed=7)], "sj_ch_rb", src="tex.png")
r_sj_c = render1([fx.scan_jitter(10.0, band_height=6.0, density=0.45, chromatic=4.0, seed=7, channels="rg")], "sj_ch_rg", src="tex.png")
r_sj_n = render1([fx.scan_jitter(10.0, band_height=6.0, density=0.45, chromatic=0.0, seed=7)], "sj_ch_none", src="tex.png")
check(float(np.abs(r_sj_b[..., 1] - r_sj_n[..., 1]).max()) <= 1.0 and float(np.abs(r_sj_c[..., 2] - r_sj_n[..., 2]).max()) <= 1.0
      and float(np.abs(r_sj_b - r_sj_c).max()) > 1.0,
      "scan_jitter channels: 'rb' keeps green on the main shift, 'rg' keeps blue; the two differ")

# ---------------------------------------------------------------- save + reopen
print("== save / reopen")
sc = core.new_scene("persist", 1, 5, width=W, height=H, fps=FPS)
A = core.image_layer("A", OUT / "tex.png", (0, 0, W, H), z=1, interpolation="Closest",
                     effects=[fx.turbulent_displace(8.0, 30.0, (0, 0), 2.0, 0.0), fx.wave_warp("triangle", 5, 50, 60, 1.5, 10)])
fx.of(A)[0].key("evolution", 0.0, 1, curve="ease-in-out"); fx.of(A)[0].key("evolution", 60.0, 5)
B = core.image_layer("B", OUT / "coord_small.png", (60, 40, 120, 90), z=2, interpolation="Closest",
                     effects=[fx.corner_pin(*P2, source=SR), fx.bulge((120, 90), 50, 0.0)])
fx.of(B)[0].key("ul_x", 20.0, 1, curve="linear"); fx.of(B)[0].key("ul_x", 60.0, 5)
fx.of(B)[1].key("height", 0.0, 1); fx.of(B)[1].key("height", 1.2, 3)
C = core.color_layer("C", (10, 120, 60, 50), (0.2, 0.8, 0.5, 1), z=3)
core.group("G", [C], effects=[fx.optics_compensation(70, 1, (40, 145), 0, 2.0), fx.lens_distortion(0.0, 0.1, 1)])
grp = [o for o in bpy.data.objects if o.get("k2d_fx") and o.name.startswith("G")][0]
fx.of(grp)[1].key("distortion", 0.0, 1); fx.of(grp)[1].key("distortion", 0.2, 5)
D = core.image_layer("D", OUT / "tex.png", (0, 0, W, H), z=4, interpolation="Closest",
                     effects=[fx.scan_jitter(0.0, 6.0, 0.5, 3.0, seed=5)])
fx.of(D)[0].key("amount", 0.0, 1, curve="linear"); fx.of(D)[0].key("amount", 10.0, 5)
FR = [1, 3, 5]
orig = px(sc, "persist", FR)
desc = json.loads(json.dumps(readback.describe(sc), sort_keys=True))
effs = [r_["effects"] for r_ in desc if r_["name"] == "B"][0]
check([e["id"] for e in effs] == ["corner_pin", "bulge"] and isinstance(effs[0]["params"]["ul_x"], dict),
      f"describe reports the stack with the keyed pin: {[e['id'] for e in effs]}")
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
        again = core._pixels(RE / f"F{f:04d}.png")
        d = float(np.abs(again - orig[f]).max())
        check(d == 0 and orig[f].max() > 0, f"reopened frame {f} identical to the original render (max diff {d:.0f})")
    d2 = json.loads((RE / "describe.json").read_text())
    check(d2 == desc, "readback.describe rows identical after reopen")

print("\nmeasured:", json.dumps(STATS, indent=None))
print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
