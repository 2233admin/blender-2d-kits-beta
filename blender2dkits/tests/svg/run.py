"""blender2dkits SVG test: gradients, <use> / <symbol>, <clipPath> and closed-path strokes of shape.svg_layer / path_layer,
against an analytic numpy reference (no browser, no librsvg).

Run from the repo root:  python tools/run.py tests/svg/run.py
Outputs go to tests/svg/out/. Exit code 1 on any FAIL.

Reference: every case lists its shapes by hand in frame px (inside tests: exact circles / ellipses / polygons, with the
transforms worked out here, not by the code under test) and its paints: SVG 1.1 / 2 gradient formulas (linear projection,
two-point radial = the largest t with |p - c(t)| = r(t), spread pad / reflect / repeat, straight-alpha stop interpolation as
Chromium does for SVG). Pixel colour = paints composited (source-over) on a black background, evaluated at the pixel centre;
pixels within 2 px of an edge are supersampled 16 x 16 (exact area coverage). Checks: away from edges max error <= 2 code
values; edge pixels: mean and max reported, bounded per case.
"""
import json
import math
import os
import shutil
import sys
import warnings
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy                                      # noqa: E402
import numpy as np                              # noqa: E402
from blender2dkits import core, readback, shape   # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
shape.set_cache_dir(OUT / "cache")
W, H = 400, 300
FAIL = []
STATS = {}
MAXERR = {"interior": 0.0, "edge_mean": 0.0}


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def write_png(path, arr):
    import struct
    import zlib
    arr = np.ascontiguousarray(np.clip(arr, 0, 255), dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c_ = struct.pack(">I", len(data)) + tag + data
        return c_ + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


# ============================================================================ matrices (test-local)
def mm(*ms):
    """Product of 3x3 matrices given as (a, b, c, d, e, f) (SVG order), leftmost applied last."""
    out = np.eye(3)
    for m in ms:
        a, b, c, d, e, f = m
        out = out @ np.array([[a, c, e], [b, d, f], [0, 0, 1.0]])
    return out


def T(x, y):
    return (1, 0, 0, 1, x, y)


def S(sx, sy=None):
    return (sx, 0, 0, sx if sy is None else sy, 0, 0)


def R(deg, cx=0.0, cy=0.0):
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return tuple(mm(T(cx, cy), (c, s, -s, c, 0, 0), T(-cx, -cy))[[0, 1, 0, 1, 0, 1], [0, 0, 1, 1, 2, 2]])


def apply_inv(M, x, y):
    Mi = np.linalg.inv(M)
    return Mi[0, 0] * x + Mi[0, 1] * y + Mi[0, 2], Mi[1, 0] * x + Mi[1, 1] * y + Mi[1, 2]


# ============================================================================ reference shapes (inside tests, frame px)
def rect_in(x, y, w, h, M=None):
    M = np.eye(3) if M is None else M

    def f(px, py):
        u, v = apply_inv(M, px, py)
        return (u >= x) & (u <= x + w) & (v >= y) & (v <= y + h)
    return f


def ellipse_in(cx, cy, rx, ry, M=None):
    M = np.eye(3) if M is None else M

    def f(px, py):
        u, v = apply_inv(M, px, py)
        return ((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2 <= 1.0
    return f


def poly_in(pts, rule="nonzero", M=None):
    P = np.asarray(pts, float)
    M = np.eye(3) if M is None else M

    def f(px, py):
        u, v = apply_inv(M, px, py)
        w = np.zeros(np.shape(u), int)
        for k in range(len(P)):
            (x1, y1), (x2, y2) = P[k], P[(k + 1) % len(P)]
            up = (y1 <= v) & (y2 > v)
            dn = (y2 <= v) & (y1 > v)
            with np.errstate(divide="ignore", invalid="ignore"):
                xi = x1 + (v - y1) * (x2 - x1) / (y2 - y1)
            w += np.where(up & (u < xi), 1, 0) - np.where(dn & (u < xi), 1, 0)
        return (w != 0) if rule == "nonzero" else (w % 2 == 1)
    return f


def AND(*fs):
    def f(px, py):
        out = fs[0](px, py)
        for g in fs[1:]:
            out = out & g(px, py)
        return out
    return f


def OR(*fs):
    def f(px, py):
        out = fs[0](px, py)
        for g in fs[1:]:
            out = out | g(px, py)
        return out
    return f


def NOT(f0):
    return lambda px, py: ~f0(px, py)


def band_in(seg_pts, hw, closed=True):
    """Within hw of a polyline (round joins): the exact SVG stroke for round joins."""
    P = np.asarray(seg_pts, float)
    n = len(P)

    def f(px, py):
        best = np.full(np.shape(px), 1e9)
        for k in range(n if closed else n - 1):
            a, b = P[k], P[(k + 1) % n]
            e = b - a
            t = np.clip(((px - a[0]) * e[0] + (py - a[1]) * e[1]) / (e @ e), 0, 1)
            best = np.minimum(best, np.hypot(px - a[0] - t * e[0], py - a[1] - t * e[1]))
        return best <= hw
    return f


# ============================================================================ reference paints
def hexc(h):
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def solid(col, a=1.0):
    c = np.array(hexc(col) if isinstance(col, str) else col[:3], float)

    def f(px, py):
        n = np.shape(px)
        return np.broadcast_to(c, n + (3,)), np.full(n, float(a)), np.zeros(n, bool)
    return f


def two_point_t(gx, gy, cx, cy, r, fx, fy, fr):
    cdx, cdy, dr = cx - fx, cy - fy, r - fr
    pdx, pdy = gx - fx, gy - fy
    a = cdx * cdx + cdy * cdy - dr * dr
    b = pdx * cdx + pdy * cdy + fr * dr
    c = pdx * pdx + pdy * pdy - fr * fr
    disc = b * b - a * c
    s = np.sqrt(np.maximum(disc, 0))
    t1, t2 = (b + s) / a, (b - s) / a
    tmax, tmin = np.maximum(t1, t2), np.minimum(t1, t2)
    t = np.where(fr + tmax * dr >= 0, tmax, tmin)
    return t, (disc >= 0) & (fr + t * dr >= 0)


def grad(kind, geo, stops, M, spread="pad", mult=1.0):
    """stops [(offset, '#rrggbb', alpha)] (already valid SVG offsets). M: gradient space -> frame px (3x3)."""
    pos = np.array([s[0] for s in stops], float)
    cols = np.array([hexc(s[1]) + (s[2] * mult,) for s in stops], float)

    def f(px, py):
        gx, gy = apply_inv(M, px, py)
        if kind == "linear":
            x1, y1, x2, y2 = geo
            ex, ey = x2 - x1, y2 - y1
            t = ((gx - x1) * ex + (gy - y1) * ey) / (ex * ex + ey * ey)
            ok = np.ones(np.shape(t), bool)
        else:
            t, ok = two_point_t(gx, gy, *geo)
        unstable = np.zeros(np.shape(t), bool)
        if spread == "reflect":
            t = 1 - np.abs(np.mod(t, 2) - 1)
        elif spread == "repeat":
            unstable = np.abs(t - np.round(t)) < 0.01          # wrap-around: a float rounding apart flips the colour
            t = np.mod(t, 1)
        ch = np.stack([np.interp(t, pos, cols[:, k]) for k in range(4)], -1)
        return ch[..., :3], ch[..., 3] * ok, unstable
    return f


# ============================================================================ reference renderer
XC, YC = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)


def composite(items, px, py):
    out = np.zeros(np.shape(px) + (3,))
    uns = np.zeros(np.shape(px), bool)
    for inside, paint in items:
        m = inside(px, py)
        c, a, u = paint(px, py)
        a = np.where(m, a, 0.0)
        out = c * a[..., None] + out * (1 - a[..., None])
        uns |= u & m
    return out, uns


def ref_render(items, n=16):
    col, uns = composite(items, XC, YC)
    col = col * 255
    edge = np.zeros((H, W), bool)
    for inside, _ in items:
        m = inside(XC, YC)
        e = np.zeros_like(m)
        e[:, 1:] |= m[:, 1:] != m[:, :-1]
        e[:, :-1] |= m[:, 1:] != m[:, :-1]
        e[1:, :] |= m[1:, :] != m[:-1, :]
        e[:-1, :] |= m[1:, :] != m[:-1, :]
        edge |= e
    for _ in range(2):
        d = edge.copy()
        d[1:, :] |= edge[:-1, :]
        d[:-1, :] |= edge[1:, :]
        d[:, 1:] |= edge[:, :-1]
        d[:, :-1] |= edge[:, 1:]
        edge = d
    ys, xs = np.nonzero(edge)
    sub = (np.arange(n) + .5) / n
    for i0 in range(0, len(ys), 300):       # edge pixels: exact area coverage of each shape x its paint at the pixel centre
        py, px = ys[i0:i0 + 300], xs[i0:i0 + 300]
        PX = (px[:, None, None] + sub[None, None, :] + 0 * sub[None, :, None]).reshape(len(py), -1)
        PY = (py[:, None, None] + sub[None, :, None] + 0 * sub[None, None, :]).reshape(len(py), -1)
        out = np.zeros((len(py), 3))
        for inside, paint in items:
            cov = inside(PX, PY).mean(1)
            c, a, _u = paint(px + .5, py + .5)
            a = a * cov
            out = c * a[:, None] + out * (1 - a[:, None])
        col[py, px] = out * 255
    return col, edge, uns


def render(name, build):
    core.new_scene(name, 1, 1, W, H)
    core.color_layer("bg", (0, 0, W, H), "#000000", z=0.5)
    build()
    paths = core.render(bpy.context.scene, [1], str(OUT / name))
    return core.pixels(paths[0])


def compare(name, ours, items, edge_mean_max=3.0, edge_max_max=80.0, interior_max=2.0, group_opacity=1.0):
    ref, edge, uns = ref_render(items)
    ref = ref * group_opacity            # a group over the black background
    edge = edge & ~uns
    d = np.abs(ours - ref).max(2)
    inner = ~edge & ~uns
    imax = float(d[inner].max()) if inner.any() else 0.0
    emean = float(d[edge].mean()) if edge.any() else 0.0
    emax = float(d[edge].max()) if edge.any() else 0.0
    STATS[name] = dict(interior_max=imax, edge_mean=round(emean, 3), edge_max=emax, edge_px=int(edge.sum()),
                       unstable_px=int((uns & ~edge).sum()))
    MAXERR["interior"] = max(MAXERR["interior"], imax)
    MAXERR["edge_mean"] = max(MAXERR["edge_mean"], emean)
    if imax > interior_max:
        yy, xx = np.unravel_index(np.argmax(np.where(inner, d, -1)), d.shape)
        print(f"  worst interior px ({xx}, {yy}): ours {ours[yy, xx]} ref {np.round(ref[yy, xx], 1)}")
    write_png(OUT / f"diff_{name}.png", np.concatenate([ours, ref, np.repeat((d * 4)[..., None], 3, 2)], 1))
    check(imax <= interior_max and emean <= edge_mean_max and emax <= edge_max_max,
          f"{name}: away from edges max err {imax:.0f} (limit {interior_max:.0f}); edge px {int(edge.sum())}: mean {emean:.2f} "
          f"max {emax:.0f}" + (f"; {int((uns & ~edge).sum())} px at repeat wrap-around skipped" if (uns & ~edge).any() else ""))
    return d


def svg(body, extra=""):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}" {extra}>{body}</svg>')


def run_svg(name, text, items, msgs=None, **kw):
    sink = msgs if msgs is not None else []
    ours = render(name, lambda: shape.svg_layer(name, text, z=1, warn=sink.append))
    return compare(name, ours, items, **kw)


# ============================================================================ self-check of the radial reference
print("== reference self-check: two-point radial t vs bisection")
rng = np.random.default_rng(1)
for geo in [(200, 150, 120, 150, 120, 0), (200, 150, 130, 230, 170, 30), (0.5, 0.5, 0.5, 0.3, 0.4, 0.1)]:
    cx, cy, r, fx, fy, fr = geo
    pts = rng.uniform(-1, 1, (300, 2)) * r * 0.95 + (cx, cy)
    t_ref, ok = two_point_t(pts[:, 0], pts[:, 1], *geo)
    lo, hi = np.full(len(pts), -1.0), np.full(len(pts), 5.0)
    for _ in range(80):        # nested circles: h(t) = |p - c(t)| - r(t) decreases; root = the gradient's t
        mid = (lo + hi) / 2
        h = np.hypot(pts[:, 0] - (fx + mid * (cx - fx)), pts[:, 1] - (fy + mid * (cy - fy))) - (fr + mid * (r - fr))
        lo, hi = np.where(h > 0, mid, lo), np.where(h > 0, hi, mid)
    sel = ok & (lo > 0)
    err = float(np.abs(t_ref[sel] - lo[sel]).max())
    check(err < 1e-6 and sel.sum() > 200, f"reference two-point t matches bisection for {geo}: max |dt| {err:.2e} ({sel.sum()} pts)")

# ============================================================================ gradients
print("== gradients")
RG = [(0, "#ff0000", 1), (1, "#0000ff", 1)]
run_svg("g01_linear_obb_default",
        svg('<defs><linearGradient id="g"><stop offset="0" stop-color="#ff0000"/><stop offset="1" stop-color="#0000ff"/>'
            '</linearGradient></defs><rect x="40" y="40" width="320" height="220" fill="url(#g)"/>'),
        [(rect_in(40, 40, 320, 220), grad("linear", (0, 0, 1, 0), RG, mm((320, 0, 0, 220, 40, 40))))])

STOPS3 = [(0.0, "#ffcc00", 1.0), (0.5, "#00ff80", 0.5), (1.0, "#8000ff", 1.0)]
run_svg("g02_linear_user_pad_stop_opacity",
        svg('<linearGradient id="g" gradientUnits="userSpaceOnUse" x1="100" y1="50" x2="300" y2="250">'
            '<stop offset="0" stop-color="#ffcc00"/><stop offset="50%" style="stop-color:#00ff80;stop-opacity:0.5"/>'
            '<stop offset="1" stop-color="#8000ff"/></linearGradient><rect x="20" y="20" width="360" height="260" fill="url(#g)"/>'),
        [(rect_in(20, 20, 360, 260), grad("linear", (100, 50, 300, 250), STOPS3, np.eye(3)))])

for spread in ("reflect", "repeat"):
    run_svg(f"g03_linear_{spread}",
            svg(f'<linearGradient id="g" gradientUnits="userSpaceOnUse" x1="150" y1="0" x2="200" y2="30" spreadMethod="{spread}">'
                '<stop offset="0.1" stop-color="#ffffff"/><stop offset="0.9" stop-color="#204080"/></linearGradient>'
                '<rect x="10" y="10" width="380" height="280" fill="url(#g)"/>'),
            [(rect_in(10, 10, 380, 280), grad("linear", (150, 0, 200, 30), [(0.1, "#ffffff", 1), (0.9, "#204080", 1)],
                                              np.eye(3), spread))])

# objectBoundingBox + gradientTransform rotate(30 .5 .5) on a non-square ellipse: bands computed in bbox space
run_svg("g04_linear_obb_gradientTransform",
        svg('<linearGradient id="g" gradientTransform="rotate(30 .5 .5)" x1="0.2" x2="0.8">'
            '<stop offset="0" stop-color="#00ffff"/><stop offset="1" stop-color="#ff00ff"/></linearGradient>'
            '<ellipse cx="200" cy="150" rx="160" ry="90" fill="url(#g)"/>'),
        [(ellipse_in(200, 150, 160, 90), grad("linear", (0.2, 0, 0.8, 0), [(0, "#00ffff", 1), (1, "#ff00ff", 1)],
                                              mm((320, 0, 0, 180, 40, 60), R(30, .5, .5))))])

run_svg("g05_radial_obb_default",
        svg('<radialGradient id="g"><stop offset="0" stop-color="#ffffff"/><stop offset="0.7" stop-color="#ff8000"/>'
            '<stop offset="1" stop-color="#000080"/></radialGradient><rect x="30" y="50" width="340" height="200" fill="url(#g)"/>'),
        [(rect_in(30, 50, 340, 200), grad("radial", (.5, .5, .5, .5, .5, 0), [(0, "#ffffff", 1), (0.7, "#ff8000", 1),
                                                                             (1, "#000080", 1)], mm((340, 0, 0, 200, 30, 50))))])

run_svg("g06_radial_user_focal",
        svg('<radialGradient id="g" gradientUnits="userSpaceOnUse" cx="200" cy="150" r="120" fx="150" fy="120">'
            '<stop offset="0" stop-color="#ffff00"/><stop offset="0.5" stop-color="#ff0040"/><stop offset="1" stop-color="#2000a0"/>'
            '</radialGradient><rect x="10" y="10" width="380" height="280" fill="url(#g)"/>'),
        [(rect_in(10, 10, 380, 280), grad("radial", (200, 150, 120, 150, 120, 0), [(0, "#ffff00", 1), (0.5, "#ff0040", 1),
                                                                                  (1, "#2000a0", 1)], np.eye(3)))])

run_svg("g07_radial_fr_repeat",
        svg('<radialGradient id="g" gradientUnits="userSpaceOnUse" cx="200" cy="150" r="130" fx="230" fy="170" fr="30" '
            'spreadMethod="repeat"><stop offset="0" stop-color="#000000"/><stop offset="1" stop-color="#40ff80"/></radialGradient>'
            '<rect x="10" y="10" width="380" height="280" fill="url(#g)"/>'),
        [(rect_in(10, 10, 380, 280), grad("radial", (200, 150, 130, 230, 170, 30), [(0, "#000000", 1), (1, "#40ff80", 1)],
                                          np.eye(3), "repeat"))])

run_svg("g08_radial_reflect_transform",
        svg('<radialGradient id="g" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="60" spreadMethod="reflect" '
            'gradientTransform="translate(200 150) rotate(25) scale(1.5 0.7)"><stop offset="0" stop-color="#ffffff"/>'
            '<stop offset="1" stop-color="#ff2000"/></radialGradient><rect x="10" y="10" width="380" height="280" fill="url(#g)"/>'),
        [(rect_in(10, 10, 380, 280), grad("radial", (0, 0, 60, 0, 0, 0), [(0, "#ffffff", 1), (1, "#ff2000", 1)],
                                          mm(T(200, 150), R(25), S(1.5, 0.7)), "reflect"))])

# href inheritance: stops from 'base'; units / coords overridden; radial taking stops from a linear one (xlink:href)
run_svg("g09_href_inheritance",
        svg('<defs><linearGradient id="base" gradientUnits="userSpaceOnUse" x1="0" x2="400" spreadMethod="pad">'
            '<stop offset="0.2" stop-color="#00ff00"/><stop offset="0.8" stop-color="#0000ff" stop-opacity="0.6"/></linearGradient>'
            '<linearGradient id="g2" href="#base" x1="40" y1="20" x2="160" y2="140" spreadMethod="reflect"/>'
            '<radialGradient id="g3" xlink:href="#base" gradientUnits="objectBoundingBox" cx="0.5" cy="0.5" r="0.5" fx="0.3"/></defs>'
            '<rect x="10" y="10" width="180" height="280" fill="url(#g2)"/>'
            '<circle cx="300" cy="150" r="90" fill="url(#g3)"/>'),
        [(rect_in(10, 10, 180, 280), grad("linear", (40, 20, 160, 140), [(0.2, "#00ff00", 1), (0.8, "#0000ff", 0.6)],
                                          np.eye(3), "reflect")),
         (ellipse_in(300, 150, 90, 90), grad("radial", (.5, .5, .5, .3, .5, 0), [(0.2, "#00ff00", 1), (0.8, "#0000ff", 0.6)],
                                             mm((180, 0, 0, 180, 210, 60))))])

# stroke gradient on a thick closed stroke + fill-opacity on a gradient fill
run_svg("g10_stroke_gradient_fill_opacity",
        svg('<linearGradient id="s" gradientUnits="userSpaceOnUse" x1="60" y1="0" x2="340" y2="0">'
            '<stop offset="0" stop-color="#ffff00"/><stop offset="1" stop-color="#00ffff"/></linearGradient>'
            '<radialGradient id="f"><stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#ff0000"/></radialGradient>'
            '<path d="M80 60 H320 V240 H80 Z" fill="url(#f)" fill-opacity="0.6" stroke="url(#s)" stroke-width="30" '
            'stroke-linejoin="miter"/>'),
        [(rect_in(80, 60, 240, 180), grad("radial", (.5, .5, .5, .5, .5, 0), [(0, "#ffffff", 1), (1, "#ff0000", 1)],
                                          mm((240, 0, 0, 180, 80, 60)), mult=0.6)),
         (AND(rect_in(65, 45, 270, 210), NOT(rect_in(95, 75, 210, 150))),
          grad("linear", (60, 0, 340, 0), [(0, "#ffff00", 1), (1, "#00ffff", 1)], np.eye(3)))])

# element transform carries an objectBoundingBox gradient (bbox in the element's own user space)
RT = mm(R(20, 200, 150))
run_svg("g11_rotated_group_obb",
        svg('<linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ff8000"/>'
            '<stop offset="1" stop-color="#0040ff"/></linearGradient>'
            '<g transform="rotate(20 200 150)"><rect x="80" y="80" width="240" height="140" fill="url(#g)"/></g>'),
        [(rect_in(80, 80, 240, 140, RT), grad("linear", (0, 0, 1, 1), [(0, "#ff8000", 1), (1, "#0040ff", 1)],
                                              RT @ mm((240, 0, 0, 140, 80, 80))))])

# degenerate / fallback paints
msgs = []
run_svg("g12_degenerate_and_fallback",
        svg('<linearGradient id="one"><stop offset="0.3" stop-color="#ff00ff"/></linearGradient>'
            '<linearGradient id="none"/>'
            '<linearGradient id="zero" gradientUnits="userSpaceOnUse" x1="50" y1="50" x2="50" y2="50">'
            '<stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#00ff00"/></linearGradient>'
            '<rect x="20" y="20" width="100" height="100" fill="url(#one)"/>'
            '<rect x="150" y="20" width="100" height="100" fill="url(#none)" stroke="#ffffff" stroke-width="2"/>'
            '<rect x="280" y="20" width="100" height="100" fill="url(#zero)"/>'
            '<rect x="20" y="160" width="100" height="100" fill="url(#missing) #00ffff"/>'
            '<rect x="150" y="160" width="100" height="100" fill="url(#missing2)" stroke="#ff0000" stroke-width="4"/>'),
        [(rect_in(20, 20, 100, 100), solid("#ff00ff")),
         (AND(rect_in(149, 19, 102, 102), NOT(rect_in(151, 21, 98, 98))), solid("#ffffff")),
         (rect_in(280, 20, 100, 100), solid("#00ff00")),
         (rect_in(20, 160, 100, 100), solid("#00ffff")),
         (AND(rect_in(148, 158, 104, 104), NOT(rect_in(152, 162, 96, 96))), solid("#ff0000"))], msgs=msgs)
check(any("url(#missing)" in m and "fallback" in m for m in msgs) and any("url(#missing2)" in m for m in msgs),
      f"missing paint servers are warned about (fallback colour used when given): {[m for m in msgs if 'missing' in m]}")

# path_layer directly: fill = shape.linear(...) (frame px), stroke = shape.radial(..., units='objectBoundingBox')
print("== path_layer with gradient paints")


def b_direct():
    L = shape.path_layer("pl", "M60 60 L340 60 L340 240 L60 240 Z",
                         fill=shape.linear((60, 0), (340, 0), [(0, "#ff0000"), ("50%", "#ffffff", 0.5), (1, "#0000ff")],
                                           spread="pad"),
                         stroke=shape.radial((0.5, 0.5), 0.5, [(0, "#ffff00"), (1, "#00ff00")], units="objectBoundingBox"),
                         stroke_width=20, z=1)
    try:
        shape.key_color(L, "fill", "#ffffff", 1)
        check(False, "key_color on a gradient fill raises")
    except ValueError as e:
        check("gradient" in str(e), f"key_color on a gradient fill raises ValueError ({e})")
    src = next(r for r in readback.describe(bpy.context.scene) if r["name"] == "pl")["source"]
    check(src["fill"]["type"] == "linear" and src["stroke"]["units"] == "objectBoundingBox",
          f"readback source keeps the gradient paints (fill type {src['fill']['type']}, stroke units {src['stroke']['units']})")


ours = render("g13_path_layer_direct", b_direct)
compare("g13_path_layer_direct", ours,
        [(rect_in(60, 60, 280, 180), grad("linear", (60, 0, 340, 0), [(0, "#ff0000", 1), (.5, "#ffffff", .5), (1, "#0000ff", 1)],
                                          np.eye(3))),
         (AND(rect_in(50, 50, 300, 200), NOT(rect_in(70, 70, 260, 160))),
          grad("radial", (.5, .5, .5, .5, .5, 0), [(0, "#ffff00", 1), (1, "#00ff00", 1)], mm((280, 0, 0, 180, 60, 60))))])

# ============================================================================ <use> / <symbol>
print("== <use> and <symbol>")
msgs = []
RU = mm(T(200, 0), R(10))
run_svg("u01_use_xy_transform_inherit",
        svg('<defs><rect id="r" x="20" y="30" width="120" height="80"/>'
            '<g id="grp" transform="translate(10 0)"><circle cx="40" cy="220" r="30" fill="#ff00ff"/>'
            '<use href="#r" x="0" y="0" fill="#ffffff" transform="scale(0.5)"/></g></defs>'
            '<use href="#r" x="30" y="20" fill="#ff8000"/>'
            '<use xlink:href="#r" transform="translate(200 0) rotate(10)" style="fill:#00ff00"/>'
            '<use href="#grp" x="100" y="0"/>'
            '<use href="#nothere"/>'),
        [(rect_in(50, 50, 120, 80), solid("#ff8000")),
         (rect_in(20, 30, 120, 80, RU), solid("#00ff00")),
         (ellipse_in(150, 220, 30, 30), solid("#ff00ff")),
         (rect_in(120, 15, 60, 40), solid("#ffffff"))], msgs=msgs)
check(any("#nothere" in m for m in msgs), "a <use> of a missing id is warned about")

run_svg("u02_symbol_viewbox_meet_clip",
        svg('<symbol id="s" viewBox="0 0 10 10"><rect width="10" height="10" fill="#0080ff"/>'
            '<circle cx="10" cy="5" r="8" fill="#ff8000"/></symbol>'
            '<use href="#s" x="50" y="40" width="100" height="50"/>'
            '<symbol id="v" viewBox="0 0 10 10" overflow="visible"><circle cx="10" cy="5" r="8" fill="#ffff00"/></symbol>'
            '<use href="#v" x="200" y="200" width="100" height="50"/>'),
        [(rect_in(75, 40, 50, 50), solid("#0080ff")),
         (AND(ellipse_in(125, 65, 40, 40), rect_in(50, 40, 100, 50)), solid("#ff8000")),
         (ellipse_in(275, 225, 40, 40), solid("#ffff00"))])

run_svg("u03_symbol_par_none_slice",
        svg('<symbol id="a" viewBox="0 0 10 10" preserveAspectRatio="none"><circle cx="5" cy="5" r="5" fill="#ff0080"/></symbol>'
            '<symbol id="b" viewBox="0 0 10 10" preserveAspectRatio="xMinYMax slice"><rect width="10" height="10" fill="#204080"/>'
            '<rect x="2" y="2" width="4" height="4" fill="#ffffff"/></symbol>'
            '<use href="#a" x="20" y="20" width="160" height="80"/>'
            '<use href="#b" x="220" y="40" width="100" height="50" transform="rotate(0)"/>'),
        [(ellipse_in(100, 60, 80, 40), solid("#ff0080")),
         (rect_in(220, 40, 100, 50), solid("#204080")),
         (AND(rect_in(240, 10, 40, 40), rect_in(220, 40, 100, 50)), solid("#ffffff"))])

msgs = []
run_svg("u04_nested_use_and_cycle",
        svg('<defs><circle id="c" r="20" fill="#00ffcc"/><g id="row"><use href="#c" x="40" y="0"/><use href="#c" x="100" y="0"/></g>'
            '<g id="loop"><use href="#loop"/></g></defs>'
            '<use href="#row" y="80"/><use href="#row" x="200" y="200" opacity="0.5"/><use href="#loop"/>'),
        [(ellipse_in(40, 80, 20, 20), solid("#00ffcc")), (ellipse_in(100, 80, 20, 20), solid("#00ffcc")),
         (ellipse_in(240, 200, 20, 20), solid("#00ffcc", 0.5)), (ellipse_in(300, 200, 20, 20), solid("#00ffcc", 0.5))],
        msgs=msgs)
check(any("32" in m for m in msgs), "a circular <use> is cut off with a warning")

# ============================================================================ <clipPath>
print("== <clipPath>")
run_svg("c01_clip_user_circle",
        svg('<clipPath id="k"><circle cx="200" cy="150" r="100"/></clipPath>'
            '<rect x="60" y="80" width="300" height="140" fill="#ff8000" clip-path="url(#k)"/>'),
        [(AND(rect_in(60, 80, 300, 140), ellipse_in(200, 150, 100, 100)), solid("#ff8000"))])

run_svg("c02_clip_obb_ellipse",
        svg('<clipPath id="k" clipPathUnits="objectBoundingBox"><circle cx=".5" cy=".5" r=".5"/></clipPath>'
            '<rect x="40" y="60" width="320" height="180" fill="#40c0ff" clip-path="url(#k)"/>'),
        [(AND(rect_in(40, 60, 320, 180), ellipse_in(200, 150, 160, 90)), solid("#40c0ff"))])

RC = mm(R(15, 200, 150))
run_svg("c03_clip_group_transform",
        svg('<clipPath id="k" transform="rotate(15 200 150)"><rect x="100" y="80" width="200" height="140"/></clipPath>'
            '<g clip-path="url(#k)"><rect x="20" y="20" width="200" height="260" fill="#ff0000"/>'
            '<rect x="220" y="20" width="160" height="260" fill="#00ff00"/></g>'),
        [(AND(rect_in(20, 20, 200, 260), rect_in(100, 80, 200, 140, RC)), solid("#ff0000")),
         (AND(rect_in(220, 20, 160, 260), rect_in(100, 80, 200, 140, RC)), solid("#00ff00"))])

STAR = [(200, 30), (270, 260), (80, 110), (320, 110), (130, 260)]
run_svg("c04_clip_rule_evenodd_use",
        svg('<defs><polygon id="st" points="' + " ".join(f"{x},{y}" for x, y in STAR) + '"/></defs>'
            '<clipPath id="k"><use href="#st" clip-rule="evenodd"/><circle cx="350" cy="250" r="40"/></clipPath>'
            '<rect x="10" y="10" width="380" height="280" fill="#ffff00" clip-path="url(#k)"/>'),
        [(AND(rect_in(10, 10, 380, 280), OR(poly_in(STAR, "evenodd"), ellipse_in(350, 250, 40, 40))), solid("#ffff00"))],
        edge_max_max=120)

run_svg("c05_clip_on_clip_intersect",
        svg('<clipPath id="a"><rect x="0" y="0" width="230" height="300"/></clipPath>'
            '<clipPath id="k" clip-path="url(#a)"><circle cx="200" cy="150" r="110"/></clipPath>'
            '<rect x="10" y="10" width="380" height="280" fill="#ff40a0" clip-path="url(#k)"/>'),
        [(AND(ellipse_in(200, 150, 110, 110), rect_in(0, 0, 230, 300)), solid("#ff40a0"))])

msgs = []
RE = mm(T(40, 20), R(-10, 160, 130))
run_svg("c06_clip_element_space_and_missing",
        svg('<clipPath id="k"><rect x="60" y="60" width="200" height="140"/></clipPath>'
            '<rect x="20" y="20" width="240" height="220" fill="#80ff00" transform="translate(40 20) rotate(-10 160 130)" '
            'clip-path="url(#k)"/>'
            '<rect x="330" y="20" width="50" height="50" fill="#ffffff" clip-path="url(#gone)"/>'),
        [(AND(rect_in(20, 20, 240, 220, RE), rect_in(60, 60, 200, 140, RE)), solid("#80ff00")),
         (rect_in(330, 20, 50, 50), solid("#ffffff"))], msgs=msgs)
check(any("url(#gone)" in m for m in msgs), "a clip-path to a missing id is warned about and drawn unclipped")

run_svg("c07_clip_with_gradient_and_stroke",
        svg('<clipPath id="k"><circle cx="200" cy="150" r="120"/></clipPath>'
            '<linearGradient id="g"><stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#ff0000"/></linearGradient>'
            '<rect x="60" y="60" width="280" height="180" fill="url(#g)" stroke="#0000ff" stroke-width="20" clip-path="url(#k)"/>'),
        [(AND(rect_in(60, 60, 280, 180), ellipse_in(200, 150, 120, 120)),
          grad("linear", (0, 0, 1, 0), [(0, "#ffffff", 1), (1, "#ff0000", 1)], mm((280, 0, 0, 180, 60, 60)))),
         (AND(rect_in(50, 50, 300, 200), NOT(rect_in(70, 70, 260, 160)), ellipse_in(200, 150, 120, 120)), solid("#0000ff"))])

# ============================================================================ closed-path strokes (item: half width, start joint)
print("== closed-path strokes: centred width, no gap or cap at the start point")
run_svg("s01_circle_stroke_annulus",
        svg('<circle cx="200" cy="150" r="80" fill="none" stroke="#ffffff" stroke-width="20"/>'),
        [(AND(ellipse_in(200, 150, 90, 90), NOT(ellipse_in(200, 150, 70, 70))), solid("#ffffff"))], edge_mean_max=2.0)

# rectangle starting mid-edge, integer stroke edges: exact pixels expected everywhere
d_rect = run_svg("s02_rect_mid_start_miter",
                 svg('<path d="M200 60 L320 60 L320 240 L80 240 L80 60 Z" fill="none" stroke="#ffffff" stroke-width="16"/>'),
                 [(AND(rect_in(72, 52, 256, 196), NOT(rect_in(88, 68, 224, 164))), solid("#ffffff"))], edge_mean_max=0.5,
                 edge_max_max=12)       # only the 4 inner-corner pixels differ (known path corner limit, docs/shape.md)
ours = core.pixels(OUT / "s02_rect_mid_start_miter" / "F0001.png") if (OUT / "s02_rect_mid_start_miter" / "F0001.png").exists() else None
if ours is not None:
    col = ours[:, 200, 0]
    top = col[40:80]
    cov = top / 255.0
    centre = float((cov * (np.arange(40, 80) + .5)).sum() / max(cov.sum(), 1e-9))
    check(abs(cov.sum() - 16) < 0.05 and abs(centre - 60) < 0.05,
          f"stroke across the start point (x=200, top edge): covered width {cov.sum():.3f} px (16), centred at y={centre:.3f} (60)")
    side = ours[150, 60:100, 0] / 255.0
    cs = float((side * (np.arange(60, 100) + .5)).sum() / max(side.sum(), 1e-9))
    check(abs(side.sum() - 16) < 0.05 and abs(cs - 80) < 0.05,
          f"left edge (y=150): covered width {side.sum():.3f} px (16), centred at x={cs:.3f} (80)")

TRI = [(120, 70), (320, 110), (180, 250)]
run_svg("s03_closed_triangle_round_join_at_start",
        svg('<path d="M120 70 L320 110 L180 250 Z" fill="none" stroke="#ffffff" stroke-width="14" stroke-linejoin="round"/>'),
        [(band_in(TRI, 7.0), solid("#ffffff"))], edge_mean_max=2.0)

# closed path with the last point repeated before Z, and an arc-closed path: start point joined, not capped
run_svg("s04_repeated_start_point_and_arc_close",
        svg('<path d="M60 60 L180 60 L180 160 L60 160 L60 60 Z" fill="none" stroke="#ffffff" stroke-width="10" stroke-linecap="square"/>'
            '<path d="M300 150 A70 70 0 0 1 160 150 A70 70 0 0 1 300 150 Z" fill="none" stroke="#00ff00" stroke-width="12" stroke-linecap="round"/>'),
        [(AND(rect_in(55, 55, 130, 110), NOT(rect_in(65, 65, 110, 90))), solid("#ffffff")),
         (AND(ellipse_in(230, 150, 76, 76), NOT(ellipse_in(230, 150, 64, 64))), solid("#00ff00"))], edge_mean_max=2.0)

# ============================================================================ group opacity, warnings, readback
print("== group opacity, unsupported features, readback")
msgs = []
run_svg("m01_group_opacity_nested_group",
        svg('<g opacity="0.5"><rect x="50" y="50" width="200" height="150" fill="#ff0000"/>'
            '<rect x="150" y="100" width="200" height="150" fill="#0000ff"/></g>'),
        [(rect_in(50, 50, 200, 150), solid("#ff0000")), (rect_in(150, 100, 200, 150), solid("#0000ff"))], msgs=msgs,
        group_opacity=0.5)     # the overlap shows blue at 50 %, not blue over red

msgs = []


def b_unsup():
    shape.svg_layer("un", svg('<pattern id="p" width="4" height="4"/><mask id="m"/>'
                              '<rect x="10" y="10" width="50" height="50" fill="url(#p)" stroke="#fff"/>'
                              '<rect x="80" y="10" width="50" height="50" fill="#fff" mask="url(#m)"/>'
                              '<text x="5" y="5">x</text><image href="a.png"/>'), z=1, warn=msgs.append)


render("m02_unsupported", b_unsup)
for what in ("pattern", "mask", "<text>", "<image>"):
    check(any(what in m for m in msgs), f"unsupported {what} is warned about")

def flat(rows):
    for r_ in rows:
        yield r_
        yield from flat(r_.get("members", []))


rows = list(flat(readback.describe(bpy.context.scene)))
cl = [r for r in rows if r.get("kind") == "path"]
check(len(cl) == 2, f"m02: two path layers built from the unsupported-feature file ({len(cl)})")


def b_rb():
    shape.svg_layer("rb", svg('<clipPath id="k"><circle cx="100" cy="100" r="50"/></clipPath>'
                              '<linearGradient id="g"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#000"/>'
                              '</linearGradient><rect x="20" y="20" width="200" height="160" fill="url(#g)" clip-path="url(#k)"/>'),
                    z=1)


render("m03_readback", b_rb)
core.save(OUT / "m03.blend")
r = next(r for r in flat(readback.describe(bpy.context.scene)) if r.get("kind") == "path")
check(r["source"]["fill"]["type"] == "linear" and len(r["source"]["clip_path"]) == 1
      and r["source"]["bake"]["rect"][2] <= 104 + 1,
      f"readback: gradient fill and clip_path in the source; plane shrunk to the clip ({r['source']['bake']['rect']})")
nodes = {n.name for n in bpy.data.node_groups}
check(any(n.startswith("blender2dkits.shape_paint.") for n in nodes) and any(n.startswith("blender2dkits.shape_clip.") for n in nodes),
      "node groups blender2dkits.shape_paint.<n> and blender2dkits.shape_clip.<image> exist")

# fully clipped element: no layer
def b_hidden():
    shape.svg_layer("hid", svg('<clipPath id="k"><rect x="300" y="200" width="10" height="10"/></clipPath>'
                               '<rect x="10" y="10" width="50" height="50" fill="#fff" clip-path="url(#k)"/>'
                               '<rect x="100" y="10" width="50" height="50" fill="#fff"/>'), z=1)


render("m04_hidden", b_hidden)
check(len([o for o in bpy.data.objects if o.get("k2d_kind") == "path"]) == 1, "an element clipped away entirely makes no layer")

print("STAT " + json.dumps(STATS))
print(f"MAX interior error {MAXERR['interior']:.0f} code values; max edge mean {MAXERR['edge_mean']:.2f}")
(OUT / "stats.json").write_text(json.dumps(STATS, indent=1))
print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
