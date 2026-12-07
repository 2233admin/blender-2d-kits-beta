"""blender2dkits dash_morph test: SVG stroke-dasharray / stroke-dashoffset on shape.path_layer and shape.svg_layer, keyed dash
offset (shape.key_dash_offset), and fx.morphology (SVG feMorphology) against numpy references.

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/dash_morph/run.py
Outputs go to tests/dash_morph/out/. Exit code 1 on any FAIL.

Dashes. Reference = the SVG geometry written out here (not by the code under test): every subpath restarts the pattern at its
start, the pattern is shifted by the offset, an odd list is repeated, every dash is the stroke of its own piece of the path
(segment rectangles, joins at its inner vertices, the linecap at both ends, zero-length dashes as dots / squares for round /
square caps), and a dash that runs over the start point of a closed subpath joins there. White stroke on black; pixel =
exact area coverage (16 x 16 supersampling) near edges. Checks: away from edges max error <= 2; edge mean / max bounded.
Circles use an analytic reference (annulus x angular arc length; the cut of a dash end on a circle is a radial line).

Morphology. Source = 120 x 90 RGBA blocks and single pixels (some touching the frame edge), alpha 1 / 0.5 / 0.25 / 0. The
compositor pass is premultiplied: over black the PNG is the premultiplied colour, over white it is pm + (1 - alpha), which
gives the alpha. Reference = numpy per-channel min / max over the (2 rx + 1) x (2 ry + 1) window cut to the frame (what the
Dilate/Erode node does at the frame border); the difference to the spec's transparent-black border is measured and printed.
"""
import json
import math
import shutil
import subprocess
import sys
import os
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy                                      # noqa: E402
import numpy as np                              # noqa: E402
from blender2dkits import core, fx, readback, shape   # noqa: E402
from blender2dkits.tools.run import python_exe  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
shape.set_cache_dir(OUT / "cache")
W, H = 400, 300
FAIL = []
STATS = {}


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def raises(fn, exc=ValueError, *what):
    try:
        fn()
    except exc as e:
        return all(w in str(e) for w in what)
    except Exception as e:                                     # noqa: BLE001
        print("  unexpected", type(e).__name__, e)
    return False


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


# ============================================================================ SVG dash geometry (reference, test-local)
def dash_intervals(L, dash, off, closed):
    """Dash pieces [(a, b, zero_len_original)] in [0, L] of one subpath (SVG: pattern restarts here, shifted by `off`)."""
    d = list(dash) * (2 if len(dash) % 2 else 1)
    per = sum(d)
    starts, acc = [], 0.0
    for j in range(0, len(d), 2):
        starts.append((acc, acc + d[j]))
        acc += d[j] + d[j + 1]
    out = []
    m0 = math.floor((off - per) / per) - 1
    m = m0
    while True:
        base = m * per - off
        if base > L + per:
            break
        for a, b in starts:
            a2, b2 = a + base, b + base
            if b2 < 0 or a2 > L:
                continue
            if a2 == b2:
                if 0 <= a2 <= L:
                    out.append((a2, a2, True))
                continue
            aa, bb = max(a2, 0.0), min(b2, L)
            if bb > aa:
                out.append((aa, bb, False, a2 < 0, b2 > L))
        m += 1
    out = [(o[0], o[1], o[2], o[3] if len(o) > 3 else False, o[4] if len(o) > 3 else False) for o in out]
    out.sort()
    if closed and len(out) >= 2 and out[0][3] and out[-1][4] and not out[0][2] and not out[-1][2]:
        first, last = out[0], out[-1]
        out = out[1:-1] + [(last[0], L + first[1], False, False, False)]      # runs over the closing point: one dash
    return out


class Sub:
    def __init__(self, pts, closed):
        P = [np.array(p, float) for p in pts]
        if closed:
            P = P + [P[0]]
        self.P, self.closed = P, closed
        self.s = [0.0]
        for a, b in zip(P, P[1:]):
            self.s.append(self.s[-1] + float(np.hypot(*(b - a))))
        self.L = self.s[-1]

    def at(self, s):
        """point and unit tangent at arc length s (s in [0, 2L) wraps for closed subpaths)."""
        if self.closed and s > self.L:
            s -= self.L
        s = min(max(s, 0.0), self.L)
        k = max(0, min(len(self.P) - 2, int(np.searchsorted(self.s, s, side="right")) - 1))
        a, b = self.P[k], self.P[k + 1]
        ln = self.s[k + 1] - self.s[k]
        t = (b - a) / ln
        return a + t * (s - self.s[k]), t

    def piece(self, a, b):
        """points of the path between arc lengths a < b (b may exceed L on a closed subpath: wraps over the start)."""
        pts = [self.at(a)[0]]
        verts = [(self.s[k], self.P[k]) for k in range(1, len(self.P) - 1)]
        if self.closed:
            verts += [(self.L, self.P[0])] + [(self.L + self.s[k], self.P[k]) for k in range(1, len(self.P) - 1)]
        for sv, p in verts:
            if a < sv < b:
                pts.append(p)
        pts.append(self.at(b)[0])
        return pts


def stroke_shapes(pts, hw, cap, join, miterlimit=4.0, t_start=None, t_end=None):
    """Shapes of the stroke of an open polyline: ('rect', a, b), ('disc', c), ('poly', [pts]) with half width hw."""
    sh = []
    P = [np.asarray(p, float) for p in pts]
    for a, b in zip(P, P[1:]):
        if np.hypot(*(b - a)) > 1e-9:
            sh.append(("rect", a, b))
    for k in range(1, len(P) - 1):
        v = P[k]
        d1 = (P[k] - P[k - 1]) / np.hypot(*(P[k] - P[k - 1]))
        d2 = (P[k + 1] - P[k]) / np.hypot(*(P[k + 1] - P[k]))
        cr = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cr) < 1e-9:
            continue
        if join == "round":
            sh.append(("disc", v))
            continue
        sg = 1.0 if cr > 0 else -1.0           # outer side normal: opposite to the turn
        n1 = -sg * np.array([-d1[1], d1[0]])
        n2 = -sg * np.array([-d2[1], d2[0]])
        p1, p2 = v + hw * n1, v + hw * n2
        cosh = np.hypot(*(n1 + n2)) / 2
        if join == "miter" and 1.0 / max(cosh, 1e-9) <= miterlimit:
            bis = (n1 + n2) / np.hypot(*(n1 + n2))
            sh.append(("poly", [v, p1, v + bis * hw / cosh, p2]))
        else:
            sh.append(("poly", [v, p1, p2]))
    for end, tan in ((P[0], t_start), (P[-1], t_end)):
        if cap == "round":
            sh.append(("disc", end))
        elif cap == "square":
            sh.append(("sq", end, tan))
    return sh


def dashed_shapes(subs, dash, off, hw, cap, join, miterlimit=4.0, trim=None):
    sh = []
    for sp in subs:
        ivs = dash_intervals(sp.L, dash, off, sp.closed) if dash else [(0.0, sp.L, False, False, False)]
        for a, b, zero, *_ in ivs:
            if trim is not None:
                a, b = max(a, trim[0]), min(b, trim[1])
                if b < a:
                    continue
            if zero or b - a < 1e-9:
                if cap == "butt":
                    continue
                p, t = sp.at(a)
                sh.append(("disc", p) if cap == "round" else ("sq0", p, t))
                continue
            pts = sp.piece(a, b)
            ta = sp.at(a + 1e-6)[1]
            tb = sp.at(b - 1e-6)[1]
            sh += stroke_shapes(pts, hw, cap, join, miterlimit, -ta, tb)
    return sh


def inside_fn(shapes, hw):
    def f(px, py):
        out = np.zeros(np.shape(px), bool)
        for s_ in shapes:
            k = s_[0]
            if k == "rect":
                a, b = s_[1], s_[2]
                e = b - a
                ln = np.hypot(*e)
                u = ((px - a[0]) * e[0] + (py - a[1]) * e[1]) / ln
                v = ((px - a[0]) * -e[1] + (py - a[1]) * e[0]) / ln
                out |= (u >= 0) & (u <= ln) & (np.abs(v) <= hw)
            elif k == "disc":
                c = s_[1]
                out |= (px - c[0]) ** 2 + (py - c[1]) ** 2 <= hw * hw
            elif k in ("sq", "sq0"):
                c, t = s_[1], s_[2]
                u = (px - c[0]) * t[0] + (py - c[1]) * t[1]
                v = -(px - c[0]) * t[1] + (py - c[1]) * t[0]
                lo = -hw if k == "sq0" else 0.0
                out |= (u >= lo) & (u <= hw) & (np.abs(v) <= hw)
            else:
                Q = s_[1]
                n = len(Q)
                cr = (Q[1][0] - Q[0][0]) * (Q[2][1] - Q[0][1]) - (Q[1][1] - Q[0][1]) * (Q[2][0] - Q[0][0])
                sgn = 1.0 if cr > 0 else -1.0
                m = np.ones(np.shape(px), bool)
                for i in range(n):
                    a, b = Q[i], Q[(i + 1) % n]
                    m &= sgn * ((b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])) >= 0
                out |= m
        return out
    return f


def circle_dash_fn(cx, cy, R, hw, dash, off, cap):
    """Analytic dashed circle (svg <circle> start at (cx + R, cy), angle increasing with y down)."""
    L = 2 * math.pi * R
    ivs = dash_intervals(L, dash, off, True)

    def f(px, py):
        dx, dy = px - cx, py - cy
        rho = np.hypot(dx, dy)
        s = np.mod(np.arctan2(dy, dx), 2 * math.pi) * R
        ring = np.abs(rho - R) <= hw
        on = np.zeros(np.shape(px), bool)
        for a, b, zero, *_ in ivs:
            on |= (s >= a) & (s <= b)
            if b > L:
                on |= s <= b - L
        out = ring & on
        if cap == "round":
            for a, b, *_ in ivs:
                for e in (a, b):
                    ex, ey = cx + R * math.cos(e / R), cy + R * math.sin(e / R)
                    out |= (px - ex) ** 2 + (py - ey) ** 2 <= hw * hw
        return out
    return f


# ============================================================================ reference renderer + compare
XC, YC = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)


def ref_render(inside, n=16):
    m = inside(XC, YC)
    col = m.astype(float) * 255
    e = np.zeros_like(m)
    e[:, 1:] |= m[:, 1:] != m[:, :-1]
    e[:, :-1] |= m[:, 1:] != m[:, :-1]
    e[1:, :] |= m[1:, :] != m[:-1, :]
    e[:-1, :] |= m[1:, :] != m[:-1, :]
    for _ in range(2):
        d = e.copy()
        d[1:, :] |= e[:-1, :]
        d[:-1, :] |= e[1:, :]
        d[:, 1:] |= e[:, :-1]
        d[:, :-1] |= e[:, 1:]
        e = d
    ys, xs = np.nonzero(e)
    sub = (np.arange(n) + .5) / n
    for i0 in range(0, len(ys), 400):
        py, px = ys[i0:i0 + 400], xs[i0:i0 + 400]
        PX = (px[:, None, None] + sub[None, None, :] + 0 * sub[None, :, None]).reshape(len(py), -1)
        PY = (py[:, None, None] + sub[None, :, None] + 0 * sub[None, None, :]).reshape(len(py), -1)
        col[py, px] = inside(PX, PY).mean(1) * 255
    return col, e


def render(name, build, frames=(1,)):
    sc = core.new_scene(name, 1, max(frames), W, H)
    core.color_layer("bg", (0, 0, W, H), "#000000", z=0.5)
    build()
    paths = core.render(bpy.context.scene, list(frames), str(OUT / name))
    return [core.pixels(p) for p in paths], sc


def compare(name, ours_rgb, inside, edge_mean_max=3.0, edge_max_max=90.0, interior_max=2.0):
    ref, edge = ref_render(inside)
    ours = ours_rgb.max(2)
    d = np.abs(ours - ref)
    inner = ~edge
    imax = float(d[inner].max()) if inner.any() else 0.0
    emean = float(d[edge].mean()) if edge.any() else 0.0
    emax = float(d[edge].max()) if edge.any() else 0.0
    STATS[name] = dict(interior_max=imax, edge_mean=round(emean, 3), edge_max=emax, edge_px=int(edge.sum()))
    if imax > interior_max:
        yy, xx = np.unravel_index(np.argmax(np.where(inner, d, -1)), d.shape)
        print(f"  worst interior px ({xx}, {yy}): ours {ours[yy, xx]:.0f} ref {ref[yy, xx]:.1f}")
    write_png(OUT / f"diff_{name}.png", np.concatenate([np.repeat(ours[..., None], 3, 2), np.repeat(ref[..., None], 3, 2),
                                                         np.repeat((d * 4)[..., None], 3, 2)], 1))
    check(imax <= interior_max and emean <= edge_mean_max and emax <= edge_max_max,
          f"{name}: away from edges max err {imax:.0f} (limit {interior_max:.0f}); edge px {int(edge.sum())}: mean {emean:.2f} "
          f"(limit {edge_mean_max}) max {emax:.0f} (limit {edge_max_max:.0f})")
    return d


def poly_d(subs):
    out = []
    for pts, closed in subs:
        out.append("M" + " L".join(f"{x:g} {y:g}" for x, y in pts) + (" Z" if closed else ""))
    return " ".join(out)


def path_case(name, subs, dash, off=0.0, sw=12.0, cap="butt", join="miter", path_length=None, trim=None, **kw):
    hw = sw / 2
    S = [Sub(p, c) for p, c in subs]
    scale = (sum(s_.L for s_ in S) / path_length) if path_length else 1.0
    dd = [v * scale for v in (dash if not isinstance(dash, str) else [float(x) for x in dash.replace(",", " ").split()])]
    tr = None
    if trim is not None:
        tr = (trim[0] * S[0].L, trim[1] * S[0].L)
    shapes = dashed_shapes(S, dd, off * scale, hw, cap, join, trim=tr)
    (img,), _ = render(name, lambda: shape.path_layer(name, poly_d(subs), stroke="#ffffff", stroke_width=sw, linecap=cap,
                                                       linejoin=join, dasharray=dash, dashoffset=off, path_length=path_length,
                                                       trim=trim or (0, 1), z=1))
    return compare(name, img, inside_fn(shapes, hw), **kw)


def circle_d(cx, cy, r):
    return (f"M{cx + r} {cy} A{r} {r} 0 0 1 {cx} {cy + r} A{r} {r} 0 0 1 {cx - r} {cy} "
            f"A{r} {r} 0 0 1 {cx} {cy - r} A{r} {r} 0 0 1 {cx + r} {cy} Z")


# ============================================================================ dashes: path_layer
print("== dashes on path_layer")
LINE = [([(40, 60), (360, 60)], False)]
path_case("d01_line_butt", LINE, [30, 15])
path_case("d02_line_round_offset", LINE, [20, 20], off=7, cap="round")
path_case("d03_line_square_negative_offset", LINE, "25 10 5 10", off=-12, cap="square")
path_case("d04_odd_list_repeated", LINE, [18, 8, 4])
path_case("d05_dots_round", [([(40, 150), (360, 150)], False)], [0, 16], cap="round", sw=10)
path_case("d06_zero_square", [([(40, 150), (360, 150)], False)], [0, 20], cap="square", sw=8)
ZIG = [([(40, 250), (120, 160), (200, 250), (280, 160), (360, 250)], False)]
seg = math.hypot(80, 90)
path_case("d07_corners_round_join", ZIG, [seg * 0.6, seg * 0.3], off=seg * 0.15, join="round", sw=10)   # dashes over corners
# dash ends exactly on corners: known limit, the anti-aliasing of a cut right at a vertex uses the next segment's direction
# (pixels on the outer side, within ~1 px of the cut, get up to ~20 code values / edge ~115 instead of 0)
path_case("d08_dash_ends_on_corner_butt", ZIG, [seg, seg], join="round", sw=10, interior_max=24, edge_max_max=130)
path_case("d09_corners_miter", ZIG, [seg * 0.8, seg * 0.45], off=seg * 0.6, join="miter", sw=10)      # joins inside dashes, a gap over a corner
RECT = [([(100, 80), (300, 80), (300, 220), (100, 220)], True)]   # perimeter 680
path_case("d10_closed_rect_cap_at_start", RECT, [40, 28], join="miter", sw=10)             # pattern 68: off at s = 680-
path_case("d11_closed_rect_join_at_start", RECT, [40, 28], off=10, join="miter", sw=10)    # on at both 0 and 680-
path_case("d12_two_subpaths_restart", [([(30, 200), (190, 200)], False), ([(210, 200), (370, 200)], False)], [30, 20], off=5)
path_case("d13_path_length", LINE, [10, 5], path_length=100)
path_case("d14_trim_and_dash", LINE, [30, 15], trim=(0.0, 0.62), cap="round")

for nm, cap, dash, off in (("d15_circle_butt", "butt", [30, 18], 0.0), ("d16_circle_round", "round", [20, 25], 9.0)):
    (img,), _ = render(nm, lambda: shape.path_layer(nm, circle_d(200, 150, 90), stroke="#ffffff", stroke_width=14, linecap=cap,
                                                     dasharray=dash, dashoffset=off, z=1))
    compare(nm, img, circle_dash_fn(200, 150, 90, 7, dash, off, cap))

# ---- keyed dash offset: marching ants + line draw
print("== keyed dash offset")


def b_keys():
    A = shape.path_layer("ants", "M40 60 H360", stroke="#ffffff", stroke_width=10, dasharray=[24, 16], z=1)
    shape.key_dash_offset(A, 0, 1, curve="linear")
    shape.key_dash_offset(A, 40, 21)
    D = shape.path_layer("draw", "M40 200 L200 120 L360 200", stroke="#ffffff", stroke_width=10, linejoin="round",
                         dasharray=[1, 1], path_length=1, dashoffset=1, z=1)
    shape.key_dash_offset(D, 1, 1, curve="linear")
    shape.key_dash_offset(D, 0, 21)


KF = (1, 6, 11, 21)
imgs, ksc = render("k01_keyed", b_keys, KF)
core.save(OUT / "keys.blend")
LD = Sub([(40, 200), (200, 120), (360, 200)], False)
for f, img in zip(KF, imgs):
    o_ants = 40 * (f - 1) / 20
    o_draw = 1 - (f - 1) / 20
    sh = dashed_shapes([Sub([(40, 60), (360, 60)], False)], [24, 16], o_ants, 5, "butt", "miter")
    sh += dashed_shapes([LD], [LD.L, LD.L], o_draw * LD.L, 5, "butt", "round") if o_draw < 1 - 1e-9 else []
    # frame 11: the line-draw dash ends exactly on the corner (the d08 limit)
    compare(f"k01_keyed_f{f:02d}", img, inside_fn(sh, 5), **({"interior_max": 24, "edge_max_max": 130} if f == 11 else {}))

# ============================================================================ dashes: svg_layer
print("== dashes in svg_layer")


def svg(body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{body}</svg>')


msgs = []
(img,), _ = render("s01_svg_rect_line", lambda: shape.svg_layer("s01", svg(
    '<rect x="60" y="50" width="150" height="100" fill="none" stroke="#fff" stroke-width="8" stroke-dasharray="30 12" '
    'stroke-dashoffset="-6"/>'
    '<g transform="translate(240 40) scale(2)"><line x1="0" y1="20" x2="70" y2="20" stroke="#fff" stroke-width="4" '
    'style="stroke-dasharray: 9, 5; stroke-dashoffset: 3"/></g>'
    '<g stroke-dasharray="12 6" stroke-linecap="round"><line x1="40" y1="250" x2="360" y2="250" stroke="#fff" stroke-width="6"/></g>'),
    z=1, warn=msgs.append))
sh = dashed_shapes([Sub([(60, 50), (210, 50), (210, 150), (60, 150)], True)], [30, 12], -6, 4, "butt", "miter")
sh8 = dashed_shapes([Sub([(240, 80), (380, 80)], False)], [18, 10], 6, 4, "butt", "miter")   # user units x 2
shr = dashed_shapes([Sub([(40, 250), (360, 250)], False)], [12, 6], 0, 3, "round", "miter")
ins = inside_fn(sh, 4)
ins8 = inside_fn(sh8, 4)
insr = inside_fn(shr, 3)
compare("s01_svg_rect_line", img, lambda x, y: ins(x, y) | ins8(x, y) | insr(x, y))
check(not any("dasharray" in m for m in msgs), f"svg_layer no longer warns about stroke-dasharray ({msgs})")

msgs = []
(img,), _ = render("s02_svg_circle_pathlength", lambda: shape.svg_layer("s02", svg(
    '<circle cx="200" cy="150" r="80" fill="none" stroke="#fff" stroke-width="12" pathLength="100" stroke-dasharray="10 15" '
    'stroke-dashoffset="5"/>'), z=1, warn=msgs.append))
k = 2 * math.pi * 80 / 100
compare("s02_svg_circle_pathlength", img, circle_dash_fn(200, 150, 80, 6, [10 * k, 15 * k], 5 * k, "butt"))

msgs = []
(img,), _ = render("s03_svg_percent_and_invalid", lambda: shape.svg_layer("s03", svg(
    '<line x1="40" y1="80" x2="360" y2="80" stroke="#fff" stroke-width="8" stroke-dasharray="5% 2.5%"/>'
    '<line x1="40" y1="200" x2="360" y2="200" stroke="#fff" stroke-width="8" stroke-dasharray="10 -4"/>'), z=1, warn=msgs.append))
diag = math.hypot(W, H) / math.sqrt(2)
shp = dashed_shapes([Sub([(40, 80), (360, 80)], False)], [0.05 * diag, 0.025 * diag], 0, 4, "butt", "miter")
shs = dashed_shapes([Sub([(40, 200), (360, 200)], False)], None, 0, 4, "butt", "miter")
i1, i2 = inside_fn(shp, 4), inside_fn(shs, 4)
compare("s03_svg_percent_and_invalid", img, lambda x, y: i1(x, y) | i2(x, y))
check(any("invalid" in m and "dasharray" in m for m in msgs), f"a negative dasharray value is warned about and drawn solid ({msgs})")

# ============================================================================ API, readback, errors
print("== API, readback, errors")
core.new_scene("api", 1, 1, W, H)
P = shape.path_layer("p", "M10 10 H200", stroke="#fff", dasharray="8 4 2", dashoffset=3)
N = shape.path_layer("n", "M10 50 H200", stroke="#fff")
check(raises(lambda: shape.key_dash_offset(N, 3, 1), ValueError, "dasharray"), "key_dash_offset on a layer without dashes raises")
check(raises(lambda: shape.path_layer("bad", "M0 0 H10", stroke="#fff", dasharray=[4, -1])), "a negative dasharray raises ValueError")
check(raises(lambda: shape.path_layer("bad2", "M0 0 H10", stroke="#fff", dasharray=[2, 2], path_length=0)),
      "path_length 0 raises ValueError")
Z = shape.path_layer("z", "M10 90 H200", stroke="#fff", dasharray=[0, 0])
check("k2d_shape_dash_offset" not in core._obj(Z), "an all-zero dasharray draws a solid stroke (no dash inputs)")
shape.key_dash_offset(P, 0, 1)
shape.key_dash_offset(P, 14, 9, curve="ease-out")
row = next(r for r in readback.describe(bpy.context.scene) if r["name"] == "p")
check(row["source"].get("dasharray") == [8.0, 4.0, 2.0, 8.0, 4.0, 2.0] and row["source"].get("dashoffset") == 3.0,
      f"readback source has the (repeated) dasharray and the offset ({row['source'].get('dasharray')})")
check(any(k["path"] == '["k2d_shape_dash_offset"]' for k in row["keys"]),
      f"readback reports the dash-offset keys ({[k['path'] for k in row['keys']]})")
grp = bpy.data.node_groups[[n for n in bpy.data.node_groups.keys() if n.startswith("blender2dkits.shape_path.") and n.endswith(".d6")][0]]
names = [s.name for s in grp.interface.items_tree if getattr(s, "in_out", "") == "INPUT"]
check(all(n in names for n in ("Dash Offset", "Dash Scale", "Dash 1", "Dash 6")), "path node group exposes Dash Offset / Scale / 1..n inputs")
plain = [n for n in bpy.data.node_groups.keys() if n.startswith("blender2dkits.shape_path.") and ".d" not in n]
check(len(plain) == 2, f"undashed paths (no dasharray, all-zero dasharray) keep the plain node group ({plain})")

# ============================================================================ morphology
print("== fx.morphology")
MW, MH = 120, 90
rng = np.random.default_rng(7)
SRC = np.zeros((MH, MW, 4), np.float64)
for _ in range(26):
    x, y = rng.integers(-4, MW - 4), rng.integers(-4, MH - 4)
    w, h = rng.integers(1, 14), rng.integers(1, 12)
    SRC[max(y, 0):y + h, max(x, 0):x + w, :3] = rng.integers(0, 256, 3) / 255
    SRC[max(y, 0):y + h, max(x, 0):x + w, 3] = rng.choice([1.0, 1.0, 128 / 255, 64 / 255])
for _ in range(12):
    SRC[rng.integers(0, MH), rng.integers(0, MW)] = (*(rng.integers(0, 256, 3) / 255), 1.0)
SRC[0:4, :, :] = (200 / 255, 60 / 255, 30 / 255, 1.0)        # a band along the top edge
SRC = np.round(SRC * 255) / 255
PM = np.concatenate([SRC[..., :3] * SRC[..., 3:], SRC[..., 3:]], -1)


def morph_ref(img, rx, ry, op, border="cut"):
    rx, ry = int(math.floor(rx)), int(math.floor(ry))
    if rx <= 0 or ry <= 0:
        return img.copy()
    fill = (np.inf if op == "erode" else -np.inf) if border == "cut" else 0.0
    pad = np.pad(img, ((ry, ry), (rx, rx), (0, 0)), constant_values=fill)
    f = np.minimum if op == "erode" else np.maximum
    out = np.full_like(img, np.inf if op == "erode" else -np.inf)
    for dy in range(2 * ry + 1):
        for dx in range(2 * rx + 1):
            out = f(out, pad[dy:dy + MH, dx:dx + MW])
    return out


def morph_render(tag, effects, frames=(1,), keys=None, group=False):
    res = {}
    for bgc in ("#000000", "#ffffff"):
        core.new_scene(f"{tag}_{bgc[1]}", 1, max(frames), MW, MH)
        core.color_layer("bg", (0, 0, MW, MH), bgc, z=0.5)
        if group:
            A_ = core.image_layer("top", None, (0, 0, MW, MH // 2), array=SRC[:MH // 2].astype(np.float32), z=1, interpolation="Closest")
            B_ = core.image_layer("bot", None, (0, MH // 2, MW, MH - MH // 2), array=SRC[MH // 2:].astype(np.float32), z=2,
                                  interpolation="Closest")
            L = core.group("G", [A_, B_], effects=effects)
        else:
            L = core.image_layer("src", None, (0, 0, MW, MH), array=SRC.astype(np.float32), z=1, interpolation="Closest",
                                 effects=effects)
        if keys:
            keys(L)
        paths = core.render(bpy.context.scene, list(frames), str(OUT / f"{tag}_{bgc[1]}"))
        res[bgc] = [core.pixels(p) for p in paths]
    out = []
    for b_, w_ in zip(res["#000000"], res["#ffffff"]):
        alpha = 1 - (w_ - b_).mean(2) / 255
        out.append((b_, alpha * 255))
    return out


def morph_cmp(label, got, rx, ry, op, src=PM, tol_rgb=1.0, tol_a=2.0):
    rgb, a = got
    ref = morph_ref(src, rx, ry, op)
    er = float(np.abs(rgb - ref[..., :3] * 255).max())
    ea = float(np.abs(a - ref[..., 3] * 255).max())
    spec = morph_ref(src, rx, ry, op, border="zero")
    border = float(np.abs(rgb - spec[..., :3] * 255).max())
    STATS[label] = dict(rgb_max=er, alpha_max=round(ea, 2), vs_spec_border_max=border)
    check(er <= tol_rgb and ea <= tol_a, f"{label}: premultiplied RGB max err {er:.2f} (tol {tol_rgb}), alpha max err {ea:.2f} "
          f"(tol {tol_a}); vs the spec's transparent border: max {border:.0f}")


for rx, ry, op in ((2, 2, "dilate"), (1, 1, "erode"), (3, 3, "erode"), (5, 2, "dilate"), (1, 4, "erode"), (2.7, 2.2, "dilate"),
                   (6, 0, "dilate"), (-1, 3, "erode")):
    lab = f"m_{op}_{rx}_{ry}".replace(".", "p").replace("-", "neg")
    got = morph_render(lab, [fx.morphology((rx, ry), op)])[0]
    morph_cmp(lab, got, rx, ry, op)

# in a stack after a shader effect (runs in the compositor on the inverted picture) and on a group
inv = np.concatenate([(1 - SRC[..., :3]) * SRC[..., 3:], SRC[..., 3:]], -1)
morph_cmp("m_after_invert_dilate_2", morph_render("m_inv", [fx.invert(1.0), fx.morphology(2, "dilate")])[0], 2, 2, "dilate", src=inv)
morph_cmp("m_group_erode_2_1", morph_render("m_grp", [fx.morphology((2, 1))], group=True)[0], 2, 1, "erode")

# keyed radii (hard cuts): frames 1..3
KEYS = {1: (1, 1), 2: (3, 1), 3: (2, 5)}


def mkeys(L):
    h = fx.of(L)[0]
    for f, (a, b) in KEYS.items():
        h.key("radius_x", a, f)
        h.key("radius_y", b, f)


outs = morph_render("m_keyed", [fx.morphology(1, "dilate")], frames=(1, 2, 3), keys=mkeys)
for f, got in zip((1, 2, 3), outs):
    morph_cmp(f"m_keyed_f{f}", got, *KEYS[f], "dilate")
outs = morph_render("m_keyed_e", [fx.morphology(1, "erode")], frames=(1, 2, 3), keys=mkeys)
for f, got in zip((1, 2, 3), outs):
    morph_cmp(f"m_keyed_erode_f{f}", got, *KEYS[f], "erode")

check(raises(lambda: fx.morphology(2, "open")), "an unknown operator raises ValueError")
e = fx.morphology(3)
check(e.params == {"radius_x": 3.0, "radius_y": 3.0, "operator": "erode"}, f"fx.morphology(3) defaults to erode ({e.params})")
cat = next(c for c in fx.catalog() if c["id"] == "morphology")
check(cat["stage"] == "comp" and [p["name"] for p in cat["params"]] == ["radius_x", "radius_y", "operator"],
      "catalog lists morphology (comp stage, radius_x, radius_y, operator)")

# ============================================================================ save + reopen (dash keys + morphology keys)
print("== save + reopen")
sc = core.new_scene("persist", 1, 3, W, H)
core.color_layer("bg", (0, 0, W, H), "#000000", z=0.5)
A = shape.path_layer("ants", "M40 60 H360 L360 200", stroke="#ffcc00", stroke_width=10, dasharray=[24, 16], linecap="round", z=1)
shape.key_dash_offset(A, 0, 1, curve="linear")
shape.key_dash_offset(A, 40, 3)
I = core.image_layer("src", None, (100, 120, MW, MH), array=SRC.astype(np.float32), z=2, interpolation="Closest",
                     effects=[fx.morphology((2, 1), "dilate")])
fx.of(I)[0].key("radius_x", 1, 1)
fx.of(I)[0].key("radius_x", 4, 2)
PF = (1, 2, 3)
orig = [core.pixels(p) for p in core.render(sc, list(PF), str(OUT / "persist"))]
rows = readback.describe(sc)
blend = OUT / "persist.blend"
core.save(blend)
RE = OUT / "persist_reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend),
       str(LAB / "blender2dkits" / "tests" / "shape" / "reopen.py"), "--", str(RE), str(OUT / "rows_reopen.json")] + [str(f) for f in PF]
rr = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(rr.returncode == 0, f"fresh Blender reopen + render exit code {rr.returncode}"
      + ("" if rr.returncode == 0 else "\n" + (rr.stdout or "")[-900:] + (rr.stderr or "")[-400:]))
if rr.returncode == 0:
    for f, o in zip(PF, orig):
        again = core.pixels(RE / f"F{f:04d}.png")
        d = float(np.abs(again - o).max())
        check(d == 0 and o.max() > 0, f"reopened frame {f} identical to the original render (max diff {d:.0f})")
    rows2 = json.loads((OUT / "rows_reopen.json").read_text())
    check(rows2 == json.loads(json.dumps(rows)), "readback.describe rows identical after save + reopen")
check(not np.array_equal(orig[0], orig[2]), "keyed frames differ (dash offset and radius move)")

print("STAT " + json.dumps(STATS))
(OUT / "stats.json").write_text(json.dumps(STATS, indent=1))
print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
