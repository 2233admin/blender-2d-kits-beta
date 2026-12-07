"""blender2dkits.shape test: CSS radial gradients vs a numpy implementation of CSS Images 3, SVG paths vs sharp (librsvg).

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/shape/run.py
Outputs go to tests/shape/out/. Exit code 1 on any FAIL. Numbers for the doc are printed as `STAT ...` lines (and written to
out/stats.json).
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common                                   # noqa: E402
from common import check, edge_stats, hex_rgb, sharp_render, save_triptych, FAIL   # noqa: E402
import bpy                                      # noqa: E402
import numpy as np                              # noqa: E402
from blender2dkits import anim, core, fx, mask, readback, shape   # noqa: E402
from blender2dkits.tools.run import python_exe

_MISS = common.text.missing_requirements(raster=True)
if _MISS:     # the path tests compare against librsvg (Node + sharp) throughout
    print("RESULT: SKIPPED (missing: " + ", ".join(_MISS) + "; see docs/install.md)")
    sys.exit(0)
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
shape.set_cache_dir(OUT / "cache")
STATS = {}


def stat(key, **kw):
    STATS[key] = kw
    print("STAT " + key + " " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in kw.items()}), flush=True)


def render_scene(name, w, h, frames, build, bg=None):
    sc = core.new_scene(name, min(frames), max(frames), w, h)
    if bg:
        core.color_layer("bg", (0, 0, w, h), bg, z=0.5)
    build(sc)
    paths = core.render(sc, frames, str(OUT / name))
    return sc, [core._pixels(p) for p in paths]


# =============================================================================================== radial: numpy reference
def ref_fixup(stops):
    rows = [[p, c] for p, c in stops]
    if rows[0][0] is None:
        rows[0][0] = 0.0
    if rows[-1][0] is None:
        rows[-1][0] = 1.0
    m = -1e9
    for r in rows:
        if r[0] is not None:
            m = max(m, r[0])
            r[0] = m
    i = 0
    while i < len(rows):
        if rows[i][0] is None:
            j = i
            while rows[j][0] is None:
                j += 1
            for k in range(i, j):
                rows[k][0] = rows[i - 1][0] + (rows[j][0] - rows[i - 1][0]) * (k - i + 1) / (j - i + 1)
            i = j
        i += 1
    return rows


def ref_radial(w, h, stops, shape_, size, center, repeating=False):
    """CSS Images 3 radial-gradient -> premultiplied RGBA float array (h, w, 4), sRGB 0..1. stops = [(pos|None, (r,g,b,a))]."""
    cx, cy = center
    X = (np.arange(w) + .5)[None, :] - cx
    Y = (np.arange(h) + .5)[:, None] - cy
    hl, hr, vt, vb = abs(cx), abs(w - cx), abs(cy), abs(h - cy)
    if isinstance(size, str):
        cs = (min(hl, hr), min(vt, vb))
        fs = (max(hl, hr), max(vt, vb))
        if shape_ == "circle":
            r = {"closest-side": min(hl, hr, vt, vb), "farthest-side": max(hl, hr, vt, vb),
                 "closest-corner": math.hypot(*cs), "farthest-corner": math.hypot(*fs)}[size]
            rx = ry = r
        else:
            rx, ry = {"closest-side": cs, "farthest-side": fs, "closest-corner": (cs[0] * math.sqrt(2), cs[1] * math.sqrt(2)),
                      "farthest-corner": (fs[0] * math.sqrt(2), fs[1] * math.sqrt(2))}[size]
    else:
        rx, ry = size
    t = np.hypot(X / rx, Y / ry)
    rows = ref_fixup(stops)
    pos = np.array([r[0] for r in rows])
    cols = np.array([r[1] for r in rows], float)
    if repeating:
        t = pos[0] + np.mod(t - pos[0], pos[-1] - pos[0])
    pm = np.stack([cols[:, 0] * cols[:, 3], cols[:, 1] * cols[:, 3], cols[:, 2] * cols[:, 3], cols[:, 3]], 1)
    return np.stack([np.interp(t, pos, pm[:, k]) for k in range(4)], -1)


def over(bg, pm):
    """premultiplied RGBA over an opaque bg colour (0..1 triple) -> 0..255 rounded RGB."""
    return np.rint((np.array(bg) * (1 - pm[..., 3:4]) + pm[..., :3]) * 255)


print("== radial gradients vs numpy (CSS Images 3)")
RW, RH = 320, 200
RECT = (20, 15, 280, 170)
BGC = "#203040"
BG01 = tuple(v / 255 for v in hex_rgb(BGC))
rw, rh = RECT[2], RECT[3]
C0 = (rw / 2, rh / 2)
cases = [
    ("default ellipse farthest-corner", dict(stops=[(0, "#ffffff", 1), (1, "#000000", 1)]),
     dict(shape_="ellipse", size="farthest-corner", center=C0)),
    ("circle closest-side centre px", dict(stops=[(0, "#ffff00", 1), (0.3, "#ff00ff", 1), (1, "#00ffff", 1)], shape="circle",
                                           size="closest-side", center=(90, 50)),
     dict(shape_="circle", size="closest-side", center=(90, 50))),
    ("ellipse closest-corner 25% 70%", dict(stops=[(0, "#ff4000", 1), (1, "#0040ff", 1)], size="closest-corner", center="25% 70%"),
     dict(shape_="ellipse", size="closest-corner", center=(0.25 * rw, 0.7 * rh))),
    ("circle farthest-side right 20%", dict(stops=[(0, "#00ff80", 1), (0.5, "#8000ff", 1), (1, "#ffffff", 1)], shape="circle",
                                            size="farthest-side", center="right 20%"),
     dict(shape_="circle", size="farthest-side", center=(rw, 0.2 * rh))),
    ("ellipse farthest-side 70% 30%", dict(stops=[(0, "#ffffff", 1), (1, "#000000", 1)], size="farthest-side", center="70% 30%"),
     dict(shape_="ellipse", size="farthest-side", center=(0.7 * rw, 0.3 * rh))),
    ("circle closest-corner 20% 80%", dict(stops=[(0, "#ffffff", 1), (1, "#000000", 1)], shape="circle", size="closest-corner",
                                           center="20% 80%"),
     dict(shape_="circle", size="closest-corner", center=(0.2 * rw, 0.8 * rh))),
    ("explicit circle 60px + None stops", dict(stops=[(None, "#ff0000", 1), (None, "#00ff00", 1), (0.8, "#0000ff", 1),
                                                       (None, "#ffffff", 1)], shape="circle", size=60),
     dict(shape_="circle", size=(60, 60), center=C0)),
    ("explicit ellipse 40% 60%", dict(stops=[(0, "#ffffff", 1), (1, "#000000", 1)], size="40% 60%"),
     dict(shape_="ellipse", size=(0.4 * rw, 0.6 * rh), center=C0)),
    ("alpha stops (premultiplied)", dict(stops=[(0, "#ff0000", 1), (0.4, "#0000ff", 0), (1, "#00ff00", 1)], shape="circle"),
     dict(shape_="circle", size="farthest-corner", center=C0)),
    ("hard stops + out-of-order", dict(stops=[(0, "#ffffff", 1), (0.5, "#ff0000", 1), (0.3, "#0000ff", 1), (0.5, "#000000", 1),
                                              (1.0, "#00ff00", 1)]),
     dict(shape_="ellipse", size="farthest-corner", center=C0)),
    ("repeating circle 80px", dict(stops=[(0.0, "#000000", 1), (0.25, "#ffffff", 1)], shape="circle", size=80, repeating=True,
                                   center=(100, 80)),
     dict(shape_="circle", size=(80, 80), center=(100, 80), repeating=True)),
    ("stops outside 0..1 + alpha", dict(stops=[(-0.2, "#ff0000", 1), (0.5, "#00ff00", 1), (1.4, "#0000ff", 0.5)], shape="circle",
                                        size="closest-corner", center="30% 40%"),
     dict(shape_="circle", size="closest-corner", center=(0.3 * rw, 0.4 * rh))),
    ("one stop", dict(stops=[(None, "#ff8000", 0.5)]),
     dict(shape_="ellipse", size="farthest-corner", center=C0)),
]


def build_radials(sc):
    for i, (nm, kw, ref) in enumerate(cases):
        L = shape.radial_gradient_layer(f"r{i}", RECT, z=1 + i, **kw)
        core.show(L, [i + 1])


sc, imgs = render_scene("radial", RW, RH, list(range(1, len(cases) + 1)), build_radials, bg=BGC)
x, y, w_, h_ = RECT
for i, (nm, kw, ref) in enumerate(cases):
    stops = [(s[0], core.rgba(s[1], s[2])) for s in kw["stops"]]
    if len(stops) == 1:
        stops.append((None, stops[0][1]))
    exp = over(BG01, ref_radial(rw, rh, stops, **ref))
    got = imgs[i][y:y + h_, x:x + w_]
    d = np.abs(got - exp)
    outside = imgs[i].copy()
    outside[y:y + h_, x:x + w_] = np.array(hex_rgb(BGC), float)
    ok_out = np.abs(outside - np.array(hex_rgb(BGC), float)).max() == 0
    n_bad = int((d.max(2) > 1).sum())
    check(d.max() <= 1.0 and ok_out, f"radial: {nm}: max err {d.max():.0f} code values, mean {d.mean():.3f}, px over 1: {n_bad} "
                                      f"(limit 1); nothing outside the rect")
    stat(f"radial_{i}", max_err=float(d.max()), mean_err=float(d.mean()), px_over_1=n_bad)

# ---- keyed radius / centre / stop colour
print("== keyed radial")


def build_keyed(sc):
    L = shape.radial_gradient_layer("kr", RECT, [(0, "#ff0000", 1), (0.5, "#0000ff", 1), (1, "#000000", 1)], shape="ellipse",
                                    size="closest-side", center=(80, 60))
    shape.key_radial(L, 1, center=(80, 60), radius=(60, 30), curve="linear")
    shape.key_radial(L, 3, center=(200, 110), radius=(120, 80))
    shape.key_stop(L, 0, 1, color="#ffff00", curve="linear")
    shape.key_stop(L, 0, 3, color="#00ff00")
    shape.key_stop(L, 1, 1, position=0.5)
    shape.key_stop(L, 1, 3, position=0.8)
    shape.key_stop(L, 2, 2, alpha=0.5)          # first key holds backwards


sc, imgs = render_scene("radial_keyed", RW, RH, [1, 2, 3], build_keyed, bg=BGC)
for f, (cen, rad, c0, p1, a2) in {1: ((80, 60), (60, 30), (1, 1, 0), 0.5, 0.5), 2: ((140, 85), (90, 55), (.5, 1, 0), 0.5, 0.5),
                                  3: ((200, 110), (120, 80), (0, 1, 0), 0.8, 0.5)}.items():
    stops = [(0.0, c0 + (1.0,)), (p1, (0, 0, 1, 1.0)), (1.0, (0, 0, 0, a2))]
    exp = over(BG01, ref_radial(rw, rh, stops, "ellipse", rad, cen))
    d = np.abs(imgs[f - 1][y:y + h_, x:x + w_] - exp)
    check(d.max() <= 1.0, f"keyed radial frame {f}: centre {cen} radii {rad} + stop colour / position / alpha keys: max err {d.max():.0f}")
    stat(f"radial_keyed_{f}", max_err=float(d.max()))


def build_kw(sc):
    shape.radial_gradient_layer("kc", RECT, [(0, "#ffffff", 1), (1, "#000000", 1)], size="closest-side", center=(70, 60))
    L = bpy.data.objects["kc"]
    shape.key_radial(L, 1, center=(70, 60))
    shape.key_radial(L, 2, center=(200, 120))


sc, imgs = render_scene("radial_kw", RW, RH, [1, 2], build_kw, bg=BGC)
for f, cen in {1: (70, 60), 2: (200, 120)}.items():
    exp = over(BG01, ref_radial(rw, rh, [(0, (1, 1, 1, 1)), (1, (0, 0, 0, 1))], "ellipse", "closest-side", cen))
    d = np.abs(imgs[f - 1][y:y + h_, x:x + w_] - exp)
    check(d.max() <= 1.0, f"closest-side ellipse follows the keyed centre {cen}: max err {d.max():.0f}")
    stat(f"radial_keyed_centre_{f}", max_err=float(d.max()))


# ---- radial + effects + mask + group
def build_comb(sc):
    shape.radial_gradient_layer("fxr", (0, 0, 160, 100), [(0, "#ff8040", 1), (1, "#ff8040", 1)], z=1, effects=[fx.invert(1.0)])
    M = shape.radial_gradient_layer("mr", (160, 0, 160, 100), [(0, "#ffffff", 1), (1, "#ffffff", 1)], z=2)
    mask.add_mask(M, "rect", rect=(180, 20, 40, 40))
    G = shape.radial_gradient_layer("gr", (0, 100, 160, 100), [(0, "#00ff00", 1), (1, "#00ff00", 1)], z=3)
    g = core.group("grp", [G], z=3)
    core.key_position(g, 100, 0, 1)


sc, imgs = render_scene("radial_comb", RW, RH, [1], build_comb)
im = imgs[0]
check(np.allclose(im[50, 80], [0, 127, 191], atol=1) and np.allclose(im[50, 40], [0, 127, 191], atol=1),
      f"radial + fx.invert: interior {im[50, 80]} (expect 0,127,191)")
check(im[30, 200].min() == 255 and im[80, 200].max() == 0 and im[30, 250].max() == 0, "radial + rect mask: inside white, outside black")
check(np.allclose(im[150, 220], [0, 255, 0]) and im[150, 40].max() == 0, "radial in a group moved by +100 px: green at x=220, nothing at x=40")
rr = next(r for r in readback.describe(sc) if r["name"] == "fxr")
check(rr["kind"] == "radial" and rr["source"]["shape"] == "ellipse" and rr["effects"][0]["id"] == "invert",
      f"readback radial: kind {rr['kind']}, source keys {sorted(rr['source'])}")

# =============================================================================================== path vs sharp
print("== paths vs sharp (librsvg)")
PW, PH = 400, 300


def svg_doc(body, w=PW, h=PH):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<rect width="{w}" height="{h}" fill="#000000"/>{body}</svg>')


def svg_path(d, fill="none", stroke="none", sw=1, rule="nonzero", cap="butt", join="miter", ml=4, extra=""):
    return (f'<path d="{d}" fill="{fill}" fill-rule="{rule}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="{cap}" '
            f'stroke-linejoin="{join}" stroke-miterlimit="{ml}" {extra}/>')


PCASES = []     # (name, d, kwargs for path_layer, svg body, palette colours)


def add(name, d, fill=None, stroke=None, sw=2.0, rule="nonzero", cap="butt", join="miter", ml=4.0):
    kw = dict(fill=fill, stroke=stroke, stroke_width=sw, fill_rule=rule, linecap=cap, linejoin=join, miterlimit=ml)
    body = svg_path(d, fill or "none", stroke or "none", sw, rule, cap, join, ml)
    PCASES.append((name, d, kw, body, [c for c in (fill, stroke) if c]))


D1 = "M40 150 C40 40 160 40 160 150 Q200 220 240 150 A40 60 20 1 0 340 160 L340 240 L60 240 Z"
add("fill: cubic + quad + arc", D1, fill="#ffffff")
D2 = "m30 30 l100 20 h60 v50 c20 30 60 30 80 0 s40 -40 60 10 q10 30 -30 40 t-60 20 a30 30 0 0 1 -50 -30 z"
add("fill: relative commands (l h v c s q t a z)", D2, fill="#ffffff")
STAR = "M200 30 L250 250 L60 100 L340 100 L150 250 Z"
add("fill: star nonzero", STAR, fill="#ffffff", rule="nonzero")
add("fill: star evenodd", STAR, fill="#ffffff", rule="evenodd")
NEST = "M50 50 L350 50 L350 250 L50 250 Z M100 100 L300 100 L300 200 L100 200 Z"
add("fill: nested same-direction loops, nonzero", NEST, fill="#ffffff", rule="nonzero")
add("fill: nested loops, evenodd (hole)", NEST, fill="#ffffff", rule="evenodd")
D3 = "M30 60 C100 0 200 140 270 60 S360 120 380 40"
add("stroke only w=6 butt", D3, stroke="#ffffff", sw=6)
add("stroke only w=1 (hairline)", D3, stroke="#ffffff", sw=1)
add("stroke only w=0.5", D3, stroke="#ffffff", sw=0.5)
add("fill + stroke w=12 miter", "M60 60 L340 80 L300 240 L100 200 Z", fill="#3080ff", stroke="#ffd040", sw=12)
add("fill + stroke w=12 round", "M60 60 L340 80 L300 240 L100 200 Z", fill="#3080ff", stroke="#ffd040", sw=12, cap="round",
    join="round")
POLY = "M40 240 L120 80 L200 240 L280 80 L360 240"
add("round caps + round joins w=24", POLY, stroke="#ffffff", sw=24, cap="round", join="round")
add("miter joins + butt caps w=20", POLY, stroke="#ffffff", sw=20, cap="butt", join="miter")
add("bevel joins + square caps w=20", POLY, stroke="#ffffff", sw=20, cap="square", join="bevel")
add("miter limit exceeded (sharp spike -> bevel)", "M40 150 L360 160 L40 170", stroke="#ffffff", sw=16, join="miter", ml=4)
add("miter limit 20 (sharp spike kept)", "M40 150 L300 160 L40 170", stroke="#ffffff", sw=10, join="miter", ml=20)
add("closed rectangle, miter joins w=18", "M100 60 L300 60 L300 240 L100 240 Z", stroke="#ffffff", sw=18, join="miter")
add("thick curve w=30 round caps", "M50 250 C50 50 350 50 350 250", stroke="#ffffff", sw=30, cap="round", join="round")
add("diagonal lines w=3 butt", "M30 30 L370 270 M30 270 L370 30", stroke="#ffffff", sw=3)

ours = []
for name, d, kw, body, pal in PCASES:
    sc_, im_ = render_scene("p", PW, PH, [1], lambda sc, d=d, kw=kw: shape.path_layer("p", d, z=1, **kw))
    ours.append(im_[0])
    core.save(OUT / "last_path.blend")
refs = sharp_render([svg_doc(c[3]) for c in PCASES], OUT / "ref")
for (name, d, kw, body, pal), o, r in zip(PCASES, ours, refs):
    palette = [(0, 0, 0)] + [hex_rgb(c) for c in pal]
    s = edge_stats(o, r, palette)
    stat("path_" + name, **s)
    save_triptych(OUT / ("diff_" + "".join(ch if ch.isalnum() else "_" for ch in name) + ".png"), o, r)
    check(s["plain_max"] <= 1.0 and s["edge_mean"] < 9.0,
          f"path: {name}: interior/exterior max err {s['plain_max']:.0f} ({s['plain_n_bad']} px > 1); "
          f"edge px {s['edge_n']}: mean {s['edge_mean']:.2f} max {s['edge_max']:.0f} p99 {s['edge_p99']:.0f}")

# ---- polyline cases against exact area coverage (8 x 8 supersampling of the analytic shape), next to librsvg's own error
print("== polylines vs analytic coverage (8x8 supersampling)")


def truth_img(polys, fill_rule, fill_c, stroke_c, hw, cand, w=PW, h=PH, n=16):
    """polys: [(Nx2 points, closed)]. Per sample: stroke colour if within hw of the polyline (round caps / joins), else fill
    colour if inside by the rule, else black. Evaluated (n x n samples per pixel) on the pixels of the boolean mask `cand` only;
    returns the mean colour (h, w, 3) in 0..255 (zeros elsewhere)."""
    E1, E2, O1, O2 = [], [], [], []
    for P, closed in polys:
        P = np.asarray(P, float)
        m = len(P)
        for k in range(m if closed else m - 1):
            O1.append(P[k]); O2.append(P[(k + 1) % m])
        for k in range(m):
            E1.append(P[k]); E2.append(P[(k + 1) % m])
    E1, E2, O1, O2 = (np.array(v) for v in (E1, E2, O1, O2))
    sub = (np.arange(n) + .5) / n
    out = np.zeros((h, w, 3))
    fc = np.array(hex_rgb(fill_c), float) if fill_c else None
    sc_ = np.array(hex_rgb(stroke_c), float) if stroke_c else None
    ys, xs = np.nonzero(cand)
    for i0 in range(0, len(ys), 200):
        py, px = ys[i0:i0 + 200], xs[i0:i0 + 200]
        PX = (px[:, None, None] + sub[None, :, None]) + 0 * sub[None, None, :]
        PY = (py[:, None, None] + sub[None, None, :]) + 0 * sub[None, :, None]
        pts = np.stack([PX.ravel(), PY.ravel()], 1)
        col = np.zeros((len(pts), 3))
        if fc is not None:
            col[shape._inside_rule(shape._winding_pts(pts, E1, E2), fill_rule)] = fc
        if sc_ is not None:
            best = np.full(len(pts), 1e9)
            for a, b_ in zip(O1, O2):
                e = b_ - a
                t = np.clip(((pts[:, 0] - a[0]) * e[0] + (pts[:, 1] - a[1]) * e[1]) / max(e @ e, 1e-12), 0, 1)
                best = np.minimum(best, np.hypot(pts[:, 0] - (a[0] + t * e[0]), pts[:, 1] - (a[1] + t * e[1])))
            col[best <= hw] = sc_
        out[py, px] = col.reshape(len(py), n * n, 3).mean(1)
    return out


def pts_of(d):
    sp = shape._clean_subpaths(shape._flatten(shape.parse_path(d)), "round")
    return [(s["P"], s["closed"]) for s in sp]


TRUTH = [("star nonzero", STAR, "#ffffff", None, 2.0, "nonzero"), ("star evenodd", STAR, "#ffffff", None, 2.0, "evenodd"),
         ("nested loops nonzero", NEST, "#ffffff", None, 2.0, "nonzero"),
         ("zigzag w=24 round / round", POLY, None, "#ffffff", 24.0, "nonzero"), ("zigzag w=1.5 round / round", POLY, None, "#ffffff", 1.5, "nonzero"),
         ("quad fill + stroke w=12 round", "M60 60 L340 80 L300 240 L100 200 Z", "#3080ff", "#ffd040", 12.0, "nonzero")]
tru_ours = {}
for nm, d, fc_, sc2, wd, rule in TRUTH:
    kw = dict(fill=fc_, stroke=sc2, stroke_width=wd, fill_rule=rule, linecap="round", linejoin="round")
    sc_, im_ = render_scene("tr", PW, PH, [1], lambda sc, d=d, kw=kw: shape.path_layer("p", d, z=1, **kw))
    ref = sharp_render([svg_doc(svg_path(d, fc_ or "none", sc2 or "none", wd, rule, "round", "round"))], OUT / "ref_tr")[0]
    pal = [(0, 0, 0)] + [hex_rgb(c) for c in (fc_, sc2) if c]
    isp = lambda a: np.any([np.abs(a - np.array(c, float)).max(2) < 0.5 for c in pal], axis=0)
    cand = ~(isp(im_[0]) & isp(ref))
    cd = cand.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cd |= np.roll(np.roll(cand, dy, 0), dx, 1)
    tr = np.where(cd[..., None], truth_img(pts_of(d), rule, fc_, sc2, wd / 2, cd), im_[0])
    st_o = edge_stats(im_[0], np.rint(tr), pal)
    st_r = edge_stats(ref, np.rint(tr), pal)
    stat("truth_" + nm, ours_edge_mean=st_o["edge_mean"], ours_edge_max=st_o["edge_max"], ours_plain_max=st_o["plain_max"],
         librsvg_edge_mean=st_r["edge_mean"], librsvg_edge_max=st_r["edge_max"], edge_px=st_o["edge_n"])
    check(st_o["plain_max"] <= 1.0 and st_o["edge_max"] <= 50 and (st_o["edge_mean"] < 2.5 or st_o["edge_n"] < 50),
          f"vs exact coverage: {nm}: ours edge mean {st_o['edge_mean']:.2f} max {st_o['edge_max']:.0f}, interior {st_o['plain_max']:.0f}  "
          f"(librsvg vs the same truth: mean {st_r['edge_mean']:.2f} max {st_r['edge_max']:.0f}; {st_o['edge_n']} edge px)")

# ---- joins and caps (miter / bevel / butt / square) against exact area coverage of the SVG stroke geometry
print("== miter / bevel joins, butt / square caps vs analytic coverage (16x16 supersampling)")


def stroke_inside(pts, P, closed, hw, cap, join, ml):
    """Boolean per point: inside the stroke of polyline P (SVG geometry: one rectangle per segment, caps butt / square, joins
    miter (with the miter limit) / bevel as triangles / kites on the outer side)."""
    P = np.asarray(P, float)
    m = len(P)
    ne = m if closed else m - 1
    segs = [(P[k], P[(k + 1) % m]) for k in range(ne)]
    ins = np.zeros(len(pts), bool)
    dirs = []
    for k, (a, b_) in enumerate(segs):
        e = b_ - a
        L = np.hypot(*e)
        u = e / L
        dirs.append(u)
        ext0 = hw if (cap == "square" and not closed and k == 0) else 0.0
        ext1 = hw if (cap == "square" and not closed and k == ne - 1) else 0.0
        al = (pts[:, 0] - a[0]) * u[0] + (pts[:, 1] - a[1]) * u[1]
        ac = -(pts[:, 0] - a[0]) * u[1] + (pts[:, 1] - a[1]) * u[0]
        ins |= (al >= -ext0) & (al <= L + ext1) & (np.abs(ac) <= hw)
    for v_i in range(m):
        if not closed and v_i in (0, m - 1):
            continue
        d1, d2 = dirs[(v_i - 1) % ne], dirs[v_i % ne]
        cr = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cr) < 1e-9:
            continue
        sg = np.sign(cr)
        n1 = sg * np.array([d1[1], -d1[0]])
        n2 = sg * np.array([d2[1], -d2[0]])
        v = P[v_i]
        cosh = np.hypot(*(n1 + n2)) / 2
        if join == "bevel" or (join == "miter" and 1 / cosh > ml):
            tris = [(v, v + hw * n1, v + hw * n2)]
        else:
            tip = v + hw * (n1 + n2) / (1 + n1 @ n2)
            tris = [(v, v + hw * n1, tip), (v, tip, v + hw * n2)]
        for A_, B_, C_ in tris:
            d0 = (B_ - A_)[0] * (C_ - A_)[1] - (B_ - A_)[1] * (C_ - A_)[0]
            w1 = ((pts[:, 0] - A_[0]) * (C_ - A_)[1] - (pts[:, 1] - A_[1]) * (C_ - A_)[0]) / d0
            w2 = ((B_ - A_)[0] * (pts[:, 1] - A_[1]) - (B_ - A_)[1] * (pts[:, 0] - A_[0])) / d0
            ins |= (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1)
    return ins


JT = [("miter joins + butt caps w=20", POLY, 20.0, "butt", "miter", 4.0, False),
      ("bevel joins + square caps w=20", POLY, 20.0, "square", "bevel", 4.0, False),
      ("miter limit exceeded -> bevel", "M40 150 L360 160 L40 170", 16.0, "butt", "miter", 4.0, False),
      ("miter limit 20 (spike kept)", "M40 150 L300 160 L40 170", 10.0, "butt", "miter", 20.0, False),
      ("closed rectangle, miter w=18", "M100 60 L300 60 L300 240 L100 240 Z", 18.0, "butt", "miter", 4.0, True),
      ("closed triangle, miter w=14 (60 deg corners)", "M200 40 L330 265 L70 265 Z", 14.0, "butt", "miter", 4.0, True)]
jt_stats = {}
for nm, d, wd, cap, join, ml, closed in JT:
    sc_, im_ = render_scene("jt", PW, PH, [1], lambda sc, d=d, wd=wd, cap=cap, join=join, ml=ml: shape.path_layer(
        "p", d, stroke="#ffffff", stroke_width=wd, linecap=cap, linejoin=join, miterlimit=ml, z=1))
    ref = sharp_render([svg_doc(svg_path(d, "none", "#ffffff", wd, "nonzero", cap, join, ml))], OUT / "ref_jt")[0]
    pal = [(0, 0, 0), (255, 255, 255)]
    isp = lambda a: np.any([np.abs(a - np.array(c, float)).max(2) < 0.5 for c in pal], axis=0)
    cand = ~(isp(im_[0]) & isp(ref))
    cd = cand.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cd |= np.roll(np.roll(cand, dy, 0), dx, 1)
    P = pts_of(d)[0][0]
    ys, xs = np.nonzero(cd)
    sub = (np.arange(16) + .5) / 16
    tr = im_[0].copy()
    cov = np.zeros(len(ys))
    for i0 in range(0, len(ys), 400):
        py, px = ys[i0:i0 + 400], xs[i0:i0 + 400]
        PX = (px[:, None, None] + sub[None, :, None]) + 0 * sub[None, None, :]
        PY = (py[:, None, None] + sub[None, None, :]) + 0 * sub[None, :, None]
        pts = np.stack([PX.ravel(), PY.ravel()], 1)
        cov[i0:i0 + 400] = stroke_inside(pts, P, closed, wd / 2, cap, join, ml).reshape(len(py), 256).mean(1)
    tr[ys, xs] = (cov * 255)[:, None]
    st_o = edge_stats(im_[0], np.rint(tr), pal)
    st_r = edge_stats(ref, np.rint(tr), pal)
    stat("truth_join_" + nm, ours_edge_mean=st_o["edge_mean"], ours_edge_max=st_o["edge_max"], ours_p99=st_o["edge_p99"],
         librsvg_edge_mean=st_r["edge_mean"], librsvg_edge_max=st_r["edge_max"], edge_px=st_o["edge_n"])
    check(st_o["plain_max"] <= 1.0 and (st_o["edge_mean"] < 3.5 or (st_o["edge_n"] < 50 and st_o["edge_max"] <= 12)) and st_o["edge_max"] <= 70,
          f"vs exact coverage: {nm}: ours edge mean {st_o['edge_mean']:.2f} max {st_o['edge_max']:.0f} p99 {st_o['edge_p99']:.0f}, interior "
          f"{st_o['plain_max']:.0f}  (librsvg vs the same truth: mean {st_r['edge_mean']:.2f} max {st_r['edge_max']:.0f}; {st_o['edge_n']} edge px)")

# ---- trim vs dashed reference
print("== trim vs stroke-dasharray")
TD = "M30 250 C60 20 200 20 230 250 S350 100 380 30"
TL = shape.path_length(TD)
for (s0, e0, cap, join) in [(0.0, 0.5, "butt", "miter"), (0.25, 0.75, "butt", "miter"), (0.0, 0.5, "round", "round"),
                            (0.1, 0.9, "square", "miter"), (0.0, 1.0, "butt", "miter")]:
    def b(sc, s0=s0, e0=e0, cap=cap, join=join):
        shape.path_layer("t", TD, stroke="#ffffff", stroke_width=14, linecap=cap, linejoin=join, trim=(s0, e0), z=1)
    sc_, im_ = render_scene("t", PW, PH, [1], b)
    span = (e0 - s0) * TL
    dash = f'stroke-dasharray="{span:.4f} {TL * 4:.4f}" stroke-dashoffset="{-s0 * TL:.4f}"'
    ref = sharp_render([svg_doc(svg_path(TD, stroke="#ffffff", sw=14, cap=cap, join=join, extra=dash))], OUT / "ref_t")[0]
    s = edge_stats(im_[0], ref, [(0, 0, 0), (255, 255, 255)])
    stat(f"trim_{s0}_{e0}_{cap}", **s)
    save_triptych(OUT / f"diff_trim_{s0}_{e0}_{cap}.png", im_[0], ref)
    check(s["plain_max"] <= 1.0 and s["edge_mean"] < 6.0,
          f"trim ({s0}, {e0}) {cap} caps vs dasharray: path length {TL:.2f} px; interior max err {s['plain_max']:.0f} "
          f"({s['plain_n_bad']} px > 1); edge px {s['edge_n']}: mean {s['edge_mean']:.2f} max {s['edge_max']:.0f}")

# ---- keyed trim / width / colour, several frames + save + reopen
print("== keyed trim / stroke width / colour; save + reopen")
KD = "M40 150 C100 20 200 20 260 150 S360 260 370 120"
KL = shape.path_length(KD)


def build_keys(sc):
    L = shape.path_layer("kp", KD, stroke="#ff0000", stroke_width=4, linecap="round", linejoin="round", z=1)
    shape.key_stroke_width(L, 4, 1, curve="linear")
    shape.key_stroke_width(L, 12, 3)
    shape.key_trim(L, 0.0, 0.25, 1)
    shape.key_trim(L, 0.1, 0.8, 3)
    shape.key_color(L, "stroke", "#ff0000", 1, curve="linear")
    shape.key_color(L, "stroke", "#0000ff", 3)
    M = shape.path_layer("dr", "M40 270 L360 270", stroke="#ffffff", stroke_width=6, linecap="butt", z=2)
    shape.key_trim(M, 0, 0, 1, curve="ease-in-out")
    shape.key_trim(M, 0, 1, 4)


KFR = [1, 2, 3, 4]
sc, kimgs = render_scene("keys", PW, PH, KFR, build_keys)
core.save(OUT / "keys.blend")
exp_frames = {1: (4, (0.0, 0.25), "rgb(255,0,0)"), 2: (8, (0.0, 0.25), "rgb(127.5,0,127.5)"), 3: (12, (0.1, 0.8), "rgb(0,0,255)"),
              4: (12, (0.1, 0.8), "rgb(0,0,255)")}
svgs = []
for f in KFR:
    wd, (s0, e0), cs = exp_frames[f]
    dash = f'stroke-dasharray="{(e0 - s0) * KL:.4f} {KL * 4:.4f}" stroke-dashoffset="{-s0 * KL:.4f}"'
    t = anim.cubic_bezier_value("ease-in-out", (f - 1) / 3)
    x1 = 40 + 320 * t
    line = f'<line x1="40" y1="270" x2="{x1:.4f}" y2="270" stroke="#fff" stroke-width="6"/>' if t > 1e-9 else ""
    svgs.append(svg_doc(svg_path(KD, stroke=cs, sw=wd, cap="round", join="round", extra=dash) + line))
krefs = sharp_render(svgs, OUT / "ref_k")
for f, ref in zip(KFR, krefs):
    s = edge_stats(kimgs[f - 1], ref, [(0, 0, 0), (255, 0, 0), (0, 0, 255), (255, 255, 255), (128, 0, 128), (127, 0, 127)])
    stat(f"keyed_frame_{f}", **s)
    check(s["edge_mean"] < 6.0 and s["plain_max"] <= 2.0,
          f"keyed frame {f}: width {exp_frames[f][0]} trim {exp_frames[f][1]} colour {exp_frames[f][2]} (+ eased draw-on line): edge px "
          f"{s['edge_n']} mean {s['edge_mean']:.2f} max {s['edge_max']:.0f}, interior max {s['plain_max']:.0f}")
rows = readback.describe(sc)
(OUT / "rows_orig.json").write_text(json.dumps(rows))
rk = next(r for r in rows if r["name"] == "kp")
check(rk["kind"] == "path" and rk["source"]["d"] == KD and {k["path"] for k in rk["keys"]} >=
      {'["k2d_shape_stroke_width"]', '["k2d_shape_trim"]', '["k2d_shape_stroke"]'},
      f"readback: kind {rk['kind']}, source, keys {[k['path'] for k in rk['keys']]}")
tw = next(k for k in rk["keys"] if k["path"] == '["k2d_shape_stroke_width"]')
check(tw["frames"] == [1, 3] and tw["values"] == [4.0, 12.0] and tw["curves"] == ["linear"], f"readback width keys {tw}")
tt = next(k for k in rk["keys"] if k["path"] == '["k2d_shape_trim"]')
check(tt["curves"] == ["step"] and tt["values"] == [[0.0, 0.25], [0.1, 0.8]], f"readback trim keys (hard cut) {tt}")
print(readback.describe_text(sc))
RE = OUT / "reopen"
cmd = [python_exe(), str(common.LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(OUT / "keys.blend"),
       str(HERE / "reopen.py"), "--", str(RE), str(OUT / "rows_reopen.json")] + [str(f) for f in KFR]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(common.LAB))
check(r.returncode == 0, f"fresh Blender reopen + render exit code {r.returncode}"
      + ("" if r.returncode == 0 else "\n" + (r.stdout or "")[-900:] + (r.stderr or "")[-400:]))
if r.returncode == 0:
    for f in KFR:
        again = core._pixels(RE / f"F{f:04d}.png")
        d = float(np.abs(again - kimgs[f - 1]).max())
        check(d == 0 and kimgs[f - 1].max() > 0, f"reopened frame {f} identical to the original render (max diff {d:.0f})")
    rows2 = json.loads((OUT / "rows_reopen.json").read_text())
    check(rows2 == json.loads(json.dumps(rows)), "readback.describe rows identical after save + reopen")

# ---- limits: max stroke width
print("== max stroke width")


def b_max(sc):
    L = shape.path_layer("mw", "M60 60 L340 80 L300 240 L100 200 Z", stroke="#ffffff", stroke_width=4, z=1)   # max = 16
    shape.key_stroke_width(L, 4, 1)
    shape.key_stroke_width(L, 16, 2)
    try:
        shape.key_stroke_width(L, 17, 3)
        check(False, "keying above max_stroke_width raises")
    except ValueError:
        check(True, "keying above max_stroke_width raises ValueError")


sc, im2 = render_scene("maxw", PW, PH, [1, 2], b_max)
rf = sharp_render([svg_doc(svg_path("M60 60 L340 80 L300 240 L100 200 Z", stroke="#fff", sw=16))], OUT / "ref_m")[0]
s = edge_stats(im2[1], rf, [(0, 0, 0), (255, 255, 255)])
stat("max_stroke_width_16", **s)
check(s["plain_max"] <= 1.0 and s["edge_mean"] < 6.0,
      f"stroke width 16 = max_stroke_width (built with 4): interior {s['plain_max']:.0f}, edge mean {s['edge_mean']:.2f} max {s['edge_max']:.0f}")

# ---- effects / mask / group / opacity on a path layer
print("== path with effects / mask / group / opacity")


def b_comb2(sc):
    shape.path_layer("e", "M10 10 L150 10 L150 90 L10 90 Z", fill="#ff8040", z=1, effects=[fx.invert(1.0)])
    P = shape.path_layer("m", "M170 10 L310 10 L310 90 L170 90 Z", fill="#ffffff", z=2)
    mask.add_mask(P, "rect", rect=(190, 20, 40, 40))
    Q = shape.path_layer("g", "M10 110 L150 110 L150 190 L10 190 Z", fill="#00ff00", z=3)
    g = core.group("grp", [Q], z=3)
    core.key_position(g, 100, 0, 1)
    shape.path_layer("o", "M170 110 L310 110 L310 190 L170 190 Z", fill="#ff0000", z=4, opacity=0.5)


sc, imgs = render_scene("path_comb", RW, RH, [1], b_comb2)
im = imgs[0]
check(np.allclose(im[50, 80], [0, 127, 191], atol=1), f"path + fx.invert: interior {im[50, 80]}")
check(im[30, 200].min() == 255 and im[80, 200].max() == 0, "path + rect mask: inside white, outside black")
check(np.allclose(im[150, 120], [0, 255, 0]) and im[150, 40].max() == 0, "path in a group moved by +100 px")
check(np.allclose(im[150, 280], [128, 0, 0], atol=1), f"path opacity 0.5: {im[150, 280]}")
rows = readback.describe(sc)
kinds = [r["kind"] for r in rows if r["name"] in ("e", "m", "o")]
check(kinds == ["path"] * 3 and any(r.get("effects") for r in rows) and any(r.get("masks") for r in rows),
      f"readback: kind path, effects, masks ({kinds})")

# ---- svg_layer
print("== svg_layer")
SVG = '''<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="0 0 400 300">
<g transform="translate(20 10) scale(1.5)">
 <rect x="10" y="10" width="100" height="60" rx="12" fill="#ff8800" stroke="#ffffff" stroke-width="4"/>
 <circle cx="180" cy="50" r="30" fill="#2090ff" fill-opacity="0.5" stroke="#00ff80" stroke-width="3"/>
 <ellipse cx="60" cy="140" rx="50" ry="25" transform="rotate(20 60 140)" fill="none" stroke="#ff4060" stroke-width="5"/>
 <polyline points="130,110 170,170 210,110 250,170" fill="none" stroke="#ffee00" stroke-width="6" stroke-linejoin="round" stroke-linecap="round"/>
 <polygon points="20,170 60,170 40,200" style="fill:#aa00ff;stroke:#fff;stroke-width:2"/>
 <line x1="10" y1="190" x2="120" y2="195" stroke="#fff" stroke-width="2"/>
 <path d="M200 120 h40 v40 h-40 z" fill="url(#nope)" stroke="#ff0" opacity="0.5"/>
 <text x="5" y="5">hi</text>
</g></svg>'''
(OUT / "t.svg").write_text(SVG, encoding="utf8")
msgs = []


def b_svg(sc):
    shape.svg_layer("svg", str(OUT / "t.svg"), z=1, warn=msgs.append)


sc, imgs = render_scene("svg", PW, PH, [1], b_svg)
body = SVG.split('>', 1)[1].rsplit('</svg>', 1)[0]
body = body.replace('fill="url(#nope)"', 'fill="none"').replace('<text x="5" y="5">hi</text>', '')
ref = sharp_render([svg_doc(body)], OUT / "ref_s")[0]
pal = [(0, 0, 0), (255, 136, 0), (255, 255, 255), (0, 255, 128), (255, 64, 96), (255, 238, 0), (170, 0, 255)]
s = edge_stats(imgs[0], ref, pal)
stat("svg_layer", **s)
check(s["edge_mean"] < 6.0 and s["plain_max"] <= 2.0,
      f"svg_layer vs sharp (rect rx, circle, rotated ellipse, polyline, polygon style=, line, nested transform): interior max "
      f"{s['plain_max']:.0f}, edge px {s['edge_n']} mean {s['edge_mean']:.2f} max {s['edge_max']:.0f}")
check(any("url(#nope)" in m for m in msgs) and any("<text>" in m for m in msgs),
      f"unsupported paint server and <text> are warned about, not silently skipped: {msgs}")
members = [o for o in bpy.data.objects if o.get("k2d_group") == "svg"]
check(len([o for o in bpy.data.objects if o.get("k2d_kind") == "group"]) == 1 and len(members) == 7,
      f"svg_layer made one group of {len(members)} path layers (7 expected)")

# ---- clip, huge shapes, two layers sharing one bake with different joins
print("== clip / size limit / shared bake")
VD = "M150 170 L250 270 L350 170"


def b_clip(sc):
    try:
        shape.path_layer("huge", "M0 0 L20000 0 L20000 20000 Z", fill="#ffffff")
        check(False, "a 20000 px shape without clip= raises")
    except ValueError as e:
        check("clip" in str(e), "a 20000 px shape without clip= raises ValueError mentioning clip")
    shape.path_layer("c", "M-5000 -5000 L20000 0 L20000 20000 Z", fill="#ff0000", clip=(0, 0, 100, 80), z=1)
    a_ = shape.path_layer("rnd", VD, stroke="#ffffff", stroke_width=30, linejoin="round", z=2)
    b_ = shape.path_layer("mit", VD, stroke="#ffffff", stroke_width=30, linejoin="miter", z=2)
    core.show(a_, [1])
    core.show(b_, [2])
    ga = a_.material.mat.node_tree.nodes["Path"].node_tree.name
    gb = b_.material.mat.node_tree.nodes["Path"].node_tree.name
    check(ga != gb, f"same geometry, round vs miter join: separate shader groups ({ga} / {gb})")


sc, imc = render_scene("clip", PW, PH, [1, 2], b_clip)
im = imc[0]
check(np.allclose(im[40, 50], [255, 0, 0]) and im[0:80, 101:140].max() == 0 and im[81:120, 0:100].max() == 0,
      "clip=(0,0,100,80): drawn inside, nothing outside the rectangle")
check(imc[0][288, 250].max() == 0 and imc[1][288, 250].min() == 255,
      f"round join tip stays inside radius 15 ({imc[0][288, 250]}), the miter tip reaches ~21 px ({imc[1][288, 250]})")

stops = [(0, "#000"), (1, "#fff")]
expected = shape.linear((1, 2), (3, 4), stops)
for points in [(1, 2, 3, 4), ((1, 2), (3, 4))]:
    check(shape.linear(points, stops=stops) == expected, f"linear paint endpoints {points}")

print(f"\n{len(FAIL)} failure(s)")
(OUT / "stats.json").write_text(json.dumps(STATS, indent=1))
sys.exit(1 if FAIL else 0)
