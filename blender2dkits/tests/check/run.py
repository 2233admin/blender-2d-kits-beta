"""blender2dkits.check test: pixel / region / bbox / centroid / edge / diff / sheets / track / report, all against known answers.

Run:  python blender2dkits/tools/run.py blender2dkits/tests/check/run.py        (also runs in plain Python with numpy: the Blender-only parts are skipped)
Synthetic PNGs are written by this test (exact anti-aliased shapes computed in numpy); one tiny real render with `core`
checks the same calls on Blender output, the pure PNG reader against `core.pixels`, `check.curve` against `anim`, and the
rewritten example (example_minimal_with_check.py) is executed at the end.
"""
import json
import math
import os
import runpy
import shutil
import struct
import sys
import zlib
from pathlib import Path

LAB = Path(os.environ.get('BL_LAB_ROOT', Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import numpy as np
from blender2dkits import check

try:
    import bpy  # noqa: F401
    from blender2dkits import core, anim
    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False

HERE = Path(__file__).resolve().parent
OUT = HERE / 'out'
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
T = check.Report('check tests', json=OUT / 'tests.json')
rng = np.random.default_rng(7)


def aa_rect(W, H, x0, y0, x1, y1, fg, bg):
    """Exact area-coverage anti-aliased axis-aligned rectangle, 8-bit rounded."""
    i, j = np.arange(W), np.arange(H)
    cx = np.clip(np.minimum(x1, i + 1) - np.maximum(x0, i), 0, 1)
    cy = np.clip(np.minimum(y1, j + 1) - np.maximum(y0, j), 0, 1)
    cov = np.outer(cy, cx)[:, :, None]
    fg, bg = np.array(fg, float), np.array(bg, float)
    return np.rint(bg + (fg - bg) * cov)


def png(name, arr):
    return check.write_png(OUT / name, arr)


# ------------------------------------------------------------------------------------------------ 1. PNG io
def encode_filtered(arr, ftype, ctype=2, depth=8):
    """Test-side PNG encoder using one filter type for every row (to test the pure reader's unfilter code)."""
    h, w = arr.shape[:2]
    a = arr.astype(np.uint8).reshape(h, -1) if depth == 8 else arr.astype('>u2').view(np.uint8).reshape(h, -1)
    bpp = {2: 3, 6: 4, 0: 1, 4: 2}[ctype] * (depth // 8)
    rows, prev = [], np.zeros(a.shape[1], np.int64)
    for y in range(h):
        cur = a[y].astype(np.int64)
        left = np.concatenate([np.zeros(bpp, np.int64), cur[:-bpp]])
        ul = np.concatenate([np.zeros(bpp, np.int64), prev[:-bpp]])
        if ftype == 0:
            f = cur
        elif ftype == 1:
            f = cur - left
        elif ftype == 2:
            f = cur - prev
        elif ftype == 3:
            f = cur - ((left + prev) >> 1)
        else:
            p = left + prev - ul
            pa, pb, pc = abs(p - left), abs(p - prev), abs(p - ul)
            pr = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, prev, ul))
            f = cur - pr
        rows.append(bytes([ftype]) + (f & 255).astype(np.uint8).tobytes())
        prev = cur
    def chunk(t, b):
        return struct.pack('>I', len(b)) + t + b + struct.pack('>I', zlib.crc32(t + b) & 0xffffffff)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, depth, ctype, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(b''.join(rows))) + chunk(b'IEND', b''))


img = rng.integers(0, 256, (23, 37, 3))
check.write_png(OUT / 'io_rgb.png', img)
T.expect('write_png/read round trip (RGB)', np.array_equal(check.read(OUT / 'io_rgb.png', backend='pure'), img))
for ft in range(5):
    p = OUT / f'io_filter{ft}.png'
    p.write_bytes(encode_filtered(img, ft))
    T.expect(f'pure reader, PNG filter {ft}', np.array_equal(check.read(p, backend='pure'), img))
rgba = rng.integers(0, 256, (11, 13, 4))
(OUT / 'io_rgba4.png').write_bytes(encode_filtered(rgba, 4, ctype=6))
T.expect('pure reader RGBA (Paeth), alpha kept / dropped',
         np.array_equal(check.read(OUT / 'io_rgba4.png', alpha=True, backend='pure'), rgba)
         and np.array_equal(check.read(OUT / 'io_rgba4.png', backend='pure'), rgba[:, :, :3]))
g16 = rng.integers(0, 65536, (9, 10))
(OUT / 'io_g16.png').write_bytes(encode_filtered(g16, 1, ctype=0, depth=16))
T.expect('pure reader 16-bit gray -> 8-bit RGB', np.array_equal(check.read(OUT / 'io_g16.png', backend='pure')[:, :, 1],
                                                                   np.rint(g16 * 255.0 / 65535.0)))

# ------------------------------------------------------------------------------------------------ 2. pixel / region
base = np.zeros((40, 60, 3))
base[:] = (54, 197, 240)
base[10, 20] = (56, 197, 240)      # off by 2 in R
base[11, 20] = (55, 196, 241)      # off by 1 in each
bp = png('base.png', base)
res = {
    'pixel exact': check.pixel(bp, 5, 5, '#36c5f0'),
    'pixel dev 1 passes at tol 1': check.pixel(bp, 20, 11, '#36c5f0'),
    'pixel dev 2 fails at tol 1': check.pixel(bp, 20, 10, '#36c5f0'),
    'pixel dev 2 passes at tol 2': check.pixel(bp, 20, 10, '#36c5f0', tol=2),
    'pixel dev 1 fails at tol 0': check.pixel(bp, 20, 11, (54, 197, 240), tol=0),
    'pixel per-channel tol': check.pixel(bp, 20, 10, (54, 197, 240), tol=(2, 0, 0)),
}
for k, want in zip(res, [True, True, False, True, False, True]):
    T.expect(k, res[k].ok == want, got=res[k].ok, want=want, detail=str(res[k]))
T.expect('Result is JSON data + one PASS/FAIL line', json.loads(json.dumps(res['pixel dev 2 fails at tol 1']))['ok'] is False
         and str(res['pixel dev 2 fails at tol 1']).startswith('FAIL ') and str(res['pixel exact']).startswith('PASS '))
try:
    check.pixel(bp, 60, 0, '#000')
    T.expect('pixel outside image raises IndexError', False)
except IndexError as e:
    T.expect('pixel outside image raises IndexError', 'outside the 60x40' in str(e))
rr = {
    'region mean in tol': check.region(bp, (0, 0, 60, 40), '#36c5f0', 'mean', 1),
    'region all: 2 pixels outside tol 0': check.region(bp, (0, 0, 60, 40), '#36c5f0', 'all', 0),
    'region all: tol 1 -> 1 pixel outside': check.region(bp, (0, 0, 60, 40), '#36c5f0', 'all', 1),
    'region all: tol 2 ok': check.region(bp, (0, 0, 60, 40), '#36c5f0', 'all', 2),
    'region max_dev 2 vs tol 1': check.region(bp, (0, 0, 60, 40), '#36c5f0', 'max_dev', 1),
    'region max_dev 2 vs tol 2': check.region(bp, (0, 0, 60, 40), '#36c5f0', 'max_dev', 2),
}
for k, want, got in zip(rr, [True, False, False, True, False, True], [None, 2, 1, 0, 2, 2]):
    T.expect(k, rr[k].ok == want and (got is None or rr[k].got == got), got=rr[k].got, want=got, detail=str(rr[k]))
st = check.region(bp, (0, 0, 60, 40))
T.expect('region without want = statistics (no ok)', 'ok' not in st and st.pixels == 2400 and abs(st.mean[0] - 54) < 0.01)
T.expect('region flatness (max_dev, want=None) fails on a bumped region',
         not check.region(bp, (18, 8, 5, 5), stat='max_dev', tol=1).ok and check.region(bp, (30, 0, 20, 10), stat='max_dev', tol=0).ok)
T.expect('RGBA want checks alpha', check.pixel(OUT / 'io_rgba4.png', 3, 4, tuple(int(v) for v in rgba[4, 3]), 0).ok
         and not check.pixel(OUT / 'io_rgba4.png', 3, 4, tuple(int(v) for v in rgba[4, 3][:3]) + (int(rgba[4, 3][3]) ^ 5,), 0).ok)
sp = check.pixels_at(bp, [(1, 1, '#36c5f0'), (2, 2, '#36c5f0'), (20, 10, '#36c5f0')])
T.expect('pixels_at returns one Result per point', len(sp) == 3 and [s.ok for s in sp] == [True, True, False])

# ------------------------------------------------------------------------------------------------ 3. geometry
X0, Y0, X1, Y1 = 100.3, 50.5, 200.75, 120.2
W_, H_ = 320, 200
aa = aa_rect(W_, H_, X0, Y0, X1, Y1, (255, 255, 255), (0, 0, 0))
ap = png('aa_rect.png', aa)
b_int = check.bbox(ap, '#ffffff', tol=0)
T.expect('bbox whole-pixel (full-coverage pixels only)', (b_int.x0, b_int.y0, b_int.x1, b_int.y1) == (101, 51, 200, 120), detail=str(b_int))
b_aa = check.bbox(ap, '#ffffff', coverage=True)
err = max(abs(b_aa.x0 - X0), abs(b_aa.y0 - Y0), abs(b_aa.x1 - X1), abs(b_aa.y1 - Y1))
T.expect('bbox coverage=True: sub-pixel edges on an anti-aliased rect', err < 0.01, got=round(err, 4), want='< 0.01 px', detail=str(b_aa))
b_w = check.bbox(ap, '#ffffff', coverage=True, want=(X0, Y0, X1, Y1), px_tol=0.01)
T.expect('bbox want= gives a Result and passes', b_w.ok and 'ok' in b_w and b_w.found, detail=str(b_w))
T.expect('bbox want= fails when off by 1 px', not check.bbox(ap, '#ffffff', coverage=True, want=(X0 + 1, Y0, X1, Y1), px_tol=0.5).ok)
T.expect('bbox: nothing found is data, not an exception', check.bbox(ap, '#ff0000').found is False
         and not check.bbox(ap, '#ff0000', want=(0, 0, 1, 1)).ok)
cc = check.centroid(ap, '#ffffff', coverage=True)
ecx, ecy = (X0 + X1) / 2, (Y0 + Y1) / 2
err = max(abs(cc.cx - ecx), abs(cc.cy - ecy))
T.expect('centroid coverage=True is sub-pixel accurate', err < 0.01, got=round(err, 4), want='< 0.01 px', detail=str(cc))
T.expect('centroid want=', check.centroid(ap, '#ffffff', coverage=True, want=(ecx, ecy), px_tol=0.02).ok)
er = check.edge(ap, row=80)
e_last = check.edge(ap, row=80, which='last')
T.expect('edge row: left edge 100.3 / right edge 200.75 (sub-pixel)', abs(er.pos - X0) < 0.01 and abs(e_last.pos - X1) < 0.01,
         got=(round(er.pos, 4), round(e_last.pos, 4)), want=(X0, X1), detail=str(er))
ec = check.edge(ap, col=150)
ec2 = check.edge(ap, col=150, which=-1)
T.expect('edge col: top 50.5 / bottom 120.2', abs(ec.pos - Y0) < 0.01 and abs(ec2.pos - Y1) < 0.01 and ec.axis == 'y',
         got=(round(ec.pos, 4), round(ec2.pos, 4)), want=(Y0, Y1))
T.expect('edge lists both edges with from / to colours', len(er.edges) == 2 and er.edges[0]['from'] == [0, 0, 0] and er.edges[0]['to'] == [255, 255, 255])
T.expect('edge span= restricts the scan, want= makes a Result', check.edge(ap, row=80, span=(150, 320), want=X1, px_tol=0.01).ok
         and check.edge(ap, row=80, span=(150, 320)).pos > 200)
T.expect('edge: flat line -> found False', check.edge(ap, row=5).found is False)
# a blurred (gaussian) step: edge = 50 % point
xs = (np.arange(200 * 64) + 0.5) / 64
step = 0.5 * (1 + np.vectorize(math.erf)((xs - 100.0) / (2.0 * math.sqrt(2))))
row = step.reshape(200, 64).mean(axis=1)
blur_img = np.repeat(np.rint(30 + row * 150)[None, :, None], 8, axis=0).repeat(3, axis=2)
bl_p = png('blur_step.png', blur_img)
eb = check.edge(bl_p, row=3)
T.expect('edge on a sigma=2 blurred step finds the 50 % point', abs(eb.pos - 100.0) < 0.05, got=round(eb.pos, 4), want=100.0)
# thin bar: 6 px wide, two edges (fully settled pixels in between)
bar = aa_rect(120, 20, 40.25, 0, 46.25, 20, (200, 80, 40), (10, 10, 10))
bar_p = png('bar.png', bar)
eb0, eb1 = check.edge(bar_p, row=5), check.edge(bar_p, row=5, which='last')
T.expect('edge: a 6 px bar gives two coloured edges', abs(eb0.pos - 40.25) < 0.02 and abs(eb1.pos - 46.25) < 0.02, got=(round(eb0.pos, 3), round(eb1.pos, 3)))
T.expect('bbox on a coloured shape and a predicate', check.bbox(bar_p, lambda a: a[:, :, 0] > 100).x0 == 40
         and check.bbox(bar_p, '#c85028', coverage=True, want=(40.25, 0, 46.25, 20), px_tol=0.02).ok)
T.expect('bbox rect= restricts the search and keeps full-image coordinates', check.bbox(ap, '#ffffff', tol=0, rect=(150, 0, 100, 200)).x0 == 150)

# ------------------------------------------------------------------------------------------------ 4. diff
A = rng.integers(0, 256, (60, 80, 3)).astype(float)
B = np.clip(A + rng.integers(-3, 4, A.shape), 0, 255)
ap_, bp_ = png('diff_a.png', A), png('diff_b.png', B)
d = check.diff(ap_, bp_, tol=1, heatmap_png=OUT / 'diff_heat.png')
ad = np.abs(B - A)
T.expect('diff mae / rmse / max match numpy', abs(d.mae - ad.mean()) < 1e-3 and abs(d.rmse - np.sqrt(((B - A) ** 2).mean())) < 1e-3
         and d.max == ad.max(), got=(d.mae, d.max), want=(round(float(ad.mean()), 4), float(ad.max())), detail=str(d))
T.expect('diff pct_over / per-channel / bias match numpy', abs(d.pct_over - 100 * (ad.max(2) > 1).mean()) < 1e-3
         and all(abs(d.channels[c] - ad[:, :, i].mean()) < 1e-3 and abs(d.bias[c] - (B - A)[:, :, i].mean()) < 1e-3 for i, c in enumerate('rgb')))
w = d.worst
T.expect('diff worst pixel is a maximum', ad[w[1], w[0]].max() == ad.max())
hm = check.read(OUT / 'diff_heat.png')
T.expect('heat-map: same size, identical pixel black, max diff bright', hm.shape == A.shape and hm[ad.max(2) == 0].max() == 0 and hm[w[1], w[0]].sum() > hm[ad.max(2) == 1].sum() / max(1, (ad.max(2) == 1).sum()))
T.expect('diff of an image with itself: 0 and black heat-map', check.diff(ap_, ap_).mae == 0 and check.heatmap(ap_, ap_).max() == 0)
T.expect('diff max_mae= gives a Result', check.diff(ap_, bp_, max_mae=5).ok and not check.diff(ap_, bp_, max_mae=0.1).ok)
T.expect('diff rect= restricts the area', abs(check.diff(ap_, bp_, rect=(10, 10, 20, 20)).mae - ad[10:30, 10:30].mean()) < 1e-3)
try:
    check.diff(ap_, bp)
    T.expect('diff of different sizes raises', False)
except ValueError as e:
    T.expect('diff of different sizes raises', 'size mismatch' in str(e))

# ------------------------------------------------------------------------------------------------ 5. sheets
red = png('red.png', np.full((90, 160, 3), (200, 30, 30), float))
blue = png('blue.png', np.full((90, 160, 3), (30, 30, 200), float))
mix = np.full((90, 160, 3), (200, 30, 30), float)
mix[40:50, 70:90] = (255, 255, 255)
mixp = png('mix.png', mix)
sh = check.compare_sheet([(red, blue), (red, mixp), (mixp, red)], OUT / 'cmp.png', labels=['A', 'B', 'C'], cols=2, tile_w=160,
                         zoom=(60, 30, 40, 30), frames=None)
S = check.read(OUT / 'cmp.png')
T.expect('compare_sheet size matches the reported layout', [S.shape[1], S.shape[0]] == sh.size)
ok_lr = True
for ent in sh.pairs[:1]:
    lx, ly, lw, lh = ent['left']
    rx, ry, rw, rh = ent['right']
    ok_lr &= (lw, lh) == (160, 90) and (rw, rh) == (160, 90) and rx > lx and ry == ly
    ok_lr &= tuple(S[ly + 45, lx + 20]) == (200, 30, 30) and tuple(S[ry + 45, rx + 20]) == (30, 30, 200)   # ORIGINAL left (red), RECREATION right (blue)
T.expect('compare_sheet: original LEFT, recreation RIGHT, tiles 160x90', ok_lr, detail=str(sh))
e1 = sh.pairs[1]
T.expect('compare_sheet: second pair is in column 2 of row 1, third wraps to row 2', e1['left'][0] > sh.pairs[0]['right'][0] and sh.pairs[2]['left'][1] > sh.pairs[0]['left'][1]
         and sh.pairs[2]['left'][0] == sh.pairs[0]['left'][0])
T.expect('compare_sheet: MAE in the layout equals check.diff', abs(sh.pairs[1]['mae'] - check.diff(red, mixp).mae) < 1e-9)
zl = sh.pairs[1]['zoom_left']
zr = sh.pairs[1]['zoom_right']
T.expect('compare_sheet zoom row: enlarged crops under the tiles, same order', zl[1] > sh.pairs[1]['left'][1] and zl[0] < zr[0]
         and tuple(S[zr[1] + 5, zr[0] + 5]) == (200, 30, 30))
hdr = S[sh.pairs[0]['left'][1] - 19:sh.pairs[0]['left'][1] - 1, sh.pairs[0]['left'][0]:sh.pairs[0]['left'][0] + 160]
T.expect('compare_sheet header has bitmap-font text (light pixels on the dark strip)', (hdr.max(axis=2) > 120).sum() > 40)
glyph = check._GLYPHS
T.expect('bitmap font covers A-Z, 0-9 and the label punctuation', all(c in glyph for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:;-_/=+()%#* '))
cs = check.contact_sheet([red, blue, mixp, red, blue], OUT / 'contact.png', cols=3, tile_w=100, labels=['a', 'b', 'c', 'd', 'e'])
C = check.read(OUT / 'contact.png')
t0, t1, t3 = (cs.tiles[i]['rect'] for i in (0, 1, 3))
T.expect('contact_sheet grid order (row-major) and tile colours', t1[0] > t0[0] and t3[1] > t0[1] and t3[0] == t0[0]
         and tuple(C[t0[1] + 5, t0[0] + 5]) == (200, 30, 30) and tuple(C[t1[1] + 5, t1[0] + 5]) == (30, 30, 200) and [C.shape[1], C.shape[0]] == cs.size)
V = check.video([red, blue, mixp] * 4, OUT / 'v.mp4', fps=12, max_mb=2)
if check.find_ffmpeg():
    T.expect('video: mp4 made and within max_mb', V.ok and not V.skipped and (OUT / 'v.mp4').stat().st_size <= 2 * 1024 * 1024 and (OUT / 'v.mp4').stat().st_size > 500, detail=str(V))
    big = png('noise.png', rng.integers(0, 256, (360, 640, 3)))
    V2 = check.video([big] * 30, OUT / 'v2.mp4', fps=30, max_mb=0.25)
    T.expect('video: a noisy clip is re-encoded under a small max_mb', V2.ok and (OUT / 'v2.mp4').stat().st_size <= 0.25 * 1024 * 1024, detail=str(V2))
else:
    T.expect('video: without ffmpeg it is a clear SKIP, not an error', V.skipped and V.ok and 'ffmpeg not found' in str(V), detail=str(V))

# ------------------------------------------------------------------------------------------------ 6. track
def anim_x(frame):
    return check.curve([(1, 100.0), (5, 900.0)], 'ease-out')(frame)


frames = []
for f in range(1, 6):
    x = anim_x(f)
    frames.append(png(f'T{f:04d}.png', aa_rect(1100, 120, x, 30, x + 120, 90, (255, 255, 255), (0, 0, 0))))
trk = check.track(frames, '#ffffff', coverage=True)
T.expect('track: frame numbers parsed from the file names, 5 entries', [t.frame for t in trk] == [1, 2, 3, 4, 5] and all(t.found for t in trk))
ce = check.curve_error(trk, 'x0', anim_x, tol=0.02)
T.expect('track vs ease-out formula: x0 within 0.02 px', ce.ok, got=ce.max_err, want='<= 0.02', detail=str(ce))
T.expect('track vs formula: x1 - x0 = 120 and y0 constant', all(abs(t.x1 - t.x0 - 120) < 0.02 and abs(t.y0 - 30) < 0.01 for t in trk))
T.expect('track vs formula: centroid x tracks the same curve', check.curve_error(trk, 'mx', lambda f: anim_x(f) + 60, tol=0.02).ok)
T.expect('curve_error fails when the formula is wrong (linear instead of ease-out)',
         not check.curve_error(trk, 'x0', check.curve([(1, 100), (5, 900)], 'linear'), tol=0.5).ok)
T.expect('curve_error accepts a list of values', check.curve_error(trk, 'x0', [anim_x(f) for f in range(1, 6)], tol=0.02).ok)
os.remove(frames[2])
png('T0003.png', np.zeros((120, 1100, 3)))
trk2 = check.track(frames, '#ffffff', coverage=True, bg='#000000')
T.expect('track: an empty frame is found=False and curve_error fails on it', trk2[2].found is False and not check.curve_error(trk2, 'x0', anim_x, tol=100).ok)
T.expect('track + curve_error are JSON data', len(json.dumps([dict(t) for t in trk]) + json.dumps(ce)) > 100)
ks = [(1, 0.0), (10, 100.0), (20, 40.0)]
fz = check.curve(ks, ['ease-in-out', (0.2, 1.4, 0.6, 1.0)])
T.expect('curve(): keys hit exactly, holds outside, per-segment easing',
         fz(1) == 0 and abs(fz(10) - 100) < 1e-9 and abs(fz(20) - 40) < 1e-9 and fz(-5) == 0 and fz(99) == 40 and abs(fz(5.5) - 50) < 1e-6 and fz(12) > 40)

# named curves: everything `curves` accepts (presets, aliases, native names), not only the CSS six
from blender2dkits import curves


def ref_bezier(c, t):
    """Independent reference: a dense sampling of the cubic-bezier (x is monotone for x1, x2 in 0..1), linear interpolation."""
    x1, y1, x2, y2 = c
    u = np.linspace(0.0, 1.0, 400001)
    xs = 3 * (1 - u) ** 2 * u * x1 + 3 * (1 - u) * u * u * x2 + u ** 3
    ys = 3 * (1 - u) ** 2 * u * y1 + 3 * (1 - u) * u * u * y2 + u ** 3
    return float(np.interp(t, xs, ys))


ts = np.linspace(0, 1, 21)
worst, bad = 0.0, []
for name, pts in curves.PRESETS.items():
    fn = check.curve([(0, 0.0), (1, 1.0)], name)
    err_n = max(abs(fn(t) - ref_bezier(pts, t)) for t in ts)
    worst = max(worst, err_n)
    if err_n > 1e-4:
        bad.append(name)
T.expect(f'check.curve takes every curves preset by name ({len(curves.PRESETS)} names) = an independent cubic-bezier sampling',
         not bad and worst < 1e-4, got=worst, want='< 1e-4', detail=str(bad))
T.expect("check.curve('ease-out-expo') is not the CSS ease-out: it lands much earlier",
         check.curve([(0, 0.0), (1, 100.0)], 'ease-out-expo')(0.3) > check.curve([(0, 0.0), (1, 100.0)], 'ease-out')(0.3) + 15)
T.expect("check.curve: the no-dash alias 'easeoutexpo' and any case resolve like 'ease-out-expo'",
         abs(check.curve([(0, 0.0), (1, 1.0)], 'EaseOutExpo')(0.2) - check.curve([(0, 0.0), (1, 1.0)], 'ease-out-expo')(0.2)) < 1e-12)
T.expect('check.curve: per-segment list mixing a CSS name, a preset and four numbers',
         abs(check.curve([(0, 0.0), (10, 10.0), (20, 20.0)], ['ease-out', 'ease-in-out-cubic'])(15) - (10 + 10 * ref_bezier(curves.PRESETS['ease-in-out-cubic'], 0.5))) < 1e-4)
for bad_name in ('no-such-curve', 'ease-sideways-expo', ''):
    try:
        check.curve([(0, 0.0), (1, 1.0)], bad_name)
        raised = False
    except ValueError as e:
        raised = 'unknown curve' in str(e)
    T.expect(f'check.curve({bad_name!r}) raises ValueError: unknown curve', raised)
if hasattr(curves, 'value'):
    # with curves.value: same numbers as curves.value for presets, native names and option forms
    worst2 = 0.0
    for name in list(curves.PRESETS) + ['back-out', 'elastic-out', 'bounce-out', 'sine-in-out', ('elastic-out', {'amplitude': 1.0, 'period': 3.0})]:
        fn = check.curve([(0, 0.0), (1, 1.0)], name)
        worst2 = max(worst2, max(abs(fn(t) - curves.value(name, float(t))) for t in ts))
    T.expect('check.curve == curves.value for presets, native names (back / elastic / bounce / sine) and the option form',
             worst2 < 1e-9, got=worst2, want='< 1e-9')
    T.expect("check.curve('back-out') overshoots 1 like the native easing", max(check.curve([(0, 0.0), (1, 1.0)], 'back-out')(t) for t in ts) > 1.05)
else:
    try:
        check.curve([(0, 0.0), (1, 1.0)], 'back-out')
        raised = False
    except ValueError as e:
        raised = 'curves.value' in str(e)
    T.expect("without curves.value a native name raises a ValueError that names curves.value", raised)

# ------------------------------------------------------------------------------------------------ 7. report
r = check.Report('inner', json=OUT / 'inner.json', echo=False)
r.pixel(bp, 5, 5, '#36c5f0')
r.pixel(bp, 20, 10, '#36c5f0')
r.expect('custom', True, got=3, want=3)
r.bbox(ap, '#ffffff', coverage=True)
r.add(check.video([red], OUT / 'skip.mp4')) if not check.find_ffmpeg() else None
codes = {}
for nm, rep in (('fail', r),):
    try:
        rep.exit()
    except SystemExit as e:
        codes[nm] = e.code
good = check.Report('good', json=OUT / 'good.json', echo=False)
good.pixel(bp, 5, 5, '#36c5f0')
try:
    good.exit()
except SystemExit as e:
    codes['good'] = e.code
T.expect('Report.exit(): 0 when all pass, 1 on any FAIL', codes == {'fail': 1, 'good': 0}, got=codes, want={'fail': 1, 'good': 0})
js = json.loads((OUT / 'inner.json').read_text())
T.expect('Report JSON: counts, results, info rows', js['ok'] is False and js['passed'] == 2 and js['failed'] == 1 and len(js['results']) == 3 and len(js['info']) == 1
         and all('summary' in x for x in js['results']), detail=str({k: js[k] for k in ('passed', 'failed', 'skipped')}))
T.expect('Report.summary()', r.summary() == 'inner: 2 PASS, 1 FAIL, 0 SKIP', got=r.summary())
try:
    r.assert_ok()
    T.expect('Report.assert_ok raises on failure', False)
except AssertionError as e:
    T.expect('Report.assert_ok raises on failure', 'FAIL' in str(e))

# ------------------------------------------------------------------------------------------------ 8. real render (Blender)
if IN_BLENDER:
    W, H = 640, 360
    sc = core.new_scene('check_t', 1, 5, width=W, height=H)
    core.color_layer('bg', (0, 0, W, H), '#101418', z=0)
    card = core.color_layer('card', (100, 150, 120, 80), '#36c5f0', z=1)
    core.key_opacity(card, 0.0, 1)
    core.key_opacity(card, 1.0, 2)
    mover = core.color_layer('mover', (0, 20, 60, 40), '#ffffff', z=2)
    for f, x in ((1, 100.0), (5, 500.0)):
        anim.key_position(mover, x, 20, f, anchor=(0, 20), curve='ease-in-out')
    paths = core.render(sc, [1, 2, 3, 4, 5], str(OUT / 'real'))
    # reader parity: built-in zlib reader == core.pixels on Blender's own PNGs
    for p in paths[:2]:
        T.expect(f'pure reader == core.pixels on {Path(p).name} (Blender-written PNG)',
                 np.array_equal(check.read(p, backend='pure'), check.read(p, backend='bpy')))
        T.expect(f'pure reader == core.pixels with alpha on {Path(p).name}', np.array_equal(check.read(p, alpha=True, backend='pure'), check.read(p, alpha=True, backend='bpy')))
    T.expect('diff mae == core.mae on real renders', abs(check.diff(paths[0], paths[1]).mae - core.mae(paths[0], paths[1])) < 1e-4,
             got=check.diff(paths[0], paths[1]).mae, want=core.mae(paths[0], paths[1]))
    T.add(check.pixel(paths[0], 300, 180, '#101418', name='render F1 bg'))
    T.add(check.pixel(paths[1], 160, 190, '#36c5f0', name='render F2 card'))
    T.add(check.pixel(paths[0], 160, 190, '#101418', name='render F1 card hidden (opacity key)'))
    T.add(check.bbox(paths[1], '#36c5f0', want=(100, 150, 220, 230), px_tol=0.5, name='render F2 card bbox'))
    T.add(check.region(paths[1], (101, 151, 118, 78), '#36c5f0', 'all', 1, name='render F2 card interior'))
    T.add(check.edge(paths[1], row=190, want=100, px_tol=0.5, name='render F2 card left edge'))
    trk = check.track(paths, '#ffffff', tol=2, coverage=True, bg='#101418')
    want = check.curve([(1, 100.0), (5, 500.0)], 'ease-in-out')
    ce = check.curve_error(trk, 'x0', want, tol=0.6, name='render: mover x0 vs anim ease-in-out')
    T.add(ce)
    T.note('measured x0 ' + ', '.join(f'{m:.2f}' for m in ce.measured) + ' | formula ' + ', '.join(f'{e:.2f}' for e in ce.expected))
    T.add(check.curve_error(trk, 'y0', lambda f: 20.0, tol=0.6, name='render: mover y0 constant'))
    # check.curve vs anim.cubic_bezier_value on every preset and custom curves
    worst = 0.0
    for cv in list(anim.PRESETS) + list(curves.PRESETS) + [(0.2, 1.5, 0.7, 1.0), (0.5, -0.4, 0.5, 1.4), 'cubic-bezier(.1,.9,.2,1)']:
        fn = check.curve([(0, 0.0), (1, 1.0)], cv)
        for t in np.linspace(0, 1, 101):
            worst = max(worst, abs(fn(t) - anim.cubic_bezier_value(cv, float(t))))
    T.expect('check.curve == anim.cubic_bezier_value (CSS names, every curves preset, custom)', worst < 1e-6, got=worst, want='< 1e-6')
    sh = check.compare_sheet([(paths[0], paths[1]), (paths[1], paths[4])], OUT / 'real_sheet.png', frames=[1, 2], tile_w=320, cols=1,
                             zoom=(100, 150, 120, 80))
    T.add(sh)
    # rewritten example: run in this same Blender session, its own Report exits 0
    try:
        runpy.run_path(str(HERE / 'example_minimal_with_check.py'), run_name='__main__')
        code = 0
    except SystemExit as e:
        code = e.code
    T.expect('example_minimal_with_check.py runs and its Report exits 0 (4 checks)', code == 0
             and json.loads((HERE / 'out' / 'example_minimal' / 'report.json').read_text())['passed'] == 4, got=code, want=0)
else:
    T.add(check._result('render', 'real Blender render + example', True, detail='not run: plain Python (no bpy)', skipped=True))

T.exit()
