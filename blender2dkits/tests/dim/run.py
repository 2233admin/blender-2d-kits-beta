# SPDX-License-Identifier: GPL-3.0-or-later
"""2D <-> 3D (blender2dkits.dim). Run: python tools/run_all.py --only dim   (EEVEE only, no GPU needed).

1  outlines: star / polygon / path / text give one `d` and matching contours; text keeps its holes
2  geometry: the pre-warped solid projects exactly onto the outline (rim 0 px; rim edges poke out <= tol), for pyramid and
   pillow, for a star off the rect centre
3  parameters change the mesh (thickness, bulge, table) and the render (rotation, mix)
4  pixels: the 3D layer's alpha at rest, and in the flat state (depth 0), against the 2D shape.path_layer coverage
5  hand-over: hard cut and white flash (peak frame, decay), the 3D layer exists only inside its frames
6  cache and readback: a second bake renders nothing, k2d_dim and the builder name are stored on the layer
"""
import json
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import blender2dkits  # noqa: E402
from blender2dkits import core, dim, shape  # noqa: E402

print('blender2dkits from', blender2dkits.__file__)
RUN = Path(tempfile.mkdtemp(prefix='blender2dkits-dim-'))
print('Test artifacts:', RUN, flush=True)
W, H = 640, 360
CX, CY, R = 300, 190, 110

# ------------------------------------------------------------------ 1 outlines
o = dim.star(CX, CY, R)
assert o.d.startswith('M ') and o.d.endswith('Z') and len(o.contours) == 1 and len(o.contours[0]) > 40
assert np.allclose(o.bounds, (CX - R, CY - R, CX + R, CY + R), atol=0.2), o.bounds
assert np.allclose(o.center, (CX, CY))
facet = dim.star(CX, CY, R, curved=False, inner=0.38)
assert len(facet.contours[0]) == 8 and ' Q ' not in facet.d
hexa = dim.polygon(CX, CY, R, 6)
assert len(hexa.contours[0]) == 6
custom = dim.from_path('M 100 100 L 200 100 L 200 200 L 100 200 Z M 130 130 L 130 170 L 170 170 L 170 130 Z', rule='evenodd')
assert len(custom.contours) == 2 and custom.rule == 'evenodd'
back = dim.Outline.from_dict(json.loads(json.dumps(o.to_dict())))
assert back.d == o.d and np.allclose(back.contours[0], o.contours[0], atol=1e-3)
txt = dim.from_text('OA', 120, 320, 180)
assert len(txt.contours) >= 3, f'O (2 contours) + A (2 contours) expected, got {len(txt.contours)}'
bx0, by0, bx1, by1 = txt.bounds
assert abs((bx0 + bx1) / 2 - 320) < 2 and abs((by0 + by1) / 2 - 180) < 2, txt.bounds
for bad in (dict(points=2),):
    try:
        dim.star(0, 0, 10, **bad)
    except ValueError:
        pass
    else:
        raise AssertionError('star with 2 points accepted')
print(f'PASS outlines: star {len(o.contours[0])} pts, faceted 8, polygon 6, text {len(txt.contours)} contours', flush=True)

# ------------------------------------------------------------------ 2 geometry: the solid lands on the outline
RECT = (CX - 154, CY - 154, 308, 308)               # star centred in the rect
ORIGIN = (RECT[0] + RECT[2] / 2, RECT[1] + RECT[3] / 2)
D = dim.camera_distance(RECT[2])
assert abs(D - 308 * 50 / 36) < 1e-9
worst = {}
cases = {'sparkle': (o, 'pyramid'), 'faceted': (facet, 'pyramid'), 'hexagon': (hexa, 'pyramid'), 'pillow': (o, 'pillow'),
         'off-centre': (dim.star(CX + 70, CY - 40, 90), 'pyramid'), 'text': (txt, 'pillow'),
         'ring': (custom, 'pillow')}
for name, (outline, mode) in cases.items():
    origin = (outline.center[0] - 20, outline.center[1] + 13) if name in ('off-centre',) else (
        ((outline.bounds[0] + outline.bounds[2]) / 2, (outline.bounds[1] + outline.bounds[3]) / 2) if name in ('text', 'ring') else ORIGIN)
    m = dim.solid_mesh(outline, origin=origin, distance=D, thickness=30, bulge=60, mode=mode)
    e = dim.overlap_error(outline, m, origin=origin, distance=D)
    worst[name] = e
    assert e['rim_max'] < 1e-6, (name, e)
    assert e['outside_max'] <= 0.41, (name, e)            # chords of the simplified rim, tol 0.4 px
    z = m['solid'][:, 2]
    assert abs(z.max() - (15 + 60)) < 1e-6 and abs(z.min() + 75) < 1e-6 or mode == 'pillow', (name, z.min(), z.max())
    assert len(m['faces']) > 8
print('PASS geometry:', ', '.join(f"{k} rim {v['rim_max']:.0e} / out {v['outside_max']:.2f} px" for k, v in worst.items()), flush=True)

# ------------------------------------------------------------------ 3 parameters
base = dim.solid_mesh(o, origin=ORIGIN, distance=D, thickness=30, bulge=60)
thick = dim.solid_mesh(o, origin=ORIGIN, distance=D, thickness=60, bulge=60)
plump = dim.solid_mesh(o, origin=ORIGIN, distance=D, thickness=30, bulge=100)
tabled = dim.solid_mesh(o, origin=ORIGIN, distance=D, thickness=30, bulge=60, table=0.4)
zr = lambda m: (m['design'][:, 2].min(), m['design'][:, 2].max())  # noqa: E731
assert zr(base) == (-75, 75) and zr(thick) == (-90, 90) and zr(plump) == (-115, 115)
assert len(tabled['faces']) > 0 and tabled['design'][:, 2].max() == 75 and len(tabled['solid']) > len(base['solid'])
asym = dim.solid_mesh(o, origin=ORIGIN, distance=D, thickness=30, bulge=60, back_bulge=20)
assert zr(asym) == (-35, 75)
flat_mesh = dim.solid_mesh(o, origin=ORIGIN, distance=D, thickness=30, bulge=60, mode='flat')
assert zr(flat_mesh) == (-15, 15)
assert np.allclose(base['flat'][:, 2], 0) and not np.allclose(base['solid'][:, :2], base['flat'][:, :2])
print('PASS mesh parameters: thickness, bulge, back_bulge, table, flat mode', flush=True)

# ------------------------------------------------------------------ 4 pixels
# 2D reference: the same outline as a white path layer on black, rendered in its own scene
ref_sc = core.new_scene('dim ref', 1, 1, W, H, 30)
ref_sc.render.image_settings.color_mode = 'RGB'
core.color_layer('black', (0, 0, W, H), '#000000', z=0)
dim.layer2d('white', o, fill='#ffffff', z=2)
ref = core.pixels(core.render(ref_sc, [1], str(RUN / 'ref'))[0])[:, :, 0] / 255.0
sc = core.new_scene('dim test', 1, 14, W, H, 30)
sc.render.compositor_device = 'CPU'
sc.render.image_settings.color_mode = 'RGB'
core.color_layer('bg', (0, 0, W, H), '#14306a', z=0)
flat2d = dim.layer2d('star2d', o, fill='#ffffff', z=5)
FR = (6, 6)
common = dict(engine='EEVEE', samples=8, cache_dir=str(RUN / 'cache'), z=6)
solid_flat = dim.solid_layer('flat3d', o, FR, depth=[(6, 0)], mix=[(6, 0)], **common)          # depth 0, flat white
assert solid_flat.bake['rendered'] == 1 and len(bpy.data.scenes) == 1
rect = json.loads(solid_flat.obj['k2d_dim'])['rect']
assert rect[2] % 2 == 0 and rect[3] % 2 == 0
png = lambda lay, f: sorted(Path(lay.bake['folder']).glob('*.png'))[f - FR[0]]    # noqa: E731
a3 = core.pixels(png(solid_flat, 6), alpha=True)[:, :, 3] / 255.0
x0, y0, w, h = rect
ref_crop = ref[y0:y0 + h, x0:x0 + w]
inter = np.count_nonzero((a3 > .5) & (ref_crop > .5))
union = np.count_nonzero((a3 > .5) | (ref_crop > .5))
iou = inter / union
diff = np.abs(a3 - ref_crop)
edge = (ref_crop > .02) & (ref_crop < .98)
interior = ref_crop > .98
print(f'flat: IoU {iou:.4f} mean {diff.mean():.5f} edge {diff[edge].mean():.3f} inside max {diff[interior].max():.3f}', flush=True)
# EEVEE softens the 3D edge by its 1.5 px reconstruction filter, so this bound is looser than the Cycles check in example 08
assert iou > 0.98, iou
assert diff[interior].max() < 0.2 and a3[interior].min() > 0.8, (diff[interior].max(), a3[interior].min())
assert diff.mean() < 0.01, diff.mean()
print(f'PASS flat state vs 2D: IoU {iou:.4f}, mean |alpha diff| {diff.mean():.5f}, edge mean {diff[edge].mean():.3f}', flush=True)

# the solid state at rest (depth 1) covers the same area: alpha seen through glass is the silhouette
solid_rest = dim.solid_layer('rest3d', o, (6, 6), **dict(common, z=7))
a_rest = core.pixels(png(solid_rest, 6), alpha=True)[:, :, 3] / 255.0
iou_rest = np.count_nonzero((a_rest > .5) & (ref_crop > .5)) / np.count_nonzero((a_rest > .5) | (ref_crop > .5))
assert iou_rest > 0.97, iou_rest
print(f'PASS solid state at rest vs 2D: IoU {iou_rest:.4f}', flush=True)

# parameters change the render: a 60 degree spin narrows the silhouette, the flat mix is white where the glass is not
solid_spin = dim.solid_layer('spin3d', o, (6, 6), rotation=[(6, (0, 60, 0))], **dict(common, z=8))
a_spin = core.pixels(png(solid_spin, 6), alpha=True)[:, :, 3] / 255.0
cols = lambda a: np.flatnonzero((a > .5).any(axis=0))  # noqa: E731
width = lambda a: cols(a).max() - cols(a).min()  # noqa: E731
assert width(a_spin) < 0.65 * width(a_rest), (width(a_spin), width(a_rest))
rgb_flat = core.pixels(png(solid_flat, 6), alpha=True)[:, :, :3]
rgb_rest = core.pixels(png(solid_rest, 6), alpha=True)[:, :, :3]
cy_, cx_ = h // 2, w // 2
assert rgb_flat[cy_ - 3:cy_ + 4, cx_ - 3:cx_ + 4].min() > 240, 'flat state is the white fill'
assert np.abs(rgb_flat.astype(int) - rgb_rest.astype(int))[interior].mean() > 8, 'glass differs from the flat colour'
print(f'PASS parameters: 60 degree spin width {width(a_spin)} px vs {width(a_rest)} px; mix 0 = white, mix 1 = glass', flush=True)

# ------------------------------------------------------------------ 5 hand-over
sc = core.new_scene('dim cut', 1, 16, W, H, 30)
sc.render.compositor_device = 'CPU'
sc.render.image_settings.color_mode = 'RGB'
core.color_layer('bg', (0, 0, W, H), '#14306a', z=0)
old = dim.layer2d('old', o, fill='#ffffff', z=5)
new = dim.solid_layer('new', o, (8, 16), rotation=[(8, (0, 0, 0))], **dict(common, z=6))
F = 8
fl = dim.cut(old, new, F, flash_args=dict(frames=5, peak=0.9, rise=1))
assert fl is not None
fr = list(range(1, 17))
png_out = core.render(sc, fr, str(RUN / 'cut'))
px = {f: core.pixels(p) for f, p in zip(fr, png_out)}
luma = {f: float(px[f].mean()) for f in fr}
lum_bg = float(px[1].mean())
assert luma[F] > 0.8 * 255 * 0.9 + 0.1 * lum_bg - 6, luma[F]               # flash peak on the cut frame
assert luma[F - 1] < luma[F] - 100 and luma[F - 2] < 80, (luma[F - 2], luma[F - 1])
decay = [luma[F + i] for i in range(0, 6)]
assert all(a > b for a, b in zip(decay, decay[1:])), decay                 # decays monotonically
assert abs(luma[F + 6] - luma[F + 7]) < 3 and luma[F + 6] < luma[F] - 60, (luma[F + 6], luma[F + 7])
# before the cut the star is the white 2D fill; after the flash it is the (non-white) glass
c = lambda f: px[f][CY - 4:CY + 5, CX - 4:CX + 5].mean(axis=(0, 1))        # noqa: E731
assert c(F - 1).min() > 240, c(F - 1)
assert c(F + 7).min() < 235 and abs(c(F + 7) - c(F - 1)).max() > 15, (c(F + 7), c(F - 1))
assert Path(new.bake['folder']).is_dir() and new.bake['frames'] == 9                      # 3D exists only for frames 8..16
fr_before = core.pixels(png_out[0])
assert np.abs(fr_before.astype(int) - px[F - 2].astype(int)).max() == 0, 'frames before the cut are identical (no 3D layer)'
print(f'PASS cut: 2D white until frame {F - 1}, flash peak {luma[F]:.0f} on frame {F}, decay '
      f'{" > ".join(f"{v:.0f}" for v in decay)}, 3D after', flush=True)

# ------------------------------------------------------------------ 6 cache and readback
again = dim.solid_layer('again', o, (8, 9), rotation=[(8, (0, 0, 0))], **dict(common, z=9))      # same parameters as `new`
assert again.bake['rendered'] == 0 and again.bake['cached'] == 2, again.bake
src = json.loads(new.obj['k2d_source'])
assert src['builder'] == 'dim_solid' and src['registered'] is True and src['params']['outline']['d'] == o.d
meta = json.loads(new.obj['k2d_dim'])
assert meta['form'] == '3d' and meta['outline']['d'] == o.d
assert json.loads(old.obj['k2d_dim'])['form'] == '2d'
from blender2dkits import readback  # noqa: E402
rows = [r for r in readback.describe(sc) if r['kind'] == 'layer3d']
assert rows and rows[0]['source']['builder'] == 'dim_solid'
print('PASS cache hit on the second bake; k2d_dim, k2d_source and readback.describe carry the outline and parameters', flush=True)
print('ALL PASS')
