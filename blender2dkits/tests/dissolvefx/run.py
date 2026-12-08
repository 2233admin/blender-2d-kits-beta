"""Pixel tests for texture dissolves. Launch through tools/run.py after the local render route clears."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT.parent), str(HERE)]
from blender2dkits import anim, comp, core, dissolvefx, fx, readback
from blender2dkits.tools.run import python_exe
from reference import coverage, decode, smooth

OUT = HERE / 'out'
OUT.mkdir(exist_ok=True)
W, H = 128, 64
RECT = (0, 0, W, H)
TOL = 1.
Y, X = np.indices((H, W))
RAMP = X / (W - 1)
NOISE = np.clip(RAMP + np.random.default_rng(42).uniform(-.09, .09, (H, W)), 0, 1)
NOISE[0, :3] = [0., .5, 1.]
WHITE = np.full((H, W, 4), 255, np.uint8)
FAIL = []


def check(ok, label):
    print(('PASS ' if ok else 'FAIL ') + label, flush=True)
    if not ok:
        FAIL.append(label)


def compare(label, got, expected):
    err = np.max(np.abs(got - expected))
    check(err <= TOL, f'{label}: max error {err:.4f} / 255 (tol {TOL})')


def scene(label, start=1, end=5):
    sc = core.new_scene(label, start, end, width=W, height=H, fps=24)
    # The CPU texture-repeat reference has a one-code-value tolerance.
    sc.render.compositor_device = 'CPU'
    sc.render.image_settings.color_mode = 'RGBA'
    return sc


def frames(sc, fs):
    return [core.pixels(path, alpha=True) for path in core.render(sc, fs, OUT / sc.name)]


def shot(label, tex, main=WHITE, black=False, **options):
    sc = scene(label)
    if black:
        core.color_layer('Black', RECT, 'black', z=0)
    dissolvefx.dissolve_layer(main, dissolve_tex=tex, **options)
    return frames(sc, [1])[0]


for t, s in [(.5, 0.), (.23, 1.), (.5, 5.), (.72, 17.7), (-.3, 1.), (1.3, 1.)]:
    got = shot(f'formula_{t}_{s}', NOISE, threshold=t, sharpness=s)[..., 3]
    compare(f'formula T={t} s={s}', got, 255 * coverage(NOISE, t, s))
    if t == .5:
        compare('N=T', got[0, 1], 127.5)

for s in (1, 5, 8):
    row = shot(f'width_{s}', RAMP, threshold=.5, sharpness=s)[H//2, :, 3]
    count = np.count_nonzero((row > 0) & (row < 255))
    ref = np.rint(255 * coverage(RAMP[0], .5, s))
    predicted = np.count_nonzero((ref > 0) & (ref < 255))
    check(count == predicted, f's={s}: soft pixels {count}, predicted PNG {predicted}, continuous {.44*(W-1)/s:.3f}')

areas = []
for flag in (False, True):
    got = shot(f'srgb_{flag}', NOISE, threshold=.5, sharpness=3, srgb=flag)[..., 3]
    expected = coverage(decode(NOISE) if flag else NOISE, .5, 3)
    areas.append(got.mean() / 255)
    compare(f'sRGB={flag} coverage={areas[-1]:.6f} expected={expected.mean():.6f}', got, 255 * expected)
check(areas[0] > areas[1], 'sRGB decoding reduces area')

# Premultiplied RGB on black with non-opaque main and rim. Includes untouched pixels on the bright side.
main = WHITE.copy()
main[..., 3] = 64
for width, intensity in [(.08, 1), (.08, 2), (.08, 0), (0, 1)]:
    label = f'rim_w{width}_i{intensity}'
    got = shot(label, RAMP, main=main, black=True, threshold=.5, rim_color=(1, .4157, 0, .8),
               rim_width=width, rim_intensity=intensity)
    factor = .8 * (1 - smooth((RAMP - .5) / width)) if width else np.zeros_like(RAMP)
    colour = 1 + factor[..., None] * (intensity * np.array([1., .4157, 0.]) - 1.)
    compare(label, got[..., :3], colour * (64 * coverage(RAMP, .5, 1))[..., None])

# rim_blend: how the rim meets the layer's own colour (straight colour s = .4 grey, alpha 64, rim (1, .4157, 0), weight w = .8 band)
dark = np.full((H, W, 4), 102, np.uint8)
dark[..., 3] = 64
RIMC = np.array([1., .4157, 0.])
for mode, intensity in [('replace', 1.), ('add', 1.), ('screen', 1.), ('multiply', 1.), ('multiply', 1.5), ('add', 2.)]:
    label = f'rim_blend_{mode}_i{intensity}'
    got = shot(label, RAMP, main=dark, black=True, threshold=.5, rim_color=(1, .4157, 0, .8), rim_width=.08,
               rim_intensity=intensity, rim_blend=mode)
    w = (.8 * (1 - smooth((RAMP - .5) / .08)))[..., None]
    sv = .4
    if mode == 'replace':
        out = sv + w * (intensity * RIMC - sv)
    elif mode == 'add':
        out = np.minimum(sv + w * intensity * RIMC, 1.0)
    elif mode == 'screen':
        out = 1 - (1 - sv) * (1 - w * intensity * RIMC)
    else:
        out = sv * np.maximum(1 + w * (RIMC - 1) * intensity, 0)
    compare(label, got[..., :3], out * (64 * coverage(RAMP, .5, 1))[..., None])
d_replace = shot('rim_blend_cmp0', RAMP, main=dark, black=True, threshold=.5, rim_color=(1, .4157, 0, .8), rim_width=.08)
d_default = shot('rim_blend_cmp1', RAMP, main=dark, black=True, threshold=.5, rim_color=(1, .4157, 0, .8), rim_width=.08, rim_blend='replace')
check(np.array_equal(d_replace, d_default), "rim_blend default = 'replace' (frame identical)")
d_add = shot('rim_blend_cmp2', RAMP, main=dark, black=True, threshold=.5, rim_color=(1, .4157, 0, .8), rim_width=.08, rim_blend='add')
check(np.abs(d_add.astype(float) - d_replace).max() > 3, "rim_blend='add' differs from 'replace' in the rim band")
try:
    shot('rim_blend_bad', RAMP, threshold=.5, rim_color='#ff0000', rim_width=.08, rim_blend='burn')
    check(False, "rim_blend='burn' rejected")
except ValueError:
    check(True, "rim_blend='burn' rejected")

rgba = np.stack((NOISE, RAMP, 1-RAMP, .2 + .6*NOISE), axis=-1)
for i, channel in enumerate(('r', 'g', 'b', 'a', 'luma')):
    got = shot('channel_' + channel, rgba, threshold=.5, invert=True, dissolve_channel=channel,
               dissolve_uv={'srgb': True})
    rgb = decode(rgba[..., :3])
    n = rgb[..., i] if i < 3 else rgba[..., 3] if i == 3 else rgb @ [.2126, .7152, .0722]
    compare(channel + ' inverted, decoded RGB and raw alpha', got[..., 3], 255 * coverage(1-n, .5, 1))

mask = np.broadcast_to([.2, .7, .1, .5], (8, 16, 4)).copy()
for mode, density in [('max', .7), ('r', .2)]:
    got = shot('mask_' + mode, NOISE, mask_tex=mask, mask_mode=mode, threshold=.5)
    compare('mask ' + mode, got[..., 3], 255 * .5 * density * coverage(NOISE, .5, 1))

pattern = WHITE.copy()
pattern[..., 0] = (X * 17 + Y * 3) % 256
flow = np.broadcast_to([1., 1.], (4, 8, 2))
got = shot('warp', NOISE, main=pattern, black=True, disturb_tex=flow, threshold=.5,
           disturb_strength=(8/W, 4/H))
expected = np.zeros_like(pattern[..., :3])
expected[2:, :-4] = pattern[:-2, 4:, :3]
compare('flow samples main at x+4,y-2; noise stays fixed', got[..., :3], expected * coverage(NOISE, .5, 1)[..., None])

# Independent bilinear lookup on a non-square map, with negative repeat coordinates and an inset box.
small = NOISE[::8, ::8]
bx, by, bw, bh = 11, 7, 80, 38


def bilinear(tex, u, v, repeat):
    h, w = tex.shape
    x, y = u*w - .5, (1-v)*h - .5
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = x-ix, y-iy

    def sample(i, j):
        if repeat:
            return tex[j % h, i % w]
        return tex[np.clip(j, 0, h-1), np.clip(i, 0, w-1)]
    return ((1-dy) * ((1-dx)*sample(ix, iy) + dx*sample(ix+1, iy))
            + dy * ((1-dx)*sample(ix, iy+1) + dx*sample(ix+1, iy+1)))


for wrap in ('repeat', 'extend'):
    sc = scene('uv_' + wrap, 7, 9)
    sc.render.fps_base = 1.25
    h = dissolvefx.dissolve_layer(WHITE, dissolve_tex=small, threshold=.5, box=(bx, by, bw, bh),
                                  dissolve_uv=dict(scale=(1.25, -.75), speed=(.8, .4), wrap=wrap))
    h.key('dissolve_offset_u', -.3, 7, curve='linear').key('dissolve_offset_u', .2, 9)
    for i, frame in enumerate(frames(sc, [7, 8, 9])):
        dt = i * 1.25 / 24
        u = (X+.5-bx)/bw * 1.25 - .3 + .25*i + dt*.8
        v = (1-(Y+.5-by)/bh) * -.75 + dt*.4
        ref = coverage(bilinear(small, u, v, wrap == 'repeat'), .5, 1)
        compare(f'{wrap} offset/scale/speed frame {7+i}', frame[..., 3], 255 * ref)

for kind in ('group', 'adjustment'):
    sc = scene(kind)
    layer = core.color_layer('White', RECT, 'white', z=1)
    if kind == 'group':
        group = core.group('Group', [layer])
        dissolvefx.dissolve_layer(group, dissolve_tex=NOISE, threshold=.5)
    else:
        comp.adjustment_layer('Adjustment', z=3, effects=[fx.dissolve(NOISE, threshold=.5)])
    compare(kind, frames(sc, [1])[0][..., 3], 255 * coverage(NOISE, .5, 1))

# Exercise a PNG path and a packed array map. Reopen in a fresh process, then replay the exported stack.
texpath = OUT / 'noise.png'
core.write_png(texpath, NOISE)
sc = scene('persist')
h = dissolvefx.dissolve_layer(WHITE, name='Main', dissolve_tex=texpath, rim_color='#ff6a00',
                              mask_tex=np.ones((4, 8), dtype=np.float32))
for param, first, last in [('threshold', -.25, 1.25), ('rim_width', .01, .08), ('sharpness', 1., 6.)]:
    h.key(param, first, 1, curve='ease-in').key(param, last, 5)
original = frames(sc, range(1, 6))
means = [im[..., 3].mean() for im in original]
check(means[0] == 255 and means[-1] == 0 and np.all(np.diff(means) < 0), f'keyed area {means}')
sc.frame_set(1)
desc = readback.describe(sc)
row = next(row for row in desc if row['name'] == 'Main')
effect = row['effects'][-1]
params = effect['params']
check(row['kind'] == 'image' and effect['id'] == 'dissolve' and params['dissolve'] == str(texpath), 'describe texture + kind')
check(params['mask'].startswith('k2d_dissolvemap_'), 'describe packed map name')
check(np.allclose(params['rim_color'], [1., 106/255, 0., 1.], atol=1e-4), 'describe rim colour')
for param in ('threshold', 'sharpness', 'rim_width'):
    check(params[param]['frames'] == [1, 5] and params[param]['curves'] == ['ease-in'], 'describe keys and curve ' + param)
script = readback.to_script(sc)
blend = core.save(OUT / 'persist.blend')
# Forking Blender for the reopen is a separate launch and needs its own local route decision.
# Same optional hook as tools/run_all.py: BLENDER2DKITS_PRE_RENDER_HOOK, else `macair route --light` if that command exists.
hook = os.environ.get('BLENDER2DKITS_PRE_RENDER_HOOK')
if hook is None:
    router = shutil.which('macair')
    hook = f'"{router}" route --light' if router else None
if hook and hook.strip().lower() not in ('none', 'off'):
    subprocess.run(hook, shell=True, check=True)
dest = OUT / 'reopened'
subprocess.run([python_exe(), str(ROOT/'tools'/'run.py'), '--blend', blend, str(HERE/'reopen.py'), '--', str(dest)], check=True)
for f in [1, 3, 5]:
    check(np.array_equal(original[f-1], core.pixels(dest/f'F{f:04d}.png', alpha=True)), f'reopen frame {f} identical')
# Only effect rows (the active frame differs after renders).
after = json.loads((dest/'describe.json').read_text(encoding='utf-8'))
check(after[0]['effects'] == row['effects'], 'reopen describe effects')
namespace = {}
exec(compile(script, '<readback.to_script>', 'exec'), namespace)
rebuilt = namespace['sc']
rebuilt.render.compositor_device = 'CPU'
rebuilt.render.image_settings.color_mode = 'RGBA'
check(readback.describe(rebuilt)[0]['effects'] == row['effects'], 'to_script rebuilds effect stack')
compare('to_script rendered middle frame', frames(rebuilt, [3])[0], original[2])

sc = scene('handle_ease')
h = dissolvefx.dissolve_layer(WHITE, dissolve_tex=NOISE)
h.ease('threshold', [(1, -.25), (5, 1.25)], curve='ease-in')
means = [im[..., 3].mean() for im in frames(sc, range(1, 6))]
check(means[0] == 255 and means[-1] == 0 and np.all(np.diff(means) < 0), 'Handle.ease threshold')

sc = scene('anim_ease')
h = dissolvefx.dissolve_layer(WHITE, dissolve_tex=NOISE)
try:
    anim.ease(h.obj, f'["{h.prop("threshold")}"]', [(1, -.25), (5, 1.25)], curve='ease-in')
except Exception as exc:
    print(f'NOTE anim.ease custom property: {exc}')
else:
    seq = frames(sc, range(1, 6))
    means = [im[..., 3].mean() for im in seq]
    check(means[0] == 255 and means[-1] == 0 and np.all(np.diff(means) < 0), 'anim.ease threshold')

# Render the same multiscale seeded cloud for both rows, on opaque black.
rng = np.random.default_rng(871)
cloud = sum(weight * bilinear(rng.random((k, 2*k)), (X+.5)/W, 1-(Y+.5)/H, True)
            for k, weight in [(3, .6), (7, .25), (14, .1), (30, .05)])
cloud = (cloud-cloud.min()) / np.ptp(cloud)
rows = []
for width in (0., .08):
    sc = scene('sheet_' + str(width), end=6)
    core.color_layer('Black', RECT, 'black', z=0)
    h = dissolvefx.dissolve_layer(WHITE, dissolve_tex=cloud, sharpness=5, rim_color='#ff6a00',
                                  rim_width=width, rim_intensity=1.5)
    for f, t in enumerate(np.linspace(-.05, 1.05, 6), 1):
        h.key('threshold', t, f)
    rows.append(np.concatenate([im[..., :3] for im in frames(sc, range(1, 7))], axis=1))
core.write_png(OUT/'sheet.png', np.concatenate(rows).astype(np.uint8))
print(f'{len(FAIL)} failure(s)')
sys.exit(bool(FAIL))
