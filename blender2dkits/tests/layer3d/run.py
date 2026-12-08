# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic integration test. Run python tools/run_all.py --only layer3d."""
import json
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from blender2dkits import core, fx, layer3d, mask, readback
from blender2dkits._compat import new_material

RECT = (8, 4, 96, 64)
RUN = Path(tempfile.mkdtemp(prefix='blender2dkits-layer3d-'))
print('Test artifacts:', RUN, flush=True)


def cards(ctx, *, width=16):
    for name, x, z, w, color in [('subject', 48, 0, width, (1, 0, 0, 1)),
                                 ('background', 12, -96, 18, (0, 1, 0, 1))]:
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([ctx.world(x+dx, 32+dy, z) for dx, dy in
                          [(-w/2, 8), (w/2, 8), (w/2, -8), (-w/2, -8)]], [], [(0, 1, 2, 3)])
        obj = ctx.add(name, mesh)
        mat = new_material(name)
        obj.data.materials.append(mat)
        tree = mat.node_tree
        em = tree.nodes.new('ShaderNodeEmission')
        em.inputs[0].default_value = color
        tree.links.new(em.outputs[0], tree.nodes['Material Output'].inputs['Surface'])


layer3d.register_builder('cards', cards)
sc = core.new_scene('Perspective test', 1, 4, width=112, height=72)
sc.render.compositor_device = 'CPU'
sc.render.image_settings.color_mode = 'RGBA'
cam = layer3d.camera_dolly_zoom([2, 4], [96, 192], lens=36, target=[48, 32, 0])
opts = dict(camera=cam, samples=1, cache_dir=RUN/'cache', params=dict(width=16))
layer = layer3d.scene_layer('Cards', RECT, 'cards', frames=[2, 4], **opts)
assert layer.bake['rendered'] == 2 and len(bpy.data.scenes) == 1
assert sc.camera.data.type == 'ORTHO' and bpy.data.objects.get('subject') is None
folder = Path(layer.bake['folder'])
assert len(list(folder.glob('*.png'))) == 2
a, b = [core.pixels(path, alpha=True) for path in sorted(folder.glob('*.png'))]
red = lambda im: (im[:, :, 0] > 220) & (im[:, :, 3] > 180)
green = lambda im: (im[:, :, 1] > 220) & (im[:, :, 3] > 180)
assert abs(np.where(red(a))[1].mean() - 47.5) < 1
assert abs(np.ptp(np.where(red(a))[1]) - 15) <= 2
subject_iou = np.count_nonzero(red(a) & red(b)) / np.count_nonzero(red(a) | red(b))
assert subject_iou > .94, 'subject should hold size during dolly zoom'
assert np.where(green(a))[1].mean() - np.where(green(b))[1].mean() > 4, 'background parallax'
assert a[0, 0, 3] == 0
print('PASS perspective framing, dolly zoom, transparency, sparse bake and isolation')

# An overlapping request fills the hole without changing what the first layer shows.
other = layer3d.scene_layer('Overlap', RECT, 'cards', frames=(2, 4), opacity=0, **opts)
assert (other.bake['rendered'], other.bake['cached']) == (1, 2)
mask.add_mask(layer, 'rect', rect=(54, 3, 50, 66))
core.key_opacity(layer, 1, 2)
core.key_opacity(layer, .5, 4)
source = next(r for r in readback.describe(sc) if r['name'] == 'Cards')
assert source['kind'] == 'layer3d'
src = source['source']
assert src['builder'] == 'cards' and src['params'] == opts['params'] and src['engine'] == 'EEVEE'
assert src['camera'] == json.loads(json.dumps(cam)) and src['frames'] == [2, 4]
imgs = [core.pixels(path, alpha=True) for path in core.render(sc, [1, 2, 3, 4], RUN/'before')]
assert imgs[0][:, :, 3].max() == imgs[2][:, :, 3].max() == 0
assert imgs[1][35, 57, 3] > 245 and imgs[1][35, 50, 3] < 5 and 120 < imgs[3][35, 57, 3] < 135
times = {p: p.stat().st_mtime_ns for p in folder.glob('*.png')}
blend = core.save(RUN/'perspective.blend')
bpy.ops.wm.open_mainfile(filepath=blend)
sc = bpy.context.scene
after = [core.pixels(path, alpha=True) for path in core.render(sc, [1, 2, 3, 4], RUN/'after')]
assert all(np.array_equal(x, y) for x, y in zip(imgs, after))
src = next(r['source'] for r in readback.describe(sc) if r['name'] == 'Cards')
opts.update(params=src['params'], camera=src['camera'])
hit = layer3d.scene_layer('From description', src['rect'], src['builder'], frames=src['frames'], **opts)
assert hit.bake['cached'] == 2 and all(p.stat().st_mtime_ns == t for p, t in times.items())
opts['params'] = dict(width=24)
changed = layer3d.scene_layer('Wider', RECT, 'cards', frames=2, **opts)
assert changed.bake['rendered'] == 1 and changed.bake['folder'] != hit.bake['folder']
wide = core.pixels(next(Path(changed.bake['folder']).glob('*.png')), alpha=True)
assert red(wide).sum() > red(a).sum()*1.3
print('PASS masked keyed sequence, cache overlap, readback, reopen and invalidation')

# Inspect the native camera halfway between keys. A builder error must unwind
# the private data and leave a retry free to use the same object names.
def inspect_camera(ctx):
    ctx.add('Temporary probe')
    ctx.scene.frame_set(3)
    camera = ctx.scene.camera
    assert camera.data.type == 'PERSP' and camera.data.dof.use_dof
    assert np.isclose(camera.location.z, 144 * core.S)
    assert np.isclose(camera.data.lens, 54)
    assert np.isclose(camera.data.sensor_width, 36)
    assert np.isclose(camera.data.dof.focus_distance, 144 * core.S)
    assert np.isclose(camera.data.dof.aperture_fstop, 3)
    assert np.isclose(camera.constraints[0].target.location.x, 4 * core.S)
    raise RuntimeError('finished camera inspection')


probe = dict(cam, sensor={2:32, 4:40}, focus_distance={2:96, 4:192},
             f_stop={2:2, 4:4}, target={2:[48, 32, 0], 4:[56, 32, 0]})
try:
    layer3d.scene_layer('Probe', RECT, inspect_camera, frames=3, camera=probe, cache_dir=RUN/'cache')
except RuntimeError as exc:
    assert str(exc) == 'finished camera inspection'
else:
    raise AssertionError('builder exception was swallowed')
assert bpy.context.scene == sc and len(bpy.data.scenes) == 1
assert bpy.data.objects.get('Temporary probe') is None
print('PASS camera channels, DOF and cleanup after builder failure')

# Generated artwork with a hard boundary for glass and light renders.
art = bpy.data.images.new('Test art', width=96, height=64)
pixels = np.ones((64, 96, 4), dtype='float32')
pixels[:, ::4, :3] = .1
art.pixels.foreach_set(pixels.ravel())
art.filepath_raw = str(RUN/'art.png')
art.file_format = 'PNG'
art.save()

for builder, params, engine in [
    ('glass_panel', dict(image=art.filepath_raw), 'CYCLES'),
    ('volume_cloud', dict(radius=20, density={1: 0, 4: 5}, anchors=[[48, 32, 0]]), 'CYCLES'),
    ('water_surface', dict(resolution=3, ripple=dict(center=[48, 32])), 'EEVEE'),
]:
    item = layer3d.scene_layer(builder, RECT, builder, params=params, engine=engine, samples=8,
                               frames=4, cache_dir=RUN/'cache', effects=[fx.saturate(.8)])
    im = core.pixels(next(Path(item.bake['folder']).glob('*.png')), alpha=True)
    assert im.shape == (64, 96, 4), (builder, im.shape)
    if builder == 'water_surface':
        # Keep the failing 9x9 Ocean grid and frame 4. Measure only opaque interior pixels.
        flat = layer3d.scene_layer('Flat water control', RECT, builder, params=dict(resolution=3, wave_scale=0),
                                   engine=engine, samples=8, frames=4, cache_dir=RUN/'cache')
        control = core.pixels(next(Path(flat.bake['folder']).glob('*.png')), alpha=True)
        water = im[4:-4, 4:-4]
        control = control[4:-4, 4:-4]
        covered = (water[:, :, 3] > 245) & (control[:, :, 3] > 245)
        assert covered.mean() > .75, f'water coverage {covered.mean():.1%}'
        weights = [.2126, .7152, .0722]
        luma = water[covered, :3] @ weights
        flat_luma = control[covered, :3] @ weights
        low, high = np.percentile(luma, [10, 90])
        residual = luma - flat_luma
        wave_contrast = np.ptp(np.percentile(residual, [5, 95]))
        stats = (f'water coverage {covered.mean():.1%}, luma p10/p90 {low:.1f}/{high:.1f}, '
                 f'wave contrast vs flat {wave_contrast:.1f} / 255')
        assert high > 10 and high - low > 3 and wave_contrast > 2, stats
        print('PASS', stats)
    else:
        assert im[:, :, :3].max() > 5, builder
    assert len(bpy.data.scenes) == 1
    print('PASS', builder, engine)
# Sample the same two patches on both frames. Fixed stripes cannot mimic a moving light.
art_options = dict(image=art.filepath_raw)
lit = layer3d.scene_layer('Lit artwork', RECT, 'light_over_art', params=art_options,
                          samples=8, frames=[1, 4], cache_dir=RUN/'cache')
for frame, png in zip([1, 4], sorted(Path(lit.bake['folder']).glob('*.png')), strict=True):
    rgba = core.pixels(png, alpha=True)
    assert rgba.shape == (64, 96, 4) and rgba[8:-8, 8:-8, 3].min() > 245, 'artwork coverage'
    luma = rgba[:, :, :3] @ [.2126, .7152, .0722]
    left, right = (np.median(luma[28:36, x:x+8]) for x in (16, 72))
    near, far = (left, right) if frame == 1 else (right, left)
    stats = f'lit artwork frame {frame}: near {near:.1f}, far {far:.1f}, falloff {near-far:.1f} / 255'
    assert near > 45 and near - far > 20, stats
    print('PASS', stats, flush=True)

streak = layer3d.scene_layer('Streak pass', RECT, 'light_over_art', frames=4, samples=8,
                             params=dict(art_options, glare='streaks', glare_only=True, threshold=.05),
                             cache_dir=RUN/'cache')
rgba = core.pixels(next(Path(streak.bake['folder']).glob('*.png')), alpha=True)
luma = rgba[:, :, :3] @ [.2126, .7152, .0722]
high = np.percentile(luma, 99)
assert high > 10, f'isolated streak pass p99 {high:.1f} / 255'
print(f'PASS isolated streak pass p99 {high:.1f} / 255', flush=True)

bad_image = RUN/'invalid-art.png'
bad_image.write_bytes(b'invalid image bytes')
try:
    layer3d.scene_layer('Invalid art', RECT, 'light_over_art', params=dict(image=bad_image),
                        frames=1, cache_dir=RUN/'cache')
except ValueError as exc:
    assert str(bad_image) in str(exc), exc
else:
    raise AssertionError('undecodable artwork accepted')
# A keyed pan leaves the water on this requested frame. The guard should diagnose it before rendering.
offscreen = dict(position={1:[48, 32, 120], 4:[1000, 32, 120]},
                 target={1:[48, 32, 0], 4:[1000, 32, 0]})
for builder, params in [('water_surface', {}), ('light_over_art', art_options)]:
    try:
        layer3d.scene_layer('Outside camera', RECT, builder, params=params, frames=4,
                            camera=offscreen, cache_dir=RUN/'cache')
    except ValueError as exc:
        assert f'{builder}: no visible surface in camera frustum at frame 4' in str(exc), exc
    else:
        raise AssertionError(f'offscreen {builder} was accepted')
    assert len(bpy.data.scenes) == 1 and bpy.context.scene == sc
    print('PASS keyed frustum check', builder)
# A camera curve is applied to the position and lens keys of the private scene (checked without rendering).
from blender2dkits import anim, curves
probe = bpy.data.scenes.new('camera curve probe')
ctx = layer3d._Context(probe, RECT)
cam_spec = layer3d.camera_dolly_zoom([1, 41], [96, 192], lens=36, target=[48, 32, 0], curve='cinema')
layer3d._camera(ctx, **cam_spec)
cam_obj = probe.camera
lens_fc = next(fc for fc in anim._fcurves(cam_obj.data.animation_data.action) if fc.data_path == 'lens')
err = max(abs(lens_fc.evaluate(f) - (36 + 36 * curves.value('cinema', (f - 1) / 40))) for f in range(1, 42))
assert err < 1e-3, err
z_fc = next(fc for fc in anim._fcurves(cam_obj.animation_data.action)
            if fc.data_path == 'location' and fc.array_index == 2)
z_expected = lambda f: (96 + 96 * curves.value('cinema', (f - 1) / 40)) * .01
err_z = max(abs(z_fc.evaluate(f) - z_expected(f)) for f in range(1, 42))
assert err_z < 1e-4, err_z
linear = layer3d.camera_dolly_zoom([1, 41], [96, 192], lens=36, target=[48, 32, 0])
probe2 = bpy.data.scenes.new('camera linear probe')
layer3d._camera(layer3d._Context(probe2, RECT), **linear)
lin_fc = next(fc for fc in anim._fcurves(probe2.camera.data.animation_data.action) if fc.data_path == 'lens')
assert abs(lin_fc.evaluate(21) - 54) < 1e-4 and abs(lens_fc.evaluate(21) - 54) > 5, 'default stays linear, cinema does not'
print(f'PASS camera curve on position (max {err_z:.1e}) and lens (max {err:.1e}); default keys stay linear', flush=True)
print('ALL PASS')
