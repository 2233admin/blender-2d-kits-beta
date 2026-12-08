"""Numeric projection checks plus a factor-1 Blender rig on a translated, off-centre shot."""
import math
import os
from pathlib import Path
import random
import runpy
import sys
from unittest.mock import patch

sys.path.insert(0, os.environ.get('BL_LAB_ROOT', str(Path(__file__).resolve().parents[3])))
import bpy
from mathutils import Vector
from blender2dkits import anim, core, framing, plugins

runpy.run_path(str(Path(__file__).with_name('technique_cases.py')), run_name='__main__')
pack_root = Path(__file__).resolve().parents[2]/'packs'/'editorial-motion'
with patch.dict(os.environ, {plugins.ENV: str(pack_root)}):
    found = next(item for item in plugins.discover() if item['id'] == 'editorial_motion')
    assert Path(found['techniques']) == pack_root/'editorial_motion'/'techniques.json'
    assert 'editorial_motion' not in sys.modules


def project(canvas, key, point):
    _, px, py, zoom = key
    return tuple(size/2 + (p-size/2)*zoom - pan
                 for size, p, pan in zip(canvas, point, (px, py)))


def at(keys, frame):
    for a, b in zip(keys, keys[1:]):
        if a[0] <= frame <= b[0]:
            t = (frame-a[0]) / (b[0]-a[0])
            return tuple((1-t)*p + t*q for p, q in zip(a, b))
    raise AssertionError(frame)


canvas = (640, 360)
straight = [(1, 0, 2, 10, 20), (3, 4, 2, 12, 20), (8, 14, 2, 17, 20)]
assert framing.simplify_box_keys(straight, tolerance_px=0) == [straight[0], straight[-1]]
assert framing.simplify_box_keys(iter(())) == []
assert framing.simplify_box_keys(straight[:1]) == straight[:1]
# A stationary origin can conceal large motion of the lower-right corner.
pulse = [(1, 0, 0, 10, 10), (3, 0, 0, 11, 11), (8, 0, 0, 10, 10)]
assert framing.simplify_box_keys(pulse, tolerance_px=1.4) == pulse
assert framing.simplify_box_keys(pulse, tolerance_px=1.42) == [pulse[0], pulse[-1]]
for samples, tol in [(straight[::-1], .5), (straight, float('nan')), ([(1, 0, 0, 0, 1)], .5)]:
    try:
        framing.simplify_box_keys(samples, tolerance_px=tol)
    except ValueError:
        continue
    raise AssertionError((samples, tol))

first = {'frame': 1, 'rect': (0, 0, 640, 360)}
for w, h in [(1920, 640), (640, 1920)]:
    framing.focus_keys((w, h), [dict(first, slot=(w*.07, h*.07, w*.93, h*.93))])
    for slot in [(0, 0, w+.001, h), (0, 0, w, h+.001)]:
        try:
            framing.focus_keys((w, h), [dict(first, slot=slot)])
        except ValueError:
            continue
        raise AssertionError(slot)
last = {'frame': 61, 'rect': (1280, 0, 640, 360)}
dense = framing.focus_keys(canvas, [first, last], tolerance_px=0)
mid = dense[30]
assert math.isclose(mid[3], 640 / math.hypot(640, 1280))
assert math.dist(project(canvas, mid, (960, 180)), (320, 180)) < 1e-9
direct = framing.focus_keys(canvas, [first, last], pullback=0, tolerance_px=0)
assert all(abs(key[3]-1) < 1e-12 for key in direct)
assert framing.focus_keys(canvas, [first, dict(first, frame=61)]) == [(1, 0, 0, 1), (61, 0, 0, 1)]
zoom = framing.focus_keys(canvas, [first, {'frame': 61, 'rect': (240, 135, 160, 90)}], tolerance_px=0)
assert abs(zoom[30][3]-2) < 1e-12
for args in [([], {}), ([first, first], {}), ([dict(first, rect=(0, 0, -1, 1))], {}),
             ([dict(first, slot=(400, 0, 300, 300))], {}), ([first], {'pullback': float('nan')}),
             ([first], {'tolerance_px': -1})]:
    try:
        framing.focus_keys(canvas, args[0], **args[1])
    except ValueError:
        continue
    raise AssertionError(args)

rng = random.Random(43)
worst = 0
for canvas in [(640, 360), (360, 640), (500, 500)]:
    w, h = canvas
    for _ in range(10):
        cues = [{'frame': f, 'rect': (rng.uniform(-2000, 2000), rng.uniform(-800, 800),
                                      rng.uniform(60, 500), rng.uniform(20, 300)),
                 'slot': (w/8, h/6, w/2, h/2)} for f in [-12, 20, 71]]
        sparse = framing.focus_keys(canvas, cues, tolerance_px=.6)
        dense = framing.focus_keys(canvas, cues, tolerance_px=0)
        for cue in cues:
            key = next(k for k in sparse if k[0] == cue['frame'])
            x, y, rw, rh = cue['rect']
            sx, sy, sw, sh = cue['slot']
            assert math.dist(project(canvas, key, (x+rw/2, y+rh/2)), (sx+sw/2, sy+sh/2)) < 1e-8
            assert math.isclose(max(rw*key[3]/sw, rh*key[3]/sh), 1)
        for key in dense:
            f, px, py, z = key
            approx = at(sparse, f)
            for x in [0, w]:
                for y in [0, h]:
                    world = (w/2 + (x-w/2+px)/z, h/2 + (y-h/2+py)/z)
                    worst = max(worst, math.dist(project(canvas, approx, world), (x, y)))
assert worst <= .6000001, worst
print(f'30 seeded multi-shot cases: maximum visible-corner error {worst:.6f} px (budget 0.6)')

canvas = (320, 180)
scene = core.new_scene('Framing', 1, 41, *canvas)
rect = (450, -20, 80, 40)
slot = (14, 20, 120, 80)
box = core.color_layer('Target', rect, '#ffffff')
keys = framing.focus_keys(canvas, [dict(first, rect=(0, 0, *canvas)), dict(frame=41, rect=rect, slot=slot)])
anim.parallax([(box, 1)], keys)
scene.frame_set(41)
centre = box.obj.matrix_world @ Vector((0, 0, 0))
assert math.dist((centre.x/core.S, -centre.y/core.S), (74, 60)) < .001
png, = core.render(scene, [41], Path(__file__).resolve().parent/'out')
import numpy as np
ys, xs = np.where(core.pixels(png)[:, :, 0] > 128)
bounds = (xs.min(), ys.min(), xs.max()+1, ys.max()+1)
assert bounds == (14, 30, 134, 90), bounds
print(f'Blender rendered subject bounds {bounds}, requested slot {slot}')

# ---- editorial_motion.reveal_word direction / curve and plan(palette=...)
import json
import numpy as np
pack_root_ = Path(__file__).resolve().parents[2] / 'packs' / 'editorial-motion'
sys.path.insert(0, str(pack_root_))
import editorial_motion
rw_scene = core.new_scene('RevealWord', 1, 5, 240, 120)
core.color_layer('RWbg', (0, 0, 240, 120), '#000000', z=0)
RW = (40, 30, 160, 60)
lit = {}
for dr in editorial_motion.DIRECTIONS:
    rw_scene = core.new_scene('RevealWord_' + dr, 1, 5, 240, 120)
    core.color_layer('RWbg', (0, 0, 240, 120), '#000000', z=0)
    word = core.color_layer('word', RW, '#ffffff', z=2)
    editorial_motion.reveal_word(word, RW, 1, 5, direction=dr, curve='linear')
    got = {f: core.pixels(p)[..., 0].astype(float) for f, p in zip((3, 5), core.render(rw_scene, [3, 5], Path(__file__).resolve().parent / 'out' / ('rw_' + dr)))}
    mid, end = got[3], got[5]
    box = mid[30:90, 40:200]
    cols, rows = (box > 128).sum(axis=0), (box > 128).sum(axis=1)
    full = (end[30:90, 40:200] > 128).all()
    if dr == 'left-to-right':
        ok = cols[:70].min() == 60 and cols[95:].max() == 0 and abs(int((cols > 0).sum()) - 80) <= 3
    elif dr == 'right-to-left':
        ok = cols[-70:].min() == 60 and cols[:65].max() == 0 and abs(int((cols > 0).sum()) - 80) <= 3
    elif dr == 'top-to-bottom':
        ok = rows[:25].min() == 160 and rows[35:].max() == 0 and abs(int((rows > 0).sum()) - 30) <= 3
    else:
        ok = rows[-25:].min() == 160 and rows[:25].max() == 0 and abs(int((rows > 0).sum()) - 30) <= 3
    assert ok and full, (dr, int((cols > 0).sum()), int((rows > 0).sum()), full)
    lit[dr] = (int((cols > 0).sum()), int((rows > 0).sum()))
print(f'reveal_word direction: the four wipes grow from the named edge to the full box at the last frame, half way at the middle with curve=linear {lit}')
rw_scene = core.new_scene('RevealWordEase', 1, 5, 240, 120)
core.color_layer('RWbg', (0, 0, 240, 120), '#000000', z=0)
word = core.color_layer('word', RW, '#ffffff', z=2)
editorial_motion.reveal_word(word, RW, 1, 5)
ease = core.pixels(core.render(rw_scene, [3], Path(__file__).resolve().parent / 'out' / 'rw_default')[0])[..., 0]
assert (ease[30:90, 40:200] > 128).any(axis=0).sum() > 85, 'default curve ease-out is further than half at the middle frame'
print('reveal_word default: left-to-right, ease-out (past half way at the middle frame)')
try:
    editorial_motion.reveal_word(word, RW, 1, 5, direction='diagonal')
    raise AssertionError('bad direction must raise')
except ValueError:
    pass
catalog_ = json.loads((pack_root_ / 'editorial_motion/techniques.json').read_text(encoding='utf8'))
study_ = json.loads((pack_root_ / 'editorial_motion/all-these-nights.json').read_text(encoding='utf8'))
from blender2dkits import techniques as techniques_
base_rows = techniques_.plan(catalog_, study_)
pal_rows = editorial_motion.plan(catalog_, study_, palette={'accent': '#ff4d2e', 'ground': '#101418', 'shadow': '#8a8f98'})
assert [r['step'] for r in base_rows] == [r['step'] for r in pal_rows]
inks = [(b['parameters'].get('ink'), p['parameters'].get('ink')) for b, p in zip(base_rows, pal_rows) if 'ink' in b['parameters']]
assert any(b != p for b, p in inks), inks
assert all(p == {'orange': '#ff4d2e', 'red': '#ff4d2e', 'gray': '#8a8f98', 'dark': '#101418', 'black': '#101418', 'near black': '#101418'}.get(b, b) for b, p in inks if isinstance(b, str) and '/' not in b), inks
assert ('yellow/black/blue', ['yellow', '#101418', 'blue']) in inks or not any('/' in b for b, _ in inks), 'a composite label maps part by part (unmapped parts stay)'
assert editorial_motion.plan(catalog_, study_) == base_rows
assert editorial_motion.resolve_ink('orange', {'orange': '#abcdef', 'accent': '#111111'}) == '#abcdef'
assert editorial_motion.resolve_ink('yellow/black/blue', {'highlight': 'Y', 'ground': 'K', 'secondary': 'B'}) == ['Y', 'K', 'B']
assert editorial_motion.resolve_ink('inherit', {'accent': 'x'}) == 'inherit'
try:
    editorial_motion.resolve_ink('orange', {}, strict=True)
    raise AssertionError('strict resolve with an empty palette must raise')
except KeyError:
    pass
print(f'editorial_motion.plan(palette=...) maps the source ink labels to the caller palette: {inks[:3]} ...')
