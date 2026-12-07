"""Pixel and persistence checks for stack effects. Run with python tools/run.py tests/stretchfx/run.py."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT.parent))
from blender2dkits import bake, core, fx, readback
from blender2dkits.tools.run import python_exe
from blender2dkits.tools.run_all import hook_command, wait_for_go

OUT = HERE / 'out'
OUT.mkdir(exist_ok=True)
W, H = 64, 32
TABLE = [(2, 4, 12, 6), (2, 8, 8, 24, 16, -3)]
# Sort a sparse row. The two equal-luma pixels carry different alpha to expose unstable ties.
row = np.empty((1, 6, 4), dtype=np.uint8)
row[..., :3] = np.array([160, 250, 80, 40, 80, 90])[:, None]
row[..., 3] = [64, 255, 128, 0, 255, 32]
result = bake.run(fx.pixel_sort(low=.2, high=.7), row / 255)
assert np.array_equal(np.rint(result * 255), row[:, [2, 1, 4, 3, 5, 0]])
print('PASS sparse luma range, stable ties and straight alpha')

sc = core.new_scene('Stretch stack', 1, 3, width=W, height=H)
sc.render.compositor_device = 'CPU'
sc.render.image_settings.color_mode = 'RGBA'
y, x = np.indices((H, W))
# Distinct row values and a permutation in x expose axis flips and incorrect ordering.
gray = (((x * 17 + y) % W) * 3 + y).astype(np.uint8)
source = np.stack([gray, gray, gray, np.full_like(gray, 255)], axis=-1)
layer = core.image_layer('Pattern', array=source, rect=(0, 0, W, H), interpolation="Closest")
sort, tear, smear = fx.add(layer, [
    fx.pixel_sort(), fx.band_tear(frame_table=TABLE), fx.pixel_stretch(jitter=0, stretch=.25)])
sort.key('descending', 0, 1).key('descending', 1, 3)
tear.key('amount', 1, 1).key('amount', 2, 2)
smear.key('progress', 0, 1).key('progress', .5, 3)
actual = [core.pixels(p, alpha=True) for p in core.render(sc, [1, 2, 3], OUT / 'before')]

ordered = np.sort(gray, axis=1)
shifted = ordered.copy()
shifted[4:12] = np.roll(ordered[4:12], 12, axis=1)
shifted[8:16, 8:24] = ordered[8:16, 14:30]
descending = ordered[:, ::-1].astype(float)
stretched = descending.copy()
# A leftward mid-sweep samples halfway between columns 31 and 32 for its 16-pixel trail.
stretched[:, 32:48] = descending[:, 31:33].mean(axis=1, keepdims=True)
for f, (frame, expected) in enumerate(zip(actual, (ordered, shifted, stretched)), 1):
    err = np.max(np.abs(frame[..., :3] - expected[..., None]))
    assert err <= 2 and np.all(frame[..., 3] == 255), f'frame {f}: max RGB error {err}'
    print(f'PASS frame {f}: max RGB error {err}')

sc.frame_set(1)
effects = readback.describe(sc)[0]['effects']
assert [row['id'] for row in effects] == ['pixel_sort', 'band_tear', 'pixel_stretch']
assert effects[1]['params']['frame_table'] == [list(row) for row in TABLE]
for row, key, frames in zip(effects, ('descending', 'amount', 'progress'), ([1, 3], [1, 2], [1, 3])):
    assert row['params'][key]['frames'] == frames
print('PASS readback stack, table and keys')

blend = core.save(OUT / 'stack.blend')
hook = hook_command()
if hook:
    allowed, reason = wait_for_go(hook)
    if not allowed:
        raise RuntimeError(reason)
dest = OUT / 'reopened'
subprocess.run([python_exe(), str(ROOT / 'tools/run.py'), '--blend', blend, str(HERE / 'reopen.py'),
                '--', str(dest)], check=True)
for f, before in enumerate(actual, 1):
    after = core.pixels(dest / f'F{f:04d}.png', alpha=True)
    assert np.array_equal(before, after), f'reopen changed frame {f}'
assert json.loads((dest / 'effects.json').read_text(encoding='utf-8')) == effects
print('PASS fresh Blender reopen: identical pixels and readback')
