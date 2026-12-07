"""Light Blender 5.3 RNA, evaluation, readback and persistence checks. No rendering."""
import math
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from blender2dkits import curves

if sys.argv[1:2] == ['--plain-preview']:
    # Plain interpreter with NumPy. Also catch accidental bpy use on hosts with bpy installed.
    assert 'bpy' not in sys.modules
    sys.modules['bpy'] = None
    names = ['bounce-out', 'elastic-out', 'back-out', 'cubic-out']
    for name in names:
        assert all(math.isfinite(v) for v in curves.speed_profile(name))
        assert 'Peak speed' in curves.describe(name)
    curves.preview_png(names, sys.argv[2])
    sys.exit(0)

import bpy
from blender2dkits import anim, core, readback
from blender2dkits.tools.run import python_exe


def check(ok, message):
    print(('PASS ' if ok else 'FAIL ') + message, flush=True)
    if not ok:
        raise AssertionError(message)


props = bpy.types.Keyframe.bl_rna.properties
modes = {item.identifier for item in props['interpolation'].enum_items}
directions = {item.identifier for item in props['easing'].enum_items}
check(all(mode in modes and direction in directions for mode, direction in curves._NATIVE.values())
      and all(key in props and props[key].type == 'FLOAT' for key in ('back', 'amplitude', 'period')),
      f'Blender {bpy.app.version_string} Keyframe RNA: {sorted(modes)}, {sorted(directions)}')

for name, fn in [('easeOutCubic', lambda t: 1-(1-t)**3),
                 ('ease-in-quad', lambda t: t*t),
                 ('ease-in-out-sine', lambda t: (1-math.cos(math.pi*t))/2)]:
    error = max(abs(anim.cubic_bezier_value(name, i/100) - fn(i/100)) for i in range(101))
    check(error < .025, f'{name} Bezier vs Penner max deviation {error:.7f}')
check(curves.ae_ease() == curves.PRESETS['easy-ease']
      and curves.ae_ease(50, 25, -20, -40, -20, 15, 30) == (.5, .25, .75, .75),
      'AE Easy Ease and signed speed in units per second')
check('50%' in curves.describe('easy-ease') and max(curves.speed_profile('easy-ease', 101)) > 1.49,
      'Easy Ease peaks halfway through')

obj = bpy.data.objects.new('Curve test', None)
bpy.context.scene.collection.objects.link(obj)
options = {'name': 'elastic-out', 'amplitude': 1.25, 'period': 6}
anim.ease(obj, 'empty_display_size', [(1, 1.), (21, 2.), (41, 3.), (61, 4.)],
          ['easeOutCubic', 'bounce-out', options])


def channel(obj):
    return next(fc for fc in anim._fcurves(obj.animation_data.action) if fc.data_path == "empty_display_size")


def bounce(t):
    if t < 1/2.75:
        return 7.5625*t*t
    if t < 2/2.75:
        return 7.5625*(t-1.5/2.75)**2 + .75
    if t < 2.5/2.75:
        return 7.5625*(t-2.25/2.75)**2 + .9375
    return 7.5625*(t-2.625/2.75)**2 + .984375


fc = channel(obj)
error = max(abs(fc.evaluate(21+i) - (2+bounce(i/20))) for i in (2, 6, 9, 15, 18))
check(error < 2e-5 and len(fc.keyframe_points) == 4, f'native bounce-out max error {error:.7g}')
core.key_table(obj, 'location', {1: (0, 0, 0), 31: (1, 0, 0)}, curve='quad-in')
quad = next(fc for fc in anim._fcurves(obj.animation_data.action) if fc.data_path == 'location' and fc.array_index == 0)
error = max(abs(quad.evaluate(1+i) - (i/30)**2) for i in (2, 6, 9, 15, 18))
check(error < 2e-5 and quad.keyframe_points[0].interpolation == 'QUAD', f'core native quad-in max error {error:.7g}')
expected = ['ease-out-cubic', 'bounce-out', options]
check(readback._keys(obj, [fc])['curves'] == expected, 'preset alias and native options round trip')

# Reuse the unit-change, 30-frame channel. Quarter frames include the elastic
# blend zone at either end and on both sides of the in-out midpoint.
cases = list(curves._NATIVE) + [
    ('back-in-out', {'back': 3.2}),
    ('elastic-out', {'amplitude': 1.4, 'period': 6.5}),
    ('elastic-in', {'amplitude': .45, 'period': 0}),
    ('elastic-in-out', {'amplitude': 0, 'period': 0}),
]
errors = {}
for case in cases:
    curves._apply_native(quad.keyframe_points[0], case)
    quad.update()
    values = curves._samples(case, 121)
    errors[str(case)] = max(abs(value - quad.evaluate(1 + i/4)) for i, value in enumerate(values))
worst = max(errors, key=errors.get)
check(errors[worst] < 2e-6, f'{len(cases)} native curves vs Blender, max error {errors[worst]:.8g} ({worst})')

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    png = curves.preview_png(['pop', 'bounce-out'], path/'curves.png')
    check(png.read_bytes()[:8] == bytes.fromhex('89504e470d0a1a0a'), 'labelled PNG written')
    plain_png = path/'native-plain.png'
    subprocess.run([python_exe(), str(Path(__file__).resolve()), '--plain-preview', str(plain_png)],
                   check=True, timeout=15)
    check(plain_png.read_bytes()[:8] == bytes.fromhex('89504e470d0a1a0a'), 'native preview in plain Python')
    blend = str(path/'curves.blend')
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    bpy.ops.wm.open_mainfile(filepath=blend)
    obj = bpy.data.objects['Curve test']
    del obj[anim._STORE]
    check(readback._keys(obj, [channel(obj)])['curves'] == expected,
          'reopened handles, native keys and parameters round trip without metadata')
