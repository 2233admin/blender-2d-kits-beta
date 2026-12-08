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

if sys.argv[1:2] == ['--plain-value']:
    # curves.value / remap / ramp / optical_zoom with no bpy at all.
    assert 'bpy' not in sys.modules
    sys.modules['bpy'] = None
    import numpy as np

    def ok(cond, message):
        print(('PASS ' if cond else 'FAIL ') + message, flush=True)
        if not cond:
            raise AssertionError(message)

    every = [*curves.PRESETS, *curves._NATIVE, 'linear', 'ease', 'ease-in', 'ease-out', 'ease-in-out', 'easeOutCubic',
             (.2, 1.4, .3, 1), 'cubic-bezier(.3,0,.1,1)', ('elastic-out', {'amplitude': 1.2, 'period': 6}),
             {'name': 'back-out', 'back': 2.2}]
    ts = np.linspace(0, 1, 41)
    worst = 0.
    for name in every:
        scalar = np.array([curves.value(name, float(t)) for t in ts])
        array = curves.value(name, ts)
        worst = max(worst, float(np.abs(scalar - array).max()))
        ok(curves.value(name, 0) == 0.0 and curves.value(name, 1) == 1.0 and array[0] == 0.0 and array[-1] == 1.0,
           f'value({name!r}) hits 0 and 1 at the ends')
    ok(worst < 1e-9, f'scalar and array paths agree on {len(every)} curves, max {worst:.2e}')
    ok(curves.value('linear', .3) == .3 and curves.value('ease-out-cubic', 2) == 1.0 and curves.value('pop', -1) == 0.0,
       'value clips t to 0..1')
    ok(curves.value('ease-out-cubic', np.full((2, 3), .5)).shape == (2, 3), 'array shape is kept')
    for bad in ('no-such-curve', (0, 0, 1), 'cubic-bezier(2,0,1,1)'):
        try:
            curves.value(bad, .5)
        except ValueError:
            continue
        raise AssertionError(f'{bad!r} accepted')
    # Cinema curves: speed peak position and size, measured on 1001 samples.
    for name in ('cinema', 'cinema-push', 'cinema-long'):
        speed = np.array(curves.speed_profile(name, 1001))
        peak = int(speed.argmax()) / 1000
        ok(.30 <= peak <= .44 and speed[0] < .01 and speed[-1] < .2,
           f'{name}: speed peak {speed.max():.2f}x mean at t={peak:.3f}, start speed {speed[0]:.3f}, end speed {speed[-1]:.3f}')
    # remap
    ok(curves.remap(5, 10, 28) == 0.0 and curves.remap(40, 10, 28) == 1.0
       and abs(curves.remap(19, 10, 28, 'linear') - .5) < 1e-12, 'remap holds before and after, linear midpoint')
    arr = curves.remap(np.arange(8, 32, 4), 10, 28, 'ease-out-expo', 0, 100)
    ok(arr[0] == 0 and arr[-1] == 100 and np.all(np.diff(arr) >= 0), 'remap on an array, scaled to 0..100')
    ok(abs(curves.remap(30, 10, 28, 'linear', clamp=False) - 20 / 18) < 1e-9
       and abs(curves.remap(10, 10, 28, 'linear', 5, 7) - 5) < 1e-12, 'remap clamp=False extends the end speed')
    ok(abs(curves.remap(34, 10, 28, 'ease-out-expo', clamp=False) - 1) < .01, 'remap clamp=False after a soft landing holds still')
    # ramp: fast in, slow show, fast out
    r = curves.ramp([(1, 6, 'ease-out-expo'), (3, 1, 'linear'), (1, 3, 'ease-in-cubic')])
    ok([round(k[0], 9) for k in r.knots] == [0, .2, .8, 1] and [round(k[1], 9) for k in r.knots] == [0, .6, .7, 1],
       'ramp knots from shares')
    ok(abs(r(0.2) - .6) < 1e-12 and abs(r(.8) - .7) < 1e-12 and r(0) == 0 and r(1) == 1, 'ramp passes through its knots')
    t = np.linspace(0, 1, 11)
    ok(np.allclose(r(t), [r(float(x)) for x in t], atol=1e-12) and np.all(np.diff(r(t)) >= 0), 'ramp scalar = array, monotonic')
    speed = np.array(r.speed(1001))
    ok(speed[200:800].max() < .6 and speed[:200].max() > 3 and speed[800:].max() > 3,
       f'ramp speed: show section {speed[200:800].max():.2f}x, entry peak {speed[:200].max():.2f}x, exit peak {speed[800:].max():.2f}x')
    keys, per = r.keys(1, 121, 0, 500)
    ok(keys == [(1.0, 0.0), (25.0, 300.0), (97.0, 350.0), (121.0, 500.0)] and per == ['ease-out-expo', 'linear', 'ease-in-cubic'],
       'ramp.keys gives knot frames, values and per-segment curves')
    for bad in ([], [(0, 1)], [(1, 0), (1, 0)], [(1,)]):
        try:
            curves.ramp(bad)
        except ValueError:
            continue
        raise AssertionError(f'ramp({bad!r}) accepted')
    # optical zoom: 1/lens follows the curve, lens does not
    zoom = curves.optical_zoom([(1, 24), (61, 50)], 'cinema', step=1)
    ok(len(zoom) == 61 and zoom[0] == (1.0, 24.0) and abs(zoom[-1][1] - 50) < 1e-9, 'optical_zoom 61 keys, both ends exact')
    err = max(abs(1 / l - (1 / 24 + (1 / 50 - 1 / 24) * curves.value('cinema', (f - 1) / 60))) for f, l in zoom)
    ok(err < 1e-12, f'optical_zoom: 1/lens equals the curve, max {err:.2e}')
    mid = dict(zoom)[31.0]
    ok(abs(mid - (24 + 26 * curves.value('cinema', .5))) > .5, f'optical_zoom differs from a direct lens interpolation ({mid:.2f} mm at mid)')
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

# curves.value against Blender's own F-curve evaluation on a two-key, 30-frame, unit-change segment (object location,
# which has no soft minimum; empty_display_size clamps its keys at 0.0001).
vobj = bpy.data.objects.new('Value test', None)
bpy.context.scene.collection.objects.link(vobj)


def blender_error(spec, n=120):
    anim.ease(vobj, 'location', [(1, (0., 0, 0)), (31, (1., 0, 0))], spec)
    f = next(fc for fc in anim._fcurves(vobj.animation_data.action) if fc.data_path == 'location' and fc.array_index == 0)
    return max(abs(curves.value(spec, i / n) - f.evaluate(1 + 30 * i / n)) for i in range(n + 1))


bezier_cases = [*curves.PRESETS, 'ease', 'ease-in', 'ease-out', 'ease-in-out', 'easeOutCubic', (.2, 1.4, .3, 1),
                'cubic-bezier(.3,0,.1,1)']
native_cases = [*curves._NATIVE, ('back-in-out', {'back': 3.2}), ('elastic-out', {'amplitude': 1.4, 'period': 6.5})]
bezier_errors = {str(c): blender_error(c) for c in bezier_cases}
native_errors = {str(c): blender_error(c) for c in native_cases}
worst_b, worst_n = max(bezier_errors, key=bezier_errors.get), max(native_errors, key=native_errors.get)
check(bezier_errors[worst_b] < 1e-4,
      f'curves.value vs Blender F-curve, {len(bezier_cases)} Bezier curves incl. cinema: max error {bezier_errors[worst_b]:.3g} ({worst_b})')
check(native_errors[worst_n] < 2e-5,
      f'curves.value vs Blender F-curve, {len(native_cases)} native curves: max error {native_errors[worst_n]:.3g} ({worst_n})')

# A ramp written as keys reproduces the ramp function in Blender.
r = curves.ramp([(1, 6, 'ease-out-expo'), (3, 1, 'linear'), (1, 3, 'ease-in-cubic')])
keys, per = r.keys(1, 121, 0, 500)
vobj = bpy.data.objects.new('Ramp test', None)
bpy.context.scene.collection.objects.link(vobj)
anim.ease(vobj, 'location', [(fr, (v, 0, 0)) for fr, v in keys], per)
f = next(fc for fc in anim._fcurves(vobj.animation_data.action) if fc.data_path == 'location' and fc.array_index == 0)
error = max(abs(500 * r((fr - 1) / 120) - f.evaluate(fr)) for fr in range(1, 122))
check(error < .01, f'ramp as keyframes vs ramp function over 121 frames: max error {error:.3g} (range 500)')

# value / remap / ramp / optical_zoom need no bpy.
result = subprocess.run([python_exe(), str(Path(__file__).resolve()), '--plain-value'], capture_output=True, text=True, timeout=60)
print(result.stdout, end='')
check(result.returncode == 0, 'curves.value, remap, ramp and optical_zoom run in plain Python (bpy blocked)'
      + (result.stderr[-400:] if result.returncode else ''))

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
