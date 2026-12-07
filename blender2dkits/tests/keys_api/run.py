"""blender2dkits key-function convention test (CONTRACT.md "Keyframe functions").

Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/keys_api/run.py
No scene render is needed for most checks: they compare fcurves (value, interpolation, handles) of the old and the new call
form on twin layers, check the written easing against the CSS formula of `anim`, and check `readback.describe` curves. One
section renders (core.key_offset vs core.key_position pixels).
For every key function: old form == new form, `curve=` writes the CSS easing (and `k2d_anim_curves`), the default is a hard cut,
`curve=` together with `interpolation=` raises, an ambiguous call raises, the key_position warning fires only on a rigged layer.
"""
import json
import math
import os
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("BL_LAB_ROOT", HERE.parents[2]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import anim, core, mask, readback, shape

FAIL = []
N = [0]


def check(ok, msg):
    N[0] += 1
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    except Exception as e:           # noqa: BLE001
        print('   wrong exception:', type(e).__name__, e)
        return False
    return False


def idblocks(layer):
    o = layer.obj if hasattr(layer, 'obj') else layer
    out = [o]
    if o.type == 'MESH' and o.data.materials and o.data.materials[0]:
        out.append(o.data.materials[0].node_tree)
    return out


def snap(layer, extra=()):
    """Everything keyed on a layer: {(idkind, data_path, index): [(frame, value, interp, hl, hr)]} + stored curves."""
    out = {}
    for i, idb in enumerate(idblocks(layer) + list(extra)):
        ad = getattr(idb, 'animation_data', None)
        if ad and ad.action:
            for fc in anim._fcurves(ad.action):
                out[(i, fc.data_path, fc.array_index)] = [
                    (round(k.co[0], 5), round(k.co[1], 5), k.interpolation, tuple(round(v, 5) for v in k.handle_left),
                     tuple(round(v, 5) for v in k.handle_right)) for k in fc.keyframe_points]
        out[(i, 'curves')] = json.loads(idb.get('k2d_anim_curves', '{}')) if hasattr(idb, 'get') else {}
    return out


def fcs(idb, path):
    return sorted([fc for fc in anim._fcurves(idb.animation_data.action) if fc.data_path == path], key=lambda f: f.array_index)


def same(a, b, msg):
    check(a == b, msg)
    if a != b:
        for k in sorted(set(a) | set(b), key=str):
            if a.get(k) != b.get(k):
                print('   differs:', k, a.get(k), '|', b.get(k))
                break


def ease_ok(fc, f0, f1, curve, msg, tol=1e-4, scalar_range=None):
    """fc follows v0 + (v1-v0) * css(curve, t) on f0..f1."""
    v0, v1 = fc.evaluate(f0), fc.evaluate(f1)
    worst = 0.0
    for f in range(int(f0), int(f1) + 1):
        t = (f - f0) / (f1 - f0)
        exp = v0 + (v1 - v0) * anim.cubic_bezier_value(curve, t)
        worst = max(worst, abs(fc.evaluate(f) - exp))
    check(worst <= tol * max(1.0, abs(v1 - v0)), f'{msg}: max |fcurve - css| = {worst:.2e}')


def hard(fc, f0, msg):
    mid = fc.evaluate(f0 + 3)
    check(abs(mid - fc.evaluate(f0)) < 1e-6 and all(k.interpolation == 'CONSTANT' for k in fc.keyframe_points), f'{msg}: hard cut by default')


CURVES = ['ease-in-out', (0.2, 0.9, 0.7, 0.1), 'cubic-bezier(0.1,0.8,0.3,1)', 'step', 'linear']

sc = core.new_scene('keys_api', 1, 40, 640, 360)


def twin(name, rect=(40, 40, 100, 60)):
    return core.color_layer(name, rect, '#ff0000', z=1)


# ------------------------------------------------------------------ core.key_opacity (layer + group)
print('--- key_opacity')
a, b = twin('op_a'), twin('op_b')
core.key_opacity(a, 0.2, 1)
core.key_opacity(a, 1.0, 11)
core.key_opacity(b, 0.2, 1, interpolation=None)
core.key_opacity(b, 1.0, 11, curve=None)
same(snap(a), snap(b), 'key_opacity: default and explicit None are the same hard-cut fcurves')
hard(fcs(a.opacity_socket.id_data, a.opacity_socket.path_from_id('default_value'))[0], 1, 'key_opacity')
a2 = twin('op_a2')
core.key_opacity(a2, 0.0, 1, interpolation='LINEAR')
core.key_opacity(a2, 1.0, 11, interpolation='LINEAR')
fc = fcs(a2.opacity_socket.id_data, a2.opacity_socket.path_from_id('default_value'))[0]
check(all(k.interpolation == 'LINEAR' for k in fc.keyframe_points) and abs(fc.evaluate(6) - 0.5) < 1e-6, 'key_opacity: interpolation=LINEAR still works')
for i, cv in enumerate(CURVES):
    L = twin(f'op_c{i}')
    core.key_opacity(L, 0.0, 1, curve=cv)
    core.key_opacity(L, 1.0, 11)
    path = L.opacity_socket.path_from_id('default_value')
    fcv = fcs(L.opacity_socket.id_data, path)[0]
    ease_ok(fcv, 1, 11, cv, f'key_opacity curve={cv}')
    # same as the anim.ease path
    M = twin(f'op_e{i}')
    anim.ease(M.opacity_socket, 'default_value', [(1, 0.0), (11, 1.0)], cv)
    def first_seg(sn):
        return {k: [v[0][:2] + v[0][2:3] + v[0][4:] if v else v] + [v[-1][:2]] for k, v in sn.items() if k[1] != 'curves'}
    same(first_seg(snap(L)), first_seg(snap(M)), f'key_opacity curve={cv} == anim.ease (first key, last key value)')
check(raises(ValueError, core.key_opacity, a, 0.5, 20, interpolation='LINEAR', curve='ease'), 'key_opacity: curve + interpolation raises')
check(raises(ValueError, core.key_opacity, a, 0.5, 20, interpolation='CONSTANT', curve='ease'), 'key_opacity: curve + explicit CONSTANT raises')
check(raises(ValueError, core.key_opacity, a, 0.5, 20, curve='no-such'), 'key_opacity: unknown curve name raises')
# re-keying a curve frame without curve forgets the stale easing
L = twin('op_re')
core.key_opacity(L, 0.0, 1, curve='ease-in-out')
core.key_opacity(L, 1.0, 11)
core.key_opacity(L, 0.5, 1)
st = snap(L)[(1, 'curves')]
check(all('1' not in v for v in st.values()), 'key_opacity: hard re-key of a frame drops its stored curve')

g_m = twin('gm')
G = core.group('G', [g_m])
core.key_opacity(G, 0.0, 1, curve='ease-out')
core.key_opacity(G, 1.0, 11)
fcg = fcs(G.obj, '["k2d_opacity"]')[0]
ease_ok(fcg, 1, 11, 'ease-out', 'key_opacity(group) curve')
G2 = core.group('G2', [twin('gm2')])
core.key_opacity(G2, 0.0, 1)
core.key_opacity(G2, 1.0, 11)
hard(fcs(G2.obj, '["k2d_opacity"]')[0], 1, 'key_opacity(group)')
check(raises(ValueError, core.key_opacity, G2, 0.5, 20, interpolation='LINEAR', curve='ease'), 'key_opacity(group): both raises')

# ------------------------------------------------------------------ core.key_blur
print('--- key_blur')
L = twin('bl')
core.key_blur(L, 0.0, 1, curve='ease-in')
core.key_blur(L, 8.0, 11)
ease_ok(fcs(L.obj, '["k2d_blur_sigma"]')[0], 1, 11, 'ease-in', 'key_blur curve')
L2 = twin('bl2')
core.key_blur(L2, 0.0, 1)
core.key_blur(L2, 8.0, 11)
hard(fcs(L2.obj, '["k2d_blur_sigma"]')[0], 1, 'key_blur')
L3 = twin('bl3')
core.key_blur(L3, 0.0, 1, 'LINEAR')
core.key_blur(L3, 8.0, 11, 'LINEAR')
check(abs(fcs(L3.obj, '["k2d_blur_sigma"]')[0].evaluate(6) - 4.0) < 1e-6, 'key_blur: positional interpolation (old call) still works')
check(raises(ValueError, core.key_blur, L2, 1.0, 20, 'LINEAR', 'ease'), 'key_blur: both raises')
row = next(r for r in readback.describe(sc) if r['name'] == 'bl')
kb = row.get('blur')
curves = (kb or {}).get('curves') if isinstance(kb, dict) else None
check(curves is not None and curves[0] != 'step', f'key_blur: readback.describe reports the curve {curves}')

# ------------------------------------------------------------------ core.key (generic) + key_table
print('--- key / key_table')
L = twin('gen')
core.key(L.obj, 'location', (1.0, 2.0, 0.0), 1, curve='ease-out')
core.key(L.obj, 'location', (3.0, 2.0, 0.0), 11)
ease_ok(fcs(L.obj, 'location')[0], 1, 11, 'ease-out', 'core.key(location, curve=) array prop')
check(raises(ValueError, core.key, L.obj, 'location', (0, 0, 0), 20, 'LINEAR', 'ease'), 'core.key: both raises')
t1, t2 = twin('tb1'), twin('tb2')
core.key_table(t1, 'opacity', {1: 0.0, 11: 1.0, 21: 0.0})
core.key_table(t2, 'opacity', {1: 0.0, 11: 1.0, 21: 0.0}, interpolation=None, curve=None)
same(snap(t1), snap(t2), 'key_table: default == explicit None')
t3 = twin('tb3')
core.key_table(t3, 'opacity', {1: 0.0, 11: 1.0, 21: 0.0}, curve='ease-in-out')
p3 = t3.opacity_socket.path_from_id('default_value')
f3 = fcs(t3.opacity_socket.id_data, p3)[0]
ease_ok(f3, 1, 11, 'ease-in-out', 'key_table curve segment 1')
ease_ok(f3, 11, 21, 'ease-in-out', 'key_table curve segment 2')
t4 = twin('tb4')
core.key_table(t4, 'position', {1: (10, 10), 11: (110, 60)}, curve='ease-out')
ease_ok(fcs(t4.obj, 'location')[0], 1, 11, 'ease-out', 'key_table position curve (x)')
t5 = twin('tb5')
core.key_table(t5, 'blur', {1: 0.0, 11: 6.0}, curve='ease')
ease_ok(fcs(t5.obj, '["k2d_blur_sigma"]')[0], 1, 11, 'ease', 'key_table blur curve')
check(raises(ValueError, core.key_table, t5, 'blur', {1: 0.0}, 'LINEAR', 'ease'), 'key_table: both raises')

# ------------------------------------------------------------------ core.key_position / key_offset + warning
print('--- key_position / key_offset')
core._WARNED.clear()
P = twin('pos')
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    core.key_position(P, 40, 40, 1, curve='ease-in-out')
    core.key_position(P, 140, 90, 11)
check(not [x for x in w if 'key_position' in str(x.message)], 'key_position: no warning on a plain layer')
ease_ok(fcs(P.obj, 'location')[0], 1, 11, 'ease-in-out', 'key_position curve (x)')
ease_ok(fcs(P.obj, 'location')[1], 1, 11, 'ease-in-out', 'key_position curve (y)')
P2 = twin('pos2')
core.key_position(P2, 40, 40, 1)
core.key_position(P2, 140, 90, 11)
hard(fcs(P2.obj, 'location')[0], 1, 'key_position')
check(raises(ValueError, core.key_position, P2, 1, 1, 20, 'LINEAR', 'ease'), 'key_position: both raises')
# key_offset == key_position for the same screen place (rect layer: top-left x0,y0 + dx,dy)
O = twin('off')
core.key_offset(O, 0, 0, 1, curve='ease-in-out')
core.key_offset(O, 100, 50, 11)
same({k: v for k, v in snap(O).items() if k[1] != 'curves' and k[1] != 'k2d_rest'},
     {k: v for k, v in snap(P).items() if k[1] != 'curves'}, 'key_offset(0,0)/(100,50) == key_position(40,40)/(140,90) fcurves')
check(raises(ValueError, core.key_offset, O, 1, 1, 20, 'LINEAR', 'ease'), 'key_offset: both raises')
# poly layer / group: offset semantics equal key_position
Q1 = core.poly_layer('pq1', [(20, 20), (80, 20), (50, 70)], '#00ff00', z=1)
Q2 = core.poly_layer('pq2', [(20, 20), (80, 20), (50, 70)], '#00ff00', z=1)
core.key_position(Q1, 5, 7, 1)
core.key_offset(Q2, 5, 7, 1)
same(snap(Q1), snap(Q2), 'poly layer: key_offset == key_position')
# a layer keyed raw first has no known authored position
R = twin('raw')
core.key(R.obj, 'location', (1.0, 1.0, 0.0), 1)
check(raises(ValueError, core.key_offset, R, 1, 1, 5), 'key_offset: location keyed by other means first -> clear error')

# warning on a rigged layer, once per session, not on plain layers
core._WARNED.clear()
RL = twin('rig1')
anim.key_rotation(RL, 0, 1)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    core.key_offset(RL, 5, 5, 1)
check(not w, 'key_offset on a rigged layer: no warning')
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    core.key_position(RL, 5, 5, 1)
    core.key_position(RL, 6, 6, 2)
kw = [x for x in w if 'anim.key_position' in str(x.message)]
check(len(kw) == 1, f'key_position on a rigged layer warns once per session ({len(kw)} warning(s) for 2 calls)')
core._WARNED.clear()
RS = twin('rot1')
RS.obj.rotation_euler = (0, 0, 0.3)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    core.key_position(RS, 5, 5, 1)
check(len([x for x in w if 'anim.key_position' in str(x.message)]) == 1, 'key_position warns on a layer with its own rotation')
core._WARNED.clear()
PL = twin('plain1')
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    core.key_position(PL, 5, 5, 1)
    core.key_table(PL, 'position', {2: (1, 1)})
check(not w, 'key_position / key_table(position) on a plain layer: silent')
# pixel / matrix unchanged: anim.key_position unaffected by the warning machinery
core._WARNED.clear()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    AL = twin('animpos')
    anim.key_position(AL, 100, 100, 1)
check(not w, 'anim.key_position never warns')

# ------------------------------------------------------------------ ring / line
print('--- key_ring / key_line')
r1 = core.ring_layer('ring1', 200, 200, 50, 6, '#ffffff', z=1)
r2 = core.ring_layer('ring2', 200, 200, 50, 6, '#ffffff', z=1)
core.key_ring(r1, 1, cx=200, r=50, width=6, opacity=1.0)
core.key_ring(r1, 11, cx=300, r=80, width=2, opacity=0.5)
core.key_ring(r2, cx=200, r=50, width=6, opacity=1.0, frame=1)
core.key_ring(r2, opacity=0.5, width=2, r=80, cx=300, frame=11)
same(snap(r1), snap(r2), 'key_ring: legacy (L, frame, ...) == convention (L, ..., frame=)')
r3 = core.ring_layer('ring3', 200, 200, 50, 6, '#ffffff', z=1)
core.key_ring(r3, r=50, opacity=1.0, frame=1, curve='ease-in-out')
core.key_ring(r3, r=80, opacity=0.5, frame=11)
node = r3.stroke
pth = node.inputs['R'].path_from_id('default_value')
ease_ok(fcs(node.id_data, pth)[0], 1, 11, 'ease-in-out', 'key_ring curve (R)')
ease_ok(fcs(r3.opacity_socket.id_data, r3.opacity_socket.path_from_id('default_value'))[0], 1, 11, 'ease-in-out', 'key_ring curve (opacity)')
hard(fcs(node.id_data, node.inputs['CX'].path_from_id('default_value'))[0], 1, 'key_ring') if fcs(node.id_data, node.inputs['CX'].path_from_id('default_value')) else None
check(raises(ValueError, core.key_ring, r3, r=1, frame=20, interpolation='LINEAR', curve='ease'), 'key_ring: both raises')
check(raises(TypeError, core.key_ring, r3, cx=5), 'key_ring: missing frame raises')
check(raises(TypeError, core.key_ring, r3, (1, 2), cx=5), 'key_ring: a tuple as frame raises')

l1 = core.line_layer('line1', (10, 10), (200, 10), 4, '#ffffff', z=1)
l2 = core.line_layer('line2', (10, 10), (200, 10), 4, '#ffffff', z=1)
core.key_line(l1, 1, p1=(10, 10), p2=(200, 10), width=4)
core.key_line(l1, 11, p1=(50, 50), p2=(300, 80), width=8)
core.key_line(l2, p1=(10, 10), p2=(200, 10), width=4, frame=1)
core.key_line(l2, p2=(300, 80), p1=(50, 50), width=8, frame=11)
same(snap(l1), snap(l2), 'key_line: legacy == convention')
l3 = core.line_layer('line3', (10, 10), (200, 10), 4, '#ffffff', z=1)
core.key_line(l3, width=4, frame=1, curve=(0.2, 0.9, 0.7, 0.1))
core.key_line(l3, width=9, frame=11)
ease_ok(fcs(l3.stroke.id_data, l3.stroke.inputs['Width'].path_from_id('default_value'))[0], 1, 11, (0.2, 0.9, 0.7, 0.1), 'key_line curve (Width)')
check(raises(ValueError, core.key_line, l3, width=1, frame=20, interpolation='LINEAR', curve='ease'), 'key_line: both raises')

# ------------------------------------------------------------------ mask
print('--- mask')
mL = [twin(f'mk{i}', (40, 40, 200, 100)) for i in range(3)]
mh = [mask.add_mask(mL[0], 'rect', rect=(40, 40, 100, 50)), mask.add_mask(mL[1], 'rect', rect=(40, 40, 100, 50)),
      mask.add_mask(mL[2], 'rect', rect=(40, 40, 100, 50))]
mh[0].key('Feather', 0, 1)
mh[0].key('Feather', 20, 11)
mh[1].key('Feather', 0, 1, interpolation=None, curve=None)
mh[1].key('Feather', 20, 11, curve=None)
same(snap(mL[0], [mh[0].node.id_data]), snap(mL[1], [mh[1].node.id_data]), 'Mask.key: default == explicit None')
mh[2].key('Feather', 0, 1, curve='ease-in-out')
mh[2].key('Feather', 20, 11)
pm = mh[2].socket('Feather').path_from_id('default_value')
ease_ok(fcs(mh[2].node.id_data, pm)[0], 1, 11, 'ease-in-out', 'Mask.key curve')
for fn, args in (('key_feather', (3.0, 20)), ('key_opacity', (0.5, 20)), ('key_offset', (3.0, 4.0, 20))):
    check(raises(ValueError, getattr(mh[2], fn), *args, interpolation='LINEAR', curve='ease'), f'Mask.{fn}: both raises')
    check(raises(ValueError, getattr(mh[2], fn), *args, 'CONSTANT', 'ease'), f'Mask.{fn}: both raises (positional)')
mh[2].key_offset(0, 0, 1, curve='ease')
mh[2].key_offset(10, 5, 11)
ease_ok(fcs(mh[2].node.id_data, mh[2].socket('Offset X').path_from_id('default_value'))[0], 1, 11, 'ease', 'Mask.key_offset curve')
mh[2].key_opacity(0.0, 1, curve='ease-out')
mh[2].key_opacity(1.0, 11)
ease_ok(fcs(mh[2].node.id_data, mh[2].socket('Opacity').path_from_id('default_value'))[0], 1, 11, 'ease-out', 'Mask.key_opacity curve')
bars = [twin(f'bw{i}', (0, 0, 300, 100)) for i in range(3)]
bh = [mask.add_mask(b, 'bars', rects=[(10, 10, 40, 40), (100, 10, 40, 40)], window=(0, 0, 300, 100)) for b in bars]
bh[0].key_window(1, x0=0, x1=100)
bh[0].key_window(11, x0=0, x1=300)
bh[1].key_window(x0=0, x1=100, frame=1)
bh[1].key_window(x1=300, x0=0, frame=11)
same(snap(bars[0], [bh[0].node.id_data]), snap(bars[1], [bh[1].node.id_data]), 'Mask.key_window: legacy == convention')
bh[2].key_window(x1=100, frame=1, curve='ease-in-out')
bh[2].key_window(x1=300, frame=11)
ease_ok(fcs(bh[2].node.id_data, bh[2].socket('Win X1').path_from_id('default_value'))[0], 1, 11, 'ease-in-out', 'Mask.key_window curve')
check(raises(TypeError, bh[2].key_window, x0=1), 'Mask.key_window: missing frame raises')
check(raises(ValueError, bh[2].key_window, frame=20, x0=1, interpolation='LINEAR', curve='ease'), 'Mask.key_window: both raises')

# ------------------------------------------------------------------ shape
print('--- shape')
STOPS = [(0, '#ff0000', 1), (1, '#0000ff', 1)]
RC = (0, 0, 200, 120)
s1 = shape.radial_gradient_layer('rg1', RC, STOPS, z=1)
s2 = shape.radial_gradient_layer('rg2', RC, STOPS, z=1)
s3 = shape.radial_gradient_layer('rg3', RC, STOPS, z=1)
s4 = shape.radial_gradient_layer('rg4', RC, STOPS, z=1)
shape.key_radial(s1, 1, center=(50, 50), radius=30)
shape.key_radial(s1, 11, center=(150, 60), radius=(60, 40))
shape.key_radial(s2, (50, 50), 30, 1)
shape.key_radial(s2, (150, 60), (60, 40), 11)
shape.key_radial(s3, center=(50, 50), radius=30, frame=1)
shape.key_radial(s3, frame=11, center=(150, 60), radius=(60, 40))
same(snap(s1), snap(s2), 'key_radial: legacy (L, frame, ...) == convention (L, center, radius, frame)')
same(snap(s1), snap(s3), 'key_radial: legacy == keyword form')
shape.key_radial(s4, (50, 50), 30, 1, 'ease-in-out')
shape.key_radial(s4, (150, 60), (60, 40), 11)
ease_ok(fcs(s4.obj, '["k2d_shape_center"]')[0] if fcs(s4.obj, '["k2d_shape_center"]') else fcs(s4.obj, [p for p in {fc.data_path for fc in anim._fcurves(s4.obj.animation_data.action)}][0])[0],
        1, 11, 'ease-in-out', 'key_radial curve (positional)')
check(raises(TypeError, shape.key_radial, s4, (1, 2), 30), 'key_radial: ambiguous (center, radius) without frame raises')
check(raises(TypeError, shape.key_radial, s4, 5, (1, 2), frame=6), 'key_radial: legacy frame + frame= raises')
check(raises(TypeError, shape.key_radial, s4, center=(1, 2)), 'key_radial: missing frame raises')
check(raises(TypeError, shape.key_radial, s4, 'x', 1, 2), 'key_radial: nonsense first argument raises')
check(raises(TypeError, shape.key_radial, s4, (1, 2), 30, 5, center=(3, 3)), 'key_radial: duplicate center raises')

t1 = shape.radial_gradient_layer('st1', RC, STOPS, z=1)
t2 = shape.radial_gradient_layer('st2', RC, STOPS, z=1)
t3 = shape.radial_gradient_layer('st3', RC, STOPS, z=1)
t4 = shape.radial_gradient_layer('st4', RC, STOPS, z=1)
shape.key_stop(t1, 0, 1, color='#ff00ff', position=0.1)
shape.key_stop(t1, 0, 11, color='#00ffff', position=0.5)
shape.key_stop(t2, 0, '#ff00ff', 1)
shape.key_stop(t2, 0, position=0.1, frame=1)
shape.key_stop(t2, 0, '#00ffff', 11)
shape.key_stop(t2, 0, position=0.5, frame=11)
same(snap(t1), snap(t2), 'key_stop: legacy (L, i, frame, color=) == convention (L, i, color, frame) + keywords')
shape.key_stop(t3, 0, color='#ff00ff', frame=1)
shape.key_stop(t3, 0, color='#00ffff', frame=11)
shape.key_stop(t4, 0, 1, color='#ff00ff')
shape.key_stop(t4, 0, 11, color='#00ffff')
same(snap(t3), snap(t4), 'key_stop: frame= keyword == legacy positional frame')
t5 = shape.radial_gradient_layer('st5', RC, STOPS, z=1)
shape.key_stop(t5, 0, position=0.0, frame=1, curve='ease-out')
shape.key_stop(t5, 0, position=1.0, frame=11)
ease_ok(fcs(t5.obj, [fc.data_path for fc in anim._fcurves(t5.obj.animation_data.action)][0])[0], 1, 11, 'ease-out', 'key_stop curve')
check(raises(ValueError, shape.key_stop, t5, 0, 5, 6), 'key_stop: (frame, number) raises (a stop colour is not a number)')
check(raises(TypeError, shape.key_stop, t5, 0, color='#fff'), 'key_stop: missing frame raises')
check(raises(TypeError, shape.key_stop, t5, 0, 1, frame=2, color='#fff'), 'key_stop: frame twice raises')

PD = 'M10 10 L110 10 L110 70 Z'
pa = shape.path_layer('pa', PD, fill='#ff0000', stroke='#ffffff', stroke_width=2, max_stroke_width=10, z=1)
pb = shape.path_layer('pb', PD, fill='#ff0000', stroke='#ffffff', stroke_width=2, max_stroke_width=10, z=1)
for f_, v_, c_ in ((1, 0.0, 'ease-in-out'), (11, 1.0, None)):
    shape.key_trim(pa, 0, v_, f_, curve=c_)
    shape.key_stroke_width(pa, 2 + 6 * v_, f_, curve=c_)
    shape.key_color(pa, 'fill', '#00ff00' if v_ else '#ff0000', f_, curve=c_)
tp = [fc.data_path for fc in anim._fcurves(pa.obj.animation_data.action)]
check(len(tp) >= 3, f'path layer keys written ({len(tp)} fcurves)')
for pth in sorted(set(tp)):
    ease_ok(fcs(pa.obj, pth)[0], 1, 11, 'ease-in-out', f'shape key {pth} curve', tol=1e-4)
check(raises(TypeError, shape.key_trim, pa, 0, 1, 'x'), 'key_trim: non-number frame raises')
check(raises(ValueError, shape.key_trim, pa, 0, 1, 20, curve='nope'), 'key_trim: unknown curve raises')
hard_ok = all(k.interpolation == 'CONSTANT' for fc in anim._fcurves(pb.obj.animation_data.action) for k in fc.keyframe_points) if (pb.obj.animation_data and pb.obj.animation_data.action) else True
shape.key_trim(pb, 0, 0, 1)
shape.key_trim(pb, 0, 1, 11)
check(all(k.interpolation == 'CONSTANT' for fc in anim._fcurves(pb.obj.animation_data.action) for k in fc.keyframe_points), 'shape.key_trim: hard cut by default')

# ------------------------------------------------------------------ anim.key_*
print('--- anim.key_*')
A1, A2 = twin('an1'), twin('an2')
anim.key_scale(A1, 1, 1, 1, anchor=(90, 70))
anim.key_scale(A1, 2, 2, 11, curve='ease-out')
anim.key_scale(A2, 1, 1, 1, (90, 70), 'linear')
anim.key_scale(A2, 2, 2, 11, curve='ease-out')
emp1, emp2 = bpy.data.objects['an1.xform'], bpy.data.objects['an2.xform']
same(snap(emp1), snap(emp2), 'anim.key_scale: keyword == positional anchor/curve')
anim.key_rotation(A1, 0, 1, curve='ease-in-out')
anim.key_rotation(A1, 90, 11)
ease_ok(fcs(emp1, 'rotation_euler')[2], 1, 11, 'ease-in-out', 'anim.key_rotation curve')
anim.key_position(A1, 90, 70, 1, curve=(0.2, 0.9, 0.7, 0.1))
anim.key_position(A1, 190, 120, 11)
ease_ok(fcs(emp1, 'location')[0], 1, 11, (0.2, 0.9, 0.7, 0.1), 'anim.key_position curve')
check(raises(ValueError, anim.key_position, A1, 1, 1, 20, curve='nope'), 'anim.key_position: unknown curve raises')

# ------------------------------------------------------------------ readback reports every curve written above
print('--- readback')
rows = readback.describe(sc)


def all_curves(o):
    if isinstance(o, dict):
        if 'curves' in o and 'frames' in o:
            yield o['curves']
        for v in o.values():
            yield from all_curves(v)
    elif isinstance(o, list):
        for v in o:
            yield from all_curves(v)


row = next(r for r in rows if r['name'] == 'op_c0')
cs = list(all_curves(row))
check(cs and cs[0] and cs[0][0] not in ('linear', 'step') and 'ease-in-out' in str(cs[0][0]), f'describe reports key_opacity curve: {cs}')
row = next(r for r in rows if r['name'] == 'pos')
cs = list(all_curves(row))
check(cs and 'ease-in-out' in str(cs), f'describe reports key_position curve: {cs}')
row = next(r for r in rows if r['name'] == 'op_a')
cs = list(all_curves(row))
check(cs and 'step' in str(cs[0]), f'describe reports a hard cut as step: {cs}')

# ------------------------------------------------------------------ render: key_offset == key_position pixels
print('--- render')
sc2 = core.new_scene('keys_api_r', 1, 3, 320, 180)
Ra = core.color_layer('ra', (20, 20, 60, 40), '#ff0000', z=1)
Rb = core.color_layer('rb', (20, 20, 60, 40), '#00ff00', z=2, blend='normal', opacity=0.0)
core.key_position(Ra, 20, 20, 1, interpolation='LINEAR')
core.key_position(Ra, 120, 80, 3, interpolation='LINEAR')
core.key_offset(Rb, 0, 0, 1, interpolation='LINEAR')
core.key_offset(Rb, 100, 60, 3, interpolation='LINEAR')
core.key_opacity(Rb, 1.0, 1)
paths = core.render(sc2, [1, 2, 3], HERE / 'out')


def px(path, x, y):
    img = bpy.data.images.load(str(path), check_existing=False)
    w = img.size[0]
    h = img.size[1]
    v = list(img.pixels[((h - 1 - y) * w + x) * 4:((h - 1 - y) * w + x) * 4 + 3])
    bpy.data.images.remove(img)
    return v


c1 = px(paths[0], 40, 40)
c3 = px(paths[2], 140, 100)
check(c1[1] > 0.9 and c3[1] > 0.9, f'render: key_offset layer (green, on top) sits where key_position put the red one: {c1} {c3}')
c2 = px(paths[1], 90, 70)
check(c2[1] > 0.9, f'render: midpoint of the linear offset move {c2}')

print(f'\n{N[0]} checks, {len(FAIL)} failed')
if FAIL:
    print('FAILED:')
    for m in FAIL:
        print('  ', m)
    sys.exit(1)
print('ALL PASS')
