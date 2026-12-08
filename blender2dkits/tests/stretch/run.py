"""blender2dkits.stretch test: rebuild reference frames with the blender2dkits.pixel_stretch group (needs the author's private
data, else skipped).

Run:  python blender2dkits/tools/run.py blender2dkits/tests/stretch/run.py 
Writes blender2dkits/tests/stretch/out/F0915.png (+ a .blend); reads pv/ read-only.
The scene is the build_smear.py scene; only the stretch maths (row/clump hash, easing, trail, tap, weight,
gain) is replaced by the group. Cloth lookup tables, paper, logos stay as in the PV port.
Target: MAE <= 0.1 on rows 132..947 (0..255 scale, all channels) against pv/out/op1/F0915.png.
"""
import os
import sys
from pathlib import Path

import numpy as np

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
PVROOT = Path(os.environ.get("BLENDER2DKITS_PV_ROOT") or LAB)  # private PV data (optional): BLENDER2DKITS_PV_ROOT, else next to the package
if not (PVROOT / "pv" / "common" / "late.py").is_file() or not (PVROOT / "pv" / "out" / "op1").is_dir():
    print(f"RESULT: SKIPPED (needs private PV data: {PVROOT / 'pv' / 'common'} and {PVROOT / 'pv' / 'out' / 'op1'})")
    sys.exit(0)
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(PVROOT / "pv" / "common"))
sys.path.insert(0, str(PVROOT / "pv" / "op2"))
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
TARGET = 0.1

import bpy  # noqa: E402
from blender2dkits import stretch  # noqa: E402
from late import *  # noqa: E402,F401,F403
import late  # noqa: E402
from scene import PV  # noqa: E402


def read_png(path):
    """uint8-valued float array (H, W, 3) of the PNG code values, row 0 = top."""
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    a = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, img.channels)[::-1, :, :3]
    bpy.data.images.remove(img)
    return np.rint(a * 255)


def compare(name, mine, ref, rows=(132, 948)):
    a = read_png(mine)[rows[0]:rows[1]]
    b = read_png(ref)[rows[0]:rows[1]]
    d = np.abs(a - b)
    mae = float(d.mean())
    print(f"{name}: MAE={mae:.4f}  max={d.max():.0f}  pixels_differing={(d.max(axis=2) > 0).sum()} "
          f"of {d.shape[0] * d.shape[1]}  per-channel={d.mean(axis=(0, 1)).round(4).tolist()}", flush=True)
    return mae


def build_f0915(clamp_edges):
    s = Stage('blender2dkits_stretch_f0915', 915, 915, ['Print', 'Frame'])
    s.out = OUT
    s.blends = OUT / 'blends'
    p = Paint('PixelStretch via blender2dkits.pixel_stretch')
    uv = p.uv()
    u, v, _ = components(p, uv)

    def mul(a, b): return p.op('MULTIPLY', a, b)
    def add(a, b): return p.op('ADD', a, b)
    def sub(a, b): return p.op('SUBTRACT', a, b)
    st = stretch.stretch_nodes(p.tree, uv, direction=(-1, 0), progress=.488, stretch=.626, jitter=.65,
                               clamp_edges=clamp_edges, width=1920, height=816)
    along, tap, w, gain = st['along'], st['tap'], st['original'], st['gain']
    jitter = .65
    prior = PV / 'out/op1/F0914.png'

    def cloth_sample(uu, offset):
        sx, _ = p.tex(DATA / 'masks/smear-cloth-x.png', uv, interp='Closest')
        sy, _ = p.tex(DATA / 'masks/smear-cloth-y.png', uv, interp='Closest')
        sx = add(sx, mul(sub(mul(uu, W), 989), .014 / W))
        sx = add(sx, offset * .08 / W)
        tuv = vector(p, sx, sub(1, mul(add(132, mul(sy, H)), 1 / 1080)))
        ink, _ = p.tex(prior, tuv)
        gm = p.node('ShaderNodeGamma', 'Deepen cloth')
        put(p.tree, gm.inputs[0], ink); gm.inputs[1].default_value = 2.28
        return gm.outputs[0]

    streak = cloth_sample(tap, 0)
    streak = p.vec('MULTIPLY', streak, vector(p, gain, gain, gain))
    ink = p.mix(streak, cloth_sample(u, 38), w)
    # ---- unchanged from build_smear.py below (paper, cloth tip, overlays) ----
    trans, _ = p.tex(DATA / 'masks/smear-transmission.png', uv)
    paperuv = vector(p, add(.12, mul(u, .05)), add(.49, mul(v, .042)))
    paper, _ = p.tex(prior, paperuv)
    paper = p.mix(rgba('#ffffff'), paper, .25)
    warm, _ = p.tex(prior, vector(p, mul(u, .2), add(.75, mul(v, .10))))
    edge = mul(mul(trans, sub(1, trans)), smooth(p, .52, .9, v))
    paper = p.mix(paper, warm, mul(edge, .38))
    base = p.mix(ink, paper, trans)
    blush, _ = p.tex(prior, vector(p, add(.07, mul(u, .10)), add(.815, mul(v, .035))))
    rr, gg, _ = components(p, blush)
    cast = p.op('MAXIMUM', 0, sub(rr, gg))
    strength = mul(mul(mul(trans, sub(1, trans)), cast), add(.22, mul(1.6, smooth(p, .68, .95, v))))
    base = p.vec('ADD', base, vector(p, mul(strength, .78), mul(strength, -.22), mul(strength, -.28)))
    full_y = add(132, mul(sub(1, v), H))
    wrist_x = add(989, mul(sub(mul(u, W), 1344), .56))
    wrist, _ = p.tex(prior, vector(p, mul(wrist_x, 1 / W), sub(1, mul(full_y, 1 / 1080))))
    tone = p.op('POWER', p.vec('DOT_PRODUCT', wrist, (.2126, .7152, .0722)), 2.28)
    warmgrey = vector(p, mul(1.04, tone), mul(.99, tone), mul(.98, tone))
    window = mul(smooth(p, 864, 867, full_y), smooth(p, 1020, 1610, mul(u, W)))
    base = p.mix(base, warmgrey, mul(window, .85))
    tip, alpha = p.tex(DATA / 'masks/smear-tip-uv.png', uv)
    tx, ty, _ = components(p, tip)
    cloth, _ = p.tex(prior, vector(p, mul(add(780, mul(tx, 600)), 1 / W), sub(1, mul(add(770, mul(ty, 85)), 1 / 1080))))
    s.rect('Row smear', 'Print', 1, p.finish(p.mix(base, cloth, mul(.70, alpha))))
    s.vector('logo915', 'Print', 2)
    s.vector('smearType', 'Print', 3)
    late.lines(s, 915, 'Print', 4)
    late.finish(s, s.comp.layer('Print'))


def build_f1236():
    import stage as op2
    from stage import Shot, Paint as P2, separate, xyz, scalar, data as d2, close_overlay, M
    s = Shot('blender2dkits_stretch_f1236', 1236, 1236, ['Torn paper', 'Left sample', 'Centre sample', 'Right sample', 'Flow', 'Bars', 'Crest', 'Type'])
    s.out = OUT
    s.blends = OUT / 'blends'
    p = P2('Hard strip displacement and translucent ink flows (blender2dkits.stretch.band_tear)')
    scale = d2('strip_scales')
    v = separate(p, p.uv())[1]
    gain = p.op('MULTIPLY', scalar(p, 'strip_gain'), scale['gain'])
    center = xyz(p, *[scalar(p, 'strip_center' + str(k)) for k in range(3)])
    target = xyz(p, *[p.op('MULTIPLY', 2, p.op('SUBTRACT', scalar(p, 'strip_target' + str(k)), .25)) for k in range(3)])
    col = stretch.band_tear(p.tree, p.uv(), M / 'clean_strip_input.png', scalar(p, 'strip_x'), gain, center, target)
    s.rect('Displaced and re-exposed strips', 'Torn paper', 1, p.finish(col))
    s.plate('Flow blend weights', M / 'flow_strength.png', 'Flow', 1)
    layers = ['Left sample', 'Centre sample', 'Right sample']
    for tap, layer in zip((-1, 0, 1), layers):
        p = P2(layer + ' in the rank-sorted row (blender2dkits.stretch.rank_sample)')
        address = separate(p, p.tex(M / 'flow_address.png', interp='Closest')[0])
        dx, dy = [p.op('SUBTRACT', p.op('ROUND', p.op('MULTIPLY', 255, address[k])), 128) for k in (0, 1)]
        radius = p.op('ROUND', p.op('MULTIPLY', 255, address[2]))
        px = p.vec('ADD', p.vec('MULTIPLY', p.uv(), (1920, -816, 0)), (-.5, 816 - .5, 0))
        sample, inside = stretch.rank_sample(p.tree, px, M / 'clean_strip_input.png', M / 'flow_order.png',
                                             dx, dy, radius, width=1920, height=816, tap=tap)
        x = separate(p, px)[0]
        cx = p.op('MINIMUM', 1920 - 1, p.op('MAXIMUM', 0, p.op('SUBTRACT', x, dx)))
        edge = p.op('ADD', p.op('LESS_THAN', cx, .5), p.op('GREATER_THAN', cx, 1920 - 1.5))
        count = p.op('SUBTRACT', 3, p.op('MULTIPLY', radius, edge))
        s.rect(layer, layer, 1, p.finish(p.vec('MULTIPLY', sample, xyz(p, *[p.op('DIVIDE', inside, count)] * 3))))
    c = s.comp
    copies = c.mix(c.mix(c.layer(layers[0]), c.layer(layers[1]), 1, 'ADD'), c.layer(layers[2]), 1, 'ADD')
    strength = c.split(c.layer('Flow'))
    col = c.layer('Torn paper')
    for k, mode in enumerate(('MIX', 'SCREEN', 'MULTIPLY')):
        col = c.mix(col, copies, strength[k], mode)
    s.finish(close_overlay(s, col, 1236, 1236))


def build_f1237():
    from stage import Shot, Paint as P2, separate, xyz, scalar, data as d2, close_overlay, A, clamp
    s = Shot('blender2dkits_stretch_f1237', 1237, 1237, ['Pull', 'Bars', 'Crest', 'Type'])
    s.out = OUT
    s.blends = OUT / 'blends'
    p = P2('Full-width pull (blender2dkits.stretch.band_tear for the held column lookup)')
    rgb = stretch.band_tear(p.tree, p.uv(), A / 'tear2_1f.png', scalar(p, 'pull_origin'))
    lum = p.vec('DOT_PRODUCT', rgb, (.2126, .7152, .0722))
    mode = scalar(p, 'pull_modes')
    raw = p.op('GREATER_THAN', mode, .6); colored = p.op('GREATER_THAN', mode, .1)
    ramp = scalar(p, 'pull_ramp')
    adj = p.op('MULTIPLY', 2, p.op('SUBTRACT', scalar(p, 'pull_adjust'), .5))
    norm = clamp(p, p.op('MULTIPLY', p.op('SUBTRACT', lum, scalar(p, 'pull_low')), p.op('MULTIPLY', 255, scalar(p, 'pull_gain'))))
    detail = p.op('ADD', p.op('MULTIPLY', norm, adj), scalar(p, 'pull_target'))
    tone = p.mix(p.op('ADD', ramp, adj), p.mix(ramp, detail, .55), raw)
    tone = clamp(p, p.op('ADD', tone, p.op('MULTIPLY', 2, p.op('SUBTRACT', scalar(p, 'pull_tail_shift'), .5))))
    palette = d2('pull_palette')
    base, _ = p.ramp(tone, [(x / 255, col, 1) for x, col in palette], 'Measured pull palette')
    chroma = p.vec('SUBTRACT', rgb, xyz(p, lum, lum, lum))
    strength = p.op('MULTIPLY', .14, colored)
    col = p.vec('ADD', base, p.vec('MULTIPLY', chroma, xyz(p, strength, strength, strength)))
    luma = p.vec('DOT_PRODUCT', col, (.2126, .7152, .0722))
    chrom = p.vec('SUBTRACT', col, xyz(p, luma, luma, luma))
    scale = 1.
    for ch in list(separate(p, chrom))[:3]:
        room = p.mix(tone, p.op('SUBTRACT', 1, tone), p.op('GREATER_THAN', ch, 0))
        limit = p.op('DIVIDE', room, p.op('MAXIMUM', 1.e-7, p.op('ABSOLUTE', ch)))
        scale = p.op('MINIMUM', scale, limit)
    out = p.vec('ADD', xyz(p, tone, tone, tone), p.vec('MULTIPLY', chrom, xyz(p, scale, scale, scale)))
    legacy, _ = p.tex(A / 'pull_own_1f.png', interp='Closest')
    out = p.mix(out, legacy, scalar(p, 'pull_undefined'))
    s.rect('Measured full-width streaks', 'Pull', 1, p.finish(out))
    s.finish(close_overlay(s, s.comp.layer('Pull'), 1237, 1237))


CASES = {
    'f0915': (lambda clamp: build_f0915(clamp), 'out/op1/F0915.png', 'F0915.png'),
    'f1236': (lambda clamp: build_f1236(), 'out/op2/F1236.png', 'F1236.png'),
    'f1237': (lambda clamp: build_f1237(), 'out/op2/F1237.png', 'F1237.png'),
}


def unit_checks():
    """Pure-numpy helpers and a build-only smoke test of other directions (no render)."""
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (6, 40, 3)).astype(np.uint8)
    mask = np.zeros((6, 40), bool); mask[:, 5:30] = True
    order = stretch.rank_order_map(img, mask)
    lum = img @ np.array([.2126, .7152, .0722])
    for y in range(6):
        assert sorted(order[y]) == list(range(40)), 'order must be a permutation'
        assert (order[y, :5] == np.arange(5)).all() and (order[y, 30:] == np.arange(30, 40)).all()
        seq = lum[y, order[y, 5:30]]
        assert (np.diff(seq) >= 0).all(), 'masked span must be ascending in luminance'
    packed = stretch.pack_index_map(np.array([[0, 255, 256, 1919]]))
    assert (packed[0, :, 0].astype(int) + 256 * packed[0, :, 1].astype(int)).tolist() == [0, 255, 256, 1919]
    mat = bpy.data.materials.new('smoke'); mat.use_nodes = True
    for d in ((0, 1), (.6, -.8), (1, 1)):
        stretch.stretch_nodes(mat.node_tree, mat.node_tree.nodes.new('ShaderNodeTexCoord').outputs['UV'], direction=d)
    assert stretch.ensure_stretch_group() is stretch.ensure_stretch_group()
    # width / height default to the scene's render size (they used to be 1920 x 816 whatever the scene was)
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = 320, 200
    mat2 = bpy.data.materials.new('smoke_size'); mat2.use_nodes = True
    uvn = mat2.node_tree.nodes.new('ShaderNodeTexCoord').outputs['UV']
    g = stretch.stretch_nodes(mat2.node_tree, uvn, direction=(-1, 0))
    gn = [n for n in mat2.node_tree.nodes if n.bl_idname == 'ShaderNodeGroup'][0]
    assert (gn.inputs['Width'].default_value, gn.inputs['Height'].default_value) == (320.0, 200.0), 'stretch_nodes follows the scene size'
    stretch.stretch_nodes(mat2.node_tree, uvn, width=1920, height=816)
    gn2 = [n for n in mat2.node_tree.nodes if n.bl_idname == 'ShaderNodeGroup'][-1]
    assert (gn2.inputs['Width'].default_value, gn2.inputs['Height'].default_value) == (1920.0, 816.0), 'explicit width / height win'
    import inspect
    assert 'width' not in inspect.signature(stretch.band_tear).parameters, 'band_tear lost its dead width argument'
    rs = inspect.signature(stretch.rank_sample).parameters
    assert rs['width'].default is None and rs['height'].default is None
    print('PASS stretch_nodes / rank_sample default to the scene size; explicit sizes win; band_tear has no dead width', flush=True)
    print('unit checks ok', flush=True)


def run_case(name):
    clamp = os.environ.get('BLENDER2DKITS_CLAMP', '0') == '1'
    OUT.mkdir(parents=True, exist_ok=True)
    build, ref, mine = CASES[name]
    build(clamp)
    return compare(name.upper(), OUT / mine, PV / ref)


def main():
    # PV's Stage parses sys.argv itself (--frames only), so options come from the environment:
    #   BLENDER2DKITS_CLAMP=1  sets the group's Clamp Edges input (default 0)
    #   BLENDER2DKITS_CASE=f0915|f1236|f1237  run only that case in this process (default: every case, one Blender each,
    #   because each PV Stage owns the whole scene).
    import subprocess
    one = os.environ.get('BLENDER2DKITS_CASE')
    if one:
        mae = run_case(one)
        print(f'RESULT {one} {mae:.6f}', flush=True)
        sys.exit(0 if mae <= TARGET else 1)
    unit_checks()
    results = {}
    for name in CASES:
        env = dict(os.environ, BLENDER2DKITS_CASE=name)
        r = subprocess.run([bpy.app.binary_path, '-b', '--factory-startup', '--python-exit-code', '1',
                            '-P', str(Path(__file__).resolve()), '--'], env=env, capture_output=True, text=True,
                           encoding='utf8', errors='replace')
        for line in r.stdout.splitlines():
            if line.startswith(('F0', 'F1', 'RESULT', 'Traceback', 'Error', '  File')) or 'Error' in line:
                print(line)
        results[name] = r.returncode
    bad = [n for n, c in results.items() if c]
    if bad:
        print('FAIL:', ', '.join(f'{n} (MAE > {TARGET} or error)' for n in bad))
        sys.exit(1)
    print(f'PASS: all cases MAE <= {TARGET}')


main()
