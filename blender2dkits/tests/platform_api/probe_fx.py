"""Test-only comp-stage effect: reads the data image `k2dtest_cmp` through `ctx.image` (no naming-convention lookup of nodes) and
shows (value + 2) / 6 of its R, G, B channels as the layer colour (alpha untouched). Imported by run.py and reopen.py."""
from blender2dkits import core, fx


def _probe(g, img, p, ctx):
    data = ctx.image('k2dtest_cmp', frame=bool(int(p['stretch'])))
    r, gg, b, _ = g.split_color(data)
    a = g.split_color(img)[3]
    if int(p['mode']) == 1:       # precision probe: (v - 1) * 4096 / 255, i.e. code k for v = 1 + k * 2^-12
        ch = [g.clamp01(g.op('MULTIPLY', g.op('SUBTRACT', c, 1.0), 4096.0 / 255.0)) for c in (r, gg, b)]
    else:
        ch = [g.clamp01(g.op('DIVIDE', g.op('ADD', c, 2.0), 6.0)) for c in (r, gg, b)]
    return g.join_color(ch[0], ch[1], ch[2], a)


if 'k2dtest_probe' not in [r['id'] for r in fx.catalog()]:
    fx.register('k2dtest_probe', 'comp', [fx.Param('stretch', 0, '', (0, 1), 'stretch the data image to the frame',
                                                   keyable=False, type='int'),
                                       fx.Param('mode', 0, '', (0, 1), '0 value map, 1 precision probe', keyable=False, type='int')],
                                'test effect')(_probe)
