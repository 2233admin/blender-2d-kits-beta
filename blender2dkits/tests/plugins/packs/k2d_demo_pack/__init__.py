"""Example technique pack for tests/plugins (and the minimal example of docs/plugins.md).

demo_tint  shader  r * (1 - amount), clamped (keyable)
demo_rows  bake    every odd frame row (y % 2 == 1, row 0 on top) gets rgb * gain
demo_badge layer   a group: a border-coloured rect with an inner rect `border` px smaller
"""
PLUGIN = {'id': 'demo_pack', 'version': '1.2.0', 'min_toolkit': '0.1.0',
          'effects': ['demo_tint', 'demo_rows'], 'layers': ['demo_badge'],
          'doc': 'test pack: a tint, a row-darkening bake effect and a badge layer'}

import json

from blender2dkits import core, fx, plugins


def register():
    @plugins.register_effect('demo_tint', 'shader', [fx.Param('amount', 0.0, '', (0.0, 1.0), 'red * (1 - amount)')],
                             'Remove red: r * (1 - amount).')
    def _demo_tint(m, px, p):
        r, g, b, a = px
        return (m('MULTIPLY', r, m('SUBTRACT', 1.0, p['amount']), clamp=True), g, b, a)

    @plugins.register_effect('demo_rows', 'bake', [fx.Param('gain', 0.5, '', (0.0, 1.0), 'odd rows: rgb * gain')],
                             'Darken every odd frame row.', frame_dependent=False)
    def _demo_rows(frame_rgba, p, ctx):
        out = frame_rgba.copy()
        out[1::2, :, :3] *= p['gain']
        return out


@plugins.layer(kind='demo_badge')
def demo_badge(name, rect, color, border=2, border_color='#ffffff', z=1):
    """A badge: `rect` filled with `border_color`, an inner rect inset by `border` px filled with `color`."""
    x, y, w, h = rect
    outer = core.color_layer(f'{name}_border', rect, border_color, z=z)
    inner = core.color_layer(f'{name}_fill', (x + border, y + border, w - 2 * border, h - 2 * border), color, z=z + 1)
    g = core.group(name, [outer, inner], z=z)
    g.obj['k2d_source'] = json.dumps({'rect': list(rect), 'color': color, 'border': border, 'border_color': border_color})
    return g
