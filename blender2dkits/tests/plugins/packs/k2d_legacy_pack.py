"""A pack written the old way: plain fx.register at import time, no register(). plugins.load attributes the effect to it
(it appeared while the module loaded) and PLUGIN['effects'] lets plugins.ensure find it for a scene without a record.

legacy_gain  shader  rgb * gain, clamped
"""
PLUGIN = {'id': 'legacy_pack', 'version': '0.3.0', 'effects': ['legacy_gain']}

from blender2dkits import fx


@fx.register('legacy_gain', 'shader', [fx.Param('gain', 1.0, '', (0.0, None), 'rgb * gain')], 'rgb * gain, clamped.')
def _legacy_gain(m, px, p):
    r, g, b, a = px
    return tuple(m('MULTIPLY', c, p['gain'], clamp=True) for c in (r, g, b)) + (a,)
