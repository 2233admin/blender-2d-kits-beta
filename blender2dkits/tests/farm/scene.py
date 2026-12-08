"""Small animated farm fixture. The script's tail consumes the full ordered sequence."""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ['BL_LAB_ROOT'])
from blender2dkits import bake, comp, core, fx

out = Path(sys.argv[sys.argv.index('--')+1])
bake.set_cache_dir(out.parent/'bake')
comp.set_cache_dir(out.parent/'precomp')
sc = core.new_scene('Farm', 1, 12, width=320, height=180)
if 'cycles' in sys.argv[sys.argv.index('--')+2:]:
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = 4


@fx.register('farm_tint', 'bake', [], 'Animate the red channel.')
def tint(rgba, params, ctx):
    result = rgba.copy()
    result[..., 0] *= ctx.frame / 12
    return result


def background(scene):
    core.color_layer('background', (0, 0, 32, 18), '#134c75', z=1)


comp.precomp('Background tile', background, (12, 8, 32, 18), frames=1, mode='render', z=1)
core.color_layer('Tint', (52, 30, 178, 110), '#ffa743', z=2, effects=[fx.farm_tint(), fx.blur(2), fx.glow(blur=3, color='#ffc870', strength=.8)])
paths = core.render(sc, range(1, 13), out)
with (out/'tail.txt').open('a', encoding='utf-8') as stream:
    stream.write(','.join(Path(p).name for p in paths) + '\n')
