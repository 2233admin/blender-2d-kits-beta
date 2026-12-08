"""Compare stills and a native animation in one Blender process on an animated 30-frame shot."""
import json
import os
import sys
import time
from pathlib import Path

import bpy
import gpu
import numpy as np

sys.path.insert(0, os.environ['BL_LAB_ROOT'])
from blender2dkits import core, devices, fx

out = Path(sys.argv[sys.argv.index('--')+1])
out.mkdir(parents=True, exist_ok=True)
factory = bpy.context.scene.render.compositor_device
new = bpy.data.scenes.new('Defaults')
defaults = dict(factory=factory, new=new.render.compositor_device)
bpy.data.scenes.remove(new)
try:
    defaults['renderer'] = gpu.platform.renderer_get()
except (SystemError, RuntimeError) as exc:
    defaults['renderer_error'] = f'{type(exc).__name__}: {exc}'
defaults['graphics_gpu'] = devices._graphics_gpu()
gpu.init()
defaults['initialized_renderer'] = gpu.platform.renderer_get()
stats = {}
modes = ['stills', 'animation']
if '--allow-cpu' in sys.argv:
    modes.append('cpu_animation')
for mode in modes:
    sc = core.new_scene('Motion', 1, 30, width=320, height=180)
    defaults['kit'] = sc.render.compositor_device
    if mode == 'cpu_animation':
        os.environ['BLENDER2DKITS_COMPOSITOR'] = 'CPU'
    devices.setup(sc)
    if mode == 'stills':
        defaults['configured'] = sc.render.compositor_device
    core.color_layer('paper', (0, 0, 320, 180), '#204561', z=1)
    bar = core.color_layer('bar', (0, 20, 90, 62), '#ffaa33', effects=[fx.blur(1.5), fx.glow(blur=3, color='#ffc870', strength=.8)], z=2)
    core.key_offset(bar, 0, 0, 1, curve='linear')
    core.key_offset(bar, 180, 65, 30)
    core.finalize(sc)
    folder = out/mode
    folder.mkdir(exist_ok=True)
    start, cpu = time.perf_counter(), time.process_time()
    if mode == 'stills':
        for f in range(1, 31):
            core._write_frame(sc, f, folder/f'F{f:04d}')
    else:
        sc.render.filepath = str(folder/'F####')
        core._render_output(sc, animation=True)
    stats[mode] = dict(seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
delta = [float(np.abs(core.pixels(out/'stills'/f'F{f:04d}.png', alpha=True) -
                      core.pixels(out/'animation'/f'F{f:04d}.png', alpha=True)).max()) for f in range(1, 31)]
result = dict(defaults=defaults, timings=stats, frames=30, max_rgba_difference=max(delta))
if 'cpu_animation' in stats:
    error = [np.abs(core.pixels(out/'cpu_animation'/f'F{f:04d}.png',alpha=True) -
                    core.pixels(out/'animation'/f'F{f:04d}.png',alpha=True)) for f in range(1,31)]
    result.update(compositor_seconds_per_frame=dict(CPU=stats['cpu_animation']['seconds']/30,GPU=stats['animation']['seconds']/30),
                  compositor_diff=dict(max=float(np.max(error)),mae=float(np.mean(error))))
(out/'comparison.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result), flush=True)
assert max(delta) == 0
