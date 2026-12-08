"""Time identical blur/glow animations under explicitly selected Blender graphics backends."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def render(out, width, height):
    import bpy
    import gpu
    sys.path.insert(0, os.environ['BL_LAB_ROOT'])
    from blender2dkits import core, fx

    frames = 8
    scene = core.new_scene('Graphics backend', 1, frames, width=width, height=height)
    core.color_layer('paper', (0, 0, width, height), '#204561', z=1)
    bar = core.color_layer('bar', (0, height/8, width/3, height/3), '#ffaa33', z=2,
                           effects=[fx.blur(width/200), fx.glow(blur=width/100, color='#ffc870', strength=.8)])
    core.key_offset(bar, 0, 0, 1, curve='linear')
    core.key_offset(bar, width/2, height/3, frames)
    core.finalize(scene)
    out.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out/'F####')
    start = time.perf_counter()
    core._render_output(scene, animation=True)
    elapsed = time.perf_counter()-start
    gpu.init()
    record = dict(backend=gpu.platform.backend_type_get(), renderer=gpu.platform.renderer_get(),
                  width=width, height=height, frames=frames, compositor=scene.render.compositor_device,
                  seconds=elapsed, seconds_per_frame=elapsed/frames)
    (out/'timing.json').write_text(json.dumps(record), encoding='utf-8')


def compare(out):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
    import farm
    results = []
    for width, height in ((320, 180), (3840, 2160)):
        for backend in ('vulkan', 'opengl'):
            dest = out/f'{width}-{backend}'
            with tempfile.TemporaryDirectory() as tmp:
                job = farm.Job(Path(__file__).resolve(), [str(dest), str(width), str(height)], Path(tmp))
                job.cmd[1:1] = ['--gpu-backend', backend]
                samples = job.phase('backend', monitor=True)
            record = json.loads((dest/'timing.json').read_text(encoding='utf-8'))
            assert record['backend'].lower() == backend, record
            assert len(list(dest.glob('F*.png'))) == record['frames']
            for field in ('dedicated', 'shared'):
                record[field] = max((p[field] for _, p in samples if p.get(field) is not None), default=None)
            results.append(record)
            (out/'comparison.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
            print(record, flush=True)


if __name__ == '__main__':
    if '--' in sys.argv:
        path, w, h = sys.argv[sys.argv.index('--')+1:]
        render(Path(path), int(w), int(h))
    else:
        compare(Path(sys.argv[1]).resolve())
