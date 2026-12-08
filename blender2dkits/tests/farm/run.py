"""Farm admission, file claims, and end-to-end pixel agreement with a serial bake."""
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.environ['BL_LAB_ROOT'])
import bpy
import numpy as np
from blender2dkits import core, _render_jobs as jobs
from blender2dkits.tools import farm, hw, run

assert jobs.select_frames('1-3, 6, 2', [6, 4, 1, 2, 3]) == [6, 1, 2, 3]
assert jobs.select_frames('none', [1]) == []
assert jobs.select_frames('-2--1', [-2, -1, 0]) == [-2, -1]
for bad in ('1-', '4-2', '1,,2'):
    try:
        jobs.select_frames(bad, [1])
    except ValueError:
        continue
    raise AssertionError(bad)

with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(lambda _: jobs.claim(folder, 4), range(2))) == [False, True]
    jobs.release(folder, os.getpid())
    assert jobs.claim(folder, 4)
    # A process died after publishing frame four of its block but before frame five.
    jobs.write_json(folder/'4.done', {'frame': 4})
    jobs.release(folder, os.getpid())
    assert jobs.claim(folder, 4) and (folder/'4.done').is_file()

# Retain only products from the selected backend, including per-frame timings.
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    source = folder/'profile'
    source.mkdir()
    (source/'F0002.png').write_bytes(b'qualified')
    job = farm.Job.__new__(farm.Job)
    job.folder, job.products, job.retained = folder, {}, {}
    row = dict(frame=2, seconds=.5, pid=12)
    job.remember('opengl',source,[row])
    info = dict(out=str(folder/'out'),prefix='F')
    job.retain(info,'vulkan')
    assert not job.retained
    job.retain(info,'opengl')
    assert (folder/'out/F0002.png').read_bytes()==b'qualified' and farm.read_json(folder/'2.done')['calibration']

G = hw.GiB
machine = dict(cpu=20, logical=24, memory_total=32*G, memory_available=24*G,
               gpus=[dict(total=8*G, used=2*G, utilization=15)])
trial = dict(rss=2*G, cores=2, gpus=[dict(delta=G, utilization=12)])
plan = farm.worker_count(machine, trial, 12, 16)
assert plan['workers'] == 3 and plan['limiting'] == ['vram'], plan
assert plan['limits']['cpu'] == 8 and plan['limits']['gpu'] == 6
busy = dict(machine, memory_available=3*G)
assert farm.memory_pressure(busy) and not farm.memory_pressure(machine)
own = {42: dict(rss=2*G)}
assert farm.live_capacity(machine, busy, trial, own, 1, plan)['workers'] == 1
assert farm.live_capacity(machine, machine, trial, {}, 0, plan)['workers'] == 3

caps = farm.resource_caps(dict(BLENDER2DKITS_FARM_MAX_CORES='4', BLENDER2DKITS_FARM_MAX_RAM_GB='8',
                               BLENDER2DKITS_FARM_MAX_VRAM_GB='4'))
limited = dict(machine, caps=caps)
capped = farm.worker_count(limited, trial, 12, 16)
assert (capped['limits']['cpu'], capped['limits']['memory'], capped['limits']['vram']) == (1, 1, 2), capped
assert farm.live_capacity(limited, machine, trial, {}, 0, plan)['workers'] == 1
assert farm.worker_count(dict(limited, memory_available=5*G), trial, 12, 16)['limits']['memory'] == 0
from blender2dkits.tools import _cpu
rows = [dict(device=d, compositor='GPU', seconds=t, max=0) for d,t in [('OPTIX',1),('HYBRID',.98),('CPU',4)]]
assert _cpu.choose(rows, 1)['device'] == 'OPTIX'
rows[1]['seconds'] = .90
assert _cpu.choose(rows, 1)['device'] == 'HYBRID'
assert _cpu.worker_threads(limited, 2) == 4 and _cpu.worker_threads(machine, 2) == 14
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import simulation
import profile_test
profile_test.check()
simulation.check(farm, hw, machine, trial)
simulation.vram_search(farm, hw)
simulation.graphics_ranking(farm._graphics)
out = here/'out'
out.mkdir(exist_ok=True)
root = Path(tempfile.mkdtemp(dir=out))
py = run.python_exe()
env = dict(os.environ, BLENDER=bpy.app.binary_path)
scene = str(here/'scene.py')


def invoke(tool, args, **overrides):
    t0 = time.monotonic()
    subprocess.run([py, str(run.REPO/'tools'/tool), *args], env=dict(env, **overrides), check=True)
    return time.monotonic()-t0


for device in ('GPU', 'CPU'):
    invoke('run.py', [str(here/'device_case.py'), '--quiet', '--', str(root/device)], BLENDER2DKITS_COMPOSITOR=device)
assert np.abs(core.pixels(root/'GPU'/'identity0001.png', alpha=True) -
              core.pixels(root/'CPU'/'identity0001.png', alpha=True)).max() <= 1
serial = root/'serial'
single = invoke('run.py', [scene, '--', str(serial)])
split = root/'split'
invoke('run.py', [scene, '--', str(split)], BLENDER2DKITS_FRAMES='2-3,11', BLENDER2DKITS_EXIT_AFTER_RENDER='1')
assert sorted(p.name for p in split.glob('*.png')) == ['F0002.png', 'F0003.png', 'F0011.png']
assert not (split/'tail.txt').exists()
# Two actual Blender processes share one paused queue. Both enter before it opens.
parallel = root/'parallel'
queue = root/'queue'
queue.mkdir()
(queue/'PAUSE').touch()
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    tasks = [pool.submit(invoke, 'run.py', [scene, '--log', str(root/f'worker-{i}.log'), '--quiet', '--', str(parallel)],
                         BLENDER2DKITS_QUEUE=str(queue), BLENDER2DKITS_FARM_BLOCK='6', BLENDER2DKITS_FARM_START_TOGETHER='1',
                         BLENDER2DKITS_EXIT_AFTER_RENDER='1') for i in range(2)]
    deadline = time.monotonic() + 60
    try:
        while len(list(queue.glob('*.ready'))) < 2:
            for task in tasks:
                if task.done():
                    task.result()
            assert time.monotonic() < deadline, 'both Blender workers must reach the queue'
            time.sleep(.05)
        (queue/'start').touch()
        time.sleep(.25)
        assert not list(queue.glob('*.claim'))
    finally:
        (queue/'start').touch()
        (queue/'PAUSE').unlink()
    for task in tasks:
        task.result()
assert len({json.loads(p.read_text())['pid'] for p in queue.glob('*.done')}) == 2
assert not (parallel/'tail.txt').exists()
automatic = root/'automatic'
auto_wall = invoke('farm.py', ['run', scene, '--', str(automatic)])
auto = json.loads((automatic/'farm_report.json').read_text(encoding='utf-8'))
assert auto['decision']['mode'] == 'serial' and auto['render']['started'] == 0
assert 'finish' not in auto['stages'] and len(auto['render']['frames']) == 12
assert auto['decision']['estimated_parallel_seconds'] > auto['decision']['estimated_serial_seconds']
farmed = root/'farm'
wall = invoke('farm.py', ['run', scene, '--min-workers', '2', '--max-workers', '2', '--', str(farmed)])
r = json.loads((farmed/'farm_report.json').read_text(encoding='utf-8'))
assert {'machine','trial','plan','render','devices','timeline','utilization','adjustments','frames_per_minute',
        'baseline_fpm','warnings','stages','graphics_backend'} <= r.keys()
graphics = r['graphics_backend']
if r.get('selftest'):
    assert graphics is None and r['selected_backend']==r['selftest']['backend']
    assert not {'trial','animation','backend_prepare'}.intersection(r['stages'])
    assert auto['decision']['source']=='selftest' and 'worker_startup_seconds' not in auto['decision']
    assert not {'trial','animation','workers','finish'}.intersection(auto['stages'])
else:
    assert graphics['candidates'][graphics['chosen']]['eligible']
    assert r['retained_frames'] and all((farmed/f'F{f:04d}.png').exists() for f in r['retained_frames'])
assert 'cpu_benchmark' not in r and 'thread_trial' not in r['plan']
assert 'external_blender' in r['machine'] and r['timeline']
assert all(r['utilization'][key].keys() == {'mean','peak'} for key in ('cpu','gpu','memory_used','vram_used'))
assert r['trial']['animation'] and r['render']['block_size'] > 1
if sys.platform == 'win32' and any(g['source'] == 'WDDM dedicated' for g in r['trial']['gpus']):
    assert all(p['dedicated'] > 0 and p['shared'] is not None for p in r['render']['processes'])
assert all(p['peak_rss'] > 0 and p['cpu_seconds'] > 0 for p in r['render']['processes'])
assert r['decision']['mode'] == 'queue' and len({f['pid'] for f in r['render']['frames'] if not f.get('calibration')}) == 2
assert len(r['render']['frames']) == 12 and len(r['plan']['limits']) == 6
assert (farmed/'farm_report.md').stat().st_size
assert (serial/'tail.txt').read_bytes() == (farmed/'tail.txt').read_bytes() == (automatic/'tail.txt').read_bytes()
for path in sorted(serial.glob('*.png')):
    reference = core.pixels(path, alpha=True)
    assert np.array_equal(reference, core.pixels(farmed/path.name, alpha=True)), path
    assert np.array_equal(reference, core.pixels(automatic/path.name, alpha=True)), path
    assert np.array_equal(reference, core.pixels(parallel/path.name, alpha=True)), path
    if (split/path.name).exists():
        assert np.array_equal(reference, core.pixels(split/path.name, alpha=True)), path
assert not np.array_equal(core.pixels(serial/'F0001.png'), core.pixels(serial/'F0012.png'))
print(f'PASS 12/12 identical RGBA frames, serial={single:.3f}s auto={auto_wall:.3f}s forced={wall:.3f}s plan={r["plan"]} report={farmed}', flush=True)
