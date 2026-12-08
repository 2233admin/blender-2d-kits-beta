"""Host-only profile tests, including a simulated machine with integrated graphics."""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
import farm
import _selftest as profile


def check():
    info = dict(frames=list(range(60)),resolution=[3840,2160,100],engine='BLENDER_EEVEE')
    gib = profile.hw.GiB
    rows = [dict(shot='4k',backend=b,workers=n,fpm=f) for b,n,f in
            [('vulkan',1,100),('opengl',1,75),('opengl',2,140),('opengl',3,190)]]
    measured = dict(plans={'4k':dict(workers=3)},rows=rows,maximum=8,
                    free_ram=24*gib,ram_reserve=5*gib,free_vram=6*gib)
    decide = farm.jobs.profile_decision
    small = decide(info,measured,110,{'dedicated':3.5*gib,'peak_rss':5*gib})
    assert small['workers']==1 and small['backend']=='vulkan' and small['prepare_limits']['vram']==1
    expensive_setup = decide(info,measured,110,{})
    assert expensive_setup['mode']=='serial' and expensive_setup['estimated_serial_seconds']<expensive_setup['estimated_parallel_seconds']
    parallel = decide(info,measured,1,{'dedicated':gib})
    assert parallel['workers']==3 and parallel['backend']=='opengl' and parallel['mode']=='queue'
    partial = dict(measured,plans={'4k':dict(workers=1,budget_truncated_backends=['vulkan'])},
                   rows=[r for r in rows if r['workers']==1])
    long = dict(info,frames=list(range(500)))
    assert decide(long,partial,1,{'dedicated':gib})['mode']=='queue'
    assert decide(info,partial,1,{'dedicated':gib})['mode']=='serial'
    assert decide(long,partial,1,{'dedicated':4*gib})['mode']=='serial'
    partial['plans']['4k']['budget_truncated_backends']=['opengl']
    assert decide(long,partial,1,{})['mode']=='serial'
    fp = dict(cards=[dict(model='Integrated',driver='1',vram_mib=None)],blender='Blender 5.3')
    machine = dict(host='fixture',logical=4,physical=4,cpu=0,memory_total=12*profile.hw.GiB,
                   memory_available=10*profile.hw.GiB,gpus=[],external_blender=[])
    class Dummy:
        def __init__(self, script, args, folder):
            self.folder, self.env = folder, {}
        def prepare(self):
            return dict(frames=list(range(1,13)),engine='EEVEE',resolution=[1920,1080,100])
    def measurement(job, shot, backend, reference, nvidia):
        assert not nvidia and job.env['BLENDER2DKITS_DEVICE']=='CPU' and job.env['BLENDER2DKITS_COMPOSITOR']=='CPU'
        row = dict(shot=shot,backend=backend,workers=1,fpm=60,dedicated=None,shared=None,difference=0,result='参考')
        return job.folder,row,dict(cores=1,rss=1000,gpus=[],seconds=1,animation=True,shared=None)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        assert profile.status(root,fp)==(None,profile.MISSING)
        with patch.object(profile.hw,'machine',return_value=machine.copy()), patch.object(profile.hw,'sample',return_value=machine.copy()), \
             patch.object(profile.hw,'blender_devices',return_value=dict(devices={'ONEAPI':['Integrated']})), \
             patch.object(profile,'fingerprint',return_value=fp), patch.object(profile,'single',side_effect=measurement) as called:
            data=profile.run(root,'blender',{},Dummy,farm.worker_count,farm.memory_pressure,farm.resource_caps,farm.jobs.write_json)
        assert called.call_count==3 and data['policy']==profile.FALLBACK
        assert set(data['plans'])==set(profile.NAMES)
        assert all(p['workers']==1 for p in data['plans'].values())
        assert (root/'RENDER_SELFTEST.md').read_text(encoding='utf-8').splitlines()[0]==profile.FALLBACK
        assert profile.status(root,fp)[0]==data
        assert profile.status(root,dict(fp,blender='Blender 5.4'))==(None,profile.STALE)
        newer=dict(fp,cards=[dict(fp['cards'][0],driver='2')])
        assert profile.digest(fp)!=profile.digest(newer) and profile.status(root,newer)[1]==profile.STALE
        assert {'machine','fingerprint','fingerprint_id','kit_version','date','elapsed','measurements','plans'}<=data.keys()
        assert profile.bucket(dict(engine='CYCLES',resolution=[10,10,100]))=='3d'
        assert profile.bucket(dict(engine='EEVEE',resolution=[3840,2160,50]))=='1080p'
        # A slow 3D benchmark must leave both 2D shots time to try concurrency.
        clock = [0.]
        deadlines = {}
        def gpu_single(job, shot, backend, reference, nvidia):
            clock[0] += 75 if shot == '3d' else 1
            row = dict(shot=shot,backend=backend,workers=1,fpm=60,dedicated=gib,
                       shared=0,difference=0,result='参考')
            return job.folder,row,dict(cores=1,rss=1000,gpus=[],seconds=1,animation=True,shared=0)
        def pool(job, info, backend, count, *args, duration, deadline):
            if count == 3:
                raise TimeoutError()
            assert deadline > clock[0]
            deadlines[job.folder.name,backend] = deadline
            clock[0] += 2
            return dict(seconds=21,processes={1:dict(shared=0,dedicated=gib),2:dict(shared=0,dedicated=gib)},
                        fpm=120 if backend=='vulkan' else 50,spill=False)
        limits = dict(limits=dict(cpu=8,memory=8,gpu=8,vram=8),limiting=['vram'])
        with patch.object(profile,'time',SimpleNamespace(monotonic=lambda:clock[0])), \
             patch.object(profile.hw,'machine',return_value=machine.copy()), patch.object(profile.hw,'sample',return_value=machine.copy()), \
             patch.object(profile.hw,'blender_devices',return_value=dict(devices={'OPTIX':['N'],'CUDA':['N']})), \
             patch.object(profile,'fingerprint',return_value=fp), patch.object(profile,'single',side_effect=gpu_single), \
             patch.object(profile._graphics,'measure_pool',side_effect=pool):
            data=profile.run(root,'blender',{},Dummy,lambda *args:limits,farm.memory_pressure,farm.resource_caps,farm.jobs.write_json)
        for shot in ('1080p','4k'):
            assert data['plans'][shot]['workers']==2
            assert data['plans'][shot]['budget_truncated_backends']==['vulkan']
            assert deadlines[shot,'opengl']>deadlines[shot,'vulkan']
        assert deadlines['4k','vulkan']>deadlines['1080p','vulkan']
    print('PASS fingerprint, expiry, local reports, resolution buckets and CPU/iGPU fallback')


if __name__=='__main__':
    check()
