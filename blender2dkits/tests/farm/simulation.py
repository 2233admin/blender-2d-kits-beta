"""Drive the actual pool with a virtual clock, deterministic crashes and a short RAM shortage."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def check(farm, hw, machine, trial):
    timing = dict(seconds=1, startup=2, teardown=1)
    warm = farm.estimate_mode(480, 2, timing, 3, 1)
    cold = farm.estimate_mode(480, 2, timing, 861, 1)
    assert warm['mode'] == cold['mode'] == 'queue'
    for field in ('estimated_parallel_seconds', 'estimated_serial_seconds'):
        assert cold[field] - warm[field] == 858
    clock = [1000.]
    processes = []
    killed = []
    crashed = []
    frames = list(range(1, 21))

    class Worker:
        def __init__(self, folder):
            self.pid = 100 + len(processes)
            self.folder = folder
            self.frame = self.returncode = None
            self.deadline = 0

        def poll(self):
            return self.returncode

        def kill(self):
            self.returncode = -9
            killed.append(self.pid)

        def wait(self):
            return self.returncode

        def tick(self):
            if self.returncode is not None:
                return
            if self.pid == 100 and clock[0] > 1008:
                self.returncode = 1
                crashed.append(self.pid)
                return
            if self.frame is not None:
                if clock[0] < self.deadline:
                    return
                farm.jobs.write_json(self.folder/f'{self.frame}.done', dict(pid=self.pid, frame=self.frame, seconds=4))
                self.frame = None
            for f in frames:
                claim = self.folder/f'{f}.claim'
                if not claim.exists() and not (self.folder/f'{f}.done').exists():
                    claim.write_text(str(self.pid))
                    self.frame, self.deadline = f, clock[0]+4
                    return
            self.returncode = 0

    def advance(seconds):
        clock[0] += seconds
        assert clock[0] < 1200, 'the scheduler failed to drain the queue'
        for worker in processes:
            worker.tick()

    def sample():
        busy = 1003 <= clock[0] < 1004
        return dict(machine, memory_available=(3*hw.GiB if busy else machine['memory_available']))

    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        job = farm.Job.__new__(farm.Job)
        job.folder, job.gate = folder, SimpleNamespace(poll=lambda: None, owned=set(), paused=False)
        job.timings, job.samples, job.events = {}, [], []
        def start(name, **env):
            w = Worker(folder)
            processes.append(w)
            job.gate.owned.add(w.pid)
            return w, folder/'worker.log'
        job.start = start
        plan = farm.worker_count(machine, trial, len(frames), 2)
        with patch.object(farm, 'time', SimpleNamespace(monotonic=lambda: clock[0], sleep=advance)), \
             patch.object(hw, 'sample', sample), patch.object(hw, 'blender_processes', return_value=[]), \
             patch.object(hw, 'processes', side_effect=lambda pids: {p: dict(rss=hw.GiB, cpu_seconds=1) for p in pids}):
            result = job.render(dict(frames=frames, out=temp, prefix='F'), plan, dict(trial, seconds=.5, animation=False), machine)
        events = {e['event'] for e in job.events}
        assert {'memory', 'resource_recovery', 'crash', 'throughput'} <= events, job.events
        assert killed[0] == 101 and crashed == [100], (killed, crashed)
        assert [f['frame'] for f in result['frames']] == frames



def vram_search(farm, hw):
    machine = dict(caps={})
    trial = dict(seconds=1., shared=80*hw.MiB, gpus=[dict(delta=2*hw.GiB)])
    cap = dict(limits=dict(cpu=8, memory=8, vram=1, gpu=5, frames=200, maximum=4))
    snap = dict(gpus=[dict(utilization=25, total=8*hw.GiB, used=3*hw.GiB)])
    one = {1: dict(dedicated=hw.GiB, shared=80*hw.MiB)}
    two = dict(one)
    two[2] = dict(one[1])
    for decision in ('faster', 'no_gain', 'spill', 'missing_counters'):
        events = []
        search = farm.VramSearch(trial, events)
        def target(now, done, counters):
            search.observe(counters)
            return search.target(cap, machine, snap, counters, done, now, 1, 1, True, False)
        assert target(0, 0, one) == 1
        assert target(24, 24, one) == 2
        readings = two if decision != 'missing_counters' else one
        if decision == 'spill':
            readings = {**two, 2: dict(two[2], shared=337*hw.MiB)}
        expected = 2 if decision == 'faster' else 1
        assert target(48, 53 if decision == 'faster' else 49, readings) == expected
        assert events[-1]['reason'] == decision, events
        if decision == 'faster':
            assert target(49, 55, two) == 2 and target(73, 84, two) == 3
    # An allocator reservation can make the raw formula round down to zero
    # even though one real worker was stable with ample physical headroom.
    zero = dict(limits=dict(cap['limits'], vram=0))
    assert farm.VramSearch(trial, []).target(zero, machine, snap, one, 0, 0, 1, 2, True, False) == 2
    capped = dict(caps={'VRAM_GB': 4})
    search = farm.VramSearch(trial, [])
    assert search.target(cap, capped, snap, one, 0, 0, 1, 2, True, False) == 1
    # A budget-limited profile can test the next count even below the VRAM estimate.
    roomy = dict(limits=dict(cap['limits'], vram=3))
    search = farm.VramSearch(trial, [])
    assert search.target(roomy,machine,snap,one,0,0,1,1,True,False,explore=True)==1
    assert search.target(roomy,machine,snap,one,24,24,1,1,True,False,explore=True)==2
    search.observe(two)
    assert search.target(roomy,machine,snap,two,54,48,1,1,True,False,explore=True)==2
    assert search.events[-1]['reason']=='faster'


def graphics_ranking(module):
    def candidates(delta):
        return dict(vulkan=dict(allowed=1, max_difference=0, measurements={1: dict(fpm=100)}),
                    opengl=dict(allowed=3, max_difference=delta, measurements={1: dict(fpm=80), 2: dict(fpm=135),
                                                                             3: dict(fpm=125)}))
    rows = candidates(0)
    assert module.rank(rows, 'vulkan', None, False, 1) == 'opengl' and rows['opengl']['workers'] == 2
    assert module.rank(rows, 'vulkan', None, True, 1) == 'vulkan'
    assert module.rank(candidates(2), 'vulkan', None, False, 1) == 'vulkan'
    assert module.rank(candidates(0), 'vulkan', 'opengl', True, 1) == 'opengl'
    try:
        module.rank(candidates(2), 'vulkan', 'opengl', False, 1)
    except ValueError:
        pass
    else:
        raise AssertionError('a forced backend must also pass the pixel gate')
