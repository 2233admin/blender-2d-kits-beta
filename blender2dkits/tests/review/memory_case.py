"""Check OS peak resident memory for the coordinator and every 120-frame 4K worker."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from blender2dkits import review, check


def peak_rss(pid):
    if os.name != "nt":
        # Linux reports the high-water mark even when the job has released its arrays.
        status = Path(f"/proc/{pid}/status").read_text()
        return 1024*int(next(line.split()[1] for line in status.splitlines() if line.startswith("VmHWM:")))
    import ctypes as c
    from ctypes import wintypes as w

    class Counters(c.Structure):
        _fields_ = [("size",w.DWORD),("faults",w.DWORD),("peak",c.c_size_t),
                    ("rest",c.c_size_t*7)]

    kernel = c.WinDLL("kernel32",use_last_error=True)
    kernel.OpenProcess.argtypes = [w.DWORD,w.BOOL,w.DWORD]
    kernel.OpenProcess.restype = w.HANDLE
    kernel.CloseHandle.argtypes = [w.HANDLE]
    memory_info = c.WinDLL("psapi",use_last_error=True).GetProcessMemoryInfo
    memory_info.argtypes = [w.HANDLE,c.POINTER(Counters),w.DWORD]
    handle = kernel.OpenProcess(0x0400|0x0010,False,pid)
    if not handle:
        raise c.WinError(c.get_last_error())
    try:
        counters = Counters(size=c.sizeof(Counters))
        if not memory_info(handle,c.byref(counters),counters.size):
            raise c.WinError(c.get_last_error())
        return counters.peak
    finally:
        kernel.CloseHandle(handle)


def run():
    peaks = []

    class MeasuredPool(ProcessPoolExecutor):
        def shutdown(self, *args, **kwargs):
            try:
                peaks.extend(peak_rss(pid) for pid in self._processes)
            finally:
                super().shutdown(*args,**kwargs)

    with TemporaryDirectory(prefix="review-memory-") as tmp:
        root = Path(tmp)
        ref,proto = root/"ref",root/"proto"
        proto.mkdir()
        image = np.full((2160,3840,3),160,np.uint8)
        check.write_png(ref/"F0.png",image)
        for i in range(120):
            if i:
                (ref/f"F{i}.png").hardlink_to(ref/"F0.png")
            if 35<=i<82:
                changed = image.copy()
                cv2.rectangle(changed,(351+i,500),(820+i,670),(240,40,71),-1)
                check.write_png(proto/f"F{i}.png",changed)
            else:
                (proto/f"F{i}.png").hardlink_to(ref/"F0.png")
        with patch("blender2dkits.review._runner.ProcessPoolExecutor",MeasuredPool):
            result = review.review(ref,proto,explore=True,out=root/"packet",keyframes=[59],gif=False)
        assert len(result.copied_reference)==73 and result.frame_count==120 and result.resolution==[3840,2160]
        parent = peak_rss(os.getpid())
        workers = f"largest of {len(peaks)} workers {max(peaks)/2**30:.3f} GiB" if peaks else "serial"
        print(f"120 native 4K frames, all measures: parent {parent/2**30:.3f} GiB, {workers}",flush=True)
        assert max([parent,*peaks])<2**30, (parent,peaks)


if __name__=="__main__":
    run()
