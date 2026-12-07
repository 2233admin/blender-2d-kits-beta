"""Native all-measure benchmark. Data and review packets live in the system temp dir."""
import argparse
import cProfile
import hashlib
import json
from math import ceil
from pathlib import Path
import pstats
import sys
import tempfile
import time

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from blender2dkits.review import review


def generate(root, count):
    ref, proto = root/"ref",root/"proto"
    ref.mkdir()
    proto.mkdir()
    y,x = np.ogrid[:1716,:4096]
    g = (118+15*((x//57+y//53)%3)+10*np.sin(x/167+y/97)).astype("B")
    base = cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
    for f in range(count):
        image = base.copy()
        cv2.circle(image,(1000+13*f,810),140,(22,20,18),-1)
        cv2.rectangle(image,(1300+11*f,620),(1930+11*f,653),(90,200,20),-1)
        other = image.copy()
        if 5<=f<5+ceil(count*59/151):
            cv2.circle(other,(1050+13*f,810),144,(53,36,35),-1)
            cv2.rectangle(other,(1350+11*f,620),(1940+11*f,667),(100,70,230),-1)
        for folder,img in ((ref,image),(proto,other)):
            cv2.imwrite(str(folder/f"F{f}.png"),img)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path)
    parser.add_argument("--frames",type=int,default=24)
    parser.add_argument("--profile",action="store_true")
    parser.add_argument("--workers",type=int)
    args = parser.parse_args()
    root = args.root or Path(tempfile.mkdtemp(prefix="review-speed-"))
    root.mkdir(parents=True,exist_ok=True)
    print(root,flush=True)
    if not (root/"ref").exists():
        generate(root,args.frames)
    cv2.setNumThreads(1)
    # Keep every timing in a fresh gate cycle, including repeated timings.
    run = Path(tempfile.mkdtemp(dir=root,prefix=f"run-{args.workers}-"))
    proto = run/"prototype"
    proto.mkdir()
    for path in (root/"proto").glob("F*.png"):
        (proto/path.name).hardlink_to(path)
    out = run/"packet"
    options = {} if args.workers is None else dict(workers=args.workers)
    profiler = cProfile.Profile()
    started = time.perf_counter()
    if args.profile:
        profiler.enable()
    result = review(root/"ref",proto,out=out,gif=False,explore=True,fps=60,**options)
    elapsed = time.perf_counter()-started
    if args.profile:
        profiler.disable()
        pstats.Stats(profiler).strip_dirs().sort_stats("cumtime").print_stats(40)
    digest = hashlib.sha256(json.dumps(result.flags,sort_keys=True).encode())
    for path in sorted(out.glob("*.csv")):
        digest.update(path.read_bytes())
    print(f"{elapsed:.2f}s, {result.frame_count} frames, {len(result.flags)} flags, {len(result.copied_reference)} copies, {digest.hexdigest()}",flush=True)


if __name__=="__main__":
    main()
