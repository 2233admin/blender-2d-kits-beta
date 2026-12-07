"""blender2dkits sequence hold='pingpong' test. Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/pingpong/run.py

1. pure Python: `timeline` mapping (endpoints not repeated, single position, offset, start_frame, gaps, absolute frame
   maps) against an independent expectation built from an explicit cycle list; existing holds unchanged.
2. render: sequence layers with hold='pingpong' (numbered, offset + start_frame, numbered with a gap, frame map with gaps,
   single file, free-named list, alpha layer) -> every scene frame must show exactly the expected file.
Prints a PASS / FAIL count, exits non-zero on failure.
"""
import os
import shutil
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sequence"))
import numpy as np
from common import read_png, write_png
from blender2dkits import core, sequence

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
SRC = OUT / "src"
SRC.mkdir(parents=True)
FAIL = []
NPASS = [0]


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if ok:
        NPASS[0] += 1
    else:
        FAIL.append(msg)


# ---------------------------------------------------------------- 1. pure Python
def cycle_pos(lo, hi, p):
    """Independent pingpong expectation: walk an explicit cycle lo..hi..lo+1."""
    if p <= hi or hi == lo:
        return min(p, hi)
    cyc = list(range(lo, hi + 1)) + list(range(hi - 1, lo, -1))
    return cyc[(p - lo) % len(cyc)]


tl = sequence.timeline
t = tl([0, 1, 2, 3], (1, 14), start_frame=1, hold='pingpong')
check([t[f] for f in range(1, 15)] == [0, 1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1],
      "timeline 0..3: 0,1,2,3,2,1,0,1,2,3,2,1,0,1 (endpoints once)")
check('pingpong' in sequence.HOLDS, "'pingpong' in HOLDS")
t = tl([5], (1, 6), hold='pingpong')
check(all(t[f] == 5 for f in range(1, 7)), "single position just holds")
t = tl([0, 1], (1, 7), hold='pingpong')
check([t[f] for f in range(1, 8)] == [0, 1, 0, 1, 0, 1, 0], "two positions alternate")
t = tl([10, 11, 12], (1, 10), start_frame=3, offset=1, hold='pingpong')
check([t[f] for f in range(1, 11)] == [None, None, 11, 12, 11, 10, 11, 12, 11, 10],
      "start_frame 3, offset 1, positions 10..12")
t = tl([10, 11, 12], (1, 8), start_frame=1, offset=-2, hold='pingpong')
check([t[f] for f in range(1, 8)] == [None, None, 10, 11, 12, 11, 10], "negative offset delays; nothing before first")
t = tl([1, 2, 4], (1, 12), hold='pingpong')
check([t[f] for f in range(1, 13)] == [1, 2, None, 4, None, 2, 1, 2, None, 4, None, 2],
      "gap at 3 stays hidden when the bounce passes over it")
t = tl([2, 3, 6], (1, 12), absolute=True, hold='pingpong')
want = [None, 2, 3, None, None, 6, None, None, 3, 2, 3, None]
check([t[f] for f in range(1, 13)] == want, "absolute frame map {2,3,6}: " + str([t[f] for f in range(1, 13)]))
bad = []
for lo, hi in ((0, 1), (0, 2), (3, 8), (1, 5), (7, 7)):
    for st in (1, 3):
        for off in (-2, 0, 4):
            t = tl(range(lo, hi + 1), (1, 40), start_frame=st, offset=off, hold='pingpong')
            for f in range(1, 41):
                p = lo + (f - st) + off
                e = None if (f < st or p < lo) else cycle_pos(lo, hi, p)
                if t[f] != e:
                    bad.append((lo, hi, st, off, f, t[f], e))
check(not bad, f"timeline vs explicit cycle, 5 ranges x 2 starts x 3 offsets x 40 frames: {len(bad)} mismatches {bad[:3]}")
bad = []
for hold in ('last', 'loop', 'hide'):
    t = tl([1, 2, 3], (1, 9), start_frame=2, offset=1, hold=hold)
    exp = {'last': [None, 2, 3, 3, 3, 3, 3, 3, 3], 'loop': [None, 2, 3, 1, 2, 3, 1, 2, 3],
           'hide': [None, 2, 3, None, None, None, None, None, None]}[hold]
    if [t[f] for f in range(1, 10)] != exp:
        bad.append(hold)
check(not bad, f"existing holds unchanged {bad}")
try:
    tl([1], (1, 2), hold='bounce')
    check(False, "unknown hold raises")
except ValueError:
    check(True, "unknown hold raises ValueError")

# ---------------------------------------------------------------- 2. render
RW, RH = 320, 180
imgs = {}
for n in range(1, 8):
    imgs[n] = np.random.default_rng(300 + n).integers(0, 256, (RH, RW, 3)).astype(np.uint8)
    write_png(SRC / f"seq{n:03d}.png", imgs[n])
GAPDIR = SRC / "gap"
for n in (1, 2, 4):
    write_png(GAPDIR / f"g{n:03d}.png", imgs[n])
write_png(SRC / "single.png", imgs[7])
free = {}
for k, name in enumerate("abc"):
    free[name] = np.random.default_rng(400 + k).integers(0, 256, (RH, RW, 3)).astype(np.uint8)
    write_png(SRC / f"pic_{name}_free.png", free[name])

SW, SH = 1280, 800
F0, F1 = 1, 14
sc = core.new_scene("pptest", F0, F1, SW, SH)
core.color_layer("bg", (0, 0, SW, SH), "#202020", z=0)
xs, ys = (20, 440, 860), (20, 380, 580)
names = "ABCDEFG"
R = {k: (xs[i % 3], ys[min(i // 3, 1)] if i < 6 else 580, RW, RH) for i, k in enumerate(names)}
P4 = str(SRC / "seq%03d.png")
sequence.sequence_layer("A_plain", P4, R["A"], z=1, numbers=(1, 4), hold="pingpong")
sequence.sequence_layer("B_start3_off1", P4, R["B"], z=2, numbers=(1, 4), start_frame=3, offset=1, hold="pingpong")
sequence.sequence_layer("C_gap", str(GAPDIR / "g%03d.png"), R["C"], z=3, hold="pingpong")
sequence.sequence_layer("D_framemap", {2: SRC / "pic_a_free.png", 3: SRC / "pic_b_free.png", 6: SRC / "pic_c_free.png"},
                        R["D"], z=4, hold="pingpong")
sequence.sequence_layer("E_single", [SRC / "single.png"], R["E"], z=5, hold="pingpong")
sequence.sequence_layer("F_freelist", [SRC / "pic_a_free.png", SRC / "pic_b_free.png", SRC / "pic_c_free.png"],
                        R["F"], z=6, hold="pingpong")
sequence.sequence_alpha_layer("G_alpha", P4, R["G"], "#ffffff", z=7, numbers=(1, 4), channel="luma", hold="pingpong")

LUMA = np.array([.2126, .7152, .0722])
ID = {1: imgs[1], 2: imgs[2], 3: imgs[3], 4: imgs[4]}


def exp_for(L, f):
    def walk(lo, hi, st, off, table):
        if f < st:
            return None
        p = lo + (f - st) + off
        if p < lo:
            return None
        return table.get(cycle_pos(lo, hi, p))
    if L == "A":
        return walk(1, 4, 1, 0, ID)
    if L == "B":
        return walk(1, 4, 3, 1, ID)
    if L == "C":
        return walk(1, 4, 1, 0, {1: imgs[1], 2: imgs[2], 4: imgs[4]})
    if L == "D":
        return {2: free["a"], 3: free["b"], 6: free["c"]}.get(cycle_pos(2, 6, f)) if f >= 2 else None
    if L == "E":
        return imgs[7]
    if L == "F":
        return [free["a"], free["b"], free["c"]][cycle_pos(0, 2, f - 1)]
    if L == "G":
        return walk(1, 4, 1, 0, ID)


frames = list(range(F0, F1 + 1))
paths = core.render(sc, frames, OUT / "render")
pix = {f: read_png(p) for f, p in zip(frames, paths)}
bgv = np.array((32, 32, 32), float)
for L in names:
    x, y, w, h = R[L]
    bad, shown = [], []
    for f in frames:
        e = exp_for(L, f)
        if L == "G":
            a = np.zeros((RH, RW, 1)) if e is None else (e * LUMA).sum(2, keepdims=True) / 255.0
            want = bgv * (1 - a) + 255.0 * a
            tol = 1.0
        else:
            want = np.broadcast_to(bgv, (RH, RW, 3)) if e is None else e.astype(float)
            tol = 0
        d = np.abs(pix[f][y:y + h, x:x + w] - want).max()
        shown.append("." if e is None else "#")
        if d > tol:
            bad.append((f, round(float(d), 2)))
    check(not bad, f"layer {L}: frames {F0}-{F1} exact, shown={''.join(shown)} bad={bad}")
# which-file identity for A: frames 1..8 must be seq 1,2,3,4,3,2,1,2
seqA = []
for f in range(1, 9):
    x, y, w, h = R["A"]
    got = pix[f][y:y + h, x:x + w]
    seqA.append(next((n for n in ID if np.abs(got - ID[n]).max() == 0), None))
check(seqA == [1, 2, 3, 4, 3, 2, 1, 2], f"layer A frames 1-8 show files {seqA}")

print(f"\n{NPASS[0]} PASS, {len(FAIL)} FAIL")
print("RESULT:", "FAILED %d" % len(FAIL) if FAIL else "all passed")
sys.exit(1 if FAIL else 0)
