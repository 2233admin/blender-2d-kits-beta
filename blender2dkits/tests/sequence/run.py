"""blender2dkits sequence test. Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/sequence/run.py

1. synthetic noise PNGs (numbered family with a missing number, plus free-named files): seven sequence layers in one
   scene (start / offset / hold last|loop|hide, explicit frame map with gaps, explicit list, multiply blend, blur);
   every scene frame must show exactly the expected file (pixel-identical inside the rect).
2. save the .blend, reopen it in a fresh Blender (tools/run.py), render two frames, results must be pixel-identical.
3. private mask files front0886..0898 (skipped when missing) as an alpha source over a colour layer vs a numpy composite (<= 1 level).
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
PVROOT = Path(os.environ.get("BLENDER2DKITS_PV_ROOT") or LAB)  # private PV data (optional): BLENDER2DKITS_PV_ROOT, else next to the package
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from common import read_png, write_png
from blender2dkits import core, sequence
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
SRC = OUT / "src"
SRC.mkdir(parents=True)
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


# ---------------------------------------------------------------- synthetic sources
RW, RH = 320, 180
BG = (32, 32, 32)
imgs = {}
for n in range(1, 9):
    if n == 5:
        continue                                     # gap in the numbered family
    a = np.random.default_rng(n).integers(0, 256, (RH, RW, 3))
    imgs[n] = a.astype(np.uint8)
    write_png(SRC / f"seq{n:03d}.png", imgs[n])
free = {}
for k, name in enumerate("abcd"):
    free[name] = np.random.default_rng(100 + k).integers(0, 256, (RH, RW, 3)).astype(np.uint8)
    write_png(SRC / f"pic_{name}_free.png", free[name])
PATTERN = str(SRC / "seq%03d.png")

# ---------------------------------------------------------------- scene
SW, SH = 1280, 800
F0, F1 = 1, 12
sc = core.new_scene("seqtest", F0, F1, SW, SH)
core.color_layer("bg", (0, 0, SW, SH), "#202020", z=0)
xs, ys = (20, 440, 860), (20, 380)
R = {k: (xs[i % 3], ys[i // 3], RW, RH) for i, k in enumerate("ABCDEF")}
R["G"] = (20, 580, RW, RH)
sequence.sequence_layer("A_start3_last", PATTERN, R["A"], z=1, start_frame=3, hold="last")
sequence.sequence_layer("B_start2_off2_loop", PATTERN, R["B"], z=2, start_frame=2, offset=2, hold="loop")
sequence.sequence_layer("C_hide", PATTERN, R["C"], z=3, hold="hide")
sequence.sequence_layer("D_framemap", {2: SRC / "pic_a_free.png", 3: SRC / "pic_b_free.png",
                                       6: SRC / "pic_c_free.png", 9: SRC / "pic_d_free.png"}, R["D"], z=4)
sequence.sequence_layer("E_list", [SRC / "seq002.png", SRC / "seq004.png", SRC / "seq006.png"], R["E"], z=5)
sequence.sequence_layer("F_multiply", PATTERN, R["F"], z=6, blend="multiply")
sequence.sequence_layer("G_blur", PATTERN, R["G"], z=7, blur=2.0)


def exp_numbered(f, start=1, offset=0, hold="last", have=(1, 2, 3, 4, 6, 7, 8)):
    if f < start:
        return None
    lo, hi = min(have), max(have)
    p = lo + (f - start) + offset
    if p < lo:
        return None
    if p > hi:
        if hold == "hide":
            return None
        p = hi if hold == "last" else lo + (p - lo) % (hi - lo + 1)
    return imgs[p] if p in have else None


def exp_for(layer, f):
    if layer == "A":
        return exp_numbered(f, start=3)
    if layer == "B":
        return exp_numbered(f, start=2, offset=2, hold="loop")
    if layer == "C":
        return exp_numbered(f, hold="hide")
    if layer == "D":
        m = {2: "a", 3: "b", 6: "c", 9: "d"}
        k = m.get(f, "d" if f > 9 else None)
        return None if k is None else free[k]
    if layer == "E":
        have = (2, 4, 6)
        p = 2 + (f - 1)
        p = 6 if p > 6 else p
        return imgs[p] if p in have else None


def crop(a, rect):
    x, y, w, h = rect
    return a[y:y + h, x:x + w]


frames = list(range(F0, F1 + 1))
paths = core.render(sc, frames, OUT / "render")
pix = {f: read_png(p) for f, p in zip(frames, paths)}
bgv = np.array(BG, float)
for L in "ABCDE":
    bad, shown = [], []
    for f in frames:
        e = exp_for(L, f)
        want = np.broadcast_to(bgv, (RH, RW, 3)) if e is None else e.astype(float)
        d = np.abs(crop(pix[f], R[L]) - want).max()
        shown.append("." if e is None else "#")
        if d != 0:
            bad.append((f, d))
    check(not bad, f"layer {L}: frames {F0}-{F1} pixel-identical, shown={''.join(shown)} bad={bad}")
# multiply layer
bad = []
for f in frames:
    e = exp_numbered(f)
    want = np.broadcast_to(bgv, (RH, RW, 3)).copy() if e is None else bgv * e / 255.0
    d = np.abs(crop(pix[f], R["F"]) - want).max()
    if d > 1:
        bad.append((f, d))
check(not bad, f"layer F multiply vs numpy: max err <= 1 level, bad={bad}")
# blur layer: mean preserved, noise flattened
f = 4
src = imgs[4].astype(float)
got = crop(pix[f], R["G"])
inner = (slice(10, RH - 10), slice(10, RW - 10))
ratio = got[inner].std() / src[inner].std()
check(abs(got[inner].mean() - src[inner].mean()) < 1.5 and ratio < 0.25,
      f"layer G blur=2: mean {got[inner].mean():.2f} vs {src[inner].mean():.2f}, std ratio {ratio:.3f} (< 0.25)")
check(np.abs(crop(pix[4], R["A"]) - imgs[2]).max() == 0, "sharp layers unaffected by blur layer (A at frame 4 = seq002)")

# ---------------------------------------------------------------- save, reopen in a fresh Blender
blend = OUT / "seq.blend"
core.save(blend)
RE = OUT / "reopen"
bl = LAB / "blender2dkits" / "tools" / "run.py"
py = python_exe()
cmd = [py, str(bl), "--blend", str(blend), str(HERE / "reopen.py"), "--", str(RE), "4", "9"]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"fresh Blender reopen+render exit code {r.returncode}"
      + ("" if r.returncode == 0 else "\n" + (r.stdout or "")[-800:] + (r.stderr or "")[-600:]))
if r.returncode == 0:
    for f in (4, 9):
        b = read_png(RE / f"F{f:04d}.png")
        d = np.abs(b - pix[f]).max()
        check(d == 0, f"reopened frame {f} identical to original render (max diff {d})")
rel_bad = [i.filepath for i in bpy.data.images if i.source in ("FILE", "SEQUENCE") and not i.filepath.startswith("//")]
check(not rel_bad, f"all image paths relative in saved file {rel_bad}")

# ---------------------------------------------------------------- real masks as alpha source
MASKS = PVROOT / "pv" / "data" / "masks"
first, last = 886, 898
if all((MASKS / f"front{n:04d}.png").is_file() for n in range(first, last + 1)):
    COL, BGC = "#ff3366", "#2040c0"
    LUMA = np.array([.2126, .7152, .0722])
    colv, bgcv = np.array([255, 51, 102], float), np.array([32, 64, 192], float)


    def alpha_of(n):
        return (read_png(MASKS / f"front{n:04d}.png") * LUMA).sum(2) / 255.0


    sc = core.new_scene("seqmask", first, last, 1920, 1080)
    core.color_layer("bg", (0, 0, 1920, 1080), BGC, z=0)
    sequence.sequence_alpha_layer("front", str(MASKS / "front%04d.png"), (0, 0, 1920, 1080), COL, z=1,
                                  channel="luma", start_frame=first, numbers=(first, last))
    fr = [886, 890, 894, 898]
    paths = core.render(sc, fr, OUT / "mask_render")
    for f, p in zip(fr, paths):
        a = alpha_of(f)
        want = bgcv * (1 - a[..., None]) + colv * a[..., None]
        e = np.abs(read_png(p) - want)
        check(e.max() <= 1.0, f"front{f:04d} alpha over colour vs numpy: max err {e.max():.2f}, mean {e.mean():.4f}, "
                              f"mask coverage {(a > 0).mean():.3f}")
    # start frame + file offset: first file appears at scene frame 884 and 2 positions are skipped -> 884 shows 888
    sc = core.new_scene("seqmask2", 884, 898, 1920, 1080)
    core.color_layer("bg", (0, 0, 1920, 1080), BGC, z=0)
    sequence.sequence_alpha_layer("front", str(MASKS / "front%04d.png"), (0, 0, 1920, 1080), COL, z=1, channel="luma",
                                  start_frame=884, offset=2, numbers=(first, last))
    p = core.render(sc, [884, 890], OUT / "mask_render2")
    for f, pp in zip((884, 890), p):
        want_file = 888 if f == 884 else 894
        a = alpha_of(want_file)
        want = bgcv * (1 - a[..., None]) + colv * a[..., None]
        e = np.abs(read_png(pp) - want).max()
        check(e <= 1.0, f"start 884 offset 2: scene frame {f} shows front{want_file:04d}, max err {e:.2f}")
else:
    print(f"SKIP real-mask section: private mask files front{first:04d}..front{last:04d} not found in {MASKS}")

# ---------------------------------------------------------------- other suites
for suite in ("core", "platform"):
    r = subprocess.run([py, str(bl), str(LAB / "blender2dkits" / "tests" / suite / "run.py")], capture_output=True, text=True,
                       cwd=str(LAB))
    check(r.returncode == 0, f"tests/{suite} still pass (exit {r.returncode})")

# File numbers and scene frames deliberately differ, skip numbers and repeat files.
sc = core.new_scene("Mapped family", 10, 24, 8, 8)
mapped = {f: SRC / f"F{(24-f)*2:04d}.png" for f in range(10, 25) if f != 12}
mapped[13] = mapped[10]
for path in mapped.values():
    value = int(path.stem[1:])
    write_png(path, np.full((8, 8, 3), value, dtype=np.uint8))
layer = sequence.sequence_layer("Family", mapped, (0, 0, 8, 8))
textures = [n for n in layer.seq.tree.nodes if n.type == 'TEX_IMAGE']
check(len(textures) == 1 and textures[0].image.source == 'SEQUENCE', "large dict uses one sequence texture")
for f in (10, 12, 13, 19, 24):
    sc.frame_set(f)
    tex = textures[0]
    check(layer.seq._show.default_value == (f in mapped) and
          (f not in mapped or f - 10 + 1 + tex.image_user.frame_offset == int(mapped[f].stem[1:])),
          f"mapped family visibility and file number at {f}")

core.color_layer("Map background", (0, 0, 8, 8), "#808080", z=0)
frames = [10, 12, 13, 19, 24]
for f, path in zip(frames, core.render(sc, frames, OUT / "mapped")):
    expected = int(mapped[f].stem[1:]) if f in mapped else 128
    check(np.max(np.abs(read_png(path) - expected)) <= 1, f"mapped family renders expected pixels at {f}")

free_map = {}
for i, letter in enumerate("abcdefghijklm"):
    path = SRC / f"free_{letter}.png"
    shutil.copyfile(mapped[10], path)
    free_map[i] = path
try:
    sequence.sequence_layer("Too many textures", free_map, (0, 0, 8, 8))
except ValueError as exc:
    check('F%04d.png' in str(exc) and 'numbers=' in str(exc), "free-name limit explains numbered input")
else:
    check(False, "13 unrelated textures exceed the Eevee limit")

print("\nRESULT:", "FAILED %d" % len(FAIL) if FAIL else "all passed")
sys.exit(1 if FAIL else 0)
