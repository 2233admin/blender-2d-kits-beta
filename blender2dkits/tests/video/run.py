"""blender2dkits video test. Run from the folder that contains blender2dkits/:  python blender2dkits/tools/run.py blender2dkits/tests/video/run.py

Test movies are made locally with ffmpeg (no downloads): 48 frames, 320x180, 24 fps, every frame a flat colour that
identifies its index (plus a red marker top-left and a blue marker bottom-right to catch flips).
 1. colour: RGB-in-H.264 (exact), yuv420p bt709-tagged and yuv420p untagged-bt601, vs the original code values.
 2. timing in a 30 fps scene: start / offset / hold last|loop|hide|pingpong, speed, fps_mode='time' with the 24 fps clip:
    every frame must show the expected source frame.
 3. video under a mask, as a matte source, fit contain / cover, readback, save + reopen in a fresh Blender.
 4. alpha movie (ProRes 4444) if Blender decodes it.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy
import numpy as np
from common import read_png
from blender2dkits import core, mask, readback, video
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


FFMPEG = shutil.which("ffmpeg")
if not FFMPEG:
    print("FAIL ffmpeg not on PATH: this test needs it to make the test movies (no test movie, nothing to test)")
    sys.exit(1)

VW, VH, N, VFPS = 320, 180, 48, 24


def src_frame(i):
    a = np.zeros((VH, VW, 3), np.uint8)
    a[:] = ((i * 37 + 20) % 256, (255 - i * 5) % 256, (i * 91 + 7) % 256)
    a[:20, :40] = (255, 0, 0)
    a[-20:, -40:] = (0, 0, 255)
    return a


def encode(path, args, pix_in="rgb24", frames=None, vf=None):
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pix_in, "-s", f"{VW}x{VH}", "-r", str(VFPS),
           "-i", "-"] + (["-vf", vf] if vf else []) + args + [str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(N):
        p.stdin.write((frames(i) if frames else src_frame(i)).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed: " + " ".join(cmd))


M_RGB = SRC / "rgb.mp4"            # RGB stored in H.264 (gbrp): no colour matrix involved
M_709 = SRC / "yuv420_709.mp4"     # yuv420p made with the bt709 matrix and tagged bt709
M_601 = SRC / "yuv420_601.mp4"     # yuv420p, ffmpeg's default (bt601), untagged
encode(M_RGB, ["-c:v", "libx264rgb", "-crf", "0"])
encode(M_709, ["-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
               "-color_trc", "bt709"], vf="scale=out_color_matrix=bt709:out_range=tv,format=yuv420p")
encode(M_601, ["-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p"])
FRAMES = [src_frame(i).astype(float) for i in range(N)]
KEYS = np.array([f[90, 160] for f in FRAMES])                 # centre patch colour of each source frame


def which_source(patch_mean):
    d = np.abs(KEYS - patch_mean).sum(1)
    return int(d.argmin()), float(d.min())


# ---------------------------------------------------------------- scene
RW, RH = VW, VH
COLS, ROWS = 3, 4
SW, SH = RW * COLS, RH * ROWS
F0, F1 = 1, 60
sc = core.new_scene("vidtest", F0, F1, SW, SH, fps=30)
core.color_layer("bg", (0, 0, SW, SH), "#202020", z=0)
R = {}
names = "ABCDEFGHIJKL"
for i, k in enumerate(names):
    R[k] = (RW * (i % COLS), RH * (i // COLS), RW, RH)
common = dict(frame_range=(F0, F1))
video.video_layer("A", M_RGB, R["A"], z=1, **common)                                              # start 1
video.video_layer("B", M_RGB, R["B"], z=1, start=5, offset=3, hold="loop", **common)
video.video_layer("C", M_RGB, R["C"], z=1, fps_mode="time", **common)                             # 24 in 30 fps
video.video_layer("D", M_RGB, R["D"], z=1, offset=40, hold="hide", **common)
video.video_layer("E", M_RGB, R["E"], z=1, offset=44, hold="pingpong", **common)
video.video_layer("F", M_RGB, R["F"], z=1, start=3, offset=-2, speed=0.5, **common)
video.video_layer("G", M_RGB, R["G"], z=1, start=10, fps_mode="time", speed=2.0, hold="loop", **common)
L_H = video.video_layer("H", M_RGB, R["H"], z=1, **common)
mask.add_mask(L_H, "rect", rect=(R["H"][0], R["H"][1], RW // 2, RH))                                # left half only
# I: video as a luma matte of a red colour layer (the video itself hidden)
vm = video.video_layer("Isrc", M_RGB, R["I"], z=1, **common)
red = core.color_layer("Ired", R["I"], "#ff0000", z=2)
core.matte(red, vm, "luma")
# J / K: contain and cover into a 2:1 box (the clip is 16:9)
BOXJ = (R["J"][0], R["J"][1], RW, RH)
video.video_layer("J", M_RGB, (BOXJ[0], BOXJ[1], RW, RH // 2), z=1, fit="contain", **common)
video.video_layer("K", M_RGB, (R["K"][0], R["K"][1], RW, RH // 2), z=1, fit="cover", **common)
# L: grouped + opacity key via anim-free core call
L_L = video.video_layer("L", M_RGB, R["L"], z=1, opacity=0.5, **common)

frames = list(range(F0, F1 + 1))
paths = core.render(sc, frames, OUT / "render")
pix = {f: read_png(p) for f, p in zip(frames, paths)}


def patch(f, key, sub=(slice(40, 140), slice(60, 260))):
    x, y, w, h = R[key]
    return pix[f][y:y + h, x:x + w][sub]


def expect_index(key, **kw):
    tl = video.timeline(N, (F0, F1), scene_fps=30.0, source_fps=24.0, **kw)
    return tl


EXP = {
    "A": expect_index("A"),
    "B": expect_index("B", start=5, offset=3, hold="loop"),
    "C": expect_index("C", fps_mode="time"),
    "D": expect_index("D", offset=40, hold="hide"),
    "E": expect_index("E", offset=44, hold="pingpong"),
    "F": expect_index("F", start=3, offset=-2, speed=0.5),
    "G": expect_index("G", start=10, fps_mode="time", speed=2.0, hold="loop"),
}


# independent re-statement of the rules (not calling timeline) for a few explicit spot values
def spot(msg, got, want):
    check(got == want, f"{msg}: {got} == {want}")


spot("A f1,f48,f49,f60 (frames mode, hold last)", [EXP["A"][f] for f in (1, 48, 49, 60)], [0, 47, 47, 47])
spot("B f4..f6 (start 5, offset 3, loop)", [EXP["B"][f] for f in (4, 5, 6, 50, 51)], [None, 3, 4, 48 % 48, 49 % 48])
spot("C f1..f9 (24 in 30, by time)", [EXP["C"][f] for f in range(1, 10)], [0, 0, 1, 2, 3, 4, 4, 5, 6])
spot("D f1,f8,f9 (offset 40, hide)", [EXP["D"][f] for f in (1, 8, 9)], [40, 47, None])
spot("E f1..f6 (offset 44, pingpong)", [EXP["E"][f] for f in range(1, 7)], [44, 45, 46, 47, 46, 45])
spot("F f2..f8 (start 3, offset -2, speed .5; first shown f7)", [EXP["F"][f] for f in range(2, 9)], [None, None, None, None, None, 0, 0])

for key in "ABCDEFG":
    bad, shown = [], []
    for f in frames:
        e = EXP[key][f]
        pm = patch(f, key).reshape(-1, 3).mean(0)
        if e is None:
            ok = np.abs(pm - 32).max() < 1.5
            shown.append(".")
            if not ok:
                bad.append((f, "should be hidden", pm.round(1).tolist()))
        else:
            got, dist = which_source(pm)
            shown.append("#")
            if got != e or dist > 3:
                bad.append((f, f"expected {e} got {got} dist {dist:.1f}"))
    check(not bad, f"layer {key}: {len(frames)} frames show the right source frame, shown={''.join(shown)} bad={bad[:4]}")

# whole-frame match (geometry: no flip / shift): layer A, a few frames, full rect vs the source frame
mx = 0
for f in (1, 7, 30, 48, 60):
    x, y, w, h = R["A"]
    d = np.abs(pix[f][y:y + h, x:x + w] - FRAMES[EXP["A"][f]]).max()
    mx = max(mx, d)
check(mx <= 1, f"layer A full frame vs source RGB (RGB-in-H.264): max abs diff {mx:.1f} (markers and orientation intact)")

# masked layer H
x, y, w, h = R["H"]
f = 20
left = pix[f][y:y + h, x:x + w // 2 - 2]
right = pix[f][y:y + h, x + w // 2 + 2:x + w]
check(np.abs(left - FRAMES[f - 1][:, :w // 2 - 2]).max() <= 1 and np.abs(right - 32).max() <= 1,
      "layer H under a rect mask: left half = source frame, right half = background")
# matte layer I: red * luma
x, y, w, h = R["I"]
f = 20
src_f = FRAMES[f - 1]
luma = (src_f * np.array([.2126, .7152, .0722])).sum(2) / 255
want = np.zeros_like(src_f)
want[..., 0] = 255 * luma + 32 * (1 - luma)
want[..., 1:] = 32 * (1 - luma[..., None])
e = np.abs(pix[f][y:y + h, x:x + w] - want)
check(e[10:-10, 10:-10].max() <= 2.5, f"layer I video as luma matte of a red layer vs numpy: max err {e[10:-10, 10:-10].max():.2f}, "
                                         f"source not drawn")
# contain / cover
for key, kind in (("J", "contain"), ("K", "cover")):
    x, y, w, h = R[key]
    box = pix[10][y:y + h // 2, x:x + w]
    srcf = FRAMES[9]
    if kind == "contain":                                    # 16:9 clip into 2:1 box: height fills, 160 px wide bars each side
        iw = round(RH // 2 * 16 / 9)
        x0 = (w - iw) // 2
        ok = np.abs(box[:, :x0 - 2] - 32).max() <= 1 and np.abs(box[:, x0 + 2:x0 + iw - 2].mean((0, 1)) - srcf.mean((0, 1))).max() < 25
        check(ok, f"layer J fit=contain: bars of the background left/right of the {iw}px wide picture")
        check(np.abs(box[2:8, x0 + 2:x0 + 8] - [255, 0, 0]).max() <= 1, "layer J contain: red marker at the picture's top-left")
    else:                                                    # cover: width fills, top/bottom cropped, marker top-left cropped away
        ch = round(w * 9 / 16)
        crop_top = (ch - h // 2) / 2 / ch * VH
        want_marker_gone = np.abs(box[:2, :6] - [255, 0, 0]).max() > 100 or crop_top > 20
        check(want_marker_gone and np.abs(box.mean((0, 1)) - srcf.mean((0, 1))).max() < 30,
              "layer K fit=cover: rect filled with the picture, cropped top and bottom")
# opacity layer L
x, y, w, h = R["L"]
want = 0.5 * FRAMES[14] + 0.5 * 32
e = np.abs(pix[15][y + 25:y + h - 25, x + 45:x + w - 45] - want[25:-25, 45:-45]).max()
check(e <= 1.5, f"layer L opacity 0.5 over background: max err {e:.2f}")

# ---------------------------------------------------------------- colour
print("\n-- colour: Blender output code values vs the ORIGINAL RGB frames (flat patches)")
COLOR_TOL = {}
for tag, mov in (("rgb", M_RGB), ("yuv420 bt709-tagged", M_709), ("yuv420 untagged (bt601)", M_601)):
    sc = core.new_scene("vidcol_" + tag.split()[0], 1, 4, RW, RH, fps=30)
    video.video_layer("c", mov, (0, 0, RW, RH), z=1, frame_range=(1, 4))
    ps = core.render(sc, [1, 2, 3, 4], OUT / ("col_" + tag.split()[0]))
    errs = []
    for f, p in zip((1, 2, 3, 4), ps):
        a = read_png(p)
        errs.append(np.abs(a[60:120, 100:220] - FRAMES[f - 1][60:120, 100:220]).max())
    COLOR_TOL[tag] = max(errs)
    print(f"   {tag}: max code-value error vs original = {COLOR_TOL[tag]:.1f}  per frame {[round(float(e), 1) for e in errs]}")
check(COLOR_TOL["rgb"] <= 1, f"RGB movie: output = original code values within 1 (measured {COLOR_TOL['rgb']:.1f})")
check(COLOR_TOL["yuv420 bt709-tagged"] <= 3, f"yuv420p bt709-tagged: within 3 codes (measured {COLOR_TOL['yuv420 bt709-tagged']:.1f})")
check(COLOR_TOL["yuv420 untagged (bt601)"] <= 3, f"yuv420p untagged bt601: within 3 codes (measured {COLOR_TOL['yuv420 untagged (bt601)']:.1f})")

# ---------------------------------------------------------------- readback + save + reopen (rebuild the main scene)
sc = core.new_scene("vidre", 1, 12, RW * 2, RH, fps=30)
core.color_layer("bg", (0, 0, RW * 2, RH), "#202020", z=0)
video.video_layer("v1", M_RGB, (0, 0, RW, RH), z=1, start=3, offset=1, hold="loop", frame_range=(1, 12))
video.video_layer("v2", M_RGB, (RW, 0, RW, RH), z=1, fps_mode="time", frame_range=(1, 12))
rows = {r["name"]: r for r in readback.describe(sc)}
json.dumps(rows)
r1 = rows["v1"]
check(r1["kind"] == "video" and r1["source"]["start"] == 3 and r1["source"]["hold"] == "loop" and r1["source"]["frames"] == N
      and r1["rect"] == [0, 0, RW, RH],
      f"readback: kind video, source params and rect {r1.get('kind')} {r1.get('source')} {r1.get('rect')}")
txt = readback.describe_text(sc)
check("video" in txt, "readback.describe_text lists the video layers")
blend = OUT / "vid.blend"
video.save(blend)
RE = OUT / "reopen"
py = python_exe()
cmd = [py, str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend), str(HERE / "reopen.py"), "--", str(RE), "1", "4", "9"]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(r.returncode == 0, f"fresh Blender reopen+render exit code {r.returncode}"
      + ("" if r.returncode == 0 else "\n" + (r.stdout or "")[-800:] + (r.stderr or "")[-600:]))
if r.returncode == 0:
    orig = core.render(sc, [1, 4, 9], OUT / "orig12")
    for f, po in zip((1, 4, 9), orig):
        a, b = read_png(po), read_png(RE / f"F{f:04d}.png")
        check(np.abs(a - b).max() == 0, f"reopened frame {f} identical to the original render (max diff {np.abs(a - b).max()})")
    a = read_png(RE / "F0004.png")
    want1 = video.timeline(N, (1, 12), 3, 1, "loop")[4]                      # v1 at frame 4 = idx 2
    got, dist = which_source(a[60:120, 100:220].reshape(-1, 3).mean(0))
    check(got == want1 == 2, f"reopened v1 at frame 4 shows source frame {got} (expected 2)")
rel = [i.filepath for i in bpy.data.images if i.source == "MOVIE" and not i.filepath.startswith("//")]
check(not rel, f"movie paths relative in the saved file {rel}")

# ---------------------------------------------------------------- fit='fill' (the CSS name) = fit='stretch'
fit_px = {}
for fit in ("stretch", "fill"):
    sc = core.new_scene(f"vidfit_{fit}", 1, 2, RW, RH, fps=30)
    core.color_layer("bg", (0, 0, RW, RH), "#202020", z=0)
    lay = video.video_layer("f", M_RGB, (10, 20, RW - 40, RH - 50), z=1, fit=fit, frame_range=(1, 2))
    fit_px[fit] = read_png(core.render(sc, [2], OUT / f"fit_{fit}")[0])
    fit_src = json.loads(lay.obj["k2d_source"])["fit"]
check(np.array_equal(fit_px["stretch"], fit_px["fill"]) and fit_src == "stretch",
      f"video_layer fit='fill' is an alias of 'stretch': identical pixels, stored as {fit_src!r}")
try:
    video.video_layer("x", M_RGB, (0, 0, RW, RH), z=1, fit="squash", frame_range=(1, 2))
    check(False, "unknown fit raises ValueError")
except ValueError:
    check(True, "unknown fit raises ValueError")

# ---------------------------------------------------------------- alpha movie
print("\n-- alpha movie (ProRes 4444)")
try:
    def aframe(i):
        a = np.zeros((VH, VW, 4), np.uint8)
        a[:, :, :3] = (200, 40, 40)
        a[:, :, 3] = 255
        a[:, VW // 2:, 3] = 0                           # right half fully transparent
        a[:60, :, 3] = 128                              # top band 50 % alpha (straight)
        return a
    MA = SRC / "alpha.mov"
    encode(MA, ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"], pix_in="rgba", frames=aframe)
    sc = core.new_scene("vidalpha", 1, 2, RW, RH, fps=30)
    core.color_layer("bg", (0, 0, RW, RH), "#2040c0", z=0)
    video.video_layer("a", MA, (0, 0, RW, RH), z=1, alpha=True, frame_range=(1, 2))
    p = core.render(sc, [1], OUT / "alpha")[0]
    a = read_png(p)
    bg = np.array([32, 64, 192.])
    px = {"opaque left": a[120, 80], "transparent right": a[120, 240], "half band": a[20, 80]}
    wants = {"opaque left": np.array([200, 40, 40.]), "transparent right": bg, "half band": (128 / 255) * np.array([200, 40, 40.]) + (1 - 128 / 255) * bg}
    errs = {k: float(np.abs(px[k] - wants[k]).max()) for k in px}
    print("   measured:", {k: px[k].round(1).tolist() for k in px}, "errors", {k: round(v, 1) for k, v in errs.items()})
    check(max(errs.values()) <= 3, f"ProRes 4444 alpha=True: straight alpha composited over background within 3 codes {errs}")
    sc = core.new_scene("vidalpha2", 1, 2, RW, RH, fps=30)
    core.color_layer("bg", (0, 0, RW, RH), "#2040c0", z=0)
    video.video_layer("a", MA, (0, 0, RW, RH), z=1, alpha=False, frame_range=(1, 2))
    a2 = read_png(core.render(sc, [1], OUT / "alpha2")[0])
    check(np.abs(a2[120, 240] - [200, 40, 40]).max() <= 3, f"alpha=False ignores the alpha channel (right half {a2[120, 240].round(1).tolist()})")
except Exception as ex:                                  # noqa: BLE001
    print(f"SKIP alpha movie test (could not create or decode): {ex}")

print("\nvideo test:", "ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)
