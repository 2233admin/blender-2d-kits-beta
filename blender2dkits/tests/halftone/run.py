"""blender2dkits.halftone tests.

1. API checks (no private data): `return_coverage`, `transparent_paper`, `size=None`, against a numpy version of the screen.
2. Rebuild two reference frames with blender2dkits.halftone and compare with the author's private reference frames on rows
   132-947 (a `SKIP` line when that data is missing).
Run (from the folder that contains blender2dkits/): python blender2dkits/tools/run.py blender2dkits/tests/halftone/run.py"""
import os, sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
PVROOT = Path(os.environ.get("BLENDER2DKITS_PV_ROOT") or ROOT)  # private PV data (optional): BLENDER2DKITS_PV_ROOT, else next to the package
sys.path.insert(0, str(ROOT))
import shutil
import bpy
import numpy as np
from blender2dkits import core, halftone as ht

HERE = ROOT / "blender2dkits/tests/halftone"
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True, exist_ok=True)
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


# ---------------------------------------------------------------- API checks
W0, H0, CELL = 128, 80, 8.0
ramp = (np.arange(W0) + 0.5) / W0                                   # tone 0 -> 1 left to right (linear ramp, texel centres)


def tone():                                   # core.new_scene clears the file's images: make the tone map inside each scene
    return core.data_image("ht_tone", np.tile(ramp, (H0, 1)))



def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ht_render(tag, build, under=None):
    sc = core.new_scene(tag, 1, 1, width=W0, height=H0, fps=30)
    if under is not None:
        core.color_layer("bg", (0, 0, W0, H0), under, z=1)
    core.shader_layer("ht", (0, 0, W0, H0), build, z=2)
    return core.pixels(core.render(sc, [1], OUT / tag)[0]).astype(float)


def cov_build(**kw):
    def build(g, px):
        col, cov = ht.halftone(g.tree, None, tone_image=tone(), cell=CELL, angle=0.0, filter="exact", return_coverage=True, **kw)
        return g.join_color(cov, cov, cov), 1.0
    return build


# numpy version of the screen (angle 0): tone read at the cell centre, k = 1 - tone, radius = merge k^2
yy, xx = np.mgrid[0:H0, 0:W0]
qx, qy = (xx + 0.5) / CELL, (yy + 0.5) / CELL
cx = (np.floor(qx) + 0.5) * CELL
tone_ref = np.clip(cx / W0, 0, 1)
k = 1 - tone_ref
dist = np.hypot(np.mod(qx, 1) * 2 - 1, np.mod(qy, 1) * 2 - 1)
cov_ref = 0.9 * smooth(-0.14, 0.10, 1.52 * k * k - dist) * (k > 0.02 - 1e-8)

got = ht_render("ht_cov", cov_build())[..., 0] / 255.0
err = float(np.abs(got - cov_ref).max())
check(err * 255 <= 2.5, f"return_coverage: the Coverage output matches the numpy screen (max err {err * 255:.2f} code values, "
      f"left half {got[:, :16].mean():.2f}, right edge {got[:, -8:].mean():.3f})")


def col_build(**kw):
    def build(g, px):
        col, cov = ht.halftone(g.tree, None, tone_image=tone(), cell=CELL, angle=0.0, filter="exact", return_coverage=True,
                               ink_color=(0, 0, 0, 1), paper_color=(1, 1, 1, 1), **kw)
        return col, 1.0
    return build


got_col = ht_render("ht_col", col_build())[..., 0] / 255.0
check(float(np.abs(got_col - (1 - got)).max()) * 255 <= 1.5,
      f"return_coverage: colour = mix(paper, ink, coverage) (white / black -> 1 - coverage, max diff "
      f"{float(np.abs(got_col - (1 - got)).max()) * 255:.2f})")


def tp_build(**kw):
    def build(g, px):
        return ht.halftone(g.tree, None, tone_image=tone(), cell=CELL, angle=0.0, filter="exact", transparent_paper=True,
                           ink_color=(1.0, 0.0, 0.0, 1.0), **kw)
    return build


grey = ht_render("ht_tp", tp_build(), under=(0.5, 0.5, 0.5, 1))
paper = grey[:, -8:]                                              # right edge: tone 1 -> no dots
dots = grey[:, :8]                                                # left edge: full ink, fused dots
check(float(np.abs(paper - 127.5).max()) <= 1.0 and float(np.abs(grey[..., 1] - 127.5 * (1 - cov_ref)).max()) <= 2.5
      and dots[..., 0].mean() > 0.9 * 255 * 0.9 and dots[..., 1].mean() < 20,
      f"transparent_paper: no paper (right edge stays the grey below, {paper[..., 0].mean():.1f}), dots are the solid ink colour "
      f"(left edge R {dots[..., 0].mean():.0f} G {dots[..., 1].mean():.0f})")

opaque = ht_render("ht_op", lambda g, px: (ht.halftone(g.tree, None, tone_image=tone(), cell=CELL, angle=0.0, filter="exact",
                                                       ink_color=(1.0, 0.0, 0.0, 1.0)), 1.0), under=(0.5, 0.5, 0.5, 1))
check(float(np.abs(opaque[:, -8:] - 255).max()) <= 1.0, "the default (paper colour) still covers what is below: right edge white")


def under_build(under_alpha):
    def build(g, px):
        pic = g.join_color(0.0, 1.0, 0.0)
        return ht.halftone(g.tree, pic, tone_image=tone(), cell=CELL, angle=0.0, filter="exact", transparent_paper=True,
                           ink_color=(1.0, 0.0, 0.0, 1.0), under_alpha=under_alpha)
    return build


ua = ht_render("ht_ua", under_build(1.0), under=(0.5, 0.5, 0.5, 1))
check(float(np.abs(ua[..., 1] - 255).max()) <= 1.0 and float(np.abs(ua[..., 0]).max()) <= 1.0,
      "transparent_paper + input_socket, under_alpha 1: the picture (green) shows everywhere, alpha 1")

# size=None: the scene size
a_ = ht_render("ht_size_none", lambda g, px: (ht.halftone(g.tree, None, tone_image=tone(), cell=CELL, filter="exact"), 1.0))
b_ = ht_render("ht_size_exp", lambda g, px: (ht.halftone(g.tree, None, tone_image=tone(), cell=CELL, filter="exact",
                                                         size=(W0, H0)), 1.0))
c_ = ht_render("ht_size_old", lambda g, px: (ht.halftone(g.tree, None, tone_image=tone(), cell=CELL, filter="exact",
                                                         size=(1920, 816)), 1.0))
check(float(np.abs(a_ - b_).max()) == 0 and float(np.abs(a_ - c_).max()) > 40,
      f"size=None reads the scene size (= size=({W0}, {H0}), max diff {float(np.abs(a_ - b_).max()):.0f}; the old default "
      f"(1920, 816) differs by {float(np.abs(a_ - c_).max()):.0f})")

if not (PVROOT / "pv/common/late.py").is_file() or not (PVROOT / "pv/out/op1").is_dir():
    print(f"SKIP private PV frame comparison (needs {PVROOT / 'pv/common'} and {PVROOT / 'pv/out/op1'})")
    print(f"{len(FAIL)} failure(s)")
    sys.exit(1 if FAIL else 0)

sys.path.insert(0, str(PVROOT / "pv/common"))
from late import *          # read-only reuse of the PV scene scaffolding
from scene import image
import bpy
import numpy as np
sys.path.insert(0, str(ROOT))
from blender2dkits import halftone as ht

HERE = ROOT / "blender2dkits/tests/halftone"
OUT = HERE / "out"
REF = PVROOT / "pv/out/op1"
TARGET = 0.1
OUT.mkdir(exist_ok=True)

s = Stage('blender2dkits_halftone_test', 921, 922, ['Paper', 'Screen', 'Lines', 'Frame'])
s.out = OUT                      # never write into pv/out
s.blends = OUT / "blends"
for f in (921, 922):
    s.solid('White stock', '#ffffff', 'Paper', 1, f=f)
    s.vector('marks' + str(f), 'Paper', 2, f)
    p = Paint(f'blender2dkits halftone {f}'); uv = p.uv()
    tone = image(FX / f'print12_ht_F{f}.png')
    cont, _ = p.tex(FX / f'print12_cont_F{f}.png', uv)
    _, a = p.tex(FX / f'print12_alpha_F{f}.png', uv)
    col = ht.halftone(p.tree, cont, tone_image=tone, uv=uv, size=(W, H), under_alpha=a)
    s.rect(p.mat.name, 'Screen', 1, p.finish(col), f)
    lines(s, f, 'Lines', 1)
c = s.comp
m = c.node('ShaderNodeMix', 'Isolated print group - multiply')
m.data_type = 'RGBA'; m.blend_type = 'MULTIPLY'; m.inputs[0].default_value = 1
put(c.tree, m.inputs[6], c.layer('Paper')); put(c.tree, m.inputs[7], c.layer('Screen'))
# same as late.finish(), spelled out
frame_overlay(s)
anim = c.tree.animation_data
if anim and anim.action:
    for layer in anim.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    for pt in curve.keyframe_points:
                        pt.interpolation = 'CONSTANT'
                    curve.update()
s.save_render(c.over(m.outputs[2], c.layer('Lines')))


def load(path):
    im = bpy.data.images.load(str(path), check_existing=False)
    im.colorspace_settings.name = 'Non-Color'
    w, h = im.size
    px = np.array(im.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, :3] * 255
    return np.rint(px)


fail = False
for f in (921, 922):
    a = load(OUT / f"F{f:04}.png")[132:948]
    b = load(REF / f"F{f:04}.png")[132:948]
    d = np.abs(a - b)
    mae = d.mean()
    print(f"F{f:04}: MAE={mae:.4f}  max={d.max():.0f}  px!=0: {(d.max(axis=2) > 0).mean()*100:.3f}%  (target <= {TARGET})")
    fail |= mae > TARGET
fail |= bool(FAIL)
print("FAIL" if fail else "PASS")
sys.exit(1 if fail else 0)
