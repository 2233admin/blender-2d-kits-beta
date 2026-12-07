"""Rebuild two reference frames with blender2dkits.halftone and compare with the author's private reference frames on rows
132-947 (skipped when that data is missing).
Run (from the folder that contains blender2dkits/): python blender2dkits/tools/run.py blender2dkits/tests/halftone/run.py"""
import os, sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
PVROOT = Path(os.environ.get("BLENDER2DKITS_PV_ROOT") or ROOT)  # private PV data (optional): BLENDER2DKITS_PV_ROOT, else next to the package
if not (PVROOT / "pv/common/late.py").is_file() or not (PVROOT / "pv/out/op1").is_dir():
    print(f"RESULT: SKIPPED (needs private PV data: {PVROOT / 'pv/common'} and {PVROOT / 'pv/out/op1'})")
    sys.exit(0)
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
print("FAIL" if fail else "PASS")
sys.exit(1 if fail else 0)
