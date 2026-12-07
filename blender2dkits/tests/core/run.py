"""blender2dkits.core test: rebuild three reference frames with the core API only (needs the author's private data, else skipped).

Run:  python blender2dkits/tools/run.py blender2dkits/tests/core/run.py
Compares rows 132-947 against the private reference frames of the original port, if present (MAE target <= 0.1); that part
is skipped when they are missing.
Also checks multiply / screen / soft_light against a numpy implementation of the W3C formulas.
"""
import os, sys
from pathlib import Path
LAB = Path(os.environ.get('BL_LAB_ROOT', Path(__file__).resolve().parents[3]))
PVROOT = Path(os.environ.get("BLENDER2DKITS_PV_ROOT") or LAB)  # private PV data (optional): BLENDER2DKITS_PV_ROOT, else next to the package
sys.path.insert(0, str(LAB))
from blender2dkits import core

DATA = PVROOT / 'pv' / 'data'
REF = PVROOT / 'pv' / 'out' / 'op1'
OUT = Path(__file__).resolve().parent / 'out'
TARGET = 0.1
BAR, PH = 132, 816   # picture rows 132..947


def logo_pop():
    sc = core.new_scene('01_logo_pop', 879, 881, letterbox=(BAR, 1080 - BAR - PH))
    pic = (0, BAR, 1920, PH)
    core.gradient_layer('Prism dark', pic, [(0, '#281642', 1), (.5, '#5C2878', 1), (1, '#1A1230', 1)], z=1, bbox=True)
    core.poly_layer('Left shard', [(x, y + BAR) for x, y in [(120, 0), (640, 0), (380, 816), (0, 580)]], '#A65CF5',
                    z=2, opacity=.28)
    core.poly_layer('Right shard', [(x, y + BAR) for x, y in [(1180, 0), (1760, 0), (1920, 620), (1340, 816)]],
                    '#E05AA8', z=3, opacity=.24)
    for f in range(879, 882):
        L = core.image_layer(f'logo{f}', DATA / 'vector' / f'logo{f}.png', pic, z=5)
        core.visible(L, f, f, sc)
    return sc


def blend_check():
    """Two colour layers per blend mode on a flat backdrop vs numpy W3C formulas (8-bit code values)."""
    import numpy as np
    sc = core.new_scene('blend', 1, 1, width=64, height=64)
    base = (0.2, 0.6, 0.9)
    src = (0.7, 0.3, 0.1)
    a = 0.6
    core.color_layer('base', (0, 0, 64, 64), base, z=1)
    core.color_layer('src', (0, 0, 64, 64), src, z=2, opacity=a, blend=MODE)
    core.render(sc, [1], OUT / f'blend_{MODE}')
    return base, src, a


def w3c(mode, b, s):
    import numpy as np
    b, s = np.array(b), np.array(s)
    if mode == 'multiply':
        return b * s
    if mode == 'screen':
        return b + s - b * s
    d = np.where(b <= .25, ((16 * b - 12) * b + 4) * b, np.sqrt(b))
    return np.where(s <= .5, b - (1 - 2 * s) * b * (1 - b), b + (2 * s - 1) * (d - b))


if __name__ == '__main__':
    import numpy as np
    from blender2dkits import comp, fx
    sc = core.new_scene('adjustment_show', 1, 3, width=64, height=32)
    core.color_layer('base', (0, 0, 64, 32), '#ff0000', z=1)
    flash = core.color_layer('flash', (0, 0, 64, 32), '#00ff00', z=2)
    core.show(flash, [3])
    grade = comp.adjustment_layer('grade', 3, effects=[fx.invert(1)])
    core.show(grade, [1, 3])
    core.show(grade.obj, [2])                 # replace only the adjustment schedule
    paths = core.render(sc, [1, 2, 3], OUT / 'adjustment_show')
    for frame, (path, rgb) in enumerate(zip(paths, [(255, 0, 0), (0, 255, 255), (0, 255, 0)]), 1):
        sc.frame_set(frame)
        assert flash.obj.hide_render == (frame != 3) and flash.obj.hide_viewport == (frame != 3)
        assert np.allclose(core.pixels(path)[16, 32], rgb, atol=1), (path, rgb)

    worst = 0
    ok = True
    have_ref = all((DATA / 'vector' / f'logo{f}.png').is_file() and (REF / f'F{f:04d}.png').is_file() for f in (879, 880, 881))
    if have_ref:
        sc = logo_pop()
        out = OUT / 'logo_pop'
        core.render(sc, [879, 880, 881], out)
        core.save(OUT / 'logo_pop.blend')
        for f in (879, 880, 881):
            m = core.mae(out / f'F{f:04d}.png', REF / f'F{f:04d}.png', rows=(BAR, BAR + PH - 1))
            worst = max(worst, m)
            print(f'F{f:04d} MAE rows 132-947 = {m:.5f}')
        ok = worst <= TARGET
    else:
        print(f'SKIP logo-pop comparison: private data not found ({DATA / "vector"}, {REF}); only the blend-mode checks run')
    # blend modes
    for MODE in ('multiply', 'screen', 'soft_light'):
        base, src, a = blend_check()
        px = core._pixels(OUT / f'blend_{MODE}' / 'F0001.png')[32, 32]
        exp = (np.array(base) * (1 - a) + w3c(MODE, base, src) * a) * 255 if MODE != 'normal' else None
        err = float(np.abs(px - exp).max())
        print(f'blend {MODE}: got {px} expected {np.round(exp, 1)} max err {err:.2f}')
        ok = ok and err <= 1.5
    print('PASS' if ok else 'FAIL', f'(worst logo MAE {worst:.5f}, target {TARGET})')
    sys.exit(0 if ok else 1)
