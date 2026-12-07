"""blender2dkits genfx test: four_color_gradient_layer, cell_pattern_layer, noise, light_rays, lens_flare on rendered PNG pixels.

Run from the folder that contains the blender2dkits package:  python local_env.py run tests/genfx/run.py
(or from the folder that contains blender2dkits/: python blender2dkits/tools/run.py blender2dkits/tests/genfx/run.py)

Light suite (1-3 checks per effect): closed-form numpy references where cheap (4-colour inverse-distance weights, contrast 0,
invert, noise statistics), defining properties elsewhere (ray direction, threshold respected, flare centre and ghost axis),
one keyed-parameter check per kind (effect param, layer key) and one save + reopen check.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy  # noqa: F401
import numpy as np
from blender2dkits import core, fx, genfx, readback
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
MAXERR = {}
W, H = 256, 160
LUMA = np.array([.2126, .7152, .0722])


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def cmp(label, got, exp, tol, group):
    err = float(np.abs(np.asarray(got, float) - np.asarray(exp, float)).max())
    check(err <= tol + 1e-6, f"{label}: max err {err:.3f} (tol {tol})")
    MAXERR[group] = max(MAXERR.get(group, 0.0), err)
    return err


def render(tag, make, frames=(1,)):
    sc = core.new_scene(tag, 1, max(frames), width=W, height=H)
    make()
    out = [core.pixels(p) for p in core.render(sc, list(frames), OUT / tag)]
    return out[0] if len(frames) == 1 else out


# ================================================================================ registry
print("== registry")
cat = {r["id"]: r for r in fx.catalog()}
for k in genfx.IDS:
    check(k in cat and cat[k]["stage"] == "comp", f"{k} registered, comp stage")
check(all(p["keyable"] for i in genfx.IDS for p in cat[i]["params"] if p["type"] == "float"),
      "every float parameter of noise / light_rays / lens_flare is keyable")
check(fx.lens_flare(type="105mm Prime").params["type"] == "prime105", "lens_flare type '105mm Prime' -> 'prime105'")

# ================================================================================ 4-color gradient
print("== four_color_gradient_layer")
PTS = [(30, 20), (220, 30), (40, 140), (200, 130)]
COLS = ["#ff3060", "#ffd040", "#3080ff", "#20e0a0"]
CV = np.array([core.rgba(c)[:3] for c in COLS])


def fc_ref(blend_amount):
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    d = np.stack([np.hypot(xx - px, yy - py) for px, py in PTS])
    dmin = d.min(0)
    w = ((dmin + 1e-3) / (d + 1e-3)) ** (genfx.FOUR_COLOR_BLEND_K / blend_amount)
    return np.einsum("khw,kc->hwc", w, CV) / w.sum(0)[..., None] * 255


for ba in (100.0, 40.0):
    got = render(f"fc_{int(ba)}", lambda: genfx.four_color_gradient_layer("g", (0, 0, W, H), PTS, COLS, blend_amount=ba))
    cmp(f"blend_amount {ba}: inverse-distance weights, p = 200 / {ba}", got, fc_ref(ba), 1.5, "four_color_gradient")

# ================================================================================ cell pattern
print("== cell_pattern_layer")


def cell(tag, frames=(1,), keys=None, **kw):
    def make():
        L = genfx.cell_pattern_layer("c", (0, 0, W, H), size=40, **kw)
        for k in keys or ():
            genfx.key_cell_pattern(L, **k)
    return render(tag, make, frames)


c0 = cell("cell_cry", cell_type="crystals")
ci = cell("cell_cry_inv", cell_type="crystals", invert=True)
cmp("invert: v + inverted v = 255", c0 + ci, np.full_like(c0, 255), 1.0, "cell_pattern")
cflat = cell("cell_c0", cell_type="bubbles", contrast=0)
cmp("contrast 0: flat 0.5 grey", cflat, np.full_like(cflat, 127.5), 0.6, "cell_pattern")
types = {t: cell(f"cell_{t}", cell_type=t) for t in ("bubbles", "plates", "tubular")}
check(all(float(np.abs(types[a] - types[b]).mean()) > 20 for a, b in (("bubbles", "plates"), ("plates", "tubular"), ("bubbles", "tubular")))
      and float(c0.std()) > 30, "cell types differ from each other and have contrast")
ev = cell("cell_evo", (1, 2, 3), keys=[dict(evolution=0, frame=1, curve="linear"), dict(evolution=40, frame=3)], cell_type="bubbles")
e20 = cell("cell_e20", cell_type="bubbles", evolution=20)
cmp("keyed evolution 0 -> 40 (linear): frame 2 == static evolution 20", ev[1], e20, 1.0, "cell_pattern")
check(float(np.abs(ev[2] - ev[0]).mean()) > 3, f"evolution moves the cells (frame 1 -> 3 mean |diff| {np.abs(ev[2] - ev[0]).mean():.2f})")

# ================================================================================ noise
print("== noise")
GREY = (0.5, 0.5, 0.5, 1.0)


def noise(tag, frames=(1,), color=GREY, **kw):
    return render(tag, lambda: core.color_layer("c", (0, 0, W, H), color, effects=[fx.noise(**kw)]), frames)


nm = noise("noise_mono", (1, 2), amount=0.5, color_noise=0)
sd_exp = 0.5 * genfx.NOISE_GAIN * 255 / np.sqrt(12)
sd = float(nm[0][..., 0].std())
check(abs(nm[0].mean() - 127.5) < 1.5 and abs(sd / sd_exp - 1) < 0.05,
      f"amount 0.5: uniform noise, mean {nm[0].mean():.2f} ~ 127.5, stdev {sd:.2f} ~ {sd_exp:.2f} (5 %)")
MAXERR["noise stdev error %"] = abs(sd / sd_exp - 1) * 100
cc = np.corrcoef(nm[0][..., 0].ravel(), nm[1][..., 0].ravel())[0, 1]
check(float(np.abs(nm[0][..., 0] - nm[0][..., 1]).max()) == 0 and abs(cc) < 0.05,
      f"color_noise 0: R = G = B; frames 1 / 2 uncorrelated (r = {cc:.3f})")
nc = noise("noise_col", amount=0.5)
check(abs(np.corrcoef(nc[..., 0].ravel(), nc[..., 1].ravel())[0, 1]) < 0.05, "color_noise 1: independent R and G noise")
BRIGHT = (0.9, 0.9, 0.9, 1.0)
ncl = noise("noise_clip", amount=0.8, color=BRIGHT)
nwr = noise("noise_wrap", amount=0.8, color=BRIGHT, clip=0)
check(ncl.min() >= 0.9 * 255 - 0.4 * 255 - 1 and (ncl == 255).mean() > 0.2 and (nwr < 60).mean() > 0.15,
      f"clip 1 clamps at 255 ({(ncl == 255).mean():.2f} of pixels), clip 0 wraps bright pixels to dark ({(nwr < 60).mean():.2f})")

# ================================================================================ light rays
print("== light_rays")
SQ = (110, 60, 30, 30)        # bright square; source point to its right -> rays stream to the left


def rays(tag, frames=(1,), keys=None, **kw):
    def make():
        core.color_layer("bg", (0, 0, W, H), "#101018")
        L = core.color_layer("sq", SQ, "#ffffff", z=2, effects=[fx.light_rays(**kw)] if kw or keys else None)
        for (param, value, frame, curve) in keys or ():
            fx.of(L)[0].key(param, value, frame, curve=curve)
    return render(tag, make, frames)


plain = rays("rays_plain")
r1 = rays("rays_1", center=(170, 75), intensity=1.0, length=0.5, threshold=0.5)
lum = r1 @ LUMA
left, right = float(lum[68:82, 70:105].mean()), float(lum[68:82, 145:165].mean())
check(left > right + 15 and right < 30, f"rays stream away from the source (left of square {left:.1f}, right {right:.1f})")
rv = rays("rays_v", center=(125, 140), length=0.5, threshold=0.5) @ LUMA      # source below: rays stream up (y is down)
up, down = float(rv[30:56, 118:132].mean()), float(rv[95:120, 118:132].mean())
check(up > down + 15, f"source below the square: rays stream upward (above {up:.1f}, below {down:.1f}); Sun Position y = 1 - y / H")
rhi = rays("rays_thr", center=(170, 75), threshold=1.5)
cmp("threshold above the square's luma: no rays (== plain)", rhi, plain, 1.0, "light_rays")
rk = rays("rays_key", (1, 2, 3), keys=[("intensity", 0.0, 1, "linear"), ("intensity", 1.0, 3, None)],
          center=(170, 75), length=0.5, threshold=0.5)
cmp("keyed intensity 0 (frame 1) == no effect", rk[0], plain, 1.0, "light_rays")
cmp("keyed intensity 1 (frame 3) == static intensity 1", rk[2], r1, 1.0, "light_rays")

# ================================================================================ lens flare
print("== lens_flare")
FC = (190.0, 40.0)


def flare(tag, **kw):
    return render(tag, lambda: core.color_layer("bg", (0, 0, W, H), "#000000", effects=[fx.lens_flare(center=FC, **kw)]))


f1 = flare("flare_zoom")
fl = f1 @ LUMA
ys, xs = np.nonzero(fl >= fl.max() - 2)
cx_, cy_ = xs.mean() + 0.5, ys.mean() + 0.5
check(abs(cx_ - FC[0]) <= 1 and abs(cy_ - FC[1]) <= 1 and len(xs) < 200,
      f"the brightest spot is centred on the flare centre ({cx_:.2f}, {cy_:.2f}), {len(xs)} px")
ax = np.array([W / 2 - FC[0], H / 2 - FC[1]])         # axis flare centre -> frame centre and beyond
perp = np.array([-ax[1], ax[0]]) / np.hypot(*ax)
on, off = [], []
for t in np.linspace(1.2, 2.0, 9):                     # beyond the frame centre, where the ghosts are
    p = np.array(FC) + t * ax
    q = p + perp * 45                                  # same distance along the axis, 45 px to the side
    for (px, py), acc in (((p[0], p[1]), on), ((q[0], q[1]), off)):
        if 0 <= px < W and 0 <= py < H:
            acc.append(fl[int(py), int(px)])
check(np.mean(on) > np.mean(off) + 3, f"ghosts lie on the axis through the frame centre (on {np.mean(on):.1f}, off {np.mean(off):.1f})")
f0 = flare("flare_off", brightness=0)
check(float(f0.max()) == 0, "brightness 0: no flare")

# ================================================================================ save + reopen
print("== save / reopen")
sc = core.new_scene("persist", 1, 3, width=W, height=H)
G = genfx.four_color_gradient_layer("grad", (0, 0, W, H), PTS, COLS, z=1)
genfx.key_four_color_gradient(G, points=[(30, 20), None, None, None], frame=1, curve="linear")
genfx.key_four_color_gradient(G, points=[(120, 80), None, None, None], colors=[None, "#ffffff", None, None], frame=3)
C = genfx.cell_pattern_layer("cells", (0, 0, W, H), cell_type="pillow", size=30, z=2, opacity=0.5, blend="multiply")
genfx.key_cell_pattern(C, evolution=0, frame=1, curve="linear")
genfx.key_cell_pattern(C, evolution=60, frame=3)
S = core.color_layer("sq", SQ, "#ffffff", z=3, effects=[fx.noise(0.2), fx.light_rays(center=(170, 75), length=0.4),
                                                        fx.lens_flare(center=FC, type="prime105")])
hs = fx.of(S)
hs[2].key("center_x", 190.0, 1, curve="ease-in-out")
hs[2].key("center_x", 80.0, 3)
FRS = [1, 2, 3]
orig = [core.pixels(p) for p in core.render(sc, FRS, OUT / "persist")]
desc = json.loads(json.dumps(readback.describe(sc), sort_keys=True))
row = {r_["name"]: r_ for r_ in desc}
check(row["grad"].get("kind") == "four_color_gradient" and row["cells"].get("kind") == "cell_pattern"
      and [e["id"] for e in row["sq"]["effects"]] == ["noise", "light_rays", "lens_flare"],
      "describe: layer kinds four_color_gradient / cell_pattern and the effect stack")
check(float(np.abs(orig[0] - orig[2]).mean()) > 3, "the persisted scene animates")
blend = OUT / "persist.blend"
core.save(blend)
RE = OUT / "persist_reopen"
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(blend),
       str(HERE / "reopen.py"), "--", str(RE)] + [str(f) for f in FRS]
res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(res.returncode == 0, f"fresh Blender reopen+render exit code {res.returncode}"
      + ("" if res.returncode == 0 else "\n" + (res.stdout or "")[-900:] + (res.stderr or "")[-400:]))
if res.returncode == 0:
    ds = [float(np.abs(core.pixels(RE / f"F{f:04d}.png") - orig[i]).max()) for i, f in enumerate(FRS)]
    check(max(ds) == 0, f"reopened frames identical to the original render (max diff {max(ds):.0f})")
    check(json.loads((RE / "describe.json").read_text()) == desc, "readback.describe rows identical after reopen")

print("\nmax errors (code values): " + ", ".join(f"{k} {v:.2f}" for k, v in MAXERR.items()))
print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
