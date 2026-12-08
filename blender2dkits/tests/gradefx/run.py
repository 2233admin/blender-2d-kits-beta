"""blender2dkits gradefx test: color_balance, lumetri, color_corrector, hue_curves, unsharp_mask, halation on rendered PNG pixels.

Run from the folder that contains the blender2dkits package:  python local_env.py run tests/gradefx/run.py
(or from the folder that contains blender2dkits/: python blender2dkits/tools/run.py blender2dkits/tests/gradefx/run.py)

Light suite (wave 6): per effect 1-3 checks of the defining property, closed-form numpy references where cheap, one keyed
parameter check and one save + reopen check. Layers are opaque and drawn 1:1 on a black frame (PNG value = colour * 255).
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import numpy as np
from blender2dkits import core, fx, gradefx, readback
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []
MAXERR = {}
W, H = 256, 160


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def cmp(label, got, exp, tol, group):
    err = float(np.abs(np.asarray(got, float) - np.asarray(exp, float)).max())
    check(err <= tol + 1e-6, f"{label}: max err {err:.3f} (tol {tol})")
    MAXERR[group] = max(MAXERR.get(group, 0.0), err)
    return err


def write_png_rgba(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def hsv_to_rgb(h, s, v):
    i = np.floor(h * 6) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    sel = [i == k for k in range(6)]
    r = np.select(sel, [v, q, p, p, t, v])
    g = np.select(sel, [t, v, v, q, p, p])
    b = np.select(sel, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


def rgb_to_hsv(c):
    mx, mn = c.max(-1), c.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-9), 0)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    dd = np.maximum(d, 1e-9)
    h = np.select([d == 0, mx == r, mx == g], [0, ((g - b) / dd) % 6, (b - r) / dd + 2], (r - g) / dd + 4) / 6
    return h, s, mx


# ---------------------------------------------------------------- test picture (opaque)
src = np.zeros((H, W, 4), np.uint8)
x = np.arange(W)
src[0:40, :, :3] = x[None, :, None]                                    # grey ramp 0..255
src[40:80, :, :3] = np.round(hsv_to_rgb(x / W, np.ones(W), np.ones(W)) * 255)[None]   # hue ramp, S = V = 1
rng = np.random.default_rng(7)
cells = rng.integers(0, 256, (3, 16, 3))
src[80:128, :, :3] = np.repeat(np.repeat(cells, 16, 0), 16, 1)       # 16 px colour patches
src[128:160, :, :3] = np.stack([x, x * 0.6, x * 0.3], -1)[None]      # warm ramp
src[..., 3] = 255
PNG = OUT / "src.png"
write_png_rgba(PNG, src)
C0 = src[..., :3] / 255.0
LUMA = np.array([.2126, .7152, .0722])


def render(tag, effects, frames=(1,), keys=None, png=PNG):
    sc = core.new_scene(tag, 1, max(frames), width=W, height=H)
    L = core.image_layer("src", png, (0, 0, W, H), interpolation="Closest", effects=effects)
    for i, param, value, frame, curve in (keys or ()):
        fx.of(L)[i].key(param, value, frame, curve=curve)
    out = [core.pixels(p)[..., :3] / 255.0 for p in core.render(sc, list(frames), OUT / tag)]
    return out[0] if len(frames) == 1 else out


def gauss(a, s):
    """Separable true Gaussian (radius 4 sigma), zero outside the frame; a: (H, W[, C])."""
    out = a.astype(float)
    r = int(np.ceil(4 * s))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    for axis in (1, 0):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (r, r)
        p = np.pad(out, pad)
        n = out.shape[axis]
        out = sum(k[i] * np.take(p, np.arange(i, i + n), axis=axis) for i in range(2 * r + 1))
    return out


CV = 255.0
# ================================================================================ registry
print("== registry")
cat = {r["id"]: r for r in fx.catalog()}
check(all(k in cat and cat[k]["stage"] == "comp" for k in gradefx.IDS), f"all ids registered, comp stage: {gradefx.IDS}")
nk = [(k, p["name"]) for k in gradefx.IDS for p in cat[k]["params"] if p["type"] == "float" and not p["keyable"]]
check(not nk, f"every float parameter keyable (non-keyable: {nk})")
try:
    fx.hue_curves(hue=[(0, 0.5), (0, 0.6)])
    check(False, "hue_curves rejects duplicate hue points")
except ValueError:
    check(True, "hue_curves rejects duplicate hue points")
check(fx.hue_curves(saturation=[(0.25, 0.2), (0.75, 0.6)]).params["points"][1] == ((0.0, 0.4), (0.25, 0.2), (0.75, 0.6), (1.0, 0.4)),
      "hue curve ends wrap (missing hue 0 / 1 points interpolated across the wrap)")

# ================================================================================ color_balance
print("== color_balance")
CB = dict(shadow_red=40, shadow_blue=-30, midtone_green=25, highlight_blue=50, highlight_red=-20)


def balance_ref(c, pres=False, **kw):
    a, b, sc = gradefx.BALANCE_MASK
    L = (c.max(-1) + c.min(-1)) / 2
    ws = np.clip((L - b) / -a + 0.5, 0, 1) * sc
    wm = np.clip((L - b) / a + 0.5, 0, 1) * np.clip((L + b - 1) / -a + 0.5, 0, 1) * sc
    wh = np.clip((L + b - 1) / a + 0.5, 0, 1) * sc
    out = c.copy()
    for i, ch in enumerate(("red", "green", "blue")):
        out[..., i] += (kw.get(f"shadow_{ch}", 0) * ws + kw.get(f"midtone_{ch}", 0) * wm + kw.get(f"highlight_{ch}", 0) * wh) / 100
    return np.clip(out, 0, 1)


cb = render("cb", [fx.color_balance(**CB)])
cmp("color_balance = GIMP / Photoshop model (HSL-lightness masks)", cb * CV, balance_ref(C0, **CB) * CV, 1.5, "color_balance")
cbp = render("cb_pres", [fx.color_balance(**CB, preserve_luminosity=1)])
hl = lambda c: (c.max(-1) + c.min(-1)) / 2
cmp("preserve_luminosity: HSL lightness kept", hl(cbp) * CV, hl(C0) * CV, 1.5, "color_balance")
check(float(np.abs(cbp - C0).mean()) * CV > 5, "preserve_luminosity still shifts the colours")

# ================================================================================ lumetri
print("== lumetri")
cmp("neutral lumetri() = identity", render("lu_id", [fx.lumetri(sharpen=0)]) * CV, C0 * CV, 0.0, "lumetri")
dec = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
enc = lambda c: np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0) ** (1 / 2.4) - 0.055)
ex = render("lu_ex", [fx.lumetri(exposure=1.0)])
cmp("exposure +1 = x2 in linear light (sRGB decode / encode)", ex * CV, np.clip(enc(dec(C0) * 2), 0, 1) * CV, 1.5, "lumetri")
ct = render("lu_ct", [fx.lumetri(contrast=50, shadows=40, saturation=60)])
k = 1 + 50 / 100 * gradefx.LUMETRI_CONTRAST_K
y = np.clip(0.5 + (C0 - 0.5) * k, 0, 1)
y = np.clip(y + 6.75 * gradefx.LUMETRI_TONE_K * 0.4 * y * (1 - y) ** 2, 0, 1)
lum = (y @ LUMA)[..., None]
cmp("contrast -> shadows bump -> saturation (closed form)", ct * CV, np.clip(lum + (y - lum) * 0.6, 0, 1) * CV, 1.5, "lumetri")
wb = render("lu_wb", [fx.lumetri(temperature=50)])
wt = render("lu_tint", [fx.lumetri(tint=50)])
grey = (slice(0, 40), slice(100, 160))
dr, db = (wb[grey][..., 0] - C0[grey][..., 0]).mean() * CV, (wb[grey][..., 2] - C0[grey][..., 2]).mean() * CV
dg = (wt[grey][..., 1] - C0[grey][..., 1]).mean() * CV
print(f"     temperature +50 on mid greys: R {dr:+.1f}, B {db:+.1f} code values; tint +50: G {dg:+.1f}")
check(dr > 3 and db < -3, "temperature + warms (red up, blue down)")
check(dg < -2, "tint + goes magenta (green down)")

# ================================================================================ color_corrector
print("== color_corrector")
CC = dict(master_gain=1.1, master_lift=0.05, master_gamma=1.2, master_contrast=0.9, master_saturation=1.3, master_brightness=0.02,
          shadows_gain=1.2, shadows_lift=0.04, midtones_gamma=0.8, midtones_saturation=0.7, highlights_gain=0.85,
          highlights_contrast=1.2, shadows_end=0.25, highlights_start=0.65)


def cc_ref(c, p):
    g = lambda k, d: p.get(k, d)
    level = c.mean(-1)
    s0, e0, mg = g("shadows_end", 0.2), g("highlights_start", 0.7), 0.1
    ls = np.zeros_like(level); lm = np.zeros_like(level); lh = np.zeros_like(level)
    a = level < s0 - mg
    ls[a] = 1
    b = ~a & (level < s0 + mg)
    lm[b] = (level[b] - s0) * (0.5 / mg) + 0.5; ls[b] = 1 - lm[b]
    cc_ = ~a & ~b & (level < e0 - mg)
    lm[cc_] = 1
    d = ~a & ~b & ~cc_ & (level < e0 + mg)
    lh[d] = (level[d] - e0) * (0.5 / mg) + 0.5; lm[d] = 1 - lh[d]
    e = ~a & ~b & ~cc_ & ~d
    lh[e] = 1

    def ctl(k, dv, kind):
        vals = {r: g(f"{r}_{k}", dv) for r in ("shadows", "midtones", "highlights")}
        if k == "gain":
            vals = {r: g(f"{r}_gain", 1) * (1 - g(f"{r}_lift", 0)) for r in vals}
        if k == "lift":
            vals = {r: g(f"{r}_lift", 0) + g(f"{r}_brightness", 0) for r in vals}
        v = ls * vals["shadows"] + lm * vals["midtones"] + lh * vals["highlights"]
        if k == "gain":
            return v * g("master_gain", 1) * (1 - g("master_lift", 0))
        if k == "lift":
            return v + g("master_lift", 0) + g("master_brightness", 0)
        return v * g(f"master_{k}", dv)
    sat, con, gam, gain, lift = ctl("saturation", 1, 0), ctl("contrast", 1, 0), ctl("gamma", 1, 0), ctl("gain", 1, 0), ctl("lift", 0, 0)
    luma = (c @ LUMA)[..., None]
    o = luma + sat[..., None] * (c - luma)
    o = 0.5 + (o - 0.5) * con[..., None]
    base = o * gain[..., None] + lift[..., None]
    o = np.where(base > 0, np.maximum(base, 0) ** (1 / gam[..., None]), o)
    return np.clip(o, 0, 1)


cc = render("cc", [fx.color_corrector(**CC)])
cmp("color_corrector = Color Correction node formula with the Fusion mapping", cc * CV, cc_ref(C0, CC) * CV, 1.5, "color_corrector")
ch = render("cc_hue", [fx.color_corrector(hue=120)])
band = (slice(84, 124), slice(0, W))
h0, s0_, v0 = rgb_to_hsv(C0[band])
hh, _, _ = rgb_to_hsv(ch[band])
ok = s0_ > 0.3
dh = ((hh - h0 - 1 / 3 + 0.5) % 1 - 0.5)[ok]
check(np.abs(dh).max() * 360 < 2.0, f"hue 120: every saturated patch rotated by 120 deg (max dev {np.abs(dh).max() * 360:.2f} deg)")

# ================================================================================ hue_curves
print("== hue_curves")
hb = (slice(40, 80), slice(0, W))
sh = render("hc_hue", [fx.hue_curves(hue=[(0, 0.5 + 60 / 360), (1, 0.5 + 60 / 360)], interpolation="linear")])
hr, _, _ = rgb_to_hsv(C0[hb])
exp = hsv_to_rgb((hr + 1 / 6) % 1, np.ones_like(hr), np.ones_like(hr))
cmp("hue curve flat at 0.5 + 60/360: hue + 60 deg", sh[hb] * CV, exp * CV, 2.0, "hue_curves")
ss = render("hc_sat", [fx.hue_curves(saturation=[(0, 0.5), (0.25, 0.5), (1 / 3, 0.25), (5 / 12, 0.5), (1, 0.5)],
                                    luminance=[(0, 0.25), (1, 0.25)], interpolation="linear")])
red = (slice(40, 80), slice(0, 4))
green = (slice(40, 80), slice(84, 87))         # hue ~ 1/3
cmp("hue-selective: red keeps S, V halved (luminance 0.25)", ss[red] * CV, C0[red] * 0.5 * CV, 1.5, "hue_curves")
_, sg, vg = rgb_to_hsv(ss[green])
check(abs(sg.mean() - 0.5) < 0.04 and abs(vg.mean() - 0.5) < 0.02,
      f"hue-selective: green S x 0.5 (S {sg.mean():.3f}), V x 0.5 (V {vg.mean():.3f})")

# ================================================================================ unsharp_mask
print("== unsharp_mask")
us = render("us", [fx.unsharp_mask(150, 2.0)])
s_ = 2.0 * gradefx.UNSHARP_SIGMA_PER_RADIUS
bl = gauss(C0, s_)
ref = np.clip(C0 + 1.5 * (C0 - bl), 0, 1)
inner = (slice(12, H - 12), slice(12, W - 12))
cmp("unsharp: c + amount (c - gaussian) (frame interior)", us[inner] * CV, ref[inner] * CV, 2.0, "unsharp_mask")
ut = render("us_t", [fx.unsharp_mask(150, 2.0, 20)])
d = C0 - bl
gate = np.abs(d) > 20 / 255
reft = np.clip(C0 + 1.5 * d * gate, 0, 1)
safe = np.abs(np.abs(d) - 20 / 255) > 3 / 255
cmp("threshold 20: only |c - blur| > 20/255 sharpened", ut[inner][safe[inner]] * CV, reft[inner][safe[inner]] * CV, 2.0, "unsharp_mask")
check(float(np.abs(ut[12:28, 12:-12] - C0[12:28, 12:-12]).max()) * CV <= 1.0, "threshold 20 leaves the smooth grey ramp untouched")

# ================================================================================ halation
print("== halation")
hs = np.zeros((H, W, 4), np.uint8)
hs[..., 3] = 255
hs[60:100, 40:80, :3] = 255                    # white: scatters
hs[60:100, 170:210, :3] = 128                  # mid grey, luma 0.5 < threshold
HPNG = OUT / "hal_src.png"
write_png_rgba(HPNG, hs)
HC = hs[..., :3] / 255.0
ha = render("hal", [fx.halation(0.7, 10, 0.8, softness=0.1)], png=HPNG)
Lh = HC @ LUMA
m = np.clip((Lh - 0.7) / 0.1, 0, 1)
gA = np.clip(gauss(m, 10) * 0.8, 0, 1)
col = np.array(gradefx.HALATION_COLOR[:3])
G = gA[..., None] * col
refh = HC + G - HC * G
cmp("halation = screen(original, tint * gaussian(highlight mask) * strength)", ha * CV, refh * CV, 2.0, "halation")
ring = ha[50:110, 82:100]                       # dark side right of the white square
check(ring[..., 0].mean() > 2 * ring[..., 1].mean() > 0 and ring[..., 1].mean() > ring[..., 2].mean(),
      f"glow on the dark side is red-orange (R {ring[..., 0].mean() * CV:.1f} > G {ring[..., 1].mean() * CV:.1f} > B {ring[..., 2].mean() * CV:.1f})")
check(float(np.abs(ha[40:120, 150:230] - HC[40:120, 150:230]).max()) * CV <= 1.0, "no halation around the below-threshold grey square")

ho = render("hal_only", [fx.halation(0.7, 10, 0.8, softness=0.1, output="halation_only")], png=HPNG)
cmp("halation output='halation_only' = the glow alone (tint * gaussian * strength, premultiplied)", ho * CV, G * CV, 2.0, "halation")
check(float(ho[60:100, 40:80].max()) * CV < 0.75 * 255 and float(ha[60:100, 40:80].min()) * CV > 0.99 * 255,
      f"halation_only drops the picture: inside the white square {float(ho[60:100, 40:80].max()) * CV:.0f} vs {float(ha[60:100, 40:80].min()) * CV:.0f} composited")
cmp("screen(original, halation_only) = composite", (HC + ho - HC * ho) * CV, ha * CV, 2.0, "halation")
hc = render("hal_col", [fx.halation(0.7, 10, 0.8, softness=0.1, color="#3a7bd5", output="halation_only")], png=HPNG)
ringc = hc[50:110, 82:100]
check(ringc[..., 2].mean() > 1.5 * ringc[..., 0].mean() > 0, f"halation color #3a7bd5 gives a blue glow (R {ringc[..., 0].mean() * CV:.1f}, B {ringc[..., 2].mean() * CV:.1f})")

# ================================================================================ keyed parameter
print("== keyed parameter")
kf = render("key", [fx.lumetri(exposure=0.0)], frames=(1, 2, 3), keys=[(0, "exposure", 0.0, 1, "linear"), (0, "exposure", 2.0, 3, None)])
cmp("keyed exposure 0 -> 2: frame 2 == static exposure 1", kf[1] * CV, ex * CV, 1.0, "keyed")
cmp("keyed exposure: frame 1 unchanged", kf[0] * CV, C0 * CV, 1.0, "keyed")

# ================================================================================ save + reopen
print("== save / reopen")
sc = core.new_scene("persist", 1, 3, width=W, height=H)
L = core.image_layer("src", PNG, (0, 0, W, H), interpolation="Closest", effects=[
    fx.lumetri(contrast=20, temperature=-20, vibrance=30, faded_film=20, sharpen=40),
    fx.color_balance(shadow_blue=30, highlight_red=20, preserve_luminosity=1),
    fx.color_corrector(midtones_gamma=1.2, master_saturation=1.1, hue=10, blend=0.8),
    fx.hue_curves(hue=[(0, 0.5), (0.33, 0.55), (0.66, 0.5)], saturation=[(0.5, 0.7)]),
    fx.unsharp_mask(60, 1.0, 5), fx.halation(0.8, 6, 0.5)])
h_ = fx.of(L)
h_[0].key("saturation", 100.0, 1, curve="linear")
h_[0].key("saturation", 40.0, 3)
h_[5].key("strength", 0.0, 1, curve="ease-out")
h_[5].key("strength", 1.0, 3)
FRS = [1, 2, 3]
orig = [core.pixels(p) for p in core.render(sc, FRS, OUT / "persist")]
desc = json.loads(json.dumps(readback.describe(sc), sort_keys=True))
effs = [r_["effects"] for r_ in desc if r_["name"] == "src"][0]
check([e["id"] for e in effs] == list(("lumetri", "color_balance", "color_corrector", "hue_curves", "unsharp_mask", "halation"))
      and isinstance(effs[0]["params"]["saturation"], dict), f"describe reports the stack and keyed params: {[e['id'] for e in effs]}")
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
    d = max(float(np.abs(core.pixels(RE / f"F{f:04d}.png") - orig[i]).max()) for i, f in enumerate(FRS))
    check(d == 0, f"reopened frames 1-3 identical to the original render (max diff {d:.0f})")
    check(json.loads((RE / "describe.json").read_text()) == desc, "readback.describe rows identical after reopen")

print("\nmax errors (code values): " + ", ".join(f"{k} {v:.2f}" for k, v in MAXERR.items()))
print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
