"""check.similarity calibration test (numpy only; runs in plain Python or under tools/run.py).

A synthetic motion-graphics frame (gradient background, card, bar, "text" strokes, disc) against variants, at 480 x 270
(scale 1) and 1920 x 1080 (scale 'auto' = 1/4). The bands below are the calibration this metric is meant to keep:
small, invisible-at-a-glance differences >= 95; a missing element or a wrong colour < 70; unrelated images ~0.
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent))
import numpy as np
from blender2dkits import check

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
FAIL = []


def ok(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAIL.append(msg)


rng = np.random.default_rng(1)
H, W = 270, 480
yy, xx = np.mgrid[0:H, 0:W]
base = np.stack([20 + 60 * xx / W, 24 + 30 * yy / H, 40 + 80 * xx / W], -1)
base[60:200, 60:220] = [54, 197, 240]
base[100:110, 260:440] = [240, 160, 48]
for i in range(8):
    base[150:190, 260 + i * 22:268 + i * 22] = 235
base[(xx - 380) ** 2 + (yy - 60) ** 2 < 35 ** 2] = [230, 60, 90]
card = (base == [54, 197, 240]).all(-1)[..., None]


def fill(y0, y1, x0, x1, src):
    m = ((yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1))[..., None]
    return np.where(m, src, base)


def score(a, b, **kw):
    return check.similarity(a, b, **kw)


# ---------------------------------------------------------------- scale 1 (480 x 270)
r = score(base, base)
ok(r["score"] == 100 and r["global"] == 100 and r["worst_tile"] == 100, f"identical = 100: {r['score']}")
for label, img, lo, hi in [
    ("noise +-2", np.clip(base + rng.integers(-2, 3, base.shape), 0, 255), 96, 99.5),
    ("brightness +6", np.clip(base + 6, 0, 255), 95, 98),
    ("card hue shift (dE ~6 on the card)", np.where(card, [70, 190, 240], base), 94, 97),
    ("card the wrong colour (orange)", np.where(card, [240, 120, 40], base), 0, 50),
    ("bar missing", fill(100, 110, 260, 440, base[105, 250]), 0, 70),
    ("text row missing", fill(150, 190, 255, 450, base[170, 250]), 0, 70),
    ("unrelated noise", rng.integers(0, 256, base.shape).astype(float), 0, 1),
    ("black", np.zeros_like(base), 0, 1),
]:
    r = score(base, img)
    ok(lo <= r["score"] <= hi, f"{label}: {r['score']:.2f} in [{lo}, {hi}]  ({r})")

r = score(base, fill(100, 110, 260, 440, base[105, 250]))
x, y, w, h = r["worst_rect"]
ok(x < 440 and x + w > 260 and y < 110 and y + h > 100, f"worst_rect {r['worst_rect']} overlaps the missing bar (260..440, 100..110)")
ok(r["global"] > 95 and r["worst_tile"] < 10, f"a local defect: whole frame {r['global']} still high, worst tile {r['worst_tile']} low")

sh = np.roll(base, 2, axis=1)
r0, r1 = score(base, sh), score(base, sh, align=3)
ok(r0["score"] < 90 and r1["score"] > 99.9 and r1["shift"] == [-2, 0],
   f"align=3 finds the 2 px shift: {r0['score']:.2f} -> {r1['score']:.2f}, shift {r1['shift']}")
r = score(base, np.where(card, [70, 190, 240], base), rect=(40, 40, 200, 180))
ok(r["size"] == [200, 180] and r["score"] < 95, f"rect= crops to the card area: size {r['size']}, score {r['score']:.2f}")

res = check.similarity(base, base, min_score=95, name="pass case")
ok(isinstance(res, check.Result) and res.ok, f"min_score -> Result ok: {res}")
res = check.similarity(base, np.zeros_like(base), min_score=95)
ok(isinstance(res, check.Result) and not res.ok, "min_score -> Result FAIL below the bar")
m = OUT / "map.png"
check.similarity(base, fill(100, 110, 260, 440, base[105, 250]), map_png=m)
mp = check.read(m)
ok(m.is_file() and mp[105, 300].max() > 150 and mp[20, 20].max() < 5, "map_png: bright at the defect, black where equal")
rep = check.Report("sim", echo=False)
rep.similarity(base, base, min_score=95)
ok(rep.ok and len(rep.results) == 1, "Report.similarity records the result")
check.write_png(OUT / "a.png", base)
check.write_png(OUT / "b.png", np.clip(base + 6, 0, 255))
r = score(str(OUT / "a.png"), str(OUT / "b.png"))
ok(95 <= r["score"] <= 98 and r["name"] == "similarity b", f"PNG paths work: {r['score']:.2f}")

# ---------------------------------------------------------------- 1080p, scale 'auto' (1/4)
big = np.kron(base, np.ones((4, 4, 1)))


def bigify(img):
    return np.kron(img, np.ones((4, 4, 1)))


r = score(big, big)
ok(r["score"] == 100 and r["scale"] == 4, f"1080p identical = 100 at scale 1/4: {r['scale']}")
for label, img, lo, hi in [
    ("grain sd 6 (invisible at full-frame viewing)", np.clip(big + rng.normal(0, 6, big.shape), 0, 255), 96, 99.5),
    ("grain sd 12", np.clip(big + rng.normal(0, 12, big.shape), 0, 255), 90, 96),
    ("1 px shift", np.roll(big, 1, axis=1), 95, 99.5),
    ("text row missing", bigify(fill(150, 190, 255, 450, base[170, 250])), 0, 70),
    ("bar missing", bigify(fill(100, 110, 260, 440, base[105, 250])), 0, 70),
]:
    r = score(big, img)
    ok(lo <= r["score"] <= hi, f"1080p {label}: {r['score']:.2f} in [{lo}, {hi}]")
r = score(big, np.clip(big + rng.normal(0, 6, big.shape), 0, 255), scale=1)
ok(r["scale"] == 1 and r["score"] < 90, f"scale=1 measures grain at full resolution (harsher): {r['score']:.2f}")
r = score(big, bigify(fill(100, 110, 260, 440, base[105, 250])))
x, y, w, h = r["worst_rect"]
ok(x < 1760 and x + w > 1040 and y < 440 and y + h > 400, f"1080p worst_rect {r['worst_rect']} is in input pixels and overlaps the bar")

print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
