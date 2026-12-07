"""readback of wave-4 structures + built-in effect autoload. Run from the repo root:  python tools/run.py tests/readback_more/run.py

 1. anim.wiggle / anim.loop: key rows carry `modifiers` (NOISE / CYCLES with their settings); describe_text marks them;
    to_script leaves a TODO for them instead of dropping them silently
 2. anim.follow_path: a `constraints` row (FOLLOW_PATH on the rig, target = the path curve, eval_time keys); `procs` log
 3. anim.key_skew: COPY_TRANSFORMS constraint k2d_skew on the rig; skew keys still listed
 4. comp.precomp (native): the members carry `nla` strips (start / scale / repeat) with the strip action's keys in action time
 5. adjustment layer with opacity < 1 (effects registered by comp): reopened in a fresh Blender WITHOUT importing comp,
    readback + render work (fx.load_builtin) and the frame is identical
 6. readback.diff of a scene against itself is empty with the new fields
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
import numpy as np
from blender2dkits import anim, comp, core, fx, readback
from blender2dkits.tools.run import python_exe

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
comp.set_cache_dir(OUT / "cache")
FAIL = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def row(rows, name):
    for r in rows:
        if r["name"] == name:
            return r
        hit = row(r.get("members", []), name)
        if hit:
            return hit
    return None


def key(r, path):
    return next((k for k in r.get("keys", []) if k["path"] == path), None)


# ---------------------------------------------------------------- 1-3 anim
sc = core.new_scene("rbm", 1, 40, width=240, height=120)
W = core.color_layer("W", (20, 20, 20, 20), "#ff0000", z=1)
core.key_position(W, 20, 20, 1)
core.key_position(W, 60, 20, 20)
anim.wiggle(W, "position", (10, 6), 2, seed=3)
LO = core.color_layer("LO", (100, 20, 20, 20), "#00ff00", z=2)
core.key_opacity(LO, 0.2, 1)
core.key_opacity(LO, 1.0, 10)
anim.loop(LO, "Opacity", "pingpong", count=3)
FP = core.color_layer("FP", (0, 0, 10, 10), "#0000ff", z=3)
anim.follow_path(FP, "M 20 100 L 220 100", (1, 30), orient=True)
SK = core.color_layer("SK", (160, 40, 30, 30), "#ffff00", z=4)
anim.key_skew(SK, 0, 0, 1)
anim.key_skew(SK, 20, 0, 20)

rows = readback.describe(sc)
r = row(rows, "W")
kp = key(r, "rig.position") if r else None          # wiggle('position') goes on the anim.rig pivot
mods = kp.get("modifiers", []) if kp else []
check(len(mods) == 2 and all(m["type"] == "NOISE" for m in mods) and {m["index"] for m in mods} == {0, 1},
      f"1 wiggle: rig.position key row has 2 NOISE modifiers (x, y): {[(m['type'], m['index']) for m in mods]}")
check(bool(mods) and all("strength" in m and "scale" in m and "phase" in m for m in mods),
      "1 NOISE modifier settings (strength / scale / phase) listed")
r = row(rows, "LO")
ko = key(r, "opacity") or (r.get("opacity") if isinstance(r.get("opacity"), dict) else None) if r else None
lm = (ko or {}).get("modifiers", [])
check(any(m["type"] == "CYCLES" for m in lm), f"1 loop: opacity key row has a CYCLES modifier: {[m['type'] for m in lm]}")
txt = readback.describe_text(sc)
check("~noise" in txt, "1 describe_text marks the noise modifier (~noise)")
scr = readback.to_script(rows)
check("modifiers" in scr and "TODO" in scr, "1 to_script leaves a TODO for F-curve modifiers")

r = row(rows, "FP")
cons = r.get("constraints", []) if r else []
fp = [c for c in cons if c["type"] == "FOLLOW_PATH"]
check(len(fp) == 1 and fp[0]["owner"] == "rig" and fp[0].get("target", "").endswith(".path"),
      f"2 follow_path: FOLLOW_PATH constraint on the rig targeting <layer>.path: {fp}")
check(bool(fp) and isinstance(fp[0].get("eval_time"), dict) and fp[0]["eval_time"]["frames"][:1] == [1],
      "2 follow_path: the path's eval_time keys are listed")
check(bool(fp) and fp[0].get("follow") is True, "2 orient=True shows as follow=True")
check(any(p.get("fn") == "follow_path" for p in (r or {}).get("procs", [])), "2 procs log lists follow_path")
check("con follow_path" in txt, "2 describe_text marks the constraint")

r = row(rows, "SK")
sk = [c for c in (r or {}).get("constraints", []) if c["name"] == "k2d_skew"]
check(len(sk) == 1 and sk[0]["type"] == "COPY_TRANSFORMS", f"3 key_skew: COPY_TRANSFORMS k2d_skew listed: {sk}")
check(any("k2d_skew_x" in k["path"] for k in (r or {}).get("keys", [])), "3 skew keys still listed")

d = readback.diff(rows, readback.describe(sc))
check(d == [] or d == {} or not d, f"6 diff of the scene against itself is empty: {d}")

# ---------------------------------------------------------------- 4 native precomp NLA
sc2 = core.new_scene("rbm_pc", 1, 12, width=200, height=100)


def mover(s):
    L = core.color_layer("sq", (0, 0, 10, 10), "#ffffff", z=1)
    for p in range(1, 6):
        core.key_position(L, 10 * (p - 1), 0, p)


comp.precomp("pc", mover, (0, 0, 60, 10), frames=(1, 5), start=3, speed=0.5, loop=True, z=1)
rows2 = readback.describe(sc2)
sq = row(rows2, "sq") or next((r_ for r_ in (row(rows2, "pc") or {}).get("members", []) if r_["name"].startswith("sq")), None)
nla = (sq or {}).get("nla", [])
strips = [s for t in nla for s in t["strips"]]
check(bool(strips), f"4 native precomp member carries nla strips: {len(strips)}")
check(bool(strips) and abs(strips[0]["start"] - 3) < 0.01 and abs(strips[0]["scale"] - 2) < 0.01,
      f"4 strip start 3, scale 2 (speed 0.5): {[(s['start'], s['scale'], s['repeat']) for s in strips[:2]]}")
ks = strips[0].get("keys", []) if strips else []
pos = next((k for k in ks if k["path"] == "position"), None)
check(pos is not None and len(pos["frames"]) == 5, f"4 strip keys = the member's 5 position keys in action time: {pos and pos['frames']}")
check("nla" in readback.describe_text(sc2), "4 describe_text notes the nla strips")

# ---------------------------------------------------------------- 5 adjustment autoload on reopen
sc3 = core.new_scene("rbm_adj", 1, 2, width=120, height=60)
core.color_layer("base", (0, 0, 120, 60), "#3060c0", z=1)
comp.adjustment_layer("inv", z=2, effects=[fx.invert(1.0)], opacity=0.5)
pre = core.pixels(core.render(sc3, [1], OUT / "adj")[0])
core.save(OUT / "adj.blend")
RE = OUT / "adj_reopen"
probe = OUT / "probe.py"
probe.write_text(
    "import sys, os, json\nfrom pathlib import Path\nsys.path.insert(0, os.environ['BL_LAB_ROOT'])\n"
    "import bpy\nfrom blender2dkits import core, readback\n"
    "out = Path(sys.argv[sys.argv.index('--') + 1])\n"
    "print('[probe] comp imported before:', 'blender2dkits.comp' in sys.modules)\n"
    "(out).mkdir(parents=True, exist_ok=True)\n"
    "(out / 'rows.json').write_text(json.dumps(readback.describe(bpy.context.scene)))\n"
    "core.render(bpy.context.scene, [1], out)\n", encoding="utf-8")
cmd = [python_exe(), str(LAB / "blender2dkits" / "tools" / "run.py"), "--blend", str(OUT / "adj.blend"), str(probe), "--", str(RE)]
p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB))
check(p.returncode == 0, f"5 reopen WITHOUT importing comp: readback + render exit {p.returncode}"
      + ("" if p.returncode == 0 else "\n" + p.stdout[-900:] + p.stderr[-400:]))
check("comp imported before: False" in p.stdout, "5 (comp really was not imported by the probe)")
if p.returncode == 0:
    dd = np.abs(core.pixels(RE / "F0001.png").astype(int) - pre.astype(int)).max()
    check(dd == 0, f"5 reopened adjustment frame identical (max diff {dd})")
    base = np.array([0x30, 0x60, 0xc0])
    check(np.abs(pre[30, 60, :3].astype(int) - base).max() > 20, f"5 (the adjustment acts: {pre[30, 60, :3]} vs base {base})")

# ---------------------------------------------------------------- 7 particles: friendly key path, auto bake in core.render
from blender2dkits import particles
sc4 = core.new_scene("rbm_pt", 1, 10, width=120, height=60)
PT = particles.emitter_layer("pt", emitter=("point", 60, 30), rate=4, speed=2, life=20, size=4, seed=1, z=1)
particles.key_input(PT, "Alpha", 1.0, 1)
particles.key_input(PT, "Alpha", 0.5, 8)
check(not particles.is_baked(PT), "7 (keying an input leaves the bake stale)")
r7 = row(readback.describe(sc4), "pt")
check(r7 is not None and key(r7, "Particles.Alpha") is not None,
      f"7 keyed particle input reads back as 'Particles.Alpha': {[k['path'] for k in (r7 or {}).get('keys', [])]}")
core.render(sc4, [8], OUT / "pt")
check(particles.is_baked(PT), "7 core.render re-baked the stale particle layer by itself (bake.ensure)")

print(f"\n{len(FAIL)} failure(s)")
sys.exit(1 if FAIL else 0)
