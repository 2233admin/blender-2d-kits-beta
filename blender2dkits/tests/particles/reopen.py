"""Run by run.py in a FRESH Blender (tools/run.py --blend p.blend): render frames 3, 12, 24, describe the scene, compare the
evaluated particles with the ones saved before, then edit the Seed input (as a person would in the UI), bake, and set it back.
Usage: python blender2dkits/tools/run.py --blend p.blend blender2dkits/tests/particles/reopen.py -- <out dir>"""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import core, particles, readback

out = Path(sys.argv[sys.argv.index("--") + 1])
out.mkdir(parents=True, exist_ok=True)
sc = bpy.context.scene
before = json.loads((out.parent / "ev_before.json").read_text())
core.render(sc, [3, 12, 24], out)
(out / "rows.json").write_text(json.dumps(readback.describe(sc)))
now = {n: particles.evaluate(n, 17, sc) for n in before}
res = {"evaluated_same": now == before, "baked_flag": particles.is_baked("drag", sc)}
particles.set_input("drag", "Seed", 99)
particles.bake("drag", sc)
res["seed_changed_moves"] = particles.evaluate("drag", 17, sc)["x"] != before["drag"]["x"]
particles.set_input("drag", "Seed", 11)
particles.bake("drag", sc)
res["seed_back_same"] = particles.evaluate("drag", 17, sc) == before["drag"]
(out / "result.json").write_text(json.dumps(res))
