"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend tests/forge/reopen.py -- <out_dir> <frame> ...): render the saved scene
WITHOUT importing anything by hand and without $BLENDER2DKITS_PLUGIN_PATH; the local pack must be found from the scene's record and
from the k2d_local folder next to the .blend. Writes <out_dir>/info.json: error (text), loaded plugins, readback rows."""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import core, plugins, readback

args = sys.argv[sys.argv.index("--") + 1:]
out, frames = Path(args[0]), [int(a) for a in args[1:]]
out.mkdir(parents=True, exist_ok=True)
sc = bpy.context.scene
info = {"loaded_before": sorted(plugins.loaded()), "env_set": plugins.ENV in os.environ}
try:
    core.render(sc, frames, out)
except ValueError as e:
    info["error"] = str(e)
info["loaded"] = {k: {"version": p.version, "module": p.module, "origin": p.origin, "path": p.path, "effects": p.effects}
                  for k, p in plugins.loaded().items()}
if "error" not in info:
    rows = readback.describe(sc)
    info["rows"] = [dict(name=r["name"], effects=[e["id"] for e in r.get("effects", [])]) for r in rows]
    star = next((r for r in rows if r["name"] == "star"), None)
    info["keys"] = sorted(k for k, v in (star["effects"][0]["params"].items() if star and star.get("effects") else []) if isinstance(v, dict))
(out / "info.json").write_text(json.dumps(info, default=str))
