"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): render frames WITHOUT importing any plugin by hand.
Usage: python tools/run.py --blend x.blend tests/plugins/reopen.py -- <out_dir> <frame> [<frame> ...]
core.render -> bake.ensure -> plugins.ensure must find the plugins ($BLENDER2DKITS_PLUGIN_PATH set by the caller, or the
folder recorded in the scene). Writes <out_dir>/info.json: error (a ValueError's text), loaded plugins, warnings, rows."""
import json
import os
import sys
import warnings
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
if os.environ.get("K2D_TEST_SYSPATH"):
    sys.path.insert(0, os.environ["K2D_TEST_SYSPATH"])
import bpy
from blender2dkits import bake, core, plugins, readback

args = sys.argv[sys.argv.index("--") + 1:]
out, frames = Path(args[0]), [int(a) for a in args[1:]]
out.mkdir(parents=True, exist_ok=True)
PACKS = ("k2d_demo_pack", "k2d_legacy_pack", "k2d_gone_pack")
info = {"pre_imported": [m for m in PACKS if m in sys.modules], "loaded_before": sorted(plugins.loaded()),
        "record": plugins.needed(bpy.context.scene)}
sc = bpy.context.scene
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    try:
        core.render(sc, frames, out)
    except ValueError as e:
        info["error"] = str(e)
        info["error_type"] = type(e).__name__
info["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught if issubclass(w.category, plugins.PluginWarning)]
info["last_warnings"] = plugins.last_warnings
info["loaded"] = {k: {"version": p.version, "module": p.module, "origin": p.origin, "path": p.path, "effects": p.effects}
                  for k, p in plugins.loaded().items()}
info["stats"] = bake.last_stats


def flat(rows):
    for r in rows:
        yield r
        yield from flat(r.get("members", []))


if "error" not in info:
    info["rows"] = [dict(name=r["name"], kind=r["kind"], source=r.get("source"), effects=[e["id"] for e in r.get("effects", [])])
                    for r in flat(readback.describe(sc))]
(out / "info.json").write_text(json.dumps(info, default=str))
