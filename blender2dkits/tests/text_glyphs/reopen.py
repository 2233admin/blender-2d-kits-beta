"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): refresh_all, write glyph info, re-render frames.
Usage: python blender2dkits/tools/run.py --blend x.blend blender2dkits/tests/text_glyphs/reopen.py -- <out_dir> <frame> [...]"""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import core, text

args = sys.argv[sys.argv.index("--") + 1:]
out, frames = Path(args[0]), [int(a) for a in args[1:]]
out.mkdir(parents=True, exist_ok=True)
sc = bpy.context.scene
glyphs = sorted((o for o in sc.objects if text.glyph_info(o)), key=lambda o: text.glyph_info(o)["rank"])
rebuilt = [o.name for o in text.refresh_all(sc)]
(out / "info.json").write_text(json.dumps({"sources": [text.glyph_info(o) for o in glyphs],
                                           "stroke": glyphs[0].get("k2d_text_stroke", ""), "rebuilt": rebuilt}),
                               encoding="utf8")
core.render(sc, frames, str(out))
