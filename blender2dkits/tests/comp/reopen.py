"""Run by tests/comp/run.py in a FRESH Blender (tools/run.py --blend comp.blend tests/comp/reopen.py -- <out_dir> <frame> ...):
describe and render the reopened file. `blender2dkits.comp` is imported first: it registers the adjustment-opacity effects."""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import comp, core, readback  # noqa: F401  (comp registers adjustment_in / adjustment_mix)

args = sys.argv[sys.argv.index("--") + 1:]
out, frames = args[0], [int(a) for a in args[1:]]
rel = [i.name for i in bpy.data.images if i.source in ('FILE', 'SEQUENCE') and not i.filepath.startswith('//')]
print('[reopen] images with non-relative path:', rel)
if rel:
    raise SystemExit('non-relative image paths after reopen')
Path(out).mkdir(parents=True, exist_ok=True)
(Path(out) / 'rows.json').write_text(json.dumps(readback.describe(bpy.context.scene)))
core.render(bpy.context.scene, frames, out)
