"""Run by run.py in a FRESH Blender (tools/run.py --blend x.blend): render the given frames from the reopened file.
python blender2dkits/tools/run.py --blend x.blend blender2dkits/tests/glsl/reopen.py -- <out_dir> <frame> ...
The GPU is not needed: the saved layer shows PNGs. Checks the image paths are relative."""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("BL_LAB_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
import bpy
from blender2dkits import core, readback

args = sys.argv[sys.argv.index("--") + 1:]
out, frames = args[0], [int(a) for a in args[1:]]
rel = [i.name for i in bpy.data.images if i.source in ('FILE', 'SEQUENCE') and not i.filepath.startswith('//')]
print('[reopen] images with non-relative path:', rel)
if rel:
    raise SystemExit('non-relative image paths after reopen')
Path(out).mkdir(parents=True, exist_ok=True)
(Path(out) / 'rows.json').write_text(json.dumps(readback.describe(bpy.context.scene)))
core.render(bpy.context.scene, frames, out)
