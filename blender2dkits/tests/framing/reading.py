"""Build two matched scenes with Blender 5.3. Pass output directory, serif and sans font paths."""
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, os.environ['BL_LAB_ROOT'])
import bpy
from blender2dkits import anim, core, framing, techniques, text

here = Path(__file__).resolve().parent
pack_root = here.parents[1] / 'packs' / 'editorial-motion'
sys.path.insert(0, str(pack_root))
import editorial_motion

catalog = json.loads((pack_root/'editorial_motion/techniques.json').read_text(encoding='utf8'))
study = json.loads((here/'reading-handoff.json').read_text(encoding='utf8'))
reveals = {row['role']: row for row in techniques.plan(catalog, study)
           if row['backend']['target'] == 'editorial_motion.reveal_word'}

output, serif, sans = map(Path, sys.argv[sys.argv.index('--') + 1:])
width, height = 768, 432
cues = [{'frame': frame, 'rect': (x, 0, width, height)}
        for frame, x in [(1, 0), (19, 294), (65, 294)]]
keys = framing.focus_keys((width, height), cues, pullback=0, tolerance_px=.25)
paper, ink = '#f2eee5', '#212838'


def build_page(with_reveals):
    parts = []
    for name, cx, cy, radius, color, z in [
            ('Disc', 395, 197, 74, '#e85d30', 1), ('Shadow', 419, 186, 65, paper, 2)]:
        points = [(cx + radius * math.cos(math.tau*i/128), cy + radius * math.sin(math.tau*i/128))
                  for i in range(128)]
        parts.append(core.poly_layer(name, points, color, z=z))
    parts.append(text.text_layer('Umbra', 'Umbra', font=str(sans), x=331, y=237,
                                 size_px=83, color=ink, engine='native', z=3))
    parts.append(core.color_layer('Column rule', (740, 70, 1.6, 292), ink, z=2))
    for role, body, x, y in [('first_line', 'After', 793, 151), ('second_line', 'the', 827, 224),
                             ('third_line', 'dark.', 845, 297)]:
        obj = text.text_layer(body, body, font=str(serif), x=x, y=y, size_px=57,
                              color=ink, engine='native', z=5)
        if with_reveals:
            start, stop = reveals[role]['frames']
            editorial_motion.reveal_word(obj, (x-3, y-66, 200, 82), start+1, stop)
        parts.append(obj)
    return core.group('Page', parts)


for name in ('camera', 'reading'):
    scene = core.new_scene(name, 1, 65, width, height, fps=60)
    core.color_layer('Paper', (0, 0, width, height), paper, z=0)
    page = build_page(with_reveals=name == 'reading')
    anim.parallax([(page, 1)], keys)
    scene.frame_set(1)
    core.finalize(scene)
    bpy.ops.file.pack_all()
    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = '//F'
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / (name+'.blend')), relative_remap=False)
