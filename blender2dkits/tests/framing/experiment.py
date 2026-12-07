"""Build the two self-contained .blend files used by the controlled rendering experiment."""
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, os.environ.get('BL_LAB_ROOT', str(Path(__file__).resolve().parents[3])))
import bpy
from mathutils import Vector
from blender2dkits import anim, core, framing, text

OUT = Path(sys.argv[sys.argv.index('--')+1]).resolve()
FONT = text.any_font(os.environ.get('FRAMING_FONT'))
W, H = 768, 432
A = (0, 0, 400, 232)
B = (1360, -126, 400, 232)
CUES = [
    {'frame': 1, 'rect': A, 'slot': (70, 60, 560, 325)},
    {'frame': 19, 'rect': A, 'slot': (70, 60, 560, 325)},
    {'frame': 103, 'rect': B, 'slot': (138, 45, 560, 325)},
    {'frame': 121, 'rect': B, 'slot': (138, 45, 560, 325)},
]


def build_art():
    art = []

    def panel(name, rect, color, z):
        art.append(core.color_layer(name, rect, color, z=z))

    def disk(name, x, y, r, color, z):
        points = [(x+r*math.cos(i*math.tau/128), y+r*math.sin(i*math.tau/128)) for i in range(128)]
        art.append(core.poly_layer(name, points, color, z=z))

    def label(name, body, x, y, size, color, z):
        art.append(text.text_layer(name, body, font=FONT, size_px=size, x=x, y=y,
                                   color=color, engine='native', z=z))

    # The line connects the physical positions of the two prints, so it remains
    # a spatial reference even when the card lettering is too small to read.
    art.append(core.poly_layer('Contact line', [(260, 118.5), (1510, -9.5),
                                                 (1510, -6.5), (260, 121.5)], '#8a9189', z=1))
    for i in range(1, 12):
        x = 260 + 1250*i/12
        y = 120 - 128*i/12
        panel(f'Time tick {i}', (x, y-6, 2, 12), '#757d77', 2)
    for idx, (rect, base, ink, accent, title, subtitle) in enumerate([
            (A, '#192e40', '#f5ecda', '#ffb75d', 'Ingress', 'FIRST CONTACT'),
            (B, '#af3f30', '#f9edcf', '#ffcf76', 'Totality', 'MAXIMUM ECLIPSE')]):
        x, y, w, h = rect
        panel(title+' paper', rect, base, 3)
        panel(title+' rule', (x+18, y+31, w-36, 1), ink, 4)
        label(title+' header', 'SOLAR OBSERVATORY', x+18, y+22, 10, ink, 5)
        label(title+' index', f'PLATE   0{idx+1}', x+317, y+22, 10, ink, 5)
        disk(title+' sun', x+305, y+114, 57, accent, 4)
        if idx == 0:
            disk('Ingress shadow', x+326, y+103, 49, base, 5)
        else:
            disk('Totality shadow', x+305, y+114, 51, base, 5)
        label(title+' phase', subtitle, x+18, y+90, 12, ink, 5)
        label(title+' name', title, x+16, y+167, 56, ink, 6)
        panel(title+' footer rule', (x+18, y+194, w-36, 1), ink, 4)
        label(title+' footer', 'APPARENT SOLAR DISC', x+18, y+216, 10, ink, 5)
        label(title+' time', ('T  -  72 MIN', 'T  +  00 MIN')[idx], x+309, y+216, 10, ink, 5)
    return core.group('Eclipse atlas', art)


for name, pullback in [('direct', 0), ('flight', 1.55)]:
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    scene = core.new_scene(name, 1, 121, W, H, fps=60)
    core.color_layer('Ground', (0, 0, W, H), '#dce0d6', z=0)
    group = build_art()
    keys = framing.focus_keys((W, H), CUES, pullback=pullback)
    rig, = anim.parallax([(group, 1)], keys)
    # Track the artwork point under the screen centre across each pair of evaluated frames.
    centre = Vector((W * core.S / 2, -H * core.S / 2, 0))
    centre_steps = []
    scene.frame_set(1)
    for frame in range(2, 122):
        point = rig.matrix_world.inverted() @ centre
        scene.frame_set(frame)
        centre_steps.append((rig.matrix_world @ point - centre).length / core.S)
    motion = {'peak_centre_step_px_per_frame': max(centre_steps),
              'departure_step_px': centre_steps[18], 'arrival_step_px': centre_steps[101],
              'camera_keys': len(keys)}
    (folder/'motion.json').write_text(json.dumps(motion, indent=2), encoding='utf-8')
    core.finalize(scene)
    scene.frame_set(1)
    scene.render.filepath = '//F'
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(folder/(name+'.blend')), relative_remap=False)
    print(f'{name}: {len(keys)} camera keys', flush=True)
