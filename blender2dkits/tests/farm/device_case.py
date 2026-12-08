"""Render an identity ramp and a combined CurveRGB reference on an explicitly selected compositor."""
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, os.environ['BL_LAB_ROOT'])
from blender2dkits import core, fx, lookfx

folder = Path(sys.argv[sys.argv.index('--')+1])
folder.mkdir(parents=True, exist_ok=True)
source = folder/'ramp.png'
core.write_png(source, np.broadcast_to(np.arange(256,dtype=np.uint8)[None,:,None], (8,256,3)))
results = {}
for label in ('identity','curves'):
    scene = core.new_scene(label,1,1,width=256,height=8)
    effects = [] if label == 'identity' else [fx.curves(rgb=[(0,0),(1,.5)],r=[(0,0),(.5,.5),(1,0)],interpolation='linear')]
    core.image_layer('ramp',source,(0,0,256,8),interpolation='Closest',effects=effects)
    path = core.render(scene,[1],folder,prefix=label)[0]
    pixels = core.pixels(path,alpha=True).astype(np.uint8)
    results[label] = dict(device=scene.render.compositor_device,rgba_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                          x204=pixels[4,204].tolist())
(folder/'device.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
