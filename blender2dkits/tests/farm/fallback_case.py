"""Compare real CPU fallback renders with the explicit CPU path on an available GPU host."""
import os
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, os.environ['BL_LAB_ROOT'])
from blender2dkits import core, devices

root = Path(sys.argv[sys.argv.index('--')+1])
for engine in ('EEVEE','CYCLES'):
    images = []
    for fallback in (False, True):
        scene = core.new_scene('Fallback',1,1,128,72)
        if engine == 'CYCLES':
            scene.render.engine = engine
            scene.cycles.samples = 4
            scene.cycles.use_denoising = False
        core.color_layer('paper',(0,0,128,72),'#194384',z=1)
        core.color_layer('card',(16,12,64,42),'#f8a632',z=2)
        with patch.dict(os.environ,BLENDER2DKITS_DEVICE='GPU' if fallback else 'CPU'), \
             patch.object(devices,'_backend',return_value=None if fallback else 'OPTIX'):
            dest = core.render(scene,[1],root/f'{engine}-{fallback}')[0]
        assert scene.render.compositor_device=='CPU'
        if engine=='CYCLES':
            assert scene.cycles.device=='CPU'
        images.append(core.pixels(dest,alpha=True))
    delta = np.abs(images[0]-images[1]).max()
    assert delta==0 and images[0][...,:3].max()-images[0][...,:3].min()>30
    print(f'PASS {engine}: fallback vs explicit CPU RGBA max delta {delta}/255',flush=True)
