"""Measure card visibility directly from both PNG sequences. Requires NumPy and Pillow."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(sys.argv[1])
COLORS = [(25, 46, 64), (175, 63, 48)]  # unique solid inks of the two cards
results = {}
for variant in ('direct', 'flight'):
    visible = []
    for frame in range(1, 122):
        with Image.open(ROOT/variant/f'F{frame:04d}.png') as image:
            rgb = np.asarray(image.convert('RGB'), dtype=np.int16)
        masks = [np.all(np.abs(rgb-color) <= 2, axis=2) for color in COLORS]
        counts = [np.count_nonzero(mask) for mask in masks]
        if frame == 61 and variant == 'flight':
            margins = []
            for mask in masks:
                y, x = np.where(mask)
                margins.append(int(min(x.min(), y.min(), rgb.shape[1]-1-x.max(), rgb.shape[0]-1-y.max())))
            assert min(margins) >= 12, f'midpoint card margins {margins}'
        visible.append(np.array(counts) / (rgb.shape[0]*rgb.shape[1]))
    fractions = np.array(visible)
    above = fractions >= .005
    results[variant] = {
        'frames': len(visible),
        'neither_at_half_percent': int((~above.any(axis=1)).sum()),
        'both_at_half_percent': int(above.all(axis=1).sum()),
        'midpoint_card_percent': (fractions[60]*100).round(3).tolist(),
        'weakest_frame_larger_card_percent': round(float(fractions.max(axis=1).min()*100), 3),
    }
    if variant == 'flight':
        results[variant]['midpoint_clearance_px'] = margins
for frame in (1, 19, 103, 121):
    with Image.open(ROOT/'direct'/f'F{frame:04d}.png') as a, Image.open(ROOT/'flight'/f'F{frame:04d}.png') as b:
        assert np.array_equal(np.array(a), np.array(b)), f'endpoint mismatch at frame {frame}'
print(json.dumps(results, indent=2))
assert results['direct']['neither_at_half_percent'] > 0
assert results['flight']['neither_at_half_percent'] == 0
assert results['flight']['both_at_half_percent'] > results['direct']['both_at_half_percent']
