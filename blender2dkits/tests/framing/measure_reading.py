"""Check decoded line coverage. Run with the directory produced by reading.py."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image

folder = Path(sys.argv[1])
counts = []
for frame in range(1, 66):
    views = []
    for variant in ('camera', 'reading'):
        with Image.open(folder / variant / f'F{frame:04d}.png') as image:
            views.append(np.asarray(image.convert('RGB')))
    camera, reading = views
    if frame in (1, 65):
        assert np.array_equal(camera, reading), f'endpoint mismatch at frame {frame}'
    # The full-height ink rule marks the split even while the page is moving.
    dark = camera.max(axis=2) < 110
    divider = np.where(dark[74:355].mean(axis=0) > .98)[0].max()
    assert np.array_equal(camera[:, :divider+1], reading[:, :divider+1]), frame
    bands = [(76, 163), (164, 238), (239, 320)]
    counts.append([[np.count_nonzero(view[lo:hi, divider+4:].max(axis=2) < 110)
                    for lo, hi in bands] for view in views])

coverage = np.array(counts) / np.array(counts[-1])
print('First frames reaching 95% of settled line ink (camera, then reading):')
arrival = 1 + np.argmax(coverage >= .95, axis=0)
print(arrival)
assert np.all(np.diff(arrival[1]) >= 2), f'line reveals collapsed: {arrival[1]}'
print('Line coverage at camera arrival (frame 19):')
print(coverage[18].round(3))
assert np.all(coverage[18, 0] > .95)
assert coverage[18, 1, 0] > .95 and np.all(coverage[18, 1, 1:] < .05)
