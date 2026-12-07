# SPDX-License-Identifier: GPL-3.0-or-later
"""Run from any directory with python -B tests/layer3d/test_pure.py."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from blender2dkits import layer3d


class LayerTests(unittest.TestCase):
    def test_dolly_zoom(self):
        cam = layer3d.camera_dolly_zoom([2, 8], [80, 160], target=[20, 30, 5], lens=24)
        for t in (0, .25, .5, 1):
            lens = (1-t)*cam['lens'][2] + t*cam['lens'][8]
            z = (1-t)*cam['position'][2][2] + t*cam['position'][8][2]
            self.assertAlmostEqual(lens / (z-5), 24/80)
        for frames, distances in [([], []), ([1, 1], [1, 2]), ([3, 2], [1, 2]), ([2], [0]), ([1, 2], [1])]:
            with self.assertRaises(ValueError):
                layer3d.camera_dolly_zoom(frames, distances, target=[0, 0, 0])

    def test_readback_hash(self):
        values = {'params': {'density': {20: .02, 1: .13}}, 'size': (64, 32)}
        self.assertEqual(layer3d._digest(values), layer3d._digest(json.loads(json.dumps(values))))
        self.assertNotEqual(layer3d._digest(values), layer3d._digest(dict(values, size=[32, 64])))
        with self.assertRaises(ValueError):
            layer3d._digest(float('nan'))

    def test_art_clip_range(self):
        limits = (.0001, 10000)
        near, far = layer3d._art_clip_range([1.3] * 4, limits)
        self.assertLess(near, 1.3)
        self.assertGreater(far, 1.3)
        self.assertLess(far / near, 300)
        self.assertEqual(layer3d._art_clip_range([-2, 2], limits), (.0001, 32))
        self.assertEqual(layer3d._art_clip_range([-4, -2], limits), limits)
        self.assertEqual(layer3d._art_clip_range([20000] * 4, limits), limits)

    def test_water_frustum(self):
        import numpy as np
        face = np.array([[0, 1, 2]])
        def visible(points):
            return layer3d._has_visible_triangle(np.array(points, dtype=float), face)
        self.assertTrue(visible([[-4, -4, 0, 1], [4, -4, 0, 1], [0, 4, 0, 1]]))
        self.assertTrue(visible([[-1, -1, -2, 1], [1, -1, 0, 1], [0, 1, 0, 1]]))
        self.assertFalse(visible([[0, 2, 0, 1], [2, 0, 0, 1], [3, 3, 0, 1]]))  # corner contact
        self.assertFalse(visible([[-1, 0, 0, 1], [0, 0, 0, 1], [1, 0, 0, 1]]))  # edge-on
        for depth, w in [(2, 1), (-2, 1), (0, -1)]:
            self.assertFalse(visible([[0, 0, depth, w], [1, 0, depth, w], [0, 1, depth, w]]))

    def test_sparse_cache(self):
        # Stub only the host and the render/placement boundaries. Exercise real on-disk decisions.
        main = SimpleNamespace(frame_start=1, frame_end=20, render=SimpleNamespace(fps=24, fps_base=1))
        host = SimpleNamespace(context=SimpleNamespace(scene=main), app=SimpleNamespace(version=(5, 3, 0)))
        place = Mock(side_effect=lambda *a, **kw: SimpleNamespace(obj={}))
        pkg = sys.modules['blender2dkits']

        def write_frames(main, fn, spec, missing):
            for frame, path in missing:
                path.write_text(str(frame))

        with TemporaryDirectory() as folder, patch.dict(sys.modules, bpy=host), \
                patch.object(pkg, 'glsl', SimpleNamespace(_frames_list=lambda fs, sc: sorted(fs)), create=True), \
                patch.object(pkg, 'bake', SimpleNamespace(_code_hash=lambda f: f.__name__), create=True), \
                patch.object(pkg, 'sequence', SimpleNamespace(sequence_layer=place), create=True), \
                patch.object(layer3d, '_render_missing', side_effect=write_frames) as render:
            def build(frames, **kwargs):
                return layer3d.scene_layer('layer', (4, 7, 32, 32), 'water_surface', frames=frames,
                                           cache_dir=folder, **kwargs)
            a = build([3, 8])
            b = build([3, 5, 8])
            c = build([3, 8], opacity=.5)
            self.assertEqual((a.bake['rendered'], b.bake['rendered'], c.bake['rendered']), (2, 1, 0))
            self.assertEqual([p.read_text() for p in place.call_args.args[1]], ['3', '8'])
            self.assertEqual(render.call_count, 2)
            changed = build([3], params={'wind': 20})
            self.assertNotEqual(a.bake['folder'], changed.bake['folder'])
            self.assertEqual(build([3], cache=False).bake['cached'], 0)


if __name__ == '__main__':
    unittest.main()
