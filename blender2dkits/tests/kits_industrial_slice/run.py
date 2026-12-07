# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic regression tests for blender2dkits.kits.industrial_slice."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from blender2dkits import kits
from blender2dkits.kits import industrial_slice as isl


class IndustrialSliceTests(unittest.TestCase):
    def setUp(self):
        self.H, self.W = 120, 180
        self.img = np.full((self.H, self.W, 3), 85, dtype=np.uint8)
        # Bright metallic disc region in center-right
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        disc = ((xx - 120) ** 2 + (yy - 60) ** 2) < 28 ** 2
        self.img[disc] = 220

    def test_all_slice_modes_and_flash(self):
        crop = self.img[30:90, 90:155]
        for mode in isl.SLICE_MODES:
            out = isl.apply_cobalt_data_slice(crop, mode=mode, flash=0.0)
            self.assertEqual(out.shape, crop.shape)
            self.assertTrue(np.isfinite(out).all())
            # Cobalt blue channel dominates red on default accent
            self.assertGreater(float(out[..., 2].mean()), float(out[..., 0].mean()))
        flashed = isl.apply_cobalt_data_slice(crop, mode='scan_blue', flash=1.0)
        self.assertGreater(float(flashed.mean()), 0.78)

    def test_compose_slices_and_code_marquee(self):
        slices = [
            isl.SliceSpec('CHK_01', 'ascii_blue', 90, 30, 65, 55),
            isl.SliceSpec('CHK_02', 'scan_blue', 25, 42, 48, 34),
        ]
        out = isl.compose_data_slices(self.img, slices)
        self.assertEqual(out.dtype, np.uint8)
        # Crisp white border on CHK_01 top edge
        self.assertGreater(int(out[30, 110, 0]), 220)

        bar_a = isl.draw_code_marquee_bars(out, ' / CLARITY / >>> ', bar_h=18, scroll_px=0, scale=1)
        bar_b = isl.draw_code_marquee_bars(out, ' / CLARITY / >>> ', bar_h=18, scroll_px=12, scale=1)
        # Top and bottom bars scroll (pixel pattern shifts cleanly)
        self.assertFalse(np.array_equal(bar_a[:18], bar_b[:18]))
        self.assertFalse(np.array_equal(bar_a[-18:], bar_b[-18:]))
        # Middle frame region untouched by marquee bars
        np.testing.assert_array_equal(bar_a[25:-25], out[25:-25])

    def test_blender_metal_world_and_bevel_if_available(self):
        try:
            import bpy
        except ImportError:
            return
        bpy.ops.wm.read_factory_settings(use_empty=True)
        w = isl.setup_cam_ray_metal_world(bpy.context.scene)
        self.assertIsNotNone(w.node_tree.nodes.get('Light Path'))
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        cube = bpy.context.active_object
        bev = isl.apply_precision_bevel(cube, width=0.02, segments=2)
        self.assertEqual(bev.type, 'BEVEL')
        frame_objs = isl.create_3d_wire_frame((0, 0, 0.5), (4.0, 2.5))
        self.assertEqual(len(frame_objs), 4)


    def test_kit_discovery_contract(self):
        self.assertIn('industrial_slice', kits.list_kits())
        meta = {m['id']: m for m in kits.discover()}['industrial_slice']
        self.assertEqual(meta['module'], 'blender2dkits.kits.industrial_slice')
        try:
            import bpy  # noqa: F401
        except ImportError:
            return
        loaded = kits.load_kit('industrial_slice')
        self.assertEqual(loaded.id, 'industrial_slice')

if __name__ == '__main__':
    res = unittest.main(argv=[sys.argv[0]], exit=False)
    sys.exit(0 if res.result.wasSuccessful() else 1)
