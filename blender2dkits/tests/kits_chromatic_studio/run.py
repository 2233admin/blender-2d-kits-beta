# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic regression tests for blender2dkits.kits.chromatic_studio."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from blender2dkits import kits
from blender2dkits.kits import chromatic_studio as cs


class ChromaticStudioTests(unittest.TestCase):
    def test_floor_caustic_wash_only_affects_bright_lower_floor(self):
        # Upper bright sky + lower bright studio floor + dark object patch
        img = np.full((120, 160, 3), 225, dtype=np.uint8)
        img[70:105, 50:70] = 8  # pure black architectural card
        out = cs.apply_floor_caustic_wash(img, shift_px=5.0, strength=1.0)
        self.assertEqual(out.dtype, np.uint8)
        # Pure black card must remain dark (unaffected by bright floor mask)
        self.assertLessEqual(int(out[85, 60].max()), 12)
        # Upper sky (y=10) stays near neutral grey-white
        self.assertLess(int(abs(int(out[10, 40, 0]) - int(out[10, 40, 2]))), 4)
        # Lower bright floor outside black card (x=90 ~ 0.56*W cyan lobe) gets subtle chromatic tint
        floor_chroma = int(out[92, 90].max()) - int(out[92, 90].min())
        self.assertGreaterEqual(floor_chroma, 4)

    def test_precision_1px_punct(self):
        img = np.full((120, 160, 3), 228, dtype=np.uint8)
        out = cs.draw_precision_1px_punct(
            img,
            crosshair_xy=(130, 80), arm=10,
            tri_points=((40, 30), (65, 35), (42, 42), (68, 60)),
            arrow_xy=(90, 80), arrow_len=20,
            white_bar_rect=(20, 95, 70, 102),
        )
        # Crosshair center darkened cleanly
        self.assertLess(int(out[80, 130, 0]), 100)
        # White bar brightened cleanly
        self.assertGreater(int(out[95, 45, 0]), 238)

    def test_blender_3d_subtechniques_if_available(self):
        try:
            import bpy
        except ImportError:
            return
        bpy.ops.wm.read_factory_settings(use_empty=True)
        rig = cs.setup_highkey_caustic_studio(bpy.context.scene)
        self.assertIsNotNone(rig['floor'])
        self.assertGreaterEqual(len(rig['lights']), 6)
        band, shift_sock = cs.create_single_axis_spectrum()
        self.assertIsNotNone(band)
        self.assertAlmostEqual(shift_sock.default_value, 0.0)
        bar = cs.create_moire_diamond_bar()
        self.assertIsNotNone(bar)
        mats = cs.build_acetate_clash_materials()
        self.assertIn('matte_black', mats)
        slices = cs.create_acetate_slice_array(count=5, material=mats['yellow_acetate'])
        self.assertEqual(len(slices), 5)


    def test_kit_discovery_contract(self):
        self.assertIn('chromatic_studio', kits.list_kits())
        meta = {m['id']: m for m in kits.discover()}['chromatic_studio']
        self.assertEqual(meta['module'], 'blender2dkits.kits.chromatic_studio')
        try:
            import bpy  # noqa: F401
        except ImportError:
            return
        loaded = kits.load_kit('chromatic_studio')
        self.assertEqual(loaded.id, 'chromatic_studio')

if __name__ == '__main__':
    res = unittest.main(argv=[sys.argv[0]], exit=False)
    sys.exit(0 if res.result.wasSuccessful() else 1)
