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

    def test_floor_caustic_wash_custom_tint_and_lobes(self):
        img = np.full((120, 160, 3), 230, dtype=np.uint8)
        green_out = cs.apply_floor_caustic_wash(img, tint='#10d050', strength=1.2)
        # Green channel clearly dominates red/blue on lower bright floor
        patch = green_out[88:102, 50:110].astype(np.float32)
        self.assertGreater(float(patch[..., 1].mean()), float(patch[..., 0].mean()) + 8.0)
        self.assertGreater(float(patch[..., 1].mean()), float(patch[..., 2].mean()) + 6.0)

        multi_out = cs.apply_floor_caustic_wash(img, tint=['#ff3355', '#2288ff'], strength=1.0)
        # Left lobe warms toward red, right lobe cools toward blue
        self.assertGreater(float(multi_out[92, 35, 0]), float(multi_out[92, 35, 2]))
        self.assertGreater(float(multi_out[92, 112, 2]), float(multi_out[92, 112, 0]))

        custom_lobes = ((0.50, 0.03, '#ffaa00', 0.25),)
        lobe_out = cs.apply_floor_caustic_wash(img, lobes=custom_lobes, y_center=0.50)
        self.assertGreater(float(lobe_out[60, 80, 0]), float(lobe_out[60, 80, 2]) + 10.0)

    def test_precision_1px_punct_custom_color_and_alpha(self):
        img = np.full((120, 160, 3), 240, dtype=np.uint8)
        full = cs.draw_precision_1px_punct(
            img,
            crosshair_xy=(120, 60), arm=10,
            tri_points=None, arrow_xy=None, white_bar_rect=None,
            color='#e11d48', alpha=1.0,
        )
        half = cs.draw_precision_1px_punct(
            img,
            crosshair_xy=(120, 60), arm=10,
            tri_points=None, arrow_xy=None, white_bar_rect=None,
            color='#e11d48', alpha=0.5,
        )
        zero = cs.draw_precision_1px_punct(
            img,
            crosshair_xy=(120, 60), arm=10,
            color='#e11d48', alpha=0.0,
        )
        np.testing.assert_array_equal(zero, img)
        # Full alpha writes crimson (#e11d48 -> R=225, G=29, B=72)
        self.assertGreater(int(full[60, 120, 0]), 215)
        self.assertLess(int(full[60, 120, 1]), 40)
        # Half alpha blends halfway between 240 and 29 (~134) without double-darkening at intersection
        self.assertTrue(125 <= int(half[60, 120, 1]) <= 145)
        self.assertEqual(int(half[60, 120, 1]), int(half[60, 125, 1]))

    def test_blender_3d_subtechniques_if_available(self):
        try:
            import bpy
        except ImportError:
            return
        bpy.ops.wm.read_factory_settings(use_empty=True)
        rig = cs.setup_highkey_caustic_studio(
            bpy.context.scene, bg_color='#eef4fb', bg_strength=0.85,
            floor_color='#dde8f5', bounce_lights=(),
        )
        self.assertIsNotNone(rig['floor'])
        self.assertEqual(len(rig['lights']), 2)
        # Default stops=None and custom hex stops both work
        band_def, shift_sock = cs.create_single_axis_spectrum(stops=None)
        self.assertIsNotNone(band_def)
        self.assertAlmostEqual(shift_sock.default_value, 0.0)
        band_custom, _ = cs.create_single_axis_spectrum(
            name='k2d.custom_band',
            stops=[(0.0, '#0a1220'), (0.5, '#38bdf8'), (1.0, '#ffffff')],
            strength=0.9,
        )
        self.assertIsNotNone(band_custom)
        bar = cs.create_moire_diamond_bar(bg_color='#102030', line_color='#cfe6ff', strength=1.2)
        self.assertIsNotNone(bar)
        mats_def = cs.build_acetate_clash_materials()
        self.assertIn('matte_black', mats_def)
        mats_custom = cs.build_acetate_clash_materials(
            palettes={
                'sky_glass': {'color': '#7dd3fc', 'rough': 0.14, 'alpha': 0.65},
                'red': '#ff2e63',
            },
            include_defaults=False,
            prefix='k2d.test_',
        )
        self.assertEqual(set(mats_custom.keys()), {'sky_glass', 'red'})
        slices = cs.create_acetate_slice_array(count=5, material=mats_custom['sky_glass'])
        self.assertEqual(len(slices), 5)


    # ---- decoupling switches: punctuation layout / scale / layer, caustic blend + layer, world switches ----

    def test_punct_default_layout_is_relative_to_the_frame(self):
        ref_w, ref_h = cs.PUNCT_REFERENCE_FRAME
        ref = np.full((ref_h, ref_w, 3), 240, dtype=np.uint8)
        # On the 1920x816 reference frame the default layout equals the old absolute-pixel layout
        np.testing.assert_array_equal(cs.draw_precision_1px_punct(ref),
                                      cs.draw_precision_1px_punct(ref, **cs.PUNCT_REFERENCE_LAYOUT))
        # On other sizes the marks land at the same relative place instead of off-frame / in a corner
        for w, h in ((960, 408), (480, 204), (1280, 720)):
            img = np.full((h, w, 3), 240, dtype=np.uint8)
            out = cs.draw_precision_1px_punct(img)
            changed = np.argwhere((out != img).any(axis=2))
            self.assertGreater(len(changed), 100, (w, h))
            cx = round(1585 / ref_w * w)
            cy = round(632 / ref_h * h)
            self.assertLess(int(out[cy, cx, 0]), 120, (w, h))                       # crosshair centre is drawn
            self.assertGreaterEqual(int(changed[:, 1].min()), 0)
            self.assertLess(int(changed[:, 1].max()), w)
        # An absolute-pixel layout copied from the reference frame leaves a small frame untouched
        small = np.full((136, 320, 3), 240, dtype=np.uint8)
        np.testing.assert_array_equal(cs.draw_precision_1px_punct(small, **cs.PUNCT_REFERENCE_LAYOUT), small)
        # units='ratio' and explicit px agree
        a = cs.draw_precision_1px_punct(small, crosshair_xy=(0.5, 0.5), units='ratio', tri_points=None, arrow_xy=None,
                                        white_bar_rect=None)
        b = cs.draw_precision_1px_punct(small, crosshair_xy=(160, 68), tri_points=None, arrow_xy=None, white_bar_rect=None)
        np.testing.assert_array_equal(a, b)

    def test_punct_scale_and_layer_output(self):
        img = np.full((200, 400, 3), 240, dtype=np.uint8)
        kw = dict(crosshair_xy=(200, 100), tri_points=None, arrow_xy=None, white_bar_rect=None)
        one = cs.draw_precision_1px_punct(img, **kw)
        two = cs.draw_precision_1px_punct(img, scale=2.0, **kw)
        self.assertEqual(int(one[100, 200 + 40, 0]), 240)          # default arm 24 px
        self.assertLess(int(two[100, 200 + 40, 0]), 120)           # scale 2 -> arm 48 px
        auto = cs.draw_precision_1px_punct(np.full((408, 960, 3), 240, np.uint8), crosshair_xy=(480, 200), scale='auto',
                                           tri_points=None, arrow_xy=None, white_bar_rect=None)
        self.assertLess(int(auto[200, 480 + 10, 0]), 120)          # auto scale = 0.5 here: arm 12 px
        self.assertEqual(int(auto[200, 480 + 16, 0]), 240)
        with self.assertRaises(ValueError):
            cs.draw_precision_1px_punct(img, scale='huge')
        # layer / mask output
        layer = cs.draw_precision_1px_punct(img, crosshair_color='#e11d48', output='layer', **kw)
        mask = cs.draw_precision_1px_punct(img, crosshair_color='#e11d48', output='mask', **kw)
        self.assertEqual(layer.shape, (200, 400, 4))
        self.assertEqual(tuple(int(v) for v in layer[100, 200]), (0xe1, 0x1d, 0x48, 255))
        self.assertEqual(int(layer[10, 10, 3]), 0)
        self.assertEqual(int(np.count_nonzero(mask)), int(np.count_nonzero(layer[..., 3])))
        half = cs.draw_precision_1px_punct(img, crosshair_color='#e11d48', alpha=0.5, output='layer', **kw)
        self.assertTrue(abs(int(half[100, 200, 3]) - 128) <= 1)
        self.assertEqual(tuple(int(v) for v in half[100, 200, :3]), (0xe1, 0x1d, 0x48))
        # baking the layer over the picture reproduces the frame output
        frame = cs.draw_precision_1px_punct(img, crosshair_color='#e11d48', alpha=0.5, **kw).astype(np.float32)
        a = half[..., 3:4].astype(np.float32) / 255.0
        baked = img.astype(np.float32) * (1.0 - a) + half[..., :3].astype(np.float32) * a
        self.assertLess(float(np.abs(baked - frame).max()), 2.5)

    def test_caustic_wash_blend_and_layer(self):
        img = np.full((120, 160, 3), 220, dtype=np.uint8)
        normal = cs.apply_floor_caustic_wash(img, tint='#10d050', strength=1.2)
        mult = cs.apply_floor_caustic_wash(img, tint='#10d050', strength=1.2, blend_mode='multiply')
        scr = cs.apply_floor_caustic_wash(img, tint='#10d050', strength=1.2, blend_mode='screen')
        floor = (slice(88, 102), slice(50, 110))
        self.assertLess(float(mult[floor].mean()), float(normal[floor].mean()))      # multiply darkens vs replace
        self.assertGreater(float(scr[floor].mean()), float(img[floor].mean()) - 0.5)   # screen never darkens
        np.testing.assert_array_equal(normal, cs.apply_floor_caustic_wash(img, tint='#10d050', strength=1.2, blend_mode='normal'))
        layer = cs.apply_floor_caustic_wash(img, tint='#10d050', strength=1.2, output='layer')
        mask = cs.apply_floor_caustic_wash(img, tint='#10d050', strength=1.2, output='mask')
        self.assertEqual(layer.shape, (120, 160, 4))
        self.assertEqual(mask.shape, (120, 160))
        self.assertEqual(int(layer[5, 5, 3]), 0)                                      # the wash only exists on the floor band
        self.assertGreater(int(layer[95, 80, 3]), 10)
        self.assertLessEqual(float(mask.max()), 0.35 + 1e-6)                          # capped by max_opacity
        np.testing.assert_allclose(mask, layer[..., 3] / 255.0, atol=1.0 / 255.0 + 1e-6)
        a = layer[..., 3:4].astype(np.float32) / 255.0
        baked = img.astype(np.float32) * (1.0 - a) + layer[..., :3].astype(np.float32) * a
        self.assertLess(float(np.abs(baked - normal.astype(np.float32)).max()), 3.5)
        with self.assertRaises(ValueError):
            cs.apply_floor_caustic_wash(img, blend_mode='burn')
        with self.assertRaises(ValueError):
            cs.apply_floor_caustic_wash(img, output='psd')

    def test_blender_world_switches_if_available(self):
        try:
            import bpy
        except ImportError:
            return
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        old = bpy.data.worlds.new('keep_me')
        old.use_nodes = True
        old.node_tree.nodes.new('ShaderNodeValue').name = 'MY_MARKER'
        sc.world = old
        rig = cs.setup_highkey_caustic_studio(sc, replace_world=False, add_floor=False, add_lights=False, bounce_lights=())
        self.assertIsNot(rig['world'], old)
        self.assertIsNotNone(old.node_tree.nodes.get('MY_MARKER'))
        self.assertEqual(rig['world'].get('k2d_previous_world'), 'keep_me')
        self.assertIsNone(rig['floor'])
        self.assertEqual(rig['lights'], [])
        sc.world = old
        rig2 = cs.setup_highkey_caustic_studio(sc, floor_size=12.0, bounce_lights=())
        self.assertIs(rig2['world'], old)                                             # default: rebuilt in place
        self.assertIsNone(old.node_tree.nodes.get('MY_MARKER'))                       # ... and its nodes are gone
        self.assertAlmostEqual(rig2['floor'].dimensions.x, 12.0, places=3)
        self.assertEqual(len(rig2['lights']), 2)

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
