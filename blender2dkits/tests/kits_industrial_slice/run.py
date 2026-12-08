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

    def test_parse_rgb_and_custom_slice_palette(self):
        np.testing.assert_allclose(isl._parse_rgb('#ff8000'), [1.0, 128 / 255.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(isl._parse_rgb('#0f8'), [0.0, 1.0, 136 / 255.0], atol=1e-5)
        np.testing.assert_allclose(isl._parse_rgb((255, 0, 128)), [1.0, 0.0, 128 / 255.0], atol=1e-5)
        np.testing.assert_allclose(isl._parse_rgb((0.2, 0.4, 0.6)), [0.2, 0.4, 0.6], atol=1e-5)
        with self.assertRaises(ValueError):
            isl._parse_rgb('#12345')

        crop = self.img[30:90, 90:155]
        warm = isl.apply_cobalt_data_slice(
            crop, mode='ascii_blue',
            accent_rgb='#e85d04', deep_rgb='#370617', highlight_rgb='#fff3b0',
        )
        # Warm crimson/amber palette: red dominates blue
        self.assertGreater(float(warm[..., 0].mean()), float(warm[..., 2].mean()) + 0.25)

    def test_slice_blend_opacity_feather_and_border(self):
        # Test all blend modes + opacity + show_border=False + feather_px
        for bmode in isl.BLEND_MODES:
            s = isl.SliceSpec(
                'S1', 'scan_blue', 80, 25, 70, 55,
                opacity=0.5, blend_mode=bmode, show_border=False, feather_px=6,
                deep_rgb='#102030', highlight_rgb='#fef3c7',
            )
            out = isl.compose_data_slices(self.img, [s], accent_rgb='#38bdf8', show_tag=False)
            self.assertEqual(out.dtype, np.uint8)
            # Outer boundary pixel of feathered borderless slice matches base exactly
            np.testing.assert_array_equal(out[25, 80], self.img[25, 80])
            # Center of slice changed from base
            self.assertFalse(np.array_equal(out[52, 115], self.img[52, 115]))

        # Custom border color & compose-level opacity
        s_b = isl.SliceSpec('S2', 'solid_cobalt', 20, 20, 50, 40, border_color='#00ff88')
        out_b = isl.compose_data_slices(self.img, [s_b], opacity=1.0)
        self.assertGreater(int(out_b[20, 35, 1]), 240)
        self.assertLess(int(out_b[20, 35, 0]), 15)

        # Opacity=0 leaves image completely untouched
        out_zero = isl.compose_data_slices(self.img, [s_b], opacity=0.0)
        np.testing.assert_array_equal(out_zero, self.img)

    def test_marquee_positions_colors_opacity_and_blend(self):
        sky = np.full((self.H, self.W, 3), (180, 215, 245), dtype=np.uint8)
        top_only = isl.draw_code_marquee_bars(
            sky, ' SKYLINE // ', bar_h=16, scale=1,
            bar_color='#e8f2fc', text_color='#1d3557', opacity=0.6,
            position='top', blend_mode='normal',
        )
        # Bottom edge completely untouched when position='top'
        np.testing.assert_array_equal(top_only[-20:], sky[-20:])
        # Top bar is bright airy tint (not forced black)
        self.assertGreater(float(top_only[:16].mean()), 180.0)

        bot_only = isl.draw_code_marquee_bars(
            sky, ' FOOTER // ', bar_h=16, scale=1,
            bar_color='#102030', text_color='#e0f2fe', opacity=0.5,
            position='bottom', blend_mode='screen',
        )
        # Top edge completely untouched when position='bottom'
        np.testing.assert_array_equal(bot_only[:20], sky[:20])
        # Screen blend never darkens bright sky
        self.assertGreaterEqual(float(bot_only[-16:].mean()), float(sky[-16:].mean()) - 1.0)

        with self.assertRaises(ValueError):
            isl.draw_code_marquee_bars(sky, 'X', position='left')
        with self.assertRaises(ValueError):
            isl.draw_code_marquee_bars(sky, 'X', blend_mode='invalid')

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


    # ---- decoupling switches: SliceSpec fields, aliases, flash colour, marquee colours, layer / mask output ----

    def test_slice_mode_aliases_and_flash_colour(self):
        crop = self.img[30:90, 90:155]
        for alias, full in isl.SLICE_MODE_ALIASES.items():
            np.testing.assert_array_equal(isl.apply_cobalt_data_slice(crop, mode=alias),
                                          isl.apply_cobalt_data_slice(crop, mode=full))
        red = isl.apply_cobalt_data_slice(crop, mode='scan', flash=1.0, flash_color='#ff0000')
        self.assertGreater(float(red[..., 0].mean()), float(red[..., 1].mean()) + 0.3)
        # a red accent with an explicit deep colour has no blue cast (the default deep colour is blue-biased)
        warm = isl.apply_cobalt_data_slice(crop, mode='scan', accent_rgb='#e11d1d', deep_rgb='#4a0808', highlight_rgb='#ffd9d0')
        self.assertGreater(float(warm[..., 0].mean()), float(warm[..., 2].mean()) + 0.2)
        with self.assertRaises(ValueError):
            isl.compose_data_slices(self.img, [isl.SliceSpec('X', 'bogus', 10, 10, 50, 40)])

    def test_every_slicespec_field_is_read_by_compose(self):
        """Each of the 8 SliceSpec fields must change the output exactly like the same compose_data_slices argument."""
        geom = (80, 25, 70, 55)
        base_kw = dict(show_tag=False)

        def one(mode, spec_kw=None, **fn_kw):
            s = isl.SliceSpec('T', mode, *geom, **(spec_kw or {}))
            return isl.compose_data_slices(self.img, [s], **base_kw, **fn_kw)

        plain = one('scan_blue')
        cases = [
            ('opacity', {'opacity': 0.5}, {'opacity': 0.5}),
            ('blend_mode', {'blend_mode': 'multiply'}, {'blend_mode': 'multiply'}),
            ('border_color', {'border_color': '#00ff88'}, {'border_color': '#00ff88'}),
            ('feather_px', {'feather_px': 8}, {'feather_px': 8}),
            ('deep_rgb', {'deep_rgb': '#402000'}, {'deep_rgb': '#402000'}),
            ('highlight_rgb', {'highlight_rgb': '#ffcc00'}, {'highlight_rgb': '#ffcc00'}),
            ('accent_rgb', {'accent_rgb': '#e11d48'}, {'accent_rgb': '#e11d48'}),
        ]
        for name, spec_kw, fn_kw in cases:
            via_spec = one('scan_blue', spec_kw)
            via_fn = one('scan_blue', None, **fn_kw)
            self.assertFalse(np.array_equal(via_spec, plain), f'SliceSpec.{name} has no effect')
            np.testing.assert_array_equal(via_spec, via_fn, err_msg=f'SliceSpec.{name} differs from the function argument')
        no_border = one('scan_blue', {'show_border': False})
        self.assertFalse(np.array_equal(no_border, plain))
        np.testing.assert_array_equal(no_border, one('scan_blue', None, show_border=False))
        # the spec wins over the function argument where it is set (blend: unless 'normal'; opacity multiplies)
        self.assertFalse(np.array_equal(one('scan_blue', {'blend_mode': 'screen'}, blend_mode='multiply'),
                                        one('scan_blue', None, blend_mode='multiply')))
        np.testing.assert_array_equal(one('scan_blue', {'opacity': 0.5}, opacity=0.5),
                                      one('scan_blue', {'opacity': 0.25}))

    def test_tag_template_flash_colour_in_compose(self):
        s = isl.SliceSpec('CHK_09', 'solid_cobalt', 20, 30, 80, 50)
        default = isl.compose_data_slices(self.img, [s])
        custom = isl.compose_data_slices(self.img, [s], tag_template='ID {tag}')
        hidden = isl.compose_data_slices(self.img, [s], show_tag=False)
        self.assertFalse(np.array_equal(default[19:30], custom[19:30]))
        self.assertFalse(np.array_equal(default[19:30], hidden[19:30]))
        np.testing.assert_array_equal(default[30:], hidden[30:])
        flash = isl.compose_data_slices(self.img, [isl.SliceSpec('F', 'solid_cobalt', 20, 30, 80, 50, flash=1.0)],
                                        flash_color='#ff0000', show_tag=False)
        self.assertGreater(float(flash[55, 60, 0]), float(flash[55, 60, 2]) + 60.0)

    def test_compose_layer_and_mask_output(self):
        slices = [
            isl.SliceSpec('A', 'ascii_blue', 90, 30, 65, 55),
            isl.SliceSpec('B', 'scan_blue', 25, 42, 48, 34, opacity=0.5, blend_mode='screen', feather_px=5),
        ]
        layer = isl.compose_data_slices(self.img, slices, output='layer')
        mask = isl.compose_data_slices(self.img, slices, output='mask')
        self.assertEqual(layer.shape, (self.H, self.W, 4))
        self.assertEqual(layer.dtype, np.uint8)
        self.assertEqual(mask.dtype, np.float32)
        np.testing.assert_allclose(mask, layer[..., 3] / 255.0, atol=1.0 / 255.0 + 1e-6)
        self.assertEqual(int(layer[5, 5, 3]), 0)
        self.assertEqual(int(layer[60, 120, 3]), 255)                    # opaque slice interior
        self.assertTrue(100 < int(layer[59, 49, 3]) < 160)               # translucent, feathered slice interior
        f32 = isl.compose_data_slices(self.img.astype(np.float32) / 255.0, slices, output='layer')
        self.assertEqual(f32.dtype, np.float32)
        # baking the layer over the picture = frame output with normal blending
        plain = [isl.SliceSpec(s.tag, s.mode, s.x, s.y, s.w, s.h, opacity=s.opacity, feather_px=s.feather_px) for s in slices]
        frame = isl.compose_data_slices(self.img, plain).astype(np.float32)
        a = layer[..., 3:4].astype(np.float32) / 255.0
        baked = self.img.astype(np.float32) * (1.0 - a) + layer[..., :3].astype(np.float32) * a
        self.assertLess(float(np.abs(baked - frame).max()), 3.5)
        with self.assertRaises(ValueError):
            isl.compose_data_slices(self.img, slices, output='gif')

    def test_marquee_colours_rule_default_text_and_layer(self):
        sky = np.full((self.H, self.W, 3), (180, 215, 245), dtype=np.uint8)
        bars = isl.draw_code_marquee_bars(sky, 'ABC', bar_h=16, scale=1, bar_colors=('#ff0000', '#0000ff'),
                                          text_colors=('#ffffff', '#ffffff'), rule_color='#00ff00')
        self.assertEqual(tuple(int(v) for v in bars[1, 0]), (255, 0, 0))              # top bar colour
        self.assertEqual(tuple(int(v) for v in bars[self.H - 2, 0]), (0, 0, 255))     # bottom bar colour
        self.assertEqual(tuple(int(v) for v in bars[16, 5]), (0, 255, 0))             # rule on the top bar's inner edge
        self.assertEqual(tuple(int(v) for v in bars[self.H - 17, 5]), (0, 255, 0))    # rule on the bottom bar's inner edge
        np.testing.assert_array_equal(bars[20:-20], sky[20:-20])
        with self.assertRaises(ValueError):
            isl.draw_code_marquee_bars(sky, 'X', bar_colors=('#ff0000',))
        empty_a = isl.draw_code_marquee_bars(sky, '', bar_h=16, scale=1)
        empty_b = isl.draw_code_marquee_bars(sky, '', bar_h=16, scale=1, default_text=' MINE ')
        self.assertFalse(np.array_equal(empty_a, empty_b))
        # layer / mask output: only the bars, with the requested opacity as alpha
        layer = isl.draw_code_marquee_bars(sky, 'ABC', bar_h=16, scale=1, bar_color='#223344', opacity=0.5,
                                           position='top', output='layer')
        mask = isl.draw_code_marquee_bars(sky, 'ABC', bar_h=16, scale=1, bar_color='#223344', opacity=0.5,
                                          position='top', output='mask')
        self.assertEqual(layer.shape, (self.H, self.W, 4))
        self.assertTrue(abs(int(layer[3, 3, 3]) - 128) <= 1)
        self.assertEqual(int(layer[40, 40, 3]), 0)
        self.assertEqual(int(layer[self.H - 3, 3, 3]), 0)
        self.assertTrue(abs(float(mask[3, 3]) - 0.5) < 0.01)
        self.assertEqual(tuple(int(v) for v in layer[3, 3, :3]), (0x22, 0x33, 0x44))   # straight colour, not pre-darkened
        bottom = isl.draw_code_marquee_bars(sky, 'ABC', bar_h=16, scale=1, position='bottom', output='mask')
        self.assertEqual(float(bottom[3, 3]), 0.0)
        self.assertEqual(float(bottom[self.H - 3, 3]), 1.0)
        # default (frame) output is the old behaviour
        np.testing.assert_array_equal(isl.draw_code_marquee_bars(sky, 'ABC', bar_h=16, scale=1),
                                      isl.draw_code_marquee_bars(sky, 'ABC', bar_h=16, scale=1, output='frame'))

    def test_blender_world_replace_and_wire_materials_if_available(self):
        try:
            import bpy
        except ImportError:
            return
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        old = bpy.data.worlds.new('my_precious_world')
        old.use_nodes = True
        marker = old.node_tree.nodes.new('ShaderNodeValue')
        marker.name = 'MY_MARKER'
        sc.world = old
        # replace_world=False: new datablock, the old one keeps its nodes
        w_new = isl.setup_cam_ray_metal_world(sc, replace_world=False, strip_color='#ffcc88')
        self.assertIsNot(w_new, old)
        self.assertIs(sc.world, w_new)
        self.assertIsNotNone(old.node_tree.nodes.get('MY_MARKER'))
        self.assertEqual(w_new.get('k2d_previous_world'), 'my_precious_world')
        ramp = next(n for n in w_new.node_tree.nodes if n.type == 'VALTORGB')
        hi = [e for e in ramp.color_ramp.elements if abs(e.position - 0.68) < 1e-6][0]
        self.assertGreater(hi.color[0], hi.color[2] + 0.1)                 # warm strip colour reached the ramp
        # replace_world=True (default): the current world is rebuilt in place and its nodes are gone
        sc.world = old
        w_same = isl.setup_cam_ray_metal_world(sc)
        self.assertIs(w_same, old)
        self.assertIsNone(old.node_tree.nodes.get('MY_MARKER'))
        # wire frames: a second colour must not repaint the first frame's material
        a = isl.create_3d_wire_frame((0, 0, 0), (2.0, 1.0), color='#ff0000')
        b = isl.create_3d_wire_frame((0, 0, 2), (2.0, 1.0), color='#00ff00')
        self.assertNotEqual(a[0].data.materials[0].name, b[0].data.materials[0].name)
        em_a = next(n for n in a[0].data.materials[0].node_tree.nodes if n.type == 'EMISSION')
        self.assertGreater(em_a.inputs['Color'].default_value[0], 0.9)
        self.assertLess(em_a.inputs['Color'].default_value[1], 0.1)
        c = isl.create_3d_wire_frame((0, 0, 4), (2.0, 1.0))
        d = isl.create_3d_wire_frame((0, 0, 6), (2.0, 1.0))
        self.assertIs(c[0].data.materials[0], d[0].data.materials[0])      # default look still shares 'k2d.guide_hairline'
        self.assertEqual(c[0].data.materials[0].name, 'k2d.guide_hairline')
        mine = bpy.data.materials.new('own_mat')
        e = isl.create_3d_wire_frame((0, 0, 8), (2.0, 1.0), material=mine)
        self.assertIs(e[0].data.materials[0], mine)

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
