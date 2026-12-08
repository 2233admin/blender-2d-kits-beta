# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic regression tests for blender2dkits.kits.inspection_boxes (and blender_passes in Blender)."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from blender2dkits import kits
from blender2dkits.kits import inspection_boxes as ib


class InspectionBoxesTests(unittest.TestCase):
    def setUp(self):
        self.H, self.W = 64, 80
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        dist = np.sqrt(((xx - 40.0) / 22.0) ** 2 + ((yy - 32.0) / 22.0) ** 2)
        self.cov = (dist <= 1.0).astype(np.float32)
        self.facing = np.clip(1.0 - dist, 0.0, 1.0) * self.cov
        self.depth = np.where(self.cov > 0.5, 0.3 + 0.4 * dist, 1.0).astype(np.float32)
        self.wire = (((xx.astype(np.int32) % 8) == 0) | ((yy.astype(np.int32) % 8) == 0)).astype(np.float32)
        self.lit = np.clip(0.3 + 0.6 * (xx / self.W), 0.0, 1.0).astype(np.float32)
        self.beauty = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        self.beauty[..., 0] = np.clip((180 + 50 * self.lit), 0, 255).astype(np.uint8)
        self.beauty[..., 1] = np.clip((195 + 40 * self.facing), 0, 255).astype(np.uint8)
        self.beauty[..., 2] = 215

    def test_tri_edge_and_halo(self):
        edge = ib.compute_tri_edge(self.cov, self.depth, self.facing)
        self.assertEqual(edge.shape, (self.H, self.W))
        self.assertGreater(edge[32, 18], 0.5)   # sphere silhouette boundary
        self.assertLess(edge[2, 2], 0.01)       # flat empty corner
        h1, h2 = ib.compute_dual_halo(self.cov, r_inner=3, r_outer=8)
        self.assertGreater(h1[32, 16], 0.05)    # halo bleeds outside silhouette
        self.assertGreater(h2[32, 12], h1[32, 12])

    def test_all_looks_valid_range(self):
        b_f = self.beauty.astype(np.float32) / 255.0
        edge = ib.compute_tri_edge(self.cov, self.depth, self.facing)
        h1, h2 = ib.compute_dual_halo(self.cov, r_inner=3, r_outer=8)
        for mode in ib.LOOK_NAMES:
            out = ib.apply_box_look(
                mode, b_f, box_slice=(10, 8, 70, 56),
                cov=self.cov, depth=self.depth, facing=self.facing,
                wire_grid=self.wire, lit=self.lit, edge=edge, halo_in=h1, halo_out=h2,
                frame_idx=5, seed=0.7,
            )
            self.assertEqual(out.shape, (48, 60, 3), mode)
            self.assertTrue(np.isfinite(out).all(), mode)
            self.assertGreaterEqual(float(out.min()), 0.0, mode)
            self.assertLessEqual(float(out.max()), 1.0, mode)

    def test_dither_and_ascii_visible_on_highkey_subject(self):
        b_f = self.beauty.astype(np.float32) / 255.0
        dith = ib.look_bayer_dot_dither(b_f, lit_crop=self.lit)
        asc = ib.look_ascii_density(b_f, lit_crop=self.lit)
        # Ensure neither collapses to pitch black on high-key bright spheres
        self.assertGreater(float(dith.mean()), 0.08)
        self.assertGreater(float(asc.mean()), 0.08)

    def test_z_order_occlusion_and_flash(self):
        # Back box (wire dark) at (8,8)-(48,48), front box (color white-flashed) at (20,20)-(60,56)
        boxes = [
            ib.BoxSpec(1, 'wire', 8, 8, 40, 40, seed=0.9),
            ib.BoxSpec(2, 'scan', 20, 20, 40, 36, seed=0.2, flash=1.0),
        ]
        out = ib.compose_inspection_boxes(
            self.beauty, boxes, cov=self.cov, depth=self.depth, facing=self.facing,
            wire_grid=self.wire, lit=self.lit, grain_strength=0.0,
        )
        self.assertEqual(out.dtype, np.uint8)
        # Inside overlap region where box 1's right border (x=47) would bleed through if Z-order failed:
        # Box 2 has flash=1.0 so pixel at (y=30, x=47) must be bright (~240), NOT box 1's dark border (~26)!
        self.assertGreater(int(out[30, 47, 0]), 220)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            ib.apply_box_look('unknown_mode', self.beauty / 255.0, box_slice=(0, 0, 10, 10))
        with self.assertRaises(ValueError):
            ib.compute_tri_edge(self.cov, self.depth.T, self.facing)
        with self.assertRaises(ValueError):
            ib.compose_inspection_boxes(self.beauty, [], default_blend_mode='bogus')
        with self.assertRaises(ValueError):
            ib.compose_inspection_boxes(
                self.beauty, [ib.BoxSpec(1, 'wire', 4, 4, 20, 20, blend_mode='bogus')],
            )
        with self.assertRaises(ValueError):
            ib.compose_inspection_boxes(
                self.beauty, [ib.BoxSpec(1, 'wire', 4, 4, 20, 20, feather_px=-1)],
            )

    def test_parse_rgb_formats(self):
        c_hex = ib._parse_rgb('#0B5D63')
        c_int = ib._parse_rgb(0x0B5D63)
        c_str_0x = ib._parse_rgb('0x0B5D63')
        c_u255 = ib._parse_rgb((11, 93, 99))
        c_f01 = ib._parse_rgb((11 / 255.0, 93 / 255.0, 99 / 255.0))
        for arr in (c_int, c_str_0x, c_u255, c_f01):
            self.assertTrue(np.allclose(c_hex, arr, atol=1e-6))
            self.assertEqual(arr.dtype, np.float32)
        self.assertTrue(np.allclose(ib._parse_rgb('#0f8'), np.array([0.0, 1.0, 136 / 255.0], dtype=np.float32)))
        self.assertTrue(np.allclose(ib._parse_rgb((1, 0, 0)), np.array([1.0, 0.0, 0.0], dtype=np.float32)))
        self.assertTrue(np.allclose(
            ib._parse_rgb(np.array([1, 2, 3], dtype=np.uint8)),
            np.array([1 / 255.0, 2 / 255.0, 3 / 255.0], dtype=np.float32),
        ))
        for bad in ('#12345', '#GGGGGG', 'rgb(1,2,3)', -1, 0x1000000, (1, 2), True, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                ib._parse_rgb(bad)

    def test_custom_palettes_all_looks(self):
        b_f = self.beauty.astype(np.float32) / 255.0
        edge = ib.compute_tri_edge(self.cov, self.depth, self.facing)
        h1, h2 = ib.compute_dual_halo(self.cov, r_inner=3, r_outer=8)

        # 1) xray custom warm palette + shell_gamma
        xr_def = ib.look_xray_fresnel(self.cov, self.facing, edge, h1, h2)
        xr_warm = ib.look_xray_fresnel(
            self.cov, self.facing, edge, h1, h2,
            palette=('#401000', '#FF6010', '#FFF0D0'), shell_gamma=2.2,
        )
        self.assertGreater(float(xr_def[..., 2].mean()), float(xr_def[..., 0].mean()))
        self.assertGreater(float(xr_warm[..., 0].mean()), float(xr_warm[..., 2].mean()))

        # 2) thermal custom 2-stop ramp + bg_gradient
        th = ib.look_thermal_6stop(self.cov, self.lit, self.facing, stops=('#000000', '#00FF00'), bg_gradient=(0.0, 1.0))
        self.assertLess(float(th[..., 0].max()), 1e-5)
        self.assertLess(float(th[..., 2].max()), 1e-5)
        self.assertAlmostEqual(float(th[0, 2, 1]), 0.0, places=4)
        self.assertAlmostEqual(float(th[-1, 2, 1]), 1.0, places=4)

        # 3) wire custom bg/line + weights
        wr = ib.look_wire_bipolar(
            self.cov, self.wire, edge,
            bg_color='#0B1D3A', line_color='#FFAA00', grid_weight=1.0, edge_weight=1.0,
        )
        self.assertTrue(np.allclose(wr[2, 2], ib._parse_rgb('#0B1D3A'), atol=1e-4))
        self.assertGreater(float(wr[32, 18, 0]), 0.7)
        self.assertLess(float(wr[32, 18, 2]), 0.25)

        # 4) halftone custom paper/ink + dot_scale
        dark_img = np.full((32, 32, 3), 0.05, dtype=np.float32)
        light_img = np.full((32, 32, 3), 0.98, dtype=np.float32)
        ht_l = ib.look_halftone_45deg(light_img, paper_color='#102030', ink_color='#FF0055', dot_scale=1.2)
        ht_d = ib.look_halftone_45deg(dark_img, paper_color='#102030', ink_color='#FF0055', dot_scale=1.3)
        self.assertTrue(np.allclose(ht_l[10, 10], ib._parse_rgb('#102030'), atol=1e-4))
        self.assertGreater(float(ht_d[..., 0].max()), 0.9)

        # 5) bayer dither custom bg/fg
        dt = ib.look_bayer_dot_dither(b_f, lit_crop=self.lit, bg_color='#001133', fg_color='#FFCC00')
        self.assertGreater(float(dt[..., 0].max()), 0.8)
        self.assertLess(float(dt[..., 0].min()), 0.02)

        # 6) ascii custom bg/fg
        ac = ib.look_ascii_density(b_f, lit_crop=self.lit, bg_color='#100020', fg_color='#00FF88')
        self.assertLess(float(ac[..., 0].max()), 0.08)
        self.assertGreater(float(ac[..., 1].max()), 0.9)

        # 7) silhouette custom bg/fg/halo
        sh = ib.look_silhouette_halo(
            self.cov, self.facing, edge, h1,
            bg_color='#0A1020', fg_color='#FFE8C2', halo_color='#00CCFF',
        )
        self.assertTrue(np.allclose(sh[2, 2], ib._parse_rgb('#0A1020'), atol=1e-3))
        self.assertGreater(float(sh[32, 40, 0]), 0.9)   # warm fg inside body
        self.assertGreater(float(sh[32, 16, 2]), float(sh[32, 16, 0]) + 0.1)  # cyan outer halo

        # 8) duotone block custom palette
        bl = ib.look_duotone_block(self.cov, edge, palette=('#112233', '#EE4422'))
        self.assertTrue(np.allclose(bl[2, 2], ib._parse_rgb('#112233'), atol=1e-5))
        self.assertTrue(np.allclose(bl[32, 40], ib._parse_rgb('#EE4422'), atol=1e-5))

        # 9) scan glitch custom tint + scan_dim
        flat = np.full((32, 32, 3), 0.8, dtype=np.float32)
        gl = ib.look_scan_glitch(flat, tint='#FF4040', scan_dim=0.5)
        self.assertAlmostEqual(float(gl[0, 10, 0] / gl[1, 10, 0]), 0.5, places=4)
        self.assertGreater(float(gl[1, 10, 0]), float(gl[1, 10, 1]) * 3.0)

        # 10) pixels mosaic custom tint + sparkle_colors
        px_no_sp = ib.look_pixels_mosaic(b_f, cov_crop=self.cov, tint='#4080FF', sparkle_colors=())
        self.assertGreater(float(px_no_sp[..., 2].mean()), float(px_no_sp[..., 0].mean()) * 2.0)
        px_sp = ib.look_pixels_mosaic(b_f, cov_crop=self.cov, size=4, tint='#000000', sparkle_colors=('#FF00FF',))
        # Every non-black pixel must be pure magenta sparkle
        nz = px_sp.sum(axis=-1) > 0.01
        if nz.any():
            self.assertTrue(np.allclose(px_sp[nz], ib._parse_rgb('#FF00FF'), atol=1e-5))

        # 11) scan bright custom lift/scan_dim/tint
        sb = ib.look_scan_bright(flat, lift=0.2, scan_dim=0.5, tint='#FF8040')
        self.assertAlmostEqual(float(sb[0, 5, 0] / sb[1, 5, 0]), 0.5, places=4)
        self.assertGreater(float(sb[1, 5, 0]), float(sb[1, 5, 1]) * 1.8)

        # 12) smoke tint custom scale/bias/tint
        sm = ib.look_smoke_tint(flat, scale=0.5, bias=0.1, tint='#2060FF')
        expected = (flat * 0.5 + 0.1) * ib._parse_rgb('#2060FF')
        self.assertTrue(np.allclose(sm, expected, atol=1e-5))

    def test_apply_box_look_kwargs_and_palette_overrides(self):
        b_f = self.beauty.astype(np.float32) / 255.0
        edge = ib.compute_tri_edge(self.cov, self.depth, self.facing)
        # Override derived default 'dark' in apply_box_look without duplicate kwarg error
        out_kw = ib.apply_box_look(
            'wire', b_f, box_slice=(4, 4, 44, 44),
            cov=self.cov, wire_grid=self.wire, edge=edge, seed=0.9,
            look_kwargs={'dark': False, 'bg_color': '#0B1D3A', 'line_color': '#8ED4FF'},
        )
        self.assertTrue(np.allclose(out_kw[0, 0], ib._parse_rgb('#0B1D3A'), atol=1e-4))

        # Verify frozen BoxSpec with dict look_kwargs is hashable and merges overrides properly
        spec_global = ib.BoxSpec(1, 'wire', 2, 2, 24, 24, show_border=False, show_ticks=False, show_label=False)
        spec_local = ib.BoxSpec(
            2, 'wire', 48, 2, 24, 24,
            look_kwargs={'bg_color': '#400000'},
            border_color=[10, 20, 30],
            show_border=False, show_ticks=False, show_label=False,
        )
        self.assertIsInstance(hash(spec_local), int)
        comp = ib.compose_inspection_boxes(
            self.beauty, [spec_global, spec_local],
            cov=self.cov, depth=self.depth, facing=self.facing, wire_grid=self.wire, lit=self.lit,
            grain_strength=0.0,
            palette_overrides={'wire': {'bg_color': '#0B1D3A', 'line_color': '#8ED4FF'}},
        )
        # Box 1 corner (cov=0, edge=0) uses palette_overrides bg '#0B1D3A' = (11, 29, 58)
        self.assertTrue(np.allclose(comp[3, 3], [11, 29, 58], atol=1))
        # Box 2 corner uses per-box look_kwargs bg '#400000' = (64, 0, 0)
        self.assertTrue(np.allclose(comp[3, 68], [64, 0, 0], atol=1))

    def test_blend_modes(self):
        # Use uniform mid-tone beauty (128, 128, 128) for clean blend assertions
        mid_u8 = np.full((64, 80, 3), 128, dtype=np.uint8)
        for bm in ib.BLEND_MODES:
            spec = ib.BoxSpec(
                1, 'wire', 10, 10, 40, 40, blend_mode=bm,
                look_kwargs={'bg_color': '#000000', 'line_color': '#FFFFFF'},
                show_border=False, show_ticks=False, show_label=False,
            )
            out = ib.compose_inspection_boxes(
                mid_u8, [spec], cov=self.cov, depth=self.depth, facing=self.facing,
                wire_grid=self.wire, grain_strength=0.0,
            )
            self.assertEqual(out.dtype, np.uint8)
            if bm in ('screen', 'add'):
                # Black wire background leaves mid-grey beauty untouched (128)!
                self.assertAlmostEqual(int(out[11, 11, 0]), 128, delta=1)
                # White edge line brightens over mid-grey (> 200)
                self.assertGreater(int(out[32, 18, 0]), 200)
            elif bm == 'multiply':
                # Black background multiplies mid-grey to 0
                self.assertLessEqual(int(out[11, 11, 0]), 1)
                # White edge leaves mid-grey (~128)
                self.assertLessEqual(int(out[32, 18, 0]), 130)

        # default_blend_mode='screen' applies to default BoxSpec (blend_mode='normal')
        spec_def = ib.BoxSpec(
            1, 'wire', 10, 10, 40, 40,
            look_kwargs={'bg_color': '#000000', 'line_color': '#FFFFFF'},
            show_border=False, show_ticks=False, show_label=False,
        )
        out_def_scr = ib.compose_inspection_boxes(
            mid_u8, [spec_def], cov=self.cov, depth=self.depth, facing=self.facing,
            wire_grid=self.wire, grain_strength=0.0, default_blend_mode='screen',
        )
        self.assertAlmostEqual(int(out_def_scr[11, 11, 0]), 128, delta=1)
        self.assertGreater(int(out_def_scr[32, 18, 0]), 200)

        # soft_light with 50% grey look leaves beauty unchanged
        spec_sl = ib.BoxSpec(
            1, 'block', 10, 10, 40, 40, blend_mode='soft_light',
            look_kwargs={'palette': ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))},
            show_border=False, show_ticks=False, show_label=False,
        )
        out_sl = ib.compose_inspection_boxes(
            self.beauty, [spec_sl], cov=self.cov, depth=self.depth, facing=self.facing,
            grain_strength=0.0,
        )
        self.assertTrue(np.allclose(out_sl, self.beauty, atol=1))

    def test_feather_and_chrome_controls(self):
        # 1) Feathered borderless box: perimeter == beauty, center == solid block color, mid-feather strictly between
        solid_bg = np.full((64, 80, 3), 20, dtype=np.uint8)
        spec_f = ib.BoxSpec(
            1, 'block', 10, 10, 40, 40,
            look_kwargs={'palette': ('#DC143C', '#DC143C')},
            feather_px=8, show_border=False, show_ticks=False, show_label=False,
        )
        out_f = ib.compose_inspection_boxes(
            solid_bg, [spec_f], cov=self.cov, depth=self.depth, facing=self.facing,
            grain_strength=0.0,
        )
        # Outer perimeter pixel untouched (feather == 0.0, no border drawn)
        self.assertTrue(np.array_equal(out_f[10, 30], [20, 20, 20]))
        self.assertTrue(np.array_equal(out_f[30, 10], [20, 20, 20]))
        # Center pixel reaches full target color #DC143C = (220, 20, 60)
        self.assertTrue(np.allclose(out_f[30, 30], [220, 20, 60], atol=1))
        # Mid-feather pixel (4px in from left edge, center y) is strictly between 20 and 220
        mid_r = int(out_f[30, 14, 0])
        self.assertGreater(mid_r, 80)
        self.assertLess(mid_r, 160)

        # 2) Custom border_color + border_alpha + show_ticks=False + show_label=False
        spec_b = ib.BoxSpec(
            1, 'color', 10, 10, 40, 40, label='TEST',
            border_color='#FF0000', border_alpha=0.5,
            show_border=True, show_ticks=False, show_label=False,
        )
        out_b = ib.compose_inspection_boxes(
            solid_bg, [spec_b], cov=self.cov, depth=self.depth, facing=self.facing,
            grain_strength=0.0,
        )
        # 1px border blended 50% between 20 and 255 -> ~138
        self.assertAlmostEqual(int(out_b[10, 25, 0]), 138, delta=2)
        self.assertAlmostEqual(int(out_b[10, 25, 1]), 10, delta=2)
        # Second row inside corner (y=11, x=13) has NO tick because show_ticks=False
        self.assertTrue(np.array_equal(out_b[11, 13], [20, 20, 20]))
        # Below box (y=54..61) has NO label because show_label=False
        self.assertTrue(np.all(out_b[52:, 10:50] == 20))

        # 3) Global border_color fallback when spec.border_color is None
        spec_gb = ib.BoxSpec(1, 'color', 10, 10, 30, 30, show_ticks=False, show_label=False)
        out_gb = ib.compose_inspection_boxes(
            solid_bg, [spec_gb], cov=self.cov, depth=self.depth, facing=self.facing,
            grain_strength=0.0, border_color='#00FFAA',
        )
        self.assertTrue(np.allclose(out_gb[10, 20], [0, 255, 170], atol=1))

    def test_backward_compatibility_exact(self):
        b_f = self.beauty.astype(np.float32) / 255.0
        edge = ib.compute_tri_edge(self.cov, self.depth, self.facing)
        h1, h2 = ib.compute_dual_halo(self.cov, r_inner=3, r_outer=8)

        # Default wire dark & light exact values
        wd = ib.look_wire_bipolar(self.cov, self.wire, edge, dark=True)
        wl = ib.look_wire_bipolar(self.cov, self.wire, edge, dark=False)
        self.assertAlmostEqual(float(wd[2, 2, 0]), 0.035, places=5)
        self.assertAlmostEqual(float(wl[2, 2, 0]), 0.955, places=5)

        # Default halftone warm paper #EFEDE6 on bright image
        bright = np.ones((16, 16, 3), dtype=np.float32)
        ht = ib.look_halftone_45deg(bright)
        self.assertTrue(np.allclose(ht[4, 4], np.array([0xEF, 0xED, 0xE6], dtype=np.float32) / 255.0, atol=1e-5))

        # Default scan_bright & smoke_tint exact formulas
        sb = ib.look_scan_bright(b_f)
        scan = np.where((np.arange(self.H) % 3) == 0, 0.88, 1.0)[:, None, None]
        self.assertTrue(np.allclose(sb, np.clip((b_f * 0.42 + 0.58) * scan, 0.0, 1.0), atol=1e-6))
        sm = ib.look_smoke_tint(b_f)
        self.assertTrue(np.allclose(sm, np.clip(b_f * 0.46 + 0.03, 0.0, 1.0), atol=1e-6))

        # Default compose_inspection_boxes chrome colors (border [26,28,34], corner tick [12,14,18])
        boxes_old = [ib.BoxSpec(1, 'xray', 8, 8, 40, 40)]
        boxes_explicit = [ib.BoxSpec(
            1, 'xray', 8, 8, 40, 40,
            blend_mode='normal', look_kwargs=None, border_color=None, border_alpha=1.0,
            show_border=True, show_ticks=True, show_label=True, feather_px=0,
        )]
        out_old = ib.compose_inspection_boxes(
            self.beauty, boxes_old, cov=self.cov, depth=self.depth, facing=self.facing,
            wire_grid=self.wire, lit=self.lit, grain_strength=0.0,
        )
        out_exp = ib.compose_inspection_boxes(
            self.beauty, boxes_explicit, cov=self.cov, depth=self.depth, facing=self.facing,
            wire_grid=self.wire, lit=self.lit, grain_strength=0.0,
            default_blend_mode='normal', palette_overrides=None, border_color=None,
        )
        self.assertTrue(np.array_equal(out_old, out_exp))
        self.assertTrue(np.array_equal(out_old[8, 25], [26, 28, 34]))   # 1px dark border
        self.assertTrue(np.array_equal(out_old[8, 8], [12, 14, 18]))    # 2px corner tick
        # Verify default xray output still finite & cyan-dominant
        xr = ib.look_xray_fresnel(self.cov, self.facing, edge, h1, h2)
        self.assertGreater(float(xr[..., 2].mean()), float(xr[..., 0].mean()))

    def test_blender_passes_if_available(self):
        try:
            import bpy  # noqa: F401
        except ImportError:
            return
        bp = ib
        m_info = bp.ensure_info_pass_material('k2d.test_info', depth_min=2.0, depth_max=10.0)
        m_det = bp.ensure_detail_pass_material('k2d.test_detail')
        self.assertIsNotNone(m_info.node_tree.nodes.get('Emission'))
        self.assertIsNotNone(m_det.node_tree.nodes.get('Emission'))


    # ---- decoupling switches: thermal ground, grain scope, warnings, flash colour, labels, layer / mask output ----

    def _frame(self, h=100, w=160):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dist = np.sqrt(((xx - 80.0) / 30.0) ** 2 + ((yy - 40.0) / 30.0) ** 2)
        cov = (dist <= 1.0).astype(np.float32)
        facing = np.clip(1.0 - dist, 0.0, 1.0) * cov
        depth = np.where(cov > 0.5, 0.3 + 0.4 * dist, 1.0).astype(np.float32)
        wire = (((xx.astype(np.int32) % 8) == 0) | ((yy.astype(np.int32) % 8) == 0)).astype(np.float32)
        beauty = np.zeros((h, w, 3), dtype=np.uint8)
        beauty[..., 0] = 150
        beauty[..., 1] = 190
        beauty[..., 2] = 230
        return beauty, cov, depth, facing, wire

    def test_thermal_transparent_ground(self):
        beauty, cov, depth, facing, wire = self._frame()
        lit = np.full(cov.shape, 0.6, dtype=np.float32)
        with self.assertRaises(ValueError):
            ib.look_thermal_6stop(cov, lit, facing, ground_mode='transparent')
        with self.assertRaises(ValueError):
            ib.look_thermal_6stop(cov, lit, facing, ground_mode='nope')
        rgb, alpha = ib.look_thermal_6stop(cov, lit, facing, ground_mode='transparent', return_alpha=True)
        np.testing.assert_array_equal(alpha, cov)
        ramp = ib.look_thermal_6stop(cov, lit, facing)
        self.assertFalse(np.array_equal(rgb[0, 0], ramp[0, 0]))          # ground is not the ramp colour any more
        np.testing.assert_allclose(rgb[40, 80], ramp[40, 80], atol=1e-5)   # subject colour unchanged
        box = ib.BoxSpec(1, 'thermal', 20, 5, 120, 80, look_kwargs={'ground_mode': 'transparent'},
                         show_border=False, show_ticks=False, show_label=False)
        out = ib.compose_inspection_boxes(beauty, [box], cov=cov, depth=depth, facing=facing, lit=lit, grain_strength=0.0)
        np.testing.assert_array_equal(out[8, 25], beauty[8, 25])          # inside the box, outside the subject: picture shows through
        self.assertFalse(np.array_equal(out[40, 80], beauty[40, 80]))      # on the subject: thermal colour
        default_out = ib.compose_inspection_boxes(
            beauty, [ib.BoxSpec(1, 'thermal', 20, 5, 120, 80, show_border=False, show_ticks=False, show_label=False)],
            cov=cov, depth=depth, facing=facing, lit=lit, grain_strength=0.0)
        self.assertFalse(np.array_equal(default_out[8, 25], beauty[8, 25]))  # default ramp ground still covers the picture

    def test_grain_scope_and_seed(self):
        beauty, cov, depth, facing, wire = self._frame()
        box = ib.BoxSpec(1, 'smoke', 40, 20, 80, 50, show_border=False, show_ticks=False, show_label=False)
        frame_scope = ib.compose_inspection_boxes(beauty, [box], grain_strength=0.2)
        boxes_scope = ib.compose_inspection_boxes(beauty, [box], grain_strength=0.2, grain_scope='boxes')
        self.assertFalse(np.array_equal(frame_scope[2:10, 2:10], beauty[2:10, 2:10]))   # default: grain over the whole frame
        np.testing.assert_array_equal(boxes_scope[0:19], beauty[0:19])                    # boxes scope: picture outside untouched
        np.testing.assert_array_equal(boxes_scope[:, 0:39], beauty[:, 0:39])
        grained_in = boxes_scope[25:60, 45:115].astype(int)
        flat_in = ib.compose_inspection_boxes(beauty, [box], grain_strength=0.0)[25:60, 45:115].astype(int)
        self.assertGreater(np.abs(grained_in - flat_in).mean(), 1.0)                      # ... but the box still has grain
        a = ib.compose_inspection_boxes(beauty, [box], grain_strength=0.2, frame_idx=0)
        b = ib.compose_inspection_boxes(beauty, [box], grain_strength=0.2, frame_idx=5)
        self.assertFalse(np.array_equal(a, b))                                            # default: moving grain
        a = ib.compose_inspection_boxes(beauty, [box], grain_strength=0.2, frame_idx=0, grain_seed=3)
        b = ib.compose_inspection_boxes(beauty, [box], grain_strength=0.2, frame_idx=5, grain_seed=3)
        np.testing.assert_array_equal(a, b)                                               # grain_seed: static grain
        with self.assertRaises(ValueError):
            ib.compose_inspection_boxes(beauty, [box], grain_scope='bogus')

    def test_missing_buffer_warning_and_strict(self):
        import warnings
        beauty, cov, depth, facing, wire = self._frame()
        boxes = [ib.BoxSpec(1, 'xray', 10, 10, 60, 50, show_label=False)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            ib.compose_inspection_boxes(beauty, boxes)
        msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        self.assertTrue(any("'cov'" in m for m in msgs), msgs)
        self.assertTrue(any("'facing'" in m for m in msgs), msgs)
        with self.assertRaises(ValueError):
            ib.compose_inspection_boxes(beauty, boxes, strict_buffers=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            ib.compose_inspection_boxes(beauty, boxes, cov=cov, facing=facing, depth=depth)
            ib.compose_inspection_boxes(beauty, [ib.BoxSpec(2, 'halftone', 10, 10, 60, 50)])   # needs no buffer
        self.assertEqual([w for w in caught if issubclass(w.category, UserWarning)], [])

    def test_flash_colour_label_and_look_knobs(self):
        beauty, cov, depth, facing, wire = self._frame(h=140)
        box_f = ib.BoxSpec(1, 'smoke', 20, 10, 60, 40, flash=1.0, show_border=False, show_ticks=False, show_label=False)
        red = ib.compose_inspection_boxes(beauty, [box_f], flash_color='#ff0000', grain_strength=0.0)
        self.assertGreater(float(red[30, 50, 0]), float(red[30, 50, 1]) + 40.0)
        white = ib.compose_inspection_boxes(beauty, [box_f], grain_strength=0.0)
        self.assertLess(abs(float(white[30, 50, 0]) - float(white[30, 50, 2])), 8.0)
        box_l = ib.BoxSpec(2, 'smoke', 10, 10, 130, 50)
        with_lbl = ib.compose_inspection_boxes(beauty, [box_l], grain_strength=0.0)
        no_lbl = ib.compose_inspection_boxes(beauty, [box_l], grain_strength=0.0, auto_label=False)
        np.testing.assert_array_equal(with_lbl[:64], no_lbl[:64])                         # box itself identical
        self.assertFalse(np.array_equal(with_lbl[64:84], no_lbl[64:84]))                  # auto debug label below the box only
        custom = ib.compose_inspection_boxes(beauty, [ib.BoxSpec(3, 'smoke', 10, 10, 130, 50, label='MINE')],
                                             grain_strength=0.0, auto_label=False)
        self.assertFalse(np.array_equal(custom[64:84], no_lbl[64:84]))                    # explicit label still drawn
        # glitch: no tear + no split + no scanlines = identity;  pixels: sparkle_density=0 = sparkle_colors=()
        b32 = beauty.astype(np.float32) / 255.0
        ident = ib.look_scan_glitch(b32, origin_xy=(10, 10), size_hw=(40, 60), tear_chance=0.0, split_px=0,
                                    tint=(1.0, 1.0, 1.0), scan_dim=1.0)
        np.testing.assert_allclose(ident, b32[10:50, 10:70], atol=1e-6)
        torn = ib.look_scan_glitch(b32 * 0.0 + np.linspace(0, 1, 160, dtype=np.float32)[None, :, None], origin_xy=(10, 10),
                                   size_hw=(60, 100), tear_chance=0.9, split_px=0, tint=(1.0, 1.0, 1.0), scan_dim=1.0)
        self.assertFalse(np.allclose(torn[..., 0], np.linspace(0, 1, 160, dtype=np.float32)[None, 10:110]))
        cov_crop = np.ones((40, 60), dtype=np.float32)
        sp_off = ib.look_pixels_mosaic(b32[10:50, 10:70], cov_crop=cov_crop, sparkle_density=0.0)
        sp_empty = ib.look_pixels_mosaic(b32[10:50, 10:70], cov_crop=cov_crop, sparkle_colors=())
        sp_on = ib.look_pixels_mosaic(b32[10:50, 10:70], cov_crop=cov_crop, sparkle_density=0.9)
        np.testing.assert_array_equal(sp_off, sp_empty)
        self.assertFalse(np.array_equal(sp_on, sp_off))

    def test_layer_and_mask_output(self):
        beauty, cov, depth, facing, wire = self._frame()
        boxes = [
            ib.BoxSpec(1, 'xray', 5, 5, 60, 50, show_label=False),
            ib.BoxSpec(2, 'wire', 90, 5, 60, 50, opacity=0.6, feather_px=6, blend_mode='screen', border_color='#ff0066',
                       border_alpha=0.5, show_label=False),
            ib.BoxSpec(3, 'thermal', 30, 60, 100, 36, look_kwargs={'ground_mode': 'transparent'}, show_label=False),
        ]
        kw = dict(cov=cov, depth=depth, facing=facing, wire_grid=wire, grain_strength=0.05)
        layer = ib.compose_inspection_boxes(beauty, boxes, output='layer', **kw)
        mask = ib.compose_inspection_boxes(beauty, boxes, output='mask', **kw)
        self.assertEqual(layer.shape, (100, 160, 4))
        self.assertEqual(layer.dtype, np.uint8)
        self.assertEqual(mask.dtype, np.float32)
        self.assertEqual(mask.shape, (100, 160))
        np.testing.assert_allclose(mask, layer[..., 3] / 255.0, atol=1.0 / 255.0 + 1e-6)
        self.assertEqual(int(layer[2, 2, 3]), 0)                       # nothing outside the boxes
        self.assertEqual(int(layer[90, 150, 3]), 0)
        self.assertEqual(int(layer[15, 30, 3]), 255)                   # opaque inside box 1
        self.assertGreater(int(layer[30, 140, 3]), 100)                # translucent inside box 2
        self.assertLess(int(layer[30, 140, 3]), 200)
        self.assertEqual(int(layer[80, 40, 3]), 0)                     # box 3: transparent ground (outside the subject)
        self.assertEqual(int(layer[65, 80, 3]), 255)                   # ... opaque on the subject
        # Baking the layer over the picture reproduces the frame output (blend modes are ignored for layers)
        plain = [ib.BoxSpec(b.box_id, b.mode, b.x, b.y, b.w, b.h, opacity=b.opacity, feather_px=b.feather_px,
                            look_kwargs=b.look_kwargs, border_color=b.border_color, border_alpha=b.border_alpha,
                            show_label=False) for b in boxes]
        frame = ib.compose_inspection_boxes(beauty, plain, grain_scope='boxes', **kw).astype(np.float32)
        a = layer[..., 3:4].astype(np.float32) / 255.0
        baked = beauty.astype(np.float32) * (1.0 - a) + layer[..., :3].astype(np.float32) * a
        self.assertLess(float(np.abs(baked - frame).max()), 3.5)
        with self.assertRaises(ValueError):
            ib.compose_inspection_boxes(beauty, boxes, output='png', **kw)
        # default output is unchanged: uint8 RGB
        self.assertEqual(ib.compose_inspection_boxes(beauty, boxes, **kw).shape, (100, 160, 3))

    def test_kit_discovery_contract(self):
        self.assertIn('inspection_boxes', kits.list_kits())
        meta = {m['id']: m for m in kits.discover()}['inspection_boxes']
        self.assertEqual(meta['module'], 'blender2dkits.kits.inspection_boxes')
        try:
            import bpy  # noqa: F401
        except ImportError:
            return
        loaded = kits.load_kit('inspection_boxes')
        self.assertEqual(loaded.id, 'inspection_boxes')

if __name__ == '__main__':
    res = unittest.main(argv=[sys.argv[0]], exit=False)
    sys.exit(0 if res.result.wasSuccessful() else 1)
