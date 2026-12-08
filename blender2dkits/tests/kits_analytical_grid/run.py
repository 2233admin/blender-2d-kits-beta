# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic regression tests for blender2dkits.kits.analytical_grid (and the bitmap font in kits/_mono_font.py)."""
import hashlib
import os
from pathlib import Path
import sys
import unittest
import warnings
import numpy as np

LAB = Path(os.environ.get('BL_LAB_ROOT', Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))
from blender2dkits import kits
import blender2dkits
from blender2dkits.kits import analytical_grid as ag
from blender2dkits.kits import _mono_font as mf

print('testing package file:', blender2dkits.__file__, flush=True)


def digest(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


class AnalyticalGridTests(unittest.TestCase):
    def setUp(self):
        self.H, self.W = 120, 160
        self.canvas = np.broadcast_to(np.array(ag.CHARCOAL_BG, np.float32), (self.H, self.W, 3)).copy()
        self.glow = np.zeros_like(self.canvas)

    def fresh(self):
        c = np.broadcast_to(np.array(ag.CHARCOAL_BG, np.float32), (self.H, self.W, 3)).copy()
        return c, np.zeros_like(c)

    def test_ortho_grid_margins_and_reveal(self):
        ag.render_ortho_local_grid(self.canvas, (20, 20, 120, 100), cell=20, major_every=2, reveal=0.5)
        # Margin outside rect remains untouched charcoal background
        np.testing.assert_allclose(self.canvas[5, 5], ag.CHARCOAL_BG, atol=1e-5)
        # Grid drawn up to x=70, not at x=110
        self.assertGreater(float(self.canvas[40, 40, 0]), ag.CHARCOAL_BG[0] + 0.1)
        np.testing.assert_allclose(self.canvas[40, 110], ag.CHARCOAL_BG, atol=1e-5)

    def test_topo_field_and_disc_suppression(self):
        topo = ag.build_topo_contour_field(80, 80, phase=0.3, n_levels=16)
        self.assertEqual(topo.shape, (80, 80))
        self.assertGreater(float(topo.max()), 0.5)
        self.canvas[20:100, 20:100] = np.clip(self.canvas[20:100, 20:100] + topo[..., None] * 0.8, 0.0, 1.0)
        ag.draw_negative_disc_anchor(self.canvas, self.glow, (60, 60), 24, core_ratio=0.15)
        # Center must be bright white core; mid-ring inside black disc must be darker than charcoal bg!
        self.assertGreater(float(self.canvas[60, 60, 0]), 0.95)
        self.assertLess(float(self.canvas[60, 46, 0]), ag.CHARCOAL_BG[0])
        self.assertGreater(float(self.glow[60, 60, 0]), 0.8)

    def test_3d_wireframe_and_callouts_and_glow(self):
        verts = ag.draw_wireframe_cube(self.canvas, (125, 60), size=0.4, scale=180.0)
        self.assertEqual(verts.shape, (8, 2))
        ag.draw_wireframe_ridge(self.canvas, (115, 70), scale=160.0, nu=12, nv=10)
        ag.draw_tilted_orbit_ring(self.canvas, (60, 60), 45, 18, -28, ticks=16)
        ag.draw_signal_waveform(self.canvas, (15, 70), (95, 45), amplitude=10.0)
        ag.draw_fui_node_callouts(
            self.canvas, self.glow,
            [(60, 60), (110, 50)], [(0, 1)],
            codes=[('F03', (100, 18), 1)], dot_matrix_origin=(100, 32),
        )
        out = ag.apply_additive_glow(self.canvas, self.glow, radius=4, strength=0.6)
        self.assertEqual(out.shape, self.canvas.shape)
        self.assertTrue(np.isfinite(out).all())
        self.assertGreater(float(out[50, 110, 0]), 0.95)

    def test_kit_discovery_contract(self):
        self.assertIn('analytical_grid', kits.list_kits())
        meta = {m['id']: m for m in kits.discover()}['analytical_grid']
        self.assertEqual(meta['module'], 'blender2dkits.kits.analytical_grid')
        try:
            import bpy  # noqa: F401
        except ImportError:
            return
        loaded = kits.load_kit('analytical_grid')
        self.assertEqual(loaded.id, 'analytical_grid')

    # ------------------------------------------------------------ defaults are bit-identical to the pre-parameter code
    def test_defaults_unchanged_golden(self):
        """Pixel digests recorded from the module before colours / alpha / seeds became parameters."""
        c, g = self.fresh(); ag.render_ortho_local_grid(c, (20, 20, 120, 100), cell=20, major_every=2, reveal=0.7)
        self.assertEqual(digest(c), '7d72486783ea86cd')
        self.assertEqual(digest(ag.build_topo_contour_field(80, 80, phase=0.3, n_levels=16)), 'ca09e4c85118cb2d')
        c, g = self.fresh(); ag.draw_negative_disc_anchor(c, g, (60, 60), 24, core_ratio=0.15)
        self.assertEqual(digest(c) + digest(g), '08846e553c6ffc9a4c19ed56275432c2')
        c, g = self.fresh(); ag.draw_tilted_orbit_ring(c, (60, 60), 45, 18, -28, ticks=16)
        self.assertEqual(digest(c), '1230a6fb7f005aa8')
        c, g = self.fresh(); ag.draw_wireframe_ridge(c, (115, 70), scale=160.0, nu=12, nv=10)
        self.assertEqual(digest(c), 'fdafe68a93bc2f12')
        c, g = self.fresh(); ag.draw_wireframe_cube(c, (125, 60), size=0.4, scale=180.0)
        self.assertEqual(digest(c), '5fc31dcf0054c58f')
        c, g = self.fresh(); ag.draw_signal_waveform(c, (15, 70), (95, 45), amplitude=10.0, phase=0.4, reveal=0.8)
        self.assertEqual(digest(c), 'bb2f6ab6d9215dbf')
        c, g = self.fresh()
        ag.draw_fui_node_callouts(c, g, [(60, 60), (110, 50)], [(0, 1)], codes=[('F03', (100, 18), 1)],
                                  dot_matrix_origin=(100, 32), reveal=0.9)
        self.assertEqual(digest(c) + digest(g), '7607e1f455629eb394748ae7024a4967')
        c, g = self.fresh()
        ag.draw_filled_disc(c, 50, 50, 12.3, (200, 100, 10)); ag.draw_circle_outline(c, 50, 50, 20, (10, 200, 10), width=3)
        ag.draw_line_aa(c, (3, 4), (150, 100), (255, 255, 255), width=3)
        ag.draw_line_aa(c, (3, 4), (150, 10), (255, 0, 255), width=1, alpha=0.5)
        self.assertEqual(digest(c), '7d219be99b51b245')
        c, g = self.fresh()
        ag.draw_fui_node_callouts(c, g, [(60, 60), (110, 50)], [(0, 1)], codes=[('F03', (100, 18), 1)])
        self.assertEqual(digest(ag.apply_additive_glow(c, g, radius=4, strength=0.6)), 'bd47d07cbb5be343')

    # ------------------------------------------------------------ new parameters
    def test_grid_colors_widths_alpha(self):
        c, _ = self.fresh()
        ag.render_ortho_local_grid(c, (20, 20, 120, 100), cell=20, major_every=2, minor_color=(255, 0, 0),
                                   major_color=(0, 255, 0), frame_color=(0, 0, 255), major_width=3, minor_width=1)
        # x=20 idx0 (major), x=40 idx1 (minor), x=60 idx2 (major)
        np.testing.assert_allclose(c[50, 60], (0, 1, 0), atol=1e-6)
        np.testing.assert_allclose(c[50, 61], (0, 1, 0), atol=1e-6)          # major_width=3 -> 3 px wide
        np.testing.assert_allclose(c[50, 59], (0, 1, 0), atol=1e-6)
        np.testing.assert_allclose(c[50, 40], (1, 0, 0), atol=1e-6)          # minor colour, 1 px
        np.testing.assert_allclose(c[50, 41], ag.CHARCOAL_BG, atol=1e-6)
        np.testing.assert_allclose(c[50, 20], (0, 0, 1), atol=1e-6)          # frame colour (left edge)
        c2, _ = self.fresh()
        ag.render_ortho_local_grid(c2, (20, 20, 120, 100), cell=20, major_every=2, minor_color=(255, 255, 255),
                                   major_color=(255, 255, 255), alpha=0.5)
        np.testing.assert_allclose(c2[50, 60], 0.5 * np.array(ag.CHARCOAL_BG) + 0.5, atol=1e-5)

    def test_wide_alpha_line_blends_once(self):
        c, _ = self.fresh()
        ag.draw_line_aa(c, (10, 60), (150, 60), (255, 255, 255), width=5, alpha=0.5)
        want = 0.5 * np.array(ag.CHARCOAL_BG) + 0.5
        np.testing.assert_allclose(c[60, 80], want, atol=1e-5)
        np.testing.assert_allclose(c[58, 80], want, atol=1e-5)
        np.testing.assert_allclose(c[57, 80], ag.CHARCOAL_BG, atol=1e-6)

    def test_topo_seed_and_center(self):
        base = ag.build_topo_contour_field(80, 80, phase=0.3, n_levels=16)
        s1 = ag.build_topo_contour_field(80, 80, phase=0.3, n_levels=16, seed=1)
        s1b = ag.build_topo_contour_field(80, 80, phase=0.3, n_levels=16, seed=1)
        s2 = ag.build_topo_contour_field(80, 80, phase=0.3, n_levels=16, seed=2)
        np.testing.assert_array_equal(s1, s1b)
        self.assertGreater(float(np.abs(s1 - base).mean()), 0.01)
        self.assertGreater(float(np.abs(s1 - s2).mean()), 0.01)
        moved = ag.build_topo_contour_field(80, 80, phase=0.3, n_levels=16, center=(0.2, 0.3))
        self.assertGreater(float(np.abs(moved - base).mean()), 0.01)
        # the contour mass follows the centre: more intensity on the left third than the right third
        self.assertGreater(float(moved[:, :27].sum()), float(moved[:, 53:].sum()))

    def test_orbit_ticks_follow_color(self):
        c, _ = self.fresh()
        ag.draw_tilted_orbit_ring(c, (60, 60), 45, 18, 0, color=(255, 0, 0), ticks=4, tick_len=10)
        # tick at angle 0 goes from rx=45 inward to 35 along the x axis: pixel (60+40, 60)
        np.testing.assert_allclose(c[60, 100], np.array([255, 0, 0]) / 255.0 * 0.88, atol=1e-5)
        c2, _ = self.fresh()
        ag.draw_tilted_orbit_ring(c2, (60, 60), 45, 18, 0, color=(255, 0, 0), ticks=4, tick_len=10, tick_color=(0, 0, 255))
        np.testing.assert_allclose(c2[60, 100], (0, 0, 1), atol=1e-5)

    def test_disc_anchor_colors_and_alpha(self):
        c, g = self.fresh()
        ag.draw_negative_disc_anchor(c, g, (60, 60), 40, disc_color=(250, 250, 250), ring_color=(255, 0, 0),
                                     inner_rings=(), core_color=(0, 255, 0), glow_color=(0, 0, 255))
        np.testing.assert_allclose(c[60, 60], (0, 1, 0), atol=1e-5)
        np.testing.assert_allclose(c[60, 100], (1, 0, 0), atol=1e-5)          # outer ring at x = 60 + 40
        np.testing.assert_allclose(c[60, 90], np.array([250, 250, 250]) / 255.0, atol=1e-5)  # disc, no inner ring there
        np.testing.assert_allclose(g[60, 60], (0, 0, 1), atol=1e-5)
        c2, g2 = self.fresh()
        ag.draw_negative_disc_anchor(c2, g2, (60, 60), 40, disc_color=(255, 255, 255), inner_rings=(), alpha=0.5)
        np.testing.assert_allclose(c2[60, 90], 0.5 * np.array(ag.CHARCOAL_BG) + 0.5, atol=1e-5)

    def test_wireframe_colors_and_alpha(self):
        c, _ = self.fresh()
        ag.draw_wireframe_ridge(c, (80, 60), scale=120.0, nu=12, nv=10, color=(255, 0, 0), shade=False)
        drawn = np.any(c != np.array(ag.CHARCOAL_BG, np.float32), axis=-1)
        self.assertGreater(int(drawn.sum()), 50)
        px = c[drawn]
        self.assertTrue(np.all(px[:, 1] < 0.3) and np.all(px[:, 0] > 0.1))   # reds only (cross lines are 0.61 red)
        self.assertTrue(np.any(np.isclose(px[:, 0], 1.0, atol=1e-5)))
        ca, _ = self.fresh()
        ag.draw_wireframe_ridge(ca, (80, 60), scale=120.0, nu=12, nv=10, color=(255, 255, 255), shade=False, alpha=0.4)
        self.assertLess(float(ca.max()), 0.95)                                   # translucent white never reaches 1.0
        self.assertGreater(float(ca.max()), 0.4)
        cc, _ = self.fresh()
        ag.draw_wireframe_cube(cc, (80, 60), size=0.5, scale=150.0, color=(0, 255, 0), width=3)
        d3 = np.any(cc != np.array(ag.CHARCOAL_BG, np.float32), axis=-1).sum()
        cc1, _ = self.fresh()
        ag.draw_wireframe_cube(cc1, (80, 60), size=0.5, scale=150.0, color=(0, 255, 0), width=1)
        self.assertGreater(int(d3), int(np.any(cc1 != np.array(ag.CHARCOAL_BG, np.float32), axis=-1).sum()) * 2)

    def test_fui_colors_shape_alpha(self):
        c, g = self.fresh()
        ag.draw_fui_node_callouts(c, g, [(30, 30), (110, 80)], [(0, 1)], node_color=(255, 0, 0), glow_color=(0, 0, 255),
                                  line_color=(0, 255, 0), code_color=(255, 255, 0), codes=[('A', (60, 10), 1)],
                                  dot_matrix_origin=(100, 60), dot_color=(255, 0, 255), dot_matrix_shape=(1, 2),
                                  dot_pitch=20.0, dot_radius=5.0)
        np.testing.assert_allclose(c[30, 30], (1, 0, 0), atol=1e-5)
        np.testing.assert_allclose(g[30, 30], (0, 0, 1), atol=1e-5)
        self.assertTrue(np.any(np.all(np.isclose(c, (0, 1, 0), atol=1e-5), axis=-1)))
        self.assertTrue(np.any(np.all(np.isclose(c, (1, 1, 0), atol=1e-5), axis=-1)))
        dots = np.all(np.isclose(c, (1, 0, 1), atol=1e-5), axis=-1)
        self.assertTrue(dots[60, 105] and dots[60, 125])                     # two dots, 20 px apart
        self.assertFalse(dots[80, 105])                                        # one row only
        ca, ga = self.fresh()
        ag.draw_fui_node_callouts(ca, ga, [(30, 30), (110, 80)], [], node_color=(255, 255, 255), alpha=0.5)
        np.testing.assert_allclose(ca[30, 30], 0.5 * np.array(ag.CHARCOAL_BG) + 0.5, atol=1e-5)

    def test_glow_blend_modes(self):
        c = np.full((20, 20, 3), 0.8, np.float32)
        g = np.zeros_like(c); g[10, 10] = 1.0
        add = ag.apply_additive_glow(c, g, radius=0, strength=0.5)
        scr = ag.apply_additive_glow(c, g, radius=0, strength=0.5, blend='screen')
        np.testing.assert_allclose(add[10, 10], 1.0, atol=1e-6)                 # 0.8 + 0.5 clips
        np.testing.assert_allclose(scr[10, 10], 1 - 0.2 * 0.5, atol=1e-6)       # never clips
        np.testing.assert_allclose(add[0, 0], 0.8, atol=1e-6)
        with self.assertRaises(ValueError):
            ag.apply_additive_glow(c, g, blend='multiply')

    def test_draw_on_transparent_and_composite(self):
        lay = ag.draw_on_transparent(ag.draw_line_aa, (160, 120), (10, 60), (150, 60), (255, 0, 0), width=3, alpha=0.5)
        self.assertEqual(lay.shape, (120, 160, 4))
        np.testing.assert_allclose(lay[60, 80], (1, 0, 0, 0.5), atol=1e-5)
        self.assertEqual(float(lay[10, 10, 3]), 0.0)
        bg = np.full((120, 160, 3), 0.2, np.float32)
        out = ag.composite_rgba(bg.copy(), lay)
        np.testing.assert_allclose(out[60, 80], 0.5 * np.array([0.2, 0.2, 0.2]) + 0.5 * np.array([1, 0, 0]), atol=1e-5)
        np.testing.assert_allclose(out[10, 10], 0.2, atol=1e-6)
        added = ag.composite_rgba(bg.copy(), lay, blend='add')
        np.testing.assert_allclose(added[60, 80], (0.2 + 0.5, 0.2, 0.2), atol=1e-5)
        mult = ag.composite_rgba(bg.copy(), lay, blend='multiply', opacity=1.0)
        np.testing.assert_allclose(mult[60, 80, 1], 0.2 * 0.5, atol=1e-5)       # green killed half way by a 0.5 red layer
        # a wireframe layer is only drawn where lines are; the rest stays transparent
        ridge = ag.draw_on_transparent(ag.draw_wireframe_ridge, (160, 120), (80, 60), scale=120.0, nu=12, nv=10,
                                       color=(255, 255, 255))
        self.assertGreater(float(ridge[..., 3].max()), 0.99)
        self.assertLess(float((ridge[..., 3] > 0).mean()), 0.2)
        with self.assertRaises(ValueError):
            ag.composite_rgba(bg.copy(), lay, blend='overlay')

    def test_downsample_box(self):
        a = np.zeros((8, 8, 3), np.float32); a[:4, :4] = 1.0
        d = ag.downsample_box(a, 2)
        self.assertEqual(d.shape, (4, 4, 3))
        np.testing.assert_allclose(d[0, 0], 1.0)
        np.testing.assert_allclose(d[3, 3], 0.0)
        half = np.zeros((4, 4, 3), np.float32); half[:, :2] = 1.0
        np.testing.assert_allclose(ag.downsample_box(half, 4)[0, 0], 0.5)


class MonoFontTests(unittest.TestCase):
    def test_alpha_blend(self):
        c = np.zeros((20, 40, 3), np.float32)
        mf.draw_text_mono(c, 2, 2, 'I', (1.0, 1.0, 1.0), alpha=0.4)
        self.assertAlmostEqual(float(c[2, 3, 0]), 0.4, places=5)               # 'I' top bar: row 0 cols 1..3
        self.assertEqual(float(c[19, 39, 0]), 0.0)
        u = np.zeros((20, 40, 3), np.uint8)
        mf.draw_text_mono(u, 2, 2, 'I', (255, 255, 255), alpha=0.5)
        self.assertEqual(int(u[2, 3, 0]), 128)
        full = np.zeros((20, 40, 3), np.float32)
        mf.draw_text_mono(full, 2, 2, 'I', (1.0, 1.0, 1.0))
        self.assertEqual(float(full[2, 3, 0]), 1.0)

    def test_on_missing(self):
        c = np.zeros((20, 60, 3), np.float32)
        mf.draw_text_mono(c, 0, 0, 'A?B', (1, 1, 1))                            # default: '?' silently skipped, pen advances
        self.assertGreater(float(c[:, 12:18].sum()), 0.0)                       # B drawn in the 3rd cell
        self.assertEqual(float(c[:, 6:12].sum()), 0.0)                          # nothing in the '?' cell
        with self.assertRaises(ValueError):
            mf.draw_text_mono(c, 0, 0, 'A?B', (1, 1, 1), on_missing='raise')
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            mf.draw_text_mono(c, 0, 0, 'a!', (1, 1, 1), on_missing='warn')
        self.assertTrue(any('no glyph' in str(x.message) for x in w))
        with warnings.catch_warnings(record=True) as w2:
            warnings.simplefilter('always')
            mf.draw_text_mono(c, 0, 0, 'abc 123 ./:', (1, 1, 1), on_missing='raise')   # lower case + space are supported
        self.assertEqual(len(w2), 0)
        with self.assertRaises(ValueError):
            mf.draw_text_mono(c, 0, 0, 'A', (1, 1, 1), on_missing='explode')

    def test_supported_chars(self):
        self.assertEqual(mf.unsupported_chars('A b 9 ./%\n'), '')
        self.assertEqual(mf.unsupported_chars('!?[]|;\'&中é'), ''.join(sorted('!?[]|;\'&中é')))
        for ch in 'ABCXYZ0189 .,:-_+=*/#%@"()<>':
            self.assertIn(ch, mf.SUPPORTED_CHARS)
        self.assertEqual(mf.SUPPORTED_CHARS, ''.join(sorted(mf.FONT_5X7)))


if __name__ == '__main__':
    res = unittest.main(argv=[sys.argv[0]], exit=False)
    sys.exit(0 if res.result.wasSuccessful() else 1)
