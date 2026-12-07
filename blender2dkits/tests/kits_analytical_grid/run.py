# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic regression tests for blender2dkits.kits.analytical_grid."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from blender2dkits import kits
from blender2dkits.kits import analytical_grid as ag


class AnalyticalGridTests(unittest.TestCase):
    def setUp(self):
        self.H, self.W = 120, 160
        self.canvas = np.broadcast_to(np.array(ag.CHARCOAL_BG, np.float32), (self.H, self.W, 3)).copy()
        self.glow = np.zeros_like(self.canvas)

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

if __name__ == '__main__':
    res = unittest.main(argv=[sys.argv[0]], exit=False)
    sys.exit(0 if res.result.wasSuccessful() else 1)
