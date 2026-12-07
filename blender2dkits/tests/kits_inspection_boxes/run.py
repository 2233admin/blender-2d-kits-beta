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
