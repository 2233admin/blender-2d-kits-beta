"""Unit tests for upgraded tools/motion_draft_helper.py (tracks, groups, wipes, blends, easing, video, 1:1 compare)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from PIL import Image

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import motion_draft_helper as mdh


class MotionDraftHelperTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_easing_endpoints_monotonic_and_asymmetric_peak(self):
        ts = np.linspace(0.0, 1.0, 201)
        for name in mdh.EASING_NAMES:
            if name == "step":
                self.assertEqual(mdh.eval_ease(name, 0.0), 0.0)
                self.assertEqual(mdh.eval_ease(name, 0.99), 0.0)
                self.assertEqual(mdh.eval_ease(name, 1.0), 1.0)
                continue
            vals = np.array([mdh.eval_ease(name, float(t)) for t in ts])
            self.assertAlmostEqual(vals[0], 0.0, places=6, msg=name)
            self.assertAlmostEqual(vals[-1], 1.0, places=6, msg=name)
            self.assertTrue(np.all(np.diff(vals) >= -1e-9), f"{name} must be monotone")
        vals = np.array([mdh.eval_ease("asymmetric_s", float(t)) for t in ts])
        vel = np.diff(vals)
        peak_t = float(ts[int(np.argmax(vel))])
        self.assertGreaterEqual(peak_t, 0.28)
        self.assertLessEqual(peak_t, 0.44)

    def test_blend_modes_match_core_over_opaque_and_translucent_backdrops(self):
        dst = Image.new("RGBA", (4, 4), (200, 200, 200, 255))
        src = Image.new("RGBA", (4, 4), (160, 160, 160, 128))
        # Exact vectors matching blender2dkits.core._blend_over and run_static_qa_bundle._blend_pass
        for mode, exp in (("add", 228), ("multiply", 163), ("screen", 217)):
            out = mdh.composite_rgba(dst, src, blend_mode=mode)
            self.assertEqual(out.getpixel((1, 1)), (exp, exp, exp, 255), mode)

        # Translucent backdrop: non-normal CSS blend keeps backdrop alpha (matching core._blend_over)
        dst_half = Image.new("RGBA", (4, 4), (100, 150, 200, 128))
        white = Image.new("RGBA", (4, 4), (255, 255, 255, 255))
        out_mul = mdh.composite_rgba(dst_half, white, blend_mode="multiply")
        self.assertEqual(out_mul.getpixel((0, 0))[3], 128)
        # Normal mode still increases alpha via Porter-Duff source-over
        out_norm = mdh.composite_rgba(dst_half, white, blend_mode="normal")
        self.assertEqual(out_norm.getpixel((0, 0))[3], 255)

    def test_wipe_layer_space_reveals_target_region(self):
        arr = np.zeros((64, 160, 4), dtype=np.uint8)
        arr[20:44, 80:140] = [240, 240, 240, 255]
        im = Image.fromarray(arr, mode="RGBA")
        half = np.asarray(mdh.apply_wipe(im, {"dir": "LEFT", "progress": 0.5, "feather_px": 0.0, "space": "LAYER"}))
        self.assertGreater(half[32, 95, 3], 200)
        self.assertEqual(half[32, 130, 3], 0)
        full = np.asarray(mdh.apply_wipe(im, {"dir": "left", "progress": 1.0, "feather_px": 0.0, "space": "layer"}))
        self.assertEqual(full[32, 130, 3], 255)

    def test_rotation_and_bbox_consistency(self):
        img = np.zeros((100, 200, 4), dtype=np.uint8)
        img[40:60, 110:136] = [255, 60, 40, 255]
        im = Image.fromarray(img, mode="RGBA")
        m = mdh.CanvasMapping(200.0, 100.0, 0.0, 0.0)
        piv = (100.0, 50.0)
        rot_im = np.asarray(m.draw_layer(im, (200, 100), rotation_deg=90.0, pivot_xy=piv))
        ys, xs = np.where(rot_im[:, :, 3] > 128)
        self.assertGreater(len(xs), 100)
        bbox = mdh._transform_bbox((110 / 200, 40 / 100, 136 / 200, 60 / 100), m, 90.0, piv)
        self.assertAlmostEqual(float(xs.mean()) + 0.5, (bbox[0] + bbox[2]) * 0.5, delta=1.0)
        self.assertAlmostEqual(float(ys.mean()) + 0.5, (bbox[1] + bbox[3]) * 0.5, delta=1.0)

    def test_rigid_group_inheritance_and_mismatch_rejection(self):
        base_plan = {
            "source": {"active_rect_px": [0, 0, 160, 80]},
            "anchors": {"pivot_a": [0.5, 0.5]},
            "canvas": {"width": 160, "height": 80},
            "motion_draft": {
                "fps": 30,
                "duration_frames": 10,
                "hold_range": [3, 6],
                "groups": {"rig": ["body", "prop"]},
                "layers": [
                    {"id": "body", "path": "a.png", "z_order": 10},
                    {"id": "prop", "path": "b.png", "z_order": 20},
                ],
                "tracks": {
                    "body": {
                        "pivot": "pivot_a",
                        "keyframes": [
                            {"frame": 0, "offset": [20, 0]},
                            {"frame": 9, "offset": [0, 0], "ease": "asymmetric_s"},
                        ],
                    }
                },
            },
        }
        ev = mdh.evaluate_motion_draft(base_plan)
        for row in ev["frames"]:
            self.assertEqual(row["layers"]["body"]["offset"], row["layers"]["prop"]["offset"])
            self.assertEqual(row["layers"]["body"]["pivot"], row["layers"]["prop"]["pivot"])

        # Mismatched explicit tracks in the same rigid group must raise
        bad_plan = json.loads(json.dumps(base_plan))
        bad_plan["motion_draft"]["tracks"]["prop"] = {
            "pivot": "pivot_a",
            "keyframes": [{"frame": 0, "offset": [0, 0]}, {"frame": 9, "offset": [0, 0]}],
        }
        with self.assertRaises(ValueError):
            mdh.evaluate_motion_draft(bad_plan)

        # Out-of-range sample_frames must raise
        bad_sample = json.loads(json.dumps(base_plan))
        bad_sample["motion_draft"]["sample_frames"] = {"entry": 0, "hold": 20, "exit": 9}
        with self.assertRaises(ValueError):
            mdh.evaluate_motion_draft(bad_sample)

    def test_tracks_storyboard_video_and_eval_share_coordinates(self):
        plate = Image.new("RGBA", (320, 160), (24, 28, 42, 255))
        plate.save(self.tmp / "plate.png")
        actor = Image.new("RGBA", (320, 160), (0, 0, 0, 0))
        arr = np.asarray(actor).copy()
        arr[40:140, 180:250] = [220, 190, 160, 255]
        Image.fromarray(arr, mode="RGBA").save(self.tmp / "actor.png")
        prop = Image.new("RGBA", (320, 160), (0, 0, 0, 0))
        parr = np.asarray(prop).copy()
        parr[60:90, 140:200] = [140, 200, 240, 255]
        Image.fromarray(parr, mode="RGBA").save(self.tmp / "prop.png")
        title = Image.new("RGBA", (320, 160), (0, 0, 0, 0))
        tarr = np.asarray(title).copy()
        tarr[30:70, 30:150] = [245, 248, 255, 255]
        Image.fromarray(tarr, mode="RGBA").save(self.tmp / "title.png")

        plan = {
            "source": {"active_rect_px": [0, 0, 320, 160]},
            "anchors": {"joint": [0.65, 0.55]},
            "canvas": {"width": 320, "height": 160},
            "motion_draft": {
                "fps": 30,
                "duration_frames": 18,
                "hold_range": [6, 12],
                "sample_frames": {"entry": 2, "hold": 9, "exit": 16},
                "groups": {"rig": ["actor", "prop"]},
                "layers": [
                    {"id": "title", "path": "title.png", "z_order": 30, "blend_mode": "screen"},
                    {"id": "plate", "path": "plate.png", "z_order": 0},
                    {"id": "actor", "path": "actor.png", "z_order": 10},
                    {"id": "prop", "path": "prop.png", "z_order": 20},
                ],
                "tracks": {
                    "plate": {
                        "keyframes": [
                            {"frame": 0, "offset": [6, 0], "scale": 1.04},
                            {"frame": 17, "offset": [-6, 0], "scale": 1.02, "ease": "linear"},
                        ]
                    },
                    "rig": {
                        "pivot": "joint",
                        "keyframes": [
                            {"frame": 0, "offset": [40, 0], "scale": 1.04, "rotation_deg": -2.0},
                            {"frame": 6, "offset": [0, 0], "scale": 1.0, "rotation_deg": 0.0, "ease": "asymmetric_s"},
                            {"frame": 12, "offset": [-4, 0], "scale": 1.0, "rotation_deg": 0.0, "ease": "linear"},
                            {"frame": 17, "offset": [-36, 0], "scale": 1.02, "rotation_deg": 1.5, "ease": "ease_in_cubic"},
                        ],
                    },
                    "title": {
                        "keyframes": [
                            {"frame": 0, "offset": [0, 0], "opacity": 0.0, "wipe": {"dir": "left", "progress": 0.0, "feather_px": 4}},
                            {"frame": 3, "offset": [0, 0], "opacity": 1.0, "wipe": {"dir": "left", "progress": 0.0, "feather_px": 4}, "ease": "step"},
                            {"frame": 8, "offset": [0, 0], "opacity": 1.0, "wipe": {"dir": "left", "progress": 1.0, "feather_px": 4}, "ease": "snap_out"},
                            {"frame": 13, "offset": [4, 0], "opacity": 1.0, "wipe": {"dir": "left", "progress": 1.0, "feather_px": 4}, "ease": "linear"},
                            {"frame": 17, "offset": [8, 0], "opacity": 0.0, "wipe": {"dir": "left", "progress": 0.0, "feather_px": 4}, "ease": "ease_in_cubic"},
                        ]
                    },
                },
            },
        }
        plan_p = self.tmp / "plan.json"
        plan_p.write_text(json.dumps(plan), encoding="utf-8")
        sheet_p = self.tmp / "sheet.png"
        mp4_p = self.tmp / "preview.mp4"
        eval_p = self.tmp / "eval.json"

        mdh.write_draft(plan_p, sheet_p, width=160)
        ev = mdh.write_motion_preview(plan_p, mp4_p, width=320, eval_dump=eval_p)
        self.assertTrue(sheet_p.is_file())
        self.assertTrue(mp4_p.is_file())
        self.assertTrue(eval_p.is_file())
        self.assertEqual(ev["source_mode"], "tracks")
        self.assertEqual(len(ev["frames"]), 18)

        for f in range(6, 13):
            self.assertEqual(ev["frames"][f]["layers"]["actor"]["offset"], ev["frames"][f]["layers"]["prop"]["offset"])
            tb = ev["frames"][f]["layers"]["title"]["canvas_bbox"]
            self.assertGreaterEqual(tb[0], 0.0)
            self.assertLessEqual(tb[2], 320.0)

        cap = cv2.VideoCapture(str(mp4_p))
        self.assertTrue(cap.isOpened())
        count = 0
        hold_rgb = None
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if count == 9:
                hold_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            count += 1
        cap.release()
        self.assertEqual(count, 18)
        self.assertIsNotNone(hold_rgb)

        with Image.open(sheet_p) as s_im:
            hold_panel = np.asarray(s_im.crop((160, 0, 320, 80)))
        hold_down = np.asarray(Image.fromarray(hold_rgb).resize((160, 80), Image.Resampling.LANCZOS))
        self.assertLess(float(np.abs(hold_panel.astype(float) - hold_down.astype(float)).mean()), 4.5)

    def test_compare_draft_uses_true_native_1to1_hero_crop(self):
        draft_p = self.tmp / "draft.png"
        hero_p = self.tmp / "hero.png"
        out_p = self.tmp / "compare.png"
        # Put a distinct 2px checkerboard at hero center to prove 1:1 native copy (no 1.5x upscale)
        hero = np.full((640, 1280, 3), 30, dtype=np.uint8)
        hero[300:340, 620:660] = 240
        hero[300:340:2, 620:660:2] = 10
        Image.fromarray(hero).save(hero_p)
        Image.new("RGB", (640, 320), (40, 50, 80)).save(draft_p)
        mdh.write_draft_vs_hero(draft_p, hero_p, out_p, panel_width=400)
        with Image.open(out_p) as im:
            arr = np.asarray(im)
        # Right column, second row contains exact 400x200 native crop centered on (640, 320) -> box [440,220,840,420]
        # Top row height: label_h=26, ph=200, pad=12, label_h=26 -> crop starts at y = 26 + 200 + 12 + 26 = 264, x = 400 + 24 = 424
        native_patch = arr[264:264 + 200, 424:424 + 400]
        expected_patch = hero[220:420, 440:840]
        np.testing.assert_array_equal(native_patch, expected_patch)

    def test_canvas_layer_space_avoids_double_crop_with_reframed_pivot(self):
        plan = {
            "source": {"active_rect_px": [0, 0, 1000, 500]},
            "framing": {"crop": [200, 100, 700, 350]},
            "canvas": {"width": 400, "height": 200},
            "anchors": {"grip": [0.45, 0.45]},  # maps to (450, 225) in source -> (200, 100) in framed canvas!
            "motion_draft": {"layer_space": "canvas", "canvas": [400, 200]},
        }
        # Identity pose in canvas space must map [0..1] -> [0..400, 0..200] (no double zoom!)
        m0 = mdh._layer_canvas_mapping(plan, (400, 200), {"pivot": "grip", "scale": 1.0, "offset": [0, 0]})
        self.assertAlmostEqual(m0.sx, 400.0, places=4)
        self.assertAlmostEqual(m0.sy, 200.0, places=4)
        self.assertAlmostEqual(m0.tx, 0.0, places=4)
        self.assertAlmostEqual(m0.ty, 0.0, places=4)
        # Scaling 2x around reframed 'grip' (200, 100) keeps (200, 100) fixed
        m2 = mdh._layer_canvas_mapping(plan, (400, 200), {"pivot": "grip", "scale": 2.0, "offset": [0, 0]})
        self.assertAlmostEqual(m2.point((0.5, 0.5))[0], 200.0, places=4)
        self.assertAlmostEqual(m2.point((0.5, 0.5))[1], 100.0, places=4)


if __name__ == "__main__":
    unittest.main()
