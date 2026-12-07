"""Synthetic regression cases for the optional workflow and public QA gates."""
import copy
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import check
from workflows import oneshot_cutin
from workflows.oneshot_cutin import (c2_entry_to_cruise, plan_cutin_spec, rank_keyframe_candidates,
                                     scale_fps_param, seconds_to_frames, validate_layer_manifest,
                                     validate_plan_facts, validate_spec)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((8, 8, 3), np.uint8)
        self.mask = np.zeros((8, 8), bool)
        self.mask[2:4, 2:4] = True

    def test_highlights(self):
        p = self.a.copy()
        p[2, 2] = [245, 0, 0]
        r = check.highlight_budget(p, max_peak245_pct=1)
        self.assertFalse(r.ok)
        self.assertEqual(r.got['source']['full']['y240_pct'], 0)
        self.assertTrue(check.highlight_budget(p, max_peak245_pct=2).ok)
        with TemporaryDirectory() as tmp:
            mask = check.write_png(Path(tmp) / 'mask.png', self.mask * 255)
            img = check.write_png(Path(tmp) / 'input.png', p)
            r = check.highlight_budget(img, max_peak245_pct=2, bg_mask=mask)
            self.assertFalse(r.ok)
            self.assertEqual(r.got['source']['background']['peak245_pct'], 25)
        self.assertFalse(check.highlight_budget(self.a, decoded_img=p, max_peak245_pct=0).ok)
        p[2, 2] = 255
        for limit, ok in [(0, False), (1, True)]:
            self.assertEqual(check.highlight_budget(p, max_y240_pct=2, core_roi=(2, 2, 1, 1),
                                                   max_core_white_px=limit).ok, ok)
        for level in [220, 221, 240, 241]:
            result = check.highlight_budget(self.a + level, max_y240_pct=0, max_y220_pct=0)
            self.assertEqual(result.got['source']['full']['y220_pct'], 100 * (level > 220))
            self.assertEqual(result.got['source']['full']['y240_pct'], 100 * (level > 240))

    def test_velocity(self):
        for sign in [-1, 1]:
            pos = np.array([0, 3, 5, 6, 7]) * sign
            self.assertTrue(check.velocity_continuity(pos, v_cruise=sign, join_index=3).ok)
        for pos in [[0, 2, 2, 3], [0, 2, 3, 5], [0, 1, 0], [0, 1, 1.8]]:
            self.assertFalse(check.velocity_continuity(pos, v_cruise=1).ok)
        r = check.velocity_continuity([9, 9, 9], v_cruise=0)
        self.assertTrue(r.ok)
        self.assertEqual(r.got, dict(velocity=[0, 0], acceleration=[0]))

    def test_step_and_flicker(self):
        b = self.a.copy()
        b[self.mask, 0] = 90
        seq = [self.a, b, self.a]
        step = check.transition_step_limit(seq, roi=(2, 2, 2, 2), mask=self.mask, max_step_mad=30)
        self.assertTrue(step.ok)
        self.assertEqual(step.got, [30, 30])
        self.assertFalse(check.transition_step_limit(seq, mask=self.mask).ok)
        self.assertTrue(check.steady_layer_flicker(seq, mask=~self.mask).ok)
        r = check.steady_layer_flicker(seq, mask=self.mask, ref_index=1)
        self.assertFalse(r.ok)
        self.assertEqual(r.got, [30, 0, 30])
        with self.assertRaises(ValueError):
            check.transition_step_limit(seq, roi=(0, 0, 1, 1), mask=self.mask)

    def test_parallax(self):
        kwargs = dict(expected_sign=-1, canvas_size=(10, 8), layer_bboxes={'title': (3, 1, 7, 7)})
        self.assertTrue(check.parallax_direction_and_bounds({'title': [-1, 0, -2]}, **kwargs).ok)
        self.assertTrue(check.parallax_direction_and_bounds(-3, **kwargs).ok)
        self.assertFalse(check.parallax_direction_and_bounds([-2, -2], **kwargs).ok)
        self.assertFalse(check.parallax_direction_and_bounds({'title': [-1, -3]}, **kwargs).ok)
        self.assertFalse(check.parallax_direction_and_bounds({'title': [1, -1]}, **kwargs).ok)
        self.assertTrue(check.parallax_direction_and_bounds(2, expected_sign=1).ok)

    def test_fonts(self):
        for token in check.DEFAULT_BANNED_FONTS:
            self.assertFalse(check.check_font_compliance(['fonts/' + token.upper() + '/body.ttc']).ok)
        self.assertTrue(check.check_font_compliance(['fonts/body.ttf']).ok)
        self.assertFalse(check.check_font_compliance('fonts/body.ttf', banned_families=['Body']).ok)

    def test_track_sync(self):
        top = [self.a, self.a + 20, self.a + 70]
        lower = [self.a, self.a + 100, self.a + 70]
        kwargs = dict(live_sync_indices=[0, 2], wait_indices=[1], post_cut_ref=2)
        self.assertTrue(check.compare_track_sync(top, lower, **kwargs).ok)
        lower[2] = self.a
        self.assertFalse(check.compare_track_sync(top, lower, **kwargs).ok)
        lower[2] = top[1] = top[2]
        self.assertFalse(check.compare_track_sync(top, lower, **dict(kwargs, post_cut_ref=top[2])).ok)

    def test_report_exports(self):
        r = check.Report(echo=False)
        plan = plan_cutin_spec()
        for gate in plan['qa']:
            self.assertIn(gate, check.__all__)
            self.assertTrue(callable(getattr(r, gate)))
        result = r.highlight_budget(self.a, name='still')
        self.assertIsInstance(result, check.Result)
        self.assertEqual(json.loads(json.dumps(r.to_dict()))['results'][0]['name'], 'still')


class WorkflowTests(unittest.TestCase):
    def test_contract_validators_exported(self):
        for validator in (validate_layer_manifest, validate_plan_facts):
            self.assertIn(validator.__name__, oneshot_cutin.__all__)
            self.assertIs(validator, getattr(oneshot_cutin.spec, validator.__name__))

    def test_still_source_contract(self):
        plan = plan_cutin_spec(features={'source_kind': 'still', 'motion_energy': 1}, route='auto')
        self.assertEqual(plan, plan_cutin_spec(source_kind='still'))
        self.assertEqual((plan['source_kind'], plan['route']), ('still', 'static_cutin'))
        self.assertEqual(plan['hard'], {'fine_matte': True})
        self.assertEqual(set(plan['qa']), {'highlight_budget', 'check_font_compliance'})
        self.assertTrue({'frames', 'seconds', 'motion', 'parallax', 'compare', 'burst_pipeline'}.isdisjoint(plan))
        self.assertTrue(validate_spec(json.loads(json.dumps(plan))))
        for patch in (dict(hard={}), dict(qa={}), dict(source_kind='video'),
                      dict(design=dict(plan['design'], font_paths=['MSYH.TTC']))):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate_spec(dict(plan, **patch))
        for options in (dict(source_kind='still', features={'source_kind': 'video'}),
                        dict(source_kind='still', route='moving_burst'), dict(source_kind='unknown')):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan_cutin_spec(**options)

    def test_video_source_compatibility(self):
        video = plan_cutin_spec(source_kind='video')
        self.assertEqual(video, plan_cutin_spec())
        self.assertTrue(video['hard']['slow_source_over_final'])
        self.assertIn('compare_track_sync', video['qa'])
        del video['source_kind']  # Previously saved v3 video.
        self.assertTrue(validate_spec(video))
        del video['hard']['optical_flow_in_out']
        with self.assertRaises(ValueError):
            validate_spec(video)
        legacy = plan_cutin_spec(plan_version=2)
        self.assertEqual(plan_cutin_spec(plan_version=2, features={'source_kind': 'still'}), legacy)

    def test_shot_led_and_saved_plans(self):
        plan = plan_cutin_spec()
        optional = {'giant_background_type', 'foreground_title', 'micro_graphics',
                    'offset_silhouette', 'falling_foreground', 'cold_start_qa'}
        self.assertEqual(plan['plan_version'], 3)
        self.assertFalse(optional.intersection(plan['hard']))
        self.assertEqual(plan['slots'], {})
        self.assertFalse(any(plan['optional'].values()))
        plan['slots'] = {'opening': 'handwritten technique'}
        self.assertTrue(validate_spec(plan))
        self.assertNotIn('manifest_version', plan)
        high_key = np.full((4, 8, 3), 255, np.uint8)
        reading = check.highlight_budget(high_key, **plan['qa']['highlight_budget'])
        self.assertTrue(reading.ok)
        self.assertEqual(reading.got['source']['full']['y240_pct'], 100)

        old = plan_cutin_spec(plan_version=2)
        self.assertFalse(check.highlight_budget(high_key, **old['qa']['highlight_budget']).ok)
        self.assertTrue(optional.issubset(old['hard']))
        self.assertTrue(old['slots'])
        del old['plan_version']
        self.assertTrue(validate_spec(old))
        del old['hard']['cold_start_qa']
        with self.assertRaises(ValueError):
            validate_spec(old)
        with self.assertRaises(ValueError):
            plan_cutin_spec(plan_version=100)
        self.assertTrue(plan_cutin_spec(paradigm='halftone_card')['slots'])

    def test_layer_manifest_contract(self):
        item = dict(id='ribbon', path='ribbon.png', role='subject', z_order=10)
        manifest = dict(manifest_version=2, canvas=dict(width=200, height=100),
                        hero='hero.png', plan='plan.json', layers=[item])
        self.assertTrue(validate_layer_manifest(manifest))
        self.assertTrue(validate_layer_manifest(dict(manifest, composite='linear_add')))
        self.assertTrue(validate_layer_manifest(dict(manifest, layers=[item, dict(item, id='base', z_order=0)])))
        for key in ('canvas', 'hero', 'plan', 'layers'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_layer_manifest({k: v for k, v in manifest.items() if k != key})
        for patch in (dict(manifest_version=4), dict(manifest_version=True), dict(canvas=dict(width=0, height=4)),
                      dict(layers=[]), dict(layers=[item, dict(item, id='base')]),
                      dict(layers=[item, dict(item, z_order=0)]), dict(layers=[dict(item, path='  ')])):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate_layer_manifest(dict(manifest, **patch))
        legacy_ids = ('bg_base', 'bg_depth_or_graphic', 'bg_giant_type', 'offset_silhouette',
                      'operator', 'weapon', 'hand_front', 'fg_particles', 'fg_title_microhud')
        legacy = {k: k + '.png' for k in legacy_ids}
        for m in (legacy, {'layers': legacy}, {'manifest_version': 1, 'layers': legacy}):
            self.assertTrue(validate_layer_manifest(m))

    def test_layered_and_native_manifest(self):
        layer = dict(id='ink', role='graphic', path='ink.png', z_order=1)
        manifest = dict(manifest_version=2, canvas=dict(width=10, height=10),
                        hero='hero.png', plan='plan.json', layers=[layer], chosen_draft='draft.jpg',
                        display_copy=['Aurora'], copy_provenance={'Aurora': 'title card'},
                        optical_finish={'glare': True})
        self.assertTrue(validate_layer_manifest(dict(manifest, composite='blender_native', blend_file='scene.blend')))
        for mode in ('normal', 'over', 'screen', 'multiply', 'overlay', 'soft-light', 'add',
                     'plus-lighter', 'linear-dodge', 'SOFT_LIGHT'):
            self.assertTrue(validate_layer_manifest(dict(manifest, composite='srgb8_layered',
                                                       layers=[dict(layer, blend_mode=mode, opacity=0.25)])))
        for invalid in (dict(blend_mode='darkroom'), dict(opacity=float('nan')), dict(opacity=True),
                        dict(opacity=-0.1), dict(opacity=1.1), dict(opacity='0.5')):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_layer_manifest(dict(manifest, composite='srgb8_layered', layers=[dict(layer, **invalid)]))

    def test_plan_facts(self):
        facts = dict(source=dict(active_rect_px=[20, 10, 620, 310]),
                     anchors=dict(grip=[.1, .5], blade_root=[.2, .5], tip=[.9, .5]),
                     weapon_check=dict(layer_id='blade', centerline=['blade_root', [.5, .5], 'tip'],
                                       valid_occluders=['hand']),
                     protection_zones=dict(face_box=[.4, .1, .6, .3]))
        self.assertTrue(validate_plan_facts(facts))
        self.assertTrue(validate_plan_facts({'active_rect_4k': [0, 10, 600, 310]}))
        self.assertTrue(validate_plan_facts({'source': {'content_band': [0, 10, 600, 310]}}))
        for patch in (dict(source=dict(active_rect_px=[20, 10, 0, 310])),
                      dict(anchors=dict(tip=[1.1, .5])),
                      dict(weapon_check=dict(facts['weapon_check'], centerline=['blade_root', 'absent'])),
                      dict(weapon_check=dict(facts['weapon_check'], valid_occluders=['blade'])),
                      dict(anchors=dict(facts['anchors'], grip=facts['anchors']['blade_root'])),
                      dict(protection_zones=dict(face_box=[.5, .1, .1, .3]))):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate_plan_facts(dict(facts, **patch))

    def test_units_and_curve(self):
        self.assertEqual(seconds_to_frames(.25, 30), 8)
        self.assertEqual(seconds_to_frames(.5, 60), 30)
        self.assertEqual(scale_fps_param(-4, 30, 60), -2)
        for sign in [-1, 1]:
            def f(t):
                return c2_entry_to_cruise(t, f_start=0, f_join=10, entry_offset=-50 * sign, v_cruise=2 * sign)
            h = .0005
            self.assertEqual(f(10), 0)
            self.assertTrue(np.all(np.diff(f(np.arange(20))) * sign >= 2 - 1e-10))
            for direction in [-1, 1]:
                d = h * direction
                self.assertAlmostEqual((f(10 + d) - f(10)) / d, 2 * sign, places=6)
                self.assertAlmostEqual((f(10 + 2*d) - 2*f(10 + d) + f(10)) / d**2, 0, places=4)
        with self.assertRaises(ValueError):
            c2_entry_to_cruise(1, f_start=0, f_join=2, entry_offset=-1, v_cruise=1, power=2)

    def test_history_and_menu(self):
        history = []
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'history.json'
            for _ in range(3):
                plan = plan_cutin_spec(recent_history=history)
                self.assertEqual(plan['slots'], plan_cutin_spec(recent_history=path)['slots'])
                history.append(plan)
            self.assertEqual(len({tuple(s['slots'].values()) for s in history}), 3)
        self.assertEqual(history[0]['paradigm'], 'two_act_reentry')
        self.assertEqual(history[0]['manual_picks'], [])
        for paradigm, branch in [('halftone_card', 'experiment'), ('layered_depth_burst', 'search')]:
            plan = plan_cutin_spec(mode='standard', paradigm=paradigm, features={'travel_sign': -1},
                                   answers=dict(standard='review', assembly='one_accent',
                                                exploration=branch, keyframes='pick'))
            self.assertTrue(plan['review_still'] and plan['explore_before_lock'])
            self.assertEqual(plan['manual_picks'], ['stage_1', 'stage_4'])
            self.assertEqual(plan['accent_slots'], ['layout'])
            self.assertLess(plan['motion']['v_cruise'], 0)
            self.assertTrue(validate_spec(json.loads(json.dumps(plan))))

    def test_validation(self):
        plan = plan_cutin_spec()
        for section in ['hard', 'motion', 'parallax', 'compare', 'qa', 'slots']:
            with self.subTest(section=section), self.assertRaises(ValueError):
                validate_spec({k: v for k, v in plan.items() if k != section})
        changes = [('hard', 'solo_reveal', False), ('frames', 'hold', 60),
                   ('motion', 'entry_offset', 5), ('motion', 'power', 2), ('motion', 'v_cruise', 0),
                   ('motion', 'v_cruise', 2), ('parallax', 'layer_deltas', {'a': -1}),
                   ('design', 'font_paths', ['MSYH.TTC']), ('qa', 'highlight_budget', {}),
                   ('qa', 'compare_track_sync', {}), ('compare', 'wait_indices', [0])]
        for section, key, value in changes:
            broken = copy.deepcopy(plan)
            broken[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                validate_spec(broken)
        for field in ['src_fps', 'fps']:
            with self.assertRaises(ValueError):
                validate_spec(dict(plan, **{field: 0}))

    def test_ranking_and_numbered_sheet(self):
        a = np.zeros((24, 32, 3), np.uint8)
        b = a.copy()
        b[::2, :8] = 200
        frames = [a] * 4 + [b] * 4 + [a] * 10
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'picks.png'
            picks = rank_keyframe_candidates(frames, min_gap=3, thumb_out=path)
            sheet = check.read(path)
            self.assertEqual(sheet.shape, (320, 720, 3))
            self.assertEqual(len(picks), 6)
            indices = sorted(row['index'] for row in picks)
            self.assertGreaterEqual(min(np.diff(indices)), 3)
            best = rank_keyframe_candidates(frames, top_k=1)[0]
            self.assertIn(best['index'], [5, 6])
            self.assertEqual(best['motion'], 0)
            self.assertEqual([p['score'] for p in picks], sorted((p['score'] for p in picks), reverse=True))
            for rank in range(6):
                x, y = rank % 3 * 240, rank // 3 * 160
                digit = np.repeat(np.repeat(check._GLYPHS[str(rank + 1)], 2, axis=0), 2, axis=1)
                np.testing.assert_array_equal(sheet[y+139:y+153, x+6:x+16, 0] == 255, digit)
        with self.assertRaises(ValueError):
            rank_keyframe_candidates(frames, font_path='Deng.ttf')


# Fixed-length fingerprints allow a public regression test without publishing its private vocabulary.
FINGERPRINTS = """
18 ed98ad14987d2922dcb70548
11 f2ee12059e5680c83dd2b9ba
1 1187b91dc5b972a91d52be4d
11 9d1d7fb0bebfe12e0e9d9c59
3 cb00f6be4b7c1161f0a9e939
3 be9d1a79a4974a48b99ea892
2 e3dc7a2a6b02278099312cb3
2 2aee7067a90bf863d92bbef1
2 adc74236cd128c9de9c36bf6
2 c56a07bf89a112f8d8e5ecaf
3 9f5dcac28401d78dd32bbc78
2 37f3552266d5b662520fc238
1 866581d1b9baeef88d5425d4
4 fe012de201ff77090eda4aac
3 a072bd87b762644e50ef8e85
2 4cb6e4cf5dc69cc161aacc16
2 8981ffa854ef7a912d45b4e5
3 ab0ba264b1147dd8ee71a63f
6 bad162626ffe2817b686d96b
8 4adcd653b50b3afca34db361
6 880a936b76248a85001cac2c
8 bbd270273f71ea275a5fc848
5 30cc6dd8ef8458e679e13ae3
5 645374ac20c6e100d499a378
8 d8d4426f2853f6de6f925c16
9 3e20cee7a28a57f28ee7d198
8 8e15f813e00c9ca6edaa5456
4 a79c356d145709bd95d78ad0
6 9fdf7113129f3038a22e9d0d
13 4194d1706ed1f408d5e02d67
8 9c2d1aa4e2b0391fee970d53
"""


class RouteTests(unittest.TestCase):
    def test_static_and_legacy(self):
        plan = plan_cutin_spec()
        self.assertEqual(plan, plan_cutin_spec(route='static_cutin', features={'motion_energy': 1}))
        self.assertEqual(plan.pop('route'), 'static_cutin')
        self.assertNotIn('burst_pipeline', plan)
        self.assertTrue(validate_spec(plan))

    def test_moving_pipeline(self):
        plan = plan_cutin_spec(route='moving_burst', features={'motion_energy': 0})
        self.assertEqual(plan['route'], 'moving_burst')
        steps = plan.pop('burst_pipeline')
        self.assertEqual(steps, ['guided_filter_alpha', 'stylize_moving_plate_frame', 'build_pose_flash_variants'])
        for fields in ({}, {'burst_pipeline': steps[:-1]}, {'burst_pipeline': steps[::-1]}):
            with self.assertRaises(ValueError):
                validate_spec(dict(plan, **fields))

    def test_auto_route(self):
        for features, expected in [({}, 'static_cutin'), ({'motion_energy': .49}, 'static_cutin'),
                                   ({'motion_energy': .5}, 'moving_burst'), ({'motion_energy': 1}, 'moving_burst')]:
            self.assertEqual(plan_cutin_spec(route='auto', features=features)['route'], expected)
        for energy in (-1, 2, 'high', float('nan')):
            with self.assertRaises(ValueError):
                plan_cutin_spec(route='auto', features={'motion_energy': energy})

    def test_invalid_route(self):
        with self.assertRaises(ValueError):
            plan_cutin_spec(route='unknown')
        for route in ('unknown', 'auto', None):
            with self.assertRaises(ValueError):
                validate_spec(dict(plan_cutin_spec(), route=route))


class PublicSourceTests(unittest.TestCase):
    def test_public_sources(self):
        directory = ROOT / 'workflows' / 'oneshot_cutin'
        self.assertTrue((directory / 'references/craft_pitfalls.md').is_file())
        sources = [Path(__file__), ROOT / 'check.py', ROOT / 'docs/curves.md', ROOT / 'docs/stretch.md']
        # Interpreter-generated bytecode embeds the checkout location. Scan all distributed files.
        sources.extend(p for p in directory.rglob('*') if p.is_file() and
                       not (p.suffix == '.pyc' and p.parent.name == '__pycache__'))
        by_length = {}
        for line in FINGERPRINTS.strip().splitlines():
            length, digest = line.split()
            by_length.setdefault(int(length), set()).add(digest)
        for path in sources:
            with self.subTest(path=path.name):
                content = (path.relative_to(ROOT).as_posix() + '\n' +
                           path.read_bytes().decode('utf-8', 'replace')).casefold()
                self.assertNotRegex(content, r'(?i)\b[a-z]:[\\/]|/(?:users|home)/[\w.-]+')
                self.assertNotRegex(content, r'(?i)bv[0-9a-z]{10}')
                for token in re.findall(r'[\w-]+', content):
                    for length, denied in by_length.items():
                        for start in range(len(token) - length + 1):
                            candidate = token[start:start + length].encode()
                            if hashlib.sha256(candidate).hexdigest()[:24] in denied:
                                self.fail(f'restricted term in {path.name}')


if __name__ == '__main__':
    unittest.main()
