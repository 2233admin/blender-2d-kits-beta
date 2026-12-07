# SPDX-License-Identifier: GPL-3.0-or-later
"""blender2dkits.tracefx & mask.tile_image test suite (procedural assets only, deterministic CPU compositor).

Run from repo root:  python tools/run.py tests/tracefx/run.py
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LAB = Path(os.environ.get('BL_LAB_ROOT', ROOT.parent))
sys.path.insert(0, str(LAB))

from blender2dkits import blur, check, comp, core, fx, mask, readback, shape, tracefx  # noqa: E402

OUT = ROOT / 'out' / 'tracefx'
OUT.mkdir(parents=True, exist_ok=True)

REPORT = check.Report('tracefx', json=str(OUT / 'report.json'))


def ok(cond, msg, got=None, want=None):
    REPORT.expect(msg, bool(cond), got=got, want=want)


def _walk(rows):
    for r in rows:
        yield r
        if 'members' in r:
            yield from _walk(r['members'])


def new_scene(name, w=320, h=240, start=1, end=5):
    sc = core.new_scene(name, start, end, w, h)
    sc.render.compositor_device = 'CPU'
    sc.render.image_settings.color_mode = 'RGBA'
    return sc


def render_one(sc, name, frame=1):
    sub = OUT / name
    p = core.render(sc, [frame], str(sub))[0]
    return core.pixels(p, alpha=True)


def render_frames(sc, name, frames):
    sub = OUT / name
    paths = core.render(sc, frames, str(sub))
    return [core.pixels(p, alpha=True) for p in paths]


def make_checker(h=32, w=32):
    yy, xx = np.mgrid[:h, :w]
    tile = (((xx < w // 2) ^ (yy < h // 2))).astype(np.float32) * 0.8 + 0.1
    return tile


def make_stripes(h=32, w=32):
    yy, _ = np.mgrid[:h, :w]
    return (np.sin(2.0 * np.pi * yy / h) * 0.5 + 0.5).astype(np.float32)


def make_scan_image(h=200, w=300):
    """Unevenly lit paper scan: left bright paper (0.94), right shadowed paper (0.56), with crisp dark strokes."""
    _, xx = np.mgrid[:h, :w]
    paper = np.where(xx < w // 2, 0.94, 0.56).astype(np.float32)
    # Soft gradient ramp transition around middle
    t = np.clip((xx - (w // 2 - 20)) / 40.0, 0.0, 1.0).astype(np.float32)
    paper = 0.94 * (1.0 - t) + 0.56 * t
    arr = np.repeat(paper[..., None], 3, axis=2)
    # Crisp dark ink bars on BOTH bright side and shadowed side
    arr[70:76, 40:120] = 0.14
    arr[120:126, 40:120] = 0.14
    arr[70:76, 180:260] = 0.10
    arr[120:126, 180:260] = 0.10
    return arr


# ---------------------------------------------------------------- 1. Blender 5.3 node group contract
for fn, expected in ((tracefx.ensure_trace_group, 'blender2dkits.trace_paper'),
                     (tracefx.ensure_bleed_group, 'blender2dkits.ink_bleed'),
                     (tracefx.ensure_extract_group, 'blender2dkits.ink_extract')):
    ng = fn()
    ok(ng.name == expected and ng.bl_idname == 'CompositorNodeTree', f'node group {expected} type/name')
    if hasattr(ng, 'is_strip_modifier'):
        ok(bool(ng.is_strip_modifier), f'{expected} is_strip_modifier')
    if hasattr(ng, 'allow_usage_in_scene_compositor_effect'):
        ok(bool(ng.allow_usage_in_scene_compositor_effect), f'{expected} allow_usage_in_scene_compositor_effect')
    ins = [s for s in ng.interface.items_tree if s.in_out == 'INPUT']
    outs = [s for s in ng.interface.items_tree if s.in_out == 'OUTPUT']
    ok(ins[0].socket_type == 'NodeSocketColor' and outs[0].socket_type == 'NodeSocketColor', f'{expected} color I/O')


# ---------------------------------------------------------------- 2. mask.tile_image & swap_image
sc = new_scene('mask_tile', 240, 240, 1, 2)
core.color_layer('bg', (0, 0, 240, 240), '#000000', z=0)
tile_a = make_checker(32, 32)
card = core.color_layer('tiled', (0, 0, 240, 240), '#ffffff', z=2)
m = mask.add_mask(card, 'tile_image', follow=True, array=tile_a, scale=1.0, rotation=0.0, levels=(0.2, 0.8))
core.key_position(card, 0, 0, 1)
core.key_position(card, 16, 0, 2)
imgs_tile = render_frames(sc, 'mask_tile', [1, 2])
f1_t, f2_t = imgs_tile[0][..., 0], imgs_tile[1][..., 0]
ok(f1_t[8, 8] < 40 and f1_t[8, 24] > 200 and f1_t[24, 8] > 200 and f1_t[24, 24] < 40,
   f'tile_image checker pattern {(int(f1_t[8,8]), int(f1_t[8,24]), int(f1_t[24,8]), int(f1_t[24,24]))}')
# Shifting layer right by 16px (half tile) with follow=True shifts tile pattern right by 16px
shift_diff = np.abs(f1_t[:, :-16].astype(int) - f2_t[:, 16:].astype(int)).mean()
ok(shift_diff < 2.0, f'tile_image follow=True tracks layer offset (diff={shift_diff:.2f})')

# Rotation + swap_image to horizontal stripes + readback
m.key('Rotation', 45.0, 1)
mask.swap_image(m, array=make_stripes(32, 32))
img_swapped = render_one(sc, 'mask_tile_swap', 1)[..., 0]
ok(np.abs(img_swapped.astype(int) - f1_t.astype(int)).mean() > 30.0, 'swap_image changes mask output')
desc_m = readback.describe(sc)
tile_row = next(r for r in _walk(desc_m) if r['name'] == 'tiled')
ok(tile_row['masks'][0]['kind'] == 'tile' and bool(tile_row['masks'][0]['source']), f'readback tile mask {tile_row["masks"][0]}')


# ---------------------------------------------------------------- 3. fx.trace_paper localized mask + step blur + veil
sc = new_scene('trace_veil', 320, 240)
core.color_layer('left_black', (0, 0, 160, 240), '#0b0d12', z=0)
core.color_layer('right_white', (160, 0, 160, 240), '#f5f5f5', z=0)
core.color_layer('bar', (0, 100, 320, 40), '#54c5f0', z=1)
bare = render_one(sc, 'veil_bare')

comp.adjustment_layer('veil', z=10, effects=[
    fx.trace_paper(box=(80, 30, 160, 180), diffusion=8.0, paper_opacity=0.55,
                   fiber_strength=0.0, rim_strength=0.0, shadow_opacity=0.0, scale=1.0)
])
veiled = render_one(sc, 'veil_local')
# Outside sheet box (x < 75 or x > 245): exact MAE == 0
mae_left = np.abs(veiled[:, :74, :3].astype(float) - bare[:, :74, :3].astype(float)).mean()
mae_right = np.abs(veiled[:, 246:, :3].astype(float) - bare[:, 246:, :3].astype(float)).mean()
ok(mae_left == 0.0 and mae_right == 0.0, f'outside localized sheet untouched MAE=({mae_left:.4f}, {mae_right:.4f})')

# Inside sheet over dark left (#0b0d12): lifted cleanly; over white right (#f5f5f5): no blowout (> 245)
dark_lifted = veiled[38:62, 100:130, :3].mean()
white_capped = veiled[38:62, 190:220, :3].max()
ok(110.0 <= dark_lifted <= 165.0, f'dark background lifted by paper veil ({dark_lifted:.1f})')
ok(white_capped <= 245, f'white highlight capped below 245 ({white_capped})')

# Step blur sigma calibration across the vertical black|white split inside box, well clear of the cyan bar (y=100)
prof = veiled[38:58, 110:210, 0].mean(axis=0) / 255.0
sigma_meas = blur.step_sigma(prof)
ok(abs(sigma_meas - 8.0) <= 1.2, f'trace_paper diffusion sigma calibrated ({sigma_meas:.2f} vs 8.0 px)')

# Fill opacity monotonicity while normal-blended front ink stays invariant
veil_means = []
for po in (0.20, 0.85):
    sc_po = new_scene(f'po_{po}', 160, 120)
    core.color_layer('bg', (0, 0, 160, 120), '#101218', z=0)
    ink = core.color_layer('ink', (100, 30, 40, 60), '#1f3a8a', z=1)
    tracefx.trace_sheet(name='s', z=10, content=[ink], mode='single_color', ink_color='#1f3a8a',
                        paper_opacity=po, diffusion=6.0, fiber_strength=0.0, bleed=0.0,
                        ink_opacity=1.0, ink_blend='normal', scale=1.0)
    im = render_one(sc_po, f'po_{po}')
    veil_means.append((float(im[40:80, 20:60, :3].mean()), float(im[45:75, 110:130, 2].mean())))
ok(veil_means[1][0] > veil_means[0][0] + 60.0 and abs(veil_means[1][1] - veil_means[0][1]) < 15.0,
   f'paper_opacity lifts backdrop while ink stays invariant {veil_means}')


# ---------------------------------------------------------------- 4. Resolution-adaptive scale='auto'
sigmas_norm = []
for res in (300, 600):
    sc_r = new_scene(f'scale_{res}', res, res)
    core.color_layer('l', (0, 0, res // 2, res), '#000000', z=0)
    core.color_layer('r', (res // 2, 0, res // 2, res), '#ffffff', z=0)
    comp.adjustment_layer('v', z=10, effects=[
        fx.trace_paper(diffusion=12.0, paper_opacity=0.0, fiber_strength=0.0, scale='auto')
    ])
    im_r = render_one(sc_r, f'scale_{res}')
    sigmas_norm.append(blur.step_sigma(im_r[res // 2, :, 0] / 255.0) / res)
ok(abs(sigmas_norm[0] - sigmas_norm[1]) < 0.002, f'scale=auto invariant normalized sigma {sigmas_norm}')


# ---------------------------------------------------------------- 5. fx.ink_bleed
sc_bl = new_scene('bleed', 240, 160)
core.color_layer('paper', (0, 0, 240, 160), '#eceef2', z=0)
bar_clean = core.color_layer('clean', (30, 50, 60, 60), '#1f3a8a', z=2, blend='multiply')
bar_bled = core.color_layer('bled', (130, 50, 60, 60), '#1f3a8a', z=2, blend='multiply',
                            effects=[fx.ink_bleed(bleed_radius=5.0, bleed_spread=2.0, bleed_opacity=0.65,
                                                  wicking=2.0, edge_pooling=0.3, scale=1.0)])
im_bl = render_one(sc_bl, 'bleed')
# 3px outside clean bar (x=26) stays paper bright; 3px outside bled bar (x=126) darkens from bleed halo
ok(im_bl[80, 26, 0] > 230 and im_bl[80, 126, 2] < 225,
   f'ink_bleed expands halo beyond edge (clean={int(im_bl[80,26,0])}, bled_b={int(im_bl[80,126,2])})')


# ---------------------------------------------------------------- 6. fx.ink_extract (3 modes, zero white halo)
scan_arr = make_scan_image(200, 300)
scan_path = OUT / 'scan.png'
core.write_png(scan_path, (np.clip(scan_arr, 0, 1) * 255).astype(np.uint8))

for mode_name in ('soft_ink', 'threshold', 'line_valley'):
    sc_ex = new_scene(f'extract_{mode_name}', 300, 200)
    core.image_layer('scan', str(scan_path), (0, 0, 300, 200), z=2,
                     effects=[fx.ink_extract(mode=mode_name, ink_color='#182038', scale=1.0)])
    im_ex = render_one(sc_ex, f'extract_{mode_name}')
    bg_a = im_ex[20:45, 40:120, 3].max()
    bg_rgb = im_ex[20:45, 40:120, :3].max()
    left_stroke_a = im_ex[72:74, 50:110, 3].mean()
    ok(bg_a == 0 and bg_rgb == 0, f'ink_extract {mode_name}: clean transparent paper zero halo (a={bg_a}, rgb={bg_rgb})')
    ok(left_stroke_a > 200, f'ink_extract {mode_name}: bright-side stroke extracted (a={left_stroke_a:.1f})')
    if mode_name == 'line_valley':
        shade_bg_a = im_ex[20:45, 180:260, 3].max()
        right_stroke_a = im_ex[72:74, 190:250, 3].mean()
        ok(shade_bg_a == 0 and right_stroke_a > 190,
           f'ink_extract line_valley suppresses shaded bg ({shade_bg_a}) and keeps ink ({right_stroke_a:.1f})')


# ---------------------------------------------------------------- 7. fx.paper_edge & fx.homogenize
sc_edge = new_scene('paper_edge', 240, 200)
core.color_layer('card', (40, 30, 160, 120), '#e8eaef', z=2,
                 effects=[fx.paper_edge(roughness=8.0, scale=28.0, rim_strength=0.45, shadow_opacity=0.35, shadow_blur=6.0)])
im_edge = render_one(sc_edge, 'paper_edge')
edge_sh_mean = float(im_edge[152:162, 60:180, 3].mean())
ok(edge_sh_mean > 15.0 and im_edge[188, 20, 3] == 0,
   f'paper_edge casts shadow below card (mean_alpha={edge_sh_mean:.1f})')

sc_hom = new_scene('homogenize', 240, 160)
core.color_layer('blk', (0, 0, 120, 160), '#000000', z=0)
core.color_layer('wht', (120, 0, 120, 160), '#ffffff', z=0)
comp.adjustment_layer('hom', z=10, effects=[fx.homogenize(variant='high_contrast', vignette=0.0)])
im_hom = render_one(sc_hom, 'homogenize')
ok(im_hom[80, 40, 0] >= 8 and im_hom[80, 200, 0] <= 243,
   f'homogenize lifts #000 ({int(im_hom[80,40,0])}) and caps #FFF ({int(im_hom[80,200,0])})')


# ---------------------------------------------------------------- 8. Backprint + Multi-sheet stacking + persistence
sc_bp = new_scene('backprint_only', 240, 160)
core.color_layer('w_bg', (0, 0, 240, 160), '#f4f4f2', z=0)
bp_l = core.color_layer('bp_l', (30, 40, 40, 80), '#10141c', z=5)
tracefx.trace_sheet(name='bp_s', z=20, bounds=(20, 20, 200, 120), backprint=[bp_l],
                    backprint_blur=1.0, backprint_opacity=0.6, diffusion=1.0,
                    paper_opacity=0.45, fiber_strength=0.0, scale=1.0)
im_bp = render_one(sc_bp, 'backprint_only')
ok(im_bp[80, 190, 0] < im_bp[80, 120, 0] - 25 and im_bp[80, 50, 0] > im_bp[80, 190, 0] + 25,
   f'backprint horizontally mirrored (orig_pos={int(im_bp[80,50,0])}, center={int(im_bp[80,120,0])}, mirrored={int(im_bp[80,190,0])})')

W, H = 360, 260
sc_stack = new_scene('stack', W, H, 1, 5)
core.color_layer('bg_dark', (0, 0, W // 2, H), '#0b0d12', z=0)
core.color_layer('bg_light', (W // 2, 0, W // 2, H), '#f4f4f2', z=0)
core.color_layer('bg_accent', (30, 100, 300, 50), '#e04f3d', z=1)

# Backprint bar strictly on left half of sheet 1 -> mirrors onto right half of sheet 1
bp_mark = core.color_layer('bp_bar', (50, 60, 40, 80), '#111622', z=5)
front_bar = core.color_layer('front_mark', (60, 70, 90, 50), '#ffffff', z=10)
mask_arr = np.ones((64, 64), dtype=np.float32)
fiber_a = make_checker(16, 16)
fiber_b = make_stripes(16, 16)

sh1 = tracefx.trace_sheet(
    name='sheet1', z=20, bounds=(20, 20, 220, 200), corner_radius=8.0,
    content=[front_bar], mode='single_color', ink_color='#1f3a8a',
    preset='soft_ink_bleed', diffusion=6.0, paper_opacity=0.52,
    fiber_tex=fiber_a, mask_map=mask_arr, backprint=[bp_mark],
    backprint_blur=2.0, backprint_opacity=0.45, scale=1.0,
)
top_bar = core.color_layer('top_mark', (190, 130, 90, 50), '#d9483b', z=35)
sh2 = tracefx.trace_sheet(
    name='sheet2', z=40, bounds=(140, 40, 200, 190), angle=2.5, corner_radius=8.0,
    content=[top_bar], mode='full_color', preset='clean_vellum',
    diffusion=8.0, paper_opacity=0.50, scale=1.0,
)
sh1.paper.key('diffusion', 2.0, 1, curve='ease-out')
sh1.paper.key('diffusion', 12.0, 5)

# Verify swap_mask_texture preserves animation keys while replacing fiber texture
tracefx.swap_mask_texture(sh1, fiber_b, slot='fiber_tex')
sh1_params = readback.describe(sc_stack)
veil_row = next(r for r in _walk(sh1_params) if r['name'] == 'sheet1.veil')
tp_fx = next(e for e in veil_row['effects'] if e['id'] == 'trace_paper')
ok(tp_fx['params']['diffusion']['frames'] == [1, 5] and tp_fx['params']['diffusion']['curves'] == ['ease-out'],
   f'swap_mask_texture keeps diffusion ease-out keys {tp_fx["params"]["diffusion"]}')

frames_orig = render_frames(sc_stack, 'stack_orig', [1, 3, 5])
f_mid = frames_orig[1]

# Variance additivity check at step x=180 (inside sheet1 & sheet2 overlap vs sheet1-only row)
sig_one = blur.step_sigma(f_mid[30, 120:240, 0] / 255.0)    # y=30 is inside sheet1 only (sheet2 starts y=40)
sig_two = blur.step_sigma(f_mid[110, 120:240, 0] / 255.0)   # y=110 crosses both sheet1 and sheet2
ok(sig_two > sig_one + 1.5, f'2-sheet stacked blur > 1-sheet blur ({sig_one:.2f} -> {sig_two:.2f} px)')

# Save + reopen persistence test (sc_stack stays active scene)
blend = core.save(OUT / 'persist.blend')
dest = OUT / 'reopened'
cmd = [sys.executable, str(ROOT / 'tools' / 'run.py'), '--blend', blend, str(HERE / 'reopen.py'), '--', str(dest)]
env = dict(os.environ)
env['BLENDER2DKITS_PRE_RENDER_HOOK'] = 'none'
subprocess.run(cmd, check=True, env=env)
for i, f in enumerate((1, 3, 5)):
    re_im = core.pixels(dest / f'F{f:04d}.png', alpha=True)
    ok(np.array_equal(frames_orig[i], re_im), f'save/reopen frame {f} bit-exact match')
after = json.loads((dest / 'describe.json').read_text(encoding='utf-8'))
after_veil = next(r for r in _walk(after) if r['name'] == 'sheet1.veil')
ok(after_veil['effects'] == veil_row['effects'], 'save/reopen readback effects match')


# ---------------------------------------------------------------- 8b. holographic_hud + 720p capillary bleed floor
sc_hud = new_scene('hud_test', 320, 240)
core.color_layer('hud_bg', (0, 0, 320, 240), '#3d4644', z=0)
u_mark = core.color_layer('u_mark', (90, 40, 140, 140), '#ffffff', z=5)
g_mark = core.color_layer('g_mark', (60, 30, 80, 32), '#ffffff', z=10)
i_mark = core.color_layer('i_mark', (50, 95, 160, 28), '#ffffff', z=12)
a_mark = core.color_layer('a_mark', (185, 130, 90, 24), '#ffffff', z=12)
gl_mark = core.ring_layer('gl_mark', 75, 165, 22, 3.0, '#ffffff', z=12)
hud = tracefx.holographic_hud(
    name='hud', z=20, under_content=[u_mark], ghost_content=[g_mark],
    ink_content=[i_mark], accent_content=[a_mark], glow_content=[gl_mark],
    preset='holographic_hud', scale='auto',
)
im_hud = render_one(sc_hud, 'hud_test')
vellum_patch = im_hud[10:90, 10:150, :3]
ok(135.0 <= float(vellum_patch.mean()) <= 185.0 and float(vellum_patch.std()) > 2.5,
   f'holographic_hud mottled vellum lift (mean={vellum_patch.mean():.1f}, std={vellum_patch.std():.2f})')
ok(float(im_hud[91, 80, :3].mean()) < float(im_hud[10:40, 10:50, :3].mean()) - 6.0,
   f'holographic_hud 720p-floor ink bleed visible 4px outside stroke ({im_hud[91, 80, :3].mean():.1f} vs {im_hud[10:40, 10:50, :3].mean():.1f})')
ok(float(im_hud[143, 75, :3].mean()) > float(vellum_patch.mean()) + 20.0,
   f'holographic_hud backlit glow ring pops ({im_hud[143, 75, :3].mean():.1f} vs {vellum_patch.mean():.1f})')


# ---------------------------------------------------------------- 9. Render multi-panel visual comparison sheet
panels = []
# Panel labels order: bare, single_color, localized edge+bp, 2-sheet stack, backlit_white, line_valley+homogenize
def make_panel_scene(tag, builder):
    sp = new_scene(f'panel_{tag}', 320, 240)
    core.color_layer('bg_d', (0, 0, 160, 240), '#0b0d12', z=0)
    core.color_layer('bg_w', (160, 0, 160, 240), '#f2f2ef', z=0)
    core.color_layer('bar1', (20, 85, 280, 32), '#e04f3d', z=1)
    core.color_layer('bar2', (70, 45, 36, 150), '#3b82f6', z=2)
    builder(sp)
    return render_one(sp, f'panel_{tag}')[..., :3]

panels.append(make_panel_scene('0_bare', lambda s: None))
panels.append(make_panel_scene('1_single', lambda s: tracefx.trace_sheet(
    name='s1', z=20, content=[core.color_layer('mk', (40, 140, 180, 42), '#ffffff', z=10)],
    mode='single_color', ink_color='#1f3a8a', preset='soft_ink_bleed', scale=1.0)))
panels.append(make_panel_scene('2_card_bp', lambda s: tracefx.trace_sheet(
    name='s2', z=20, bounds=(40, 30, 240, 180), angle=-4.0, corner_radius=10.0,
    content=[core.color_layer('mk2', (60, 140, 120, 36), '#ffffff', z=10)],
    backprint=[core.color_layer('bp2', (65, 50, 70, 30), '#181a1f', z=5)],
    mode='single_color', ink_color='#1b4d3e', preset='double_sided',
    paper_edge=dict(roughness=4.0, rim_strength=0.45, shadow_opacity=0.35, shadow_blur=7.0), scale=1.0)))
def _two_sheets(s):
    tracefx.trace_sheet(name='sa', z=20, bounds=(20, 20, 200, 190), angle=-3.0, corner_radius=8.0,
                        content=[core.color_layer('mka', (45, 55, 110, 30), '#ffffff', z=10)],
                        mode='single_color', ink_color='#1f3a8a', preset='soft_ink_bleed', scale=1.0)
    tracefx.trace_sheet(name='sb', z=40, bounds=(110, 50, 190, 165), angle=3.5, corner_radius=8.0,
                        content=[core.color_layer('mkb', (145, 130, 120, 34), '#d9483b', z=30)],
                        mode='full_color', preset='clean_vellum', scale=1.0)
panels.append(make_panel_scene('3_stacked', _two_sheets))
panels.append(make_panel_scene('4_backlit', lambda s: tracefx.trace_sheet(
    name='s4', z=20, content=[core.color_layer('mk4', (40, 140, 220, 40), '#ffffff', z=10)],
    mode='single_color', preset='backlit_white', scale=1.0)))
def _extract_hom(s):
    core.image_layer('ex', str(scan_path), (20, 30, 280, 180), z=8,
                     effects=[fx.ink_extract(mode='line_valley', ink_color='#181a1f', scale=1.0),
                              fx.ink_bleed(preset='soft_ink_bleed', scale=1.0)])
    tracefx.trace_sheet(name='s5', z=20, preset='ribbed_satin', scale=1.0)
    comp.adjustment_layer('hom_top', z=50, effects=[fx.homogenize(variant='high_contrast')])
panels.append(make_panel_scene('5_extract_satin', _extract_hom))

row0 = np.concatenate(panels[:3], axis=1)
row1 = np.concatenate(panels[3:], axis=1)
core.write_png(OUT / 'compare_sheet.png', np.concatenate([row0, row1], axis=0).astype(np.uint8))

REPORT.exit()
