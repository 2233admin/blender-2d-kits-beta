# SPDX-License-Identifier: GPL-3.0-or-later
"""blender2dkits.kits.reion test suite: kit discovery, procedural graphics, multi-phase motion, and .blend reopen.

Run:  python tools/run.py tests/kits_reion/run.py
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

LAB = Path(os.environ.get('BL_LAB_ROOT', Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(LAB))

import numpy as np
from blender2dkits import bake, core, fx, kits, plugins, readback, text
from blender2dkits.kits import reion

try:
    from blender2dkits.tools.run import python_exe
    PY = python_exe()
except Exception:
    PY = shutil.which('python') or shutil.which('python3') or 'python'

HERE = Path(__file__).resolve().parent
OUT = HERE / 'out'
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
bake.set_cache_dir(OUT / 'cache')
text.set_raster_dir(OUT / 'raster')

FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


# ---------------------------------------------------------------- 1. discovery & plugin contract
print('== 1. kit discovery & plugin registration')
kit_ids = kits.list_kits()
check('reion' in kit_ids, f'kits.list_kits() includes reion ({kit_ids})')
p_loaded = kits.load_kit('reion')
check(p_loaded.id == 'reion' and p_loaded.module == 'blender2dkits.kits.reion',
      f'load_kit("reion") -> {p_loaded.module} (origin={p_loaded.origin})')

# ---------------------------------------------------------------- 2. procedural graphic primitives
print('== 2. procedural acid primitives (no fonts needed)')
W, H = 640, 360
sc_prim = core.new_scene('reion_primitives', 1, 20, width=W, height=H)
core.color_layer('bg', (0, 0, W, H), reion.REION_LIGHT['paper'], z=0)

neb = reion.nebula_plate_layer(
    'nebula', (320, 20, 300, 320), seed=42, mode='negative',
    resolution=(300, 320), z=2,
)
star = reion.acid_star_layer(
    'star', (160, 180), size=110.0, concavity=0.22,
    color=reion.REION_LIGHT['ink'], tangent_crosshair=True, reveal=1.0, z=10,
)
petal = reion.petal_cross_layer(
    'petal', (470, 180), size=96.0, rotation=45.0,
    color=reion.REION_LIGHT['petal_light'], z=12, opacity=0.9,
)

# Also animate petal rotation to verify anim rig works cleanly
from blender2dkits import anim
anim.key_rotation(petal, 45.0, 1, curve='linear')
anim.key_rotation(petal, 90.0, 15)

prim_paths = core.render(sc_prim, [1, 15], str(OUT / 'primitives'))
p1, p15 = core.pixels(prim_paths[0]), core.pixels(prim_paths[1])

bg_px = p1[20, 20]
check(all(abs(int(bg_px[i]) - v) <= 2 for i, v in enumerate((0xEC, 0xEC, 0xE9))),
      f'paper backdrop matches #ECECE9 (got {tuple(int(v) for v in bg_px)})')
star_px = p1[180, 160]
check(star_px.mean() < 55.0, f'acid_star center is dark ink (mean={star_px.mean():.1f}, rgb={tuple(int(v) for v in star_px)})')
# Inner concave cutout (off the 45-deg tangent diagonal) should stay paper-bright
inner_cut = p1[180 - 40, 160 - 24]
check(inner_cut.mean() > 210.0, f'acid_star concave cutout keeps paper bright (mean={inner_cut.mean():.1f})')
# Nebula plate has organic dynamic range (not flat solid)
neb_patch = p1[40:300, 340:600].mean(axis=2)
check(neb_patch.std() > 14.0 and neb_patch.min() < 170.0,
      f'nebula_plate procedural contrast std={neb_patch.std():.2f}, min={neb_patch.min():.1f}')
# Petal rotation changes pixels between f1 and f15
rot_diff = float(np.abs(p1[130:230, 420:520] - p15[130:230, 420:520]).max())
check(rot_diff > 20.0, f'petal_cross animates rotation (max diff={rot_diff:.1f})')
# Plugin provenance recorded
check(star.obj.get('k2d_plugin') == 'reion@0.1.0' and neb.obj.get('k2d_plugin') == 'reion@0.1.0',
      f'plugin tags recorded ({star.obj.get("k2d_plugin")}, {neb.obj.get("k2d_plugin")})')

# Save and verify cross-process fresh-Blender reopen
blend_path = OUT / 'primitives.blend'
core.save(str(blend_path))
env = dict(os.environ, BLENDER2DKITS_BAKE_CACHE=str(OUT / 'cache'))
env.pop(plugins.ENV, None)
cmd = [PY, str(LAB / 'blender2dkits' / 'tools' / 'run.py'), '--blend', str(blend_path),
       str(HERE / 'reopen.py'), '--', str(OUT / 'reopen'), '1', '15']
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(LAB), env=env)
reopen_ok = r.returncode == 0 and (OUT / 'reopen' / 'info.json').is_file()
check(reopen_ok, f'fresh Blender reopen exit={r.returncode}' + ('' if reopen_ok else '\n' + (r.stderr or '')[-800:]))
if reopen_ok:
    info = json.loads((OUT / 'reopen' / 'info.json').read_text(encoding='utf-8'))
    check(not info['pre_imported'] and 'reion' in info['loaded_after'],
          f'reopen auto-loaded reion without manual import ({info["loaded_after"]})')
    mae_reopen = core.mae(prim_paths[0], OUT / 'reopen' / 'F0001.png')
    check(mae_reopen <= 1.0, f'reopen F0001 pixel parity MAE={mae_reopen:.3f}')

# ---------------------------------------------------------------- 3. ionization_flash & ionization_transition choreography
print('== 3. ionization_flash & ionization_transition')
sc_fx = core.new_scene('reion_flash_test', 1, 20, width=640, height=360, fps=30)
core.color_layer('fl_bg', (0, 0, 640, 360), reion.REION_LIGHT['paper'], z=0)
from blender2dkits import layout as _layout
_layout.grid_layer('fl_grid', (0, 0, 640, 360), cols=4, rows=3, style='lines',
                   color=reion.REION_LIGHT['grid'], line_width=1.4, z=2)
reion.acid_star_layer('fl_star', (320, 180), size=140.0, color=reion.REION_LIGHT['ink'],
                      tangent_crosshair=False, z=5)
h_fl = reion.ionization_flash(None, frame=5, duration=9, peak_intensity=1.35, chroma_shift=13.0, invert_peak=True)
check(h_fl.id == 'photomosh', f'ionization_flash primary translucent handle ({h_fl.id})')
fl_paths = core.render(sc_fx, [4, 5, 6, 10, 14], str(OUT / 'flash'))
im_pre, im_hit, im_inv, im_dec, im_post = [core.pixels(p) for p in fl_paths]
check(float(np.abs(im_pre - im_post).max()) <= 0.5,
      f'ionization_flash untouched before/after burst (max diff={float(np.abs(im_pre - im_post).max()):.2f})')
fl_rb = np.abs(im_hit[:, :, 0] - im_hit[:, :, 2])
check(float((fl_rb > 20.0).mean() * 100.0) > 0.8 and float(im_hit[60:80, 155:165].mean()) > 155.0,
      f'ionization_flash hit spreads prism ({(fl_rb > 20.0).mean()*100:.2f}%) without blackening thin grid')
check(float(im_inv[10:40, 10:50].mean()) < 65.0 and float(im_dec[10:40, 10:50].mean()) > 175.0
      and float(np.abs(im_dec - im_pre).mean()) > 1.5,
      f'ionization_flash 1f invert peak ({im_inv[10:40, 10:50].mean():.1f}) sustains translucent decay ({im_dec[10:40, 10:50].mean():.1f})')

sc_tr = core.new_scene('reion_transition_test', 1, 18, width=640, height=360, fps=30)
shot_a = core.group('shot_a', [
    core.color_layer('a_bg', (0, 0, 640, 360), reion.REION_LIGHT['paper'], z=0),
    reion.acid_star_layer('a_star', (320, 180), size=130.0, color=reion.REION_LIGHT['ink'], tangent_crosshair=False, z=2),
], z=1)
shot_b = core.group('shot_b', [
    core.color_layer('b_bg', (0, 0, 640, 360), reion.REION_DARK['paper'], z=0),
    reion.acid_star_layer('b_star', (320, 180), size=130.0, color=reion.REION_DARK['ink'], tangent_crosshair=False, z=2),
], z=2)
tr_info = reion.ionization_transition(shot_a, shot_b, frame=5, duration=15, incoming_glass=0.0, invert_peak=True)
check(tr_info['cut_frame'] == 12 and tr_info['end_frame'] == 20,
      f'ionization_transition +50% cut/end schedule ({tr_info["cut_frame"]}, {tr_info["end_frame"]})')
tr_paths = core.render(sc_tr, [4, 8, 11, 12, 16, 20], str(OUT / 'transition'))
t_a0, t_a1, t_cut0, t_cut1, t_b_tail, t_b1 = [core.pixels(p) for p in tr_paths]
check(float(t_a0.mean()) > 200.0 and float(t_b1.mean()) < 75.0,
      f'ionization_transition swaps light shot_a ({t_a0.mean():.1f}) to dark shot_b ({t_b1.mean():.1f})')
check(float(np.abs(t_a1[:, :, 0] - t_a1[:, :, 2]).max()) > 30.0 and float(t_cut0[10:40, 10:40].mean()) < 70.0,
      f'ionization_transition bursts prism then strobe-inverts cut boundary ({t_cut0[10:40, 10:40].mean():.1f})')
check(float(t_cut1[10:40, 10:40].mean()) > 170.0 and float(np.abs(t_b_tail - t_b1).max()) > 15.0,
      f'ionization_transition incoming cut inverted-hot ({t_cut1[10:40, 10:40].mean():.1f}) with translucent tail')

# ---------------------------------------------------------------- 4. full multi-phase sequence (requires layout + fx)
print('== 4. full reion_motion_sequence (4 phases + flash cuts)')
fonts = reion.resolve_reion_fonts()
eng = 'raster' if not text.missing_requirements(fonts=(), raster=True) else 'native'
print(f'   resolved fonts={fonts}, text_engine={eng}')

sc_seq = core.new_scene('reion_seq_test', 1, 90, width=960, height=506, fps=30)
seq = reion.reion_motion_sequence(
    'reion_seq', frame_size=(960, 506), start_frame=1, duration_scale=0.45,
    cn_title='再电离', en_title='REIONIZATION', sub_title='NGC 604',
    chapter_cn='制作流程', chapter_en='Design Process', watermark='EPOCH\n01',
    engine=eng,
)
beats = json.loads(seq.obj['k2d_source'])['params']['beats']
sc_seq.frame_end = beats['end']
f_open = beats['chapter_start']
f_chap = beats['chapter_start'] + 4
f_light = beats['flash_in'] - 2
f_mid = beats['mosh_mid']
f_mosh = beats['mosh_hold'] + 2
f_fcut = beats['flash_cut']
f_dark = beats['dark_settled'] + 3
print(f'   sampled phase frames: open={f_open}, chap={f_chap}, light={f_light}, mid={f_mid}, mosh={f_mosh}, fcut={f_fcut}, dark={f_dark}')

seq_paths = core.render(sc_seq, [f_open, f_chap, f_light, f_mid, f_mosh, f_fcut, f_dark], str(OUT / 'sequence'))
im_open, im_chap, im_light, im_mid, im_mosh, im_fcut, im_dark = [core.pixels(p) for p in seq_paths]

# Opening frame 1 must stay warm paper (never solid black)
open_luma = (0.2126 * im_open[:, :, 0] + 0.7152 * im_open[:, :, 1] + 0.0722 * im_open[:, :, 2])
check(float(open_luma.mean()) > 215.0,
      f'opening F0001 starts on warm paper instead of black (meanL={open_luma.mean():.1f})')

# Phase 1: Chapter card has light paper background and dark typography
chap_luma = (0.2126 * im_chap[:, :, 0] + 0.7152 * im_chap[:, :, 1] + 0.0722 * im_chap[:, :, 2])
check(float(np.median(chap_luma)) > 220.0 and float(chap_luma.min()) < 60.0,
      f'chapter card contrast medianL={np.median(chap_luma):.1f}, minL={chap_luma.min():.1f}')

# Phase 2: Light poster keeps warm paper & contains grid/nebula/stars
light_luma = (0.2126 * im_light[:, :, 0] + 0.7152 * im_light[:, :, 1] + 0.0722 * im_light[:, :, 2])
check(185.0 < float(light_luma.mean()) < 232.0 and float((light_luma > 240).mean() * 100.0) < 5.0,
      f'light editorial highlights controlled: meanL={light_luma.mean():.1f}, >240={(light_luma > 240).mean()*100:.2f}%')

# Phase 3: fx.photomosh dominates frame share vs tight 4f fx.ionization spikes & preserves nebula smoke
pm_frames = int(beats['flash_cut']) - int(beats['mosh_start'])
spike_frames = (int(beats['mosh_start']) - int(beats['flash_in'])) + (int(beats['dark_start']) - int(beats['flash_cut']))
check(pm_frames >= 20 and spike_frames <= 4 and pm_frames >= spike_frames * 4,
      f'photomosh frames ({pm_frames}) dominate ionization spikes ({spike_frames})')

mosh_luma = (0.2126 * im_mosh[:, :, 0] + 0.7152 * im_mosh[:, :, 1] + 0.0722 * im_mosh[:, :, 2])
rb_diff = np.abs(im_mosh[:, :, 0] - im_mosh[:, :, 2])
mosh_shift = float(np.abs(im_mosh - im_light).mean())
neb_mosh = mosh_luma[150:360, 600:830]
check(float((rb_diff > 20.0).mean() * 100.0) > 1.5 and mosh_shift > 8.0 and float(np.median(mosh_luma)) > 210.0,
      f'photomosh wide prism (>20px)={(rb_diff > 20.0).mean()*100:.2f}%, delta={mosh_shift:.2f}, medianL={np.median(mosh_luma):.1f}')
check(float(neb_mosh.min()) < 155.0 and float(neb_mosh.std()) > 14.0,
      f'photomosh preserves nebula smoke tone (min={neb_mosh.min():.1f}, std={neb_mosh.std():.1f})')
check(float(np.abs(im_mid - im_mosh).mean()) > 1.0,
      f'translucent glass mid-evolution evolves smoothly (diff={np.abs(im_mid - im_mosh).mean():.2f})')

# Phase 3->4: Flash-cut strobe inverts frame sharply right before dark CRT
fcut_luma = (0.2126 * im_fcut[:, :, 0] + 0.7152 * im_fcut[:, :, 1] + 0.0722 * im_fcut[:, :, 2])
check(float(fcut_luma.mean()) < 75.0 and float(np.abs(im_fcut - im_mosh).mean()) > 100.0,
      f'flash-cut strobe flips frame luminance before CRT cut (meanL={fcut_luma.mean():.1f})')

# Phase 4: Dark mode flips to lifted charcoal (<100 mean luma) with 6px scanline oscillation
dark_luma = (0.2126 * im_dark[:, :, 0] + 0.7152 * im_dark[:, :, 1] + 0.0722 * im_dark[:, :, 2])
row_prof = dark_luma[30:120, 380:460].mean(axis=1)
scan_amp = float(row_prof.max() - row_prof.min())
check(float(dark_luma.mean()) < 100.0 and scan_amp > 2.5,
      f'dark CRT mode meanL={dark_luma.mean():.1f}, scanline_row_pp={scan_amp:.2f}')

# Readback inspection sanity check
desc = readback.describe(sc_seq)
check(len(desc) >= 1 and any(r.get('name') == 'reion_seq' for r in desc),
      f'readback.describe sees reion_seq root ({len(desc)} top rows)')

print(f'SUMMARY: {len(FAIL)} failures')
sys.exit(1 if FAIL else 0)
