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

# ---------------------------------------------------------------- 5. decoupling parameters (palette, fonts, switches, curves)
print('== 5. decoupling parameters')
import re
import warnings
import bpy
import blender2dkits as _pkg
print(f'   testing package file: {_pkg.__file__}')


def luma(im):
    return 0.2126 * im[:, :, 0] + 0.7152 * im[:, :, 1] + 0.0722 * im[:, :, 2]


def objs(pattern):
    rx = re.compile(pattern)
    return sorted(o.name for o in bpy.data.objects if rx.match(o.name))


# 5a. fonts: blocked families, no "first font in the folder" fallback, strict mode
blocked = ['simsun.ttc', 'NSimSun.ttf', 'Songti.ttc', 'kaiti.ttf', 'simkai.ttf', 'STKaiti.ttf', 'FangSong.ttf',
           'NotoSerifSC-VF.ttf', 'SourceHanSerifSC-Bold.otf', 'msyh.ttc', 'simhei.ttf', 'Deng.ttf', 'STZhongsong.ttf',
           'Source Han Serif CN.otf', 'Noto Serif CJK SC.ttc']
check(all(reion._is_blocked_legacy_font(n) for n in blocked), 'font block list covers YaHei/SimHei/Deng/ST*/Song/Kai/Fangsong')
check(not any(reion._is_blocked_legacy_font(n) for n in ('NotoSansSC-VF.ttf', 'Georgia.ttf', 'consola.ttf', 'OPlusSans3-Bold.ttf')),
      'font block list leaves Noto Sans SC / Georgia / Consolas alone')
check(not any(reion._is_blocked_legacy_font(c) for cs in reion._FONT_CANDIDATES.values() for c in cs),
      'no default font candidate is a blocked font')
real = reion._FONT_CANDIDATES
reion._FONT_CANDIDATES = {r: ('No-Such-Font-xyz.ttf',) for r in real}
try:
    # no candidate installed: fall back to the first non-blocked font that has the role's glyphs, and say which
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        fb_fonts = reion.resolve_reion_fonts()
    msgs = ' '.join(str(w.message) for w in wl)
    fb_ok = all(v is not None and not reion._is_blocked_legacy_font(v) and os.path.isfile(v) for v in fb_fonts.values())
    check(fb_ok and reion._font_has_glyphs(fb_fonts['editorial'], '中文') and reion._font_has_glyphs(fb_fonts['acid'], 'Aa0')
          and all(v in msgs for v in fb_fonts.values()),
          f'no candidate installed -> first non-blocked font with the glyphs + warning naming it ({fb_fonts})')
    # a folder with nothing usable: None + warning
    import tempfile
    real_dirs = text._font_dirs
    with tempfile.TemporaryDirectory() as empty_dir:
        text._font_dirs = lambda: [empty_dir]
        try:
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter('always')
                none_fonts = reion.resolve_reion_fonts()
        finally:
            text._font_dirs = real_dirs
    check(all(v is None for v in none_fonts.values()) and any('no usable font' in str(w.message) for w in wl),
          f'nothing usable anywhere -> None + warning ({none_fonts})')
    try:
        reion.resolve_reion_fonts(strict_fonts=True)
        check(False, 'strict_fonts=True raises when no font resolves')
    except FileNotFoundError as e:
        check('editorial' in str(e), 'strict_fonts=True raises FileNotFoundError naming the role')
finally:
    reion._FONT_CANDIDATES = real
try:
    reion.resolve_reion_fonts(editorial_font='No-Such-Font-xyz.ttf', strict_fonts=True)
    check(False, 'strict_fonts=True raises on a missing explicit font')
except FileNotFoundError:
    check(True, 'strict_fonts=True raises on a missing explicit font')
try:
    text.resolve_font('simsun.ttc')
    have_simsun = True
except FileNotFoundError:
    have_simsun = False
if have_simsun:
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        reion.resolve_reion_fonts(editorial_font='simsun.ttc')
    check(any('blocked display font' in str(w.message) for w in wl), 'explicit SimSun override warns')
else:
    print('SKIP explicit SimSun warning (simsun.ttc not installed)')

# 5b. derive_palette
dp = reion.derive_palette('#ECECE9', '#1F242F')
worst = max(abs(int(dp[k][i:i + 2], 16) - int(reion.REION_LIGHT[k][i:i + 2], 16)) for k in reion.REION_LIGHT for i in (1, 3, 5))
check(set(dp) == set(reion.REION_LIGHT) and worst <= 14,
      f'derive_palette(paper, ink) reproduces REION_LIGHT (worst channel diff {worst})')
check(reion.derive_palette('#87CEEB', '#103060', overrides={'grid': '#FFFFFF'})['grid'] == '#FFFFFF', 'derive_palette overrides')

# 5c. dark_effects: invert mode, levels / grain / scanlines dicts
ids_rgb = [e.id for e in reion.dark_effects()]
ids_luma = [e.id for e in reion.dark_effects(invert='luma')]
ids_none = [e.id for e in reion.dark_effects(invert=None)]
check(ids_rgb == ['invert', 'levels', 'scanlines', 'film_grain'], f'dark_effects default stack unchanged ({ids_rgb})')
check(ids_luma == ['invert', 'hue_rotate', 'levels', 'scanlines', 'film_grain'] and ids_none == ['levels', 'scanlines', 'film_grain'],
      f'dark_effects invert=luma / None stacks ({ids_luma}, {ids_none})')
d_ov = {e.id: e.params for e in reion.dark_effects(levels={'out_black': 0.5}, grain={'size': 3.0, 'saturation': 1.0},
                                                    scanlines={'angle': 90.0}, grain_intensity=0.2, seed=4)}
check(d_ov['levels']['out_black'] == 0.5 and d_ov['levels']['in_white'] == 0.92 and d_ov['film_grain']['size'] == 3.0
      and d_ov['film_grain']['saturation'] == 1.0 and d_ov['film_grain']['intensity'] == 0.2 and d_ov['film_grain']['seed'] == 4
      and d_ov['scanlines']['angle'] == 90.0 and d_ov['scanlines']['period_px'] == 6.0,
      'dark_effects levels / grain / scanlines dicts merge over the defaults')
try:
    reion.dark_effects(invert='negative')
    check(False, 'dark_effects rejects an unknown invert mode')
except ValueError:
    check(True, 'dark_effects rejects an unknown invert mode')

sc_dk = core.new_scene('reion_dark_modes', 1, 3, width=64, height=36)
for nm, col, kw in (('rgb', '#4070C8', {'invert': 'rgb'}), ('luma', '#4070C8', {'invert': 'luma'}),
                    ('none', '#4070C8', {'invert': None}), ('lv_a', '#000000', {'invert': None}),
                    ('lv_b', '#000000', {'invert': None, 'levels': {'out_black': 0.5}})):
    core.group(f'dk_{nm}', [core.color_layer(f'dk_{nm}_c', (0, 0, 64, 36), col, z=0)], z={'rgb': 1, 'luma': 2, 'none': 3, 'lv_a': 4, 'lv_b': 5}[nm],
               effects=reion.dark_effects(depth=0.0, grain_intensity=0.0, **kw))
dk_px = {}
for nm, z in (('rgb', 1), ('luma', 2), ('none', 3), ('lv_a', 4), ('lv_b', 5)):
    for o in bpy.data.objects:
        if o.get('k2d_z') is not None and o.name.startswith('dk_') and not o.name.endswith('_c'):
            core.show(o, [1] if o.name == f'dk_{nm}' else [])
    dk_px[nm] = core.pixels(core.render(sc_dk, [1], str(OUT / f'dark_{nm}'))[0])[18, 32].astype(float)
check(dk_px['rgb'][0] > dk_px['rgb'][2] + 30, f'dark_effects invert=rgb turns blue into its complement (rgb={dk_px["rgb"].round(0)})')
check(dk_px['luma'][2] > dk_px['luma'][0] + 10 and luma(dk_px['luma'][None, None])[0, 0] > luma(dk_px['none'][None, None])[0, 0] + 10,
      f'dark_effects invert=luma keeps the blue hue and flips brightness (luma={dk_px["luma"].round(0)}, none={dk_px["none"].round(0)})')
check(abs(dk_px['lv_a'][0] - 0.11 * 255) < 4 and abs(dk_px['lv_b'][0] - 0.5 * 255) < 4,
      f'dark_effects levels dict lifts the black floor ({dk_px["lv_a"][0]:.1f} -> {dk_px["lv_b"][0]:.1f})')

# 5d. nebula: seed, paper_color (opaque), mode
n1 = reion._synth_nebula_rgba(96, 96, seed=1)
n1b = reion._synth_nebula_rgba(96, 96, seed=1)
n2 = reion._synth_nebula_rgba(96, 96, seed=2)
check(np.array_equal(n1, n1b) and float(np.abs(n1.astype(int) - n2.astype(int)).mean()) > 1.0, 'nebula seed changes the plate, same seed repeats')
no = reion._synth_nebula_rgba(96, 96, seed=1, paper_color='#87CEEB', opaque=True)
check(int(no[..., 3].min()) == 255 and tuple(int(v) for v in no[0, 0, :3]) == (135, 206, 235),
      f'nebula opaque=True bakes onto paper_color (alpha min {int(no[..., 3].min())}, corner {tuple(int(v) for v in no[0, 0, :3])})')
check(int(n1[..., 3].min()) == 0 and int(n1[0, 0, 3]) == 0, 'nebula default stays transparent (paper_color ignored)')


def render_star(tag, **kw):
    scn = core.new_scene(f'reion_star_{tag}', 1, 2, width=160, height=100)
    core.color_layer(f'st_{tag}_bg', (0, 0, 160, 100), '#FFFFFF', z=0)
    reion.acid_star_layer(f'st_{tag}', (80, 50), size=40, tangent_crosshair=True, reveal=1.0, z=5, **kw)
    return core.pixels(core.render(scn, [1], str(OUT / f'star_{tag}'))[0])


st_a, st_b = render_star('a'), render_star('b', crosshair_opacity=0.9)
# the 45-degree tangent arm reaches 40*0.5*1.65 = 33 px; sample on it at 28 px out (outside the star body)
tan_a, tan_b = float(st_a[50 + 20, 80 + 20].mean()), float(st_b[50 + 20, 80 + 20].mean())
check(tan_b < tan_a - 40.0, f'acid_star crosshair_opacity darkens the tangent line (default {tan_a:.0f}, 0.9 -> {tan_b:.0f})')

from blender2dkits import anim as _anim


def curves_of_obj(name, skip=()):
    """Every stored segment curve (as the lists / names the anim store keeps) on the object, its children and their materials."""
    o = bpy.data.objects[name]
    ids = []
    for ob in [o] + list(o.children_recursive):
        ids.append(ob)
        for m in (getattr(ob.data, 'materials', None) or []):
            if m is not None and m.node_tree is not None:
                ids.append(m.node_tree)
    out = []
    for idb in ids:
        for path, d in json.loads(idb.get('k2d_anim_curves', '{}')).items():
            if not any(sk in path for sk in skip):
                out.extend(d.values())
    return out


def _same(v, name):
    if v == name:
        return True
    try:
        ref = list(_anim.parse_curve(name))
    except Exception:
        return False
    return isinstance(v, (list, tuple)) and len(v) == len(ref) and bool(np.allclose(v, ref, atol=1e-4))


def has_curve(vals, name):
    return any(_same(v, name) for v in vals)


# 5e. sequence switches (small, light scenes)
def make_seq(tag, **kw):
    scn = core.new_scene(f'reion_{tag}', 1, 90, width=320, height=180, fps=30)
    seq_ = reion.reion_motion_sequence(tag, frame_size=(320, 180), duration_scale=0.3, engine=eng, **kw)
    b_ = json.loads(seq_.obj['k2d_source'])['params']['beats']
    scn.frame_end = b_['end']
    return scn, seq_, b_


def med(im):
    return np.median(im.reshape(-1, 3), axis=0)


clean = dict(enable_mosh=False, enable_spike=False, enable_dark=False)
sky = reion.derive_palette('#87CEEB', '#103060')
sc_a, seq_a, b_a = make_seq('pal', palette=sky, **clean)
f_l = b_a['flash_in'] - 2
im_a = core.pixels(core.render(sc_a, [b_a['chapter_start'] + 4, f_l], str(OUT / 'pal'))[1])
check(float(np.abs(med(im_a) - np.array([135, 206, 235])).max()) <= 8.0,
      f'palette= re-colours the paper (median rgb {med(im_a).round(0)} vs sky 135,206,235)')
check(objs(r'^pal_(mosh|spike|dark)_adj$') == [], 'enable_mosh/spike/dark=False builds no adjustment layers')

sc_b, seq_b, b_b = make_seq('nopaper', include_paper=False, **clean)
core.color_layer('under_red', (0, 0, 320, 180), '#FF0000', z=0)
f_c = b_b['chapter_start'] + 4
im_b = core.pixels(core.render(sc_b, [f_c, b_b['flash_in'] - 2], str(OUT / 'nopaper'))[0])
im_b2 = core.pixels(core.render(sc_b, [b_b['flash_in'] - 2], str(OUT / 'nopaper2'))[0])
check(objs(r'^nopaper_paper$') == [] and objs(r'^nopaper_chapter_bg$') == [],
      'include_paper=False leaves out the sequence paper and the chapter card plate')
red_ok = lambda m: m[0] >= 235 and m[1] <= 40 and m[2] <= 40       # poster halo / grid lighten the median a little
check(red_ok(med(im_b)) and red_ok(med(im_b2)),
      f'include_paper=False lets the picture under it show (median {med(im_b).round(0)}, {med(im_b2).round(0)})')

sc_c, seq_c, b_c = make_seq('dflt')
check(len(objs(r'^dflt_(mosh|spike|dark)_adj$')) == 3 and len(objs(r'^dflt_star\d+$')) == 7 and len(objs(r'^dflt_petal_\w+$')) == 4
      and len(objs(r'^dflt_cv_box\d+$')) == 9 and objs(r'^dflt_terminal$') != [],
      'defaults still build 3 adjustment layers, 7 stars, 4 petals, 9 callouts and the terminal line')
check(json.loads(seq_c.obj['k2d_source'])['params']['nebula_seed'] == 42, 'default nebula_seed is 42')
dflt_grid_curve = next(iter(json.loads(bpy.data.objects['dflt_grid']['k2d_anim_curves']).values())).get(str(b_c['grid']))
dflt_fade_curves = curves_of_obj('dflt_chapter')

sc_d, seq_d, b_d = make_seq('cust', star_specs=[((100, 90), 30.0, 0.0), ((200, 90), 20.0, 10.0)], star_color='#FF0000',
                            petal_specs=[('one', (160, 40), 30.0, None, 0.0, 0.5, 'normal')],
                            callouts=[{'rect': (0.1, 0.1, 0.1, 0.1), 'label': 'X', 'corner': 'top-left'}],
                            terminal_text='', nebula_seed=7, grid_cols=3, grid_rows=2, **clean)
check(len(objs(r'^cust_star\d+$')) == 2 and len(objs(r'^cust_petal_\w+$')) == 1 and len(objs(r'^cust_cv_box\d+$')) == 1
      and objs(r'^cust_terminal$') == [], 'star_specs / petal_specs / callouts / terminal_text replace the layout')
check(json.loads(seq_d.obj['k2d_source'])['params']['nebula_seed'] == 7, 'nebula_seed is passed on and recorded')
sc_e, seq_e, b_e = make_seq('none', star_specs=[], petal_specs=[], callouts=[], terminal_text='custom prompt_', **clean)
check(objs(r'^none_star\d+$') == [] and objs(r'^none_petal_\w+$') == [] and objs(r'^none_cv') == [] and objs(r'^none_terminal$') != [],
      'empty star_specs / petal_specs / callouts leave them out; terminal_text is custom')

# full-frame effect scope
sc_f, seq_f, b_f = make_seq('scope', fx_scope=('nebula',), enable_mosh=False, enable_spike=False)
f_dk = b_f['dark_settled'] + 3
im_f = core.pixels(core.render(sc_f, [f_dk], str(OUT / 'scope'))[0])
check(float(luma(im_f).mean()) > 150.0 and objs(r'^scope_fx_scope$') != [] and objs(r'^scope_dark_adj$') != [],
      f'fx_scope=("nebula",) keeps the paper out of the dark invert (meanL={luma(im_f).mean():.1f})')
sc_g, seq_g, b_g = make_seq('nodark', enable_dark=False)
im_g = core.pixels(core.render(sc_g, [b_g['dark_settled'] + 3], str(OUT / 'nodark'))[0])
check(float(luma(im_g).mean()) > 150.0 and objs(r'^nodark_dark_adj$') == [] and objs(r'^nodark_mosh_adj$') != [],
      f'enable_dark=False stays light after the cut (meanL={luma(im_g).mean():.1f})')
try:
    make_seq('badscope', fx_scope=('sky',))
    check(False, 'fx_scope rejects unknown groups')
except ValueError:
    check(True, 'fx_scope rejects unknown groups')

# curves
def seg_curve(obj_name, frame):
    o = bpy.data.objects[obj_name]
    return next(iter(json.loads(o['k2d_anim_curves']).values())).get(str(frame))


check(_same(dflt_grid_curve, 'ease-out') and has_curve(dflt_fade_curves, 'linear') and not has_curve(dflt_fade_curves, 'ease-in'), f'default grid reveal curve is ease-out ({dflt_grid_curve})')
sc_h, seq_h, b_h = make_seq('crv', curve_in='ease-in-cubic', curve_fade='ease-in', **clean)
check(_same(seg_curve('crv_grid', b_h['grid']), 'ease-in-cubic'), f'curve_in reaches the grid reveal ({seg_curve("crv_grid", b_h["grid"])})')
check(has_curve(curves_of_obj('crv_chapter'), 'ease-in') and has_curve(curves_of_obj('crv_nebula'), 'ease-in'),
      'curve_fade reaches the chapter card and nebula fades')
sc_i, seq_i, b_i = make_seq('crvm', curve_mosh='ease-out-cubic', enable_spike=False, enable_dark=False)
mo = bpy.data.objects['crvm_mosh_adj']
mosh_all = curves_of_obj('crvm_mosh_adj')
check(has_curve(mosh_all, 'ease-out-cubic') and not has_curve(curves_of_obj('crvm_mosh_adj', skip=('evolution',)), 'ease-in-out'),
      'curve_mosh reaches the photomosh progression keys')
sc_j = core.new_scene('reion_chapter_params', 1, 40, width=320, height=180)
cc = reion.editorial_chapter_card('cc', '章节', 'Chapter', rect=(0, 0, 320, 180), en_blend='screen', barcode_seeds=(3, 4),
                                  watermark_scale=0.4, curve_in='ease-in', curve_fade='ease-out', include_bg=False, engine=eng)
src = json.loads(cc.obj['k2d_source'])['params']
cc_curves = (curves_of_obj('cc_bc_left'), curves_of_obj('cc'))
check(has_curve(cc_curves[0], 'ease-in') and has_curve(cc_curves[1], 'ease-out'), f'chapter card curve_in / curve_fade ({cc_curves})')
check(bpy.data.objects['cc_en']['k2d_blend'] == 'screen' and src['barcode_seeds'] == [3, 4] and src['include_bg'] is False
      and objs(r'^cc_bg$') == [], 'editorial_chapter_card en_blend / barcode_seeds / include_bg')
base_card = reion.editorial_chapter_card('cd', '章节', 'Chapter', rect=(0, 0, 320, 180), include_bg=False, engine=eng)
check(bpy.data.objects['cd_en']['k2d_blend'] == 'difference', 'editorial_chapter_card en_blend defaults to difference')
sc_k = core.new_scene('reion_chapter_px', 1, 40, width=320, height=180)
core.color_layer('cpx_bg', (0, 0, 320, 180), '#FFFFFF', z=0)
reion.editorial_chapter_card('cpx', 'AB', 'CD', rect=(0, 0, 320, 180), include_bg=False, dissolve_frames=2, hold_frames=20,
                             watermark='W', engine=eng, z=5)
px_a = core.pixels(core.render(sc_k, [8], str(OUT / 'cpx_a'))[0])
sc_k2 = core.new_scene('reion_chapter_px2', 1, 40, width=320, height=180)
core.color_layer('cpx_bg', (0, 0, 320, 180), '#FFFFFF', z=0)
reion.editorial_chapter_card('cpx', 'AB', 'CD', rect=(0, 0, 320, 180), include_bg=False, dissolve_frames=2, hold_frames=20,
                             watermark='W', engine=eng, z=5, barcode_seeds=(1234, 4321), watermark_scale=0.5)
px_b = core.pixels(core.render(sc_k2, [8], str(OUT / 'cpx_b'))[0])
check(float(np.abs(px_a - px_b).mean()) > 0.05, f'chapter card barcode_seeds / watermark_scale change the pixels (mean diff {np.abs(px_a - px_b).mean():.3f})')

# flash / transition curves
sc_l = core.new_scene('reion_flash_curve', 1, 20, width=64, height=36)
core.color_layer('fc_bg', (0, 0, 64, 36), '#FFFFFF', z=0)
h_fc = reion.ionization_flash(None, frame=5, duration=9, curve_in='ease-in-cubic', curve_out='linear')
adj_o = [o for o in bpy.data.objects if o.name.startswith('ionization_flash')][0]
fc_vals = curves_of_obj(adj_o.name)
check(has_curve(fc_vals, 'ease-in-cubic') and has_curve(fc_vals, 'linear') and not has_curve(fc_vals, 'ease-in-out'),
      'ionization_flash curve_in / curve_out reach the keys')

# perimeter / code wall / callouts keyword plumbing (pixels on white)
def render_hud(tag, build):
    scn = core.new_scene(f'reion_hud_{tag}', 1, 40, width=320, height=180)
    core.color_layer(f'hud_{tag}_bg', (0, 0, 320, 180), '#FFFFFF', z=0)
    build()
    return core.pixels(core.render(scn, [36], str(OUT / f'hud_{tag}'))[0])


curves_of = curves_of_obj


tele = lambda **kw: (lambda: reion.telemetry_perimeter('tp', frame_size=(320, 180), start_frame=1, reveal_frames=6, engine=eng, **kw))
t0 = render_hud('t0', tele())
t_seed = render_hud('t1', tele(barcode_seeds=(5, 6)))
t_op = render_hud('t2', tele(text_opacity=0.3))
t_rot = render_hud('t3', tele(right_rotation=-90.0))
check(float(np.abs(t0 - t_seed).mean()) > 0.02, f'telemetry_perimeter barcode_seeds change the strips ({np.abs(t0 - t_seed).mean():.3f})')
check(float(t_op.mean()) > float(t0.mean()) + 0.05, f'telemetry_perimeter text_opacity lightens the text ({t0.mean():.2f} -> {t_op.mean():.2f})')
check(float(np.abs(t0 - t_rot).mean()) > 0.02, f'telemetry_perimeter right_rotation turns the right-hand line ({np.abs(t0 - t_rot).mean():.3f})')
t_txt = render_hud('t4', tele(top_status='ZZZZZZZZ', right_status='YYYYYYYY', bottom_status='XXXXXXXX'))
check(float(np.abs(t0 - t_txt).mean()) > 0.02, 'telemetry_perimeter status strings are replaceable')

cvb = lambda **kw: (lambda: reion.cv_callout_cluster('cv3', [{'rect': (0.2, 0.2, 0.3, 0.3), 'label': '', 'corner': 'top-left'}],
                                                      frame_size=(320, 180), start_frame=1, trim_frames=4, engine=eng, **kw))
cv0, cv1 = render_hud('c0', cvb()), render_hud('c1', cvb(box_opacity=0.3))
edge0, edge1 = float(cv0[35:38, 96:100].min()), float(cv1[35:38, 96:100].min())
check(edge1 > edge0 + 40.0, f'cv_callout_cluster box_opacity lightens the box line ({edge0:.0f} -> {edge1:.0f})')

cwb = lambda **kw: (lambda: reion.perspective_code_wall('cw3', (0, 0, 200, 180), enter_frame=1, reveal_frames=4, engine=eng, **kw))
cw0, cw1 = render_hud('w0', cwb()), render_hud('w1', cwb(code_lines=['A = 1', 'B = 2']))
check(float(np.abs(cw0 - cw1).mean()) > 0.2 and float(cw1.mean()) > float(cw0.mean()), f'perspective_code_wall code_lines replace the snippet ({cw0.mean():.1f} vs {cw1.mean():.1f})')

sc_n = core.new_scene('reion_curve_plumbing', 1, 60, width=320, height=180)
reion.perspective_code_wall('cw4', (0, 0, 100, 180), curve_in='ease-in-cubic', engine=eng)
reion.cv_callout_cluster('cv4', [{'rect': (0.2, 0.2, 0.3, 0.3), 'label': 'L', 'corner': 'top-left'}], frame_size=(320, 180),
                         curve_in='ease-in-cubic', curve_fade='ease-in-quad', engine=eng)
reion.telemetry_perimeter('tp4', frame_size=(320, 180), curve_in='ease-in-cubic', curve_fade='ease-in-quad', engine=eng)
check(has_curve(curves_of('cw4'), 'ease-in-cubic') and not has_curve(curves_of('cw4'), 'ease-out'), 'code_wall curve_in')
check(has_curve(curves_of('cv4_box0'), 'ease-in-cubic') and has_curve(curves_of('cv4_lbl0'), 'ease-in-quad'),
      'cv_callout_cluster curve_in / curve_fade')
check(has_curve(curves_of('tp4_bc_top'), 'ease-in-cubic') and has_curve(curves_of('tp4_top'), 'ease-in-quad'),
      'telemetry_perimeter curve_in / curve_fade')

print(f'SUMMARY: {len(FAIL)} failures')
sys.exit(1 if FAIL else 0)
