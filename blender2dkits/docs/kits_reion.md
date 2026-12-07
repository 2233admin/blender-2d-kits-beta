# blender2dkits.kits.reion

Internationalist modular grid and acid-editorial cosmology motion kit (`plugin id: 'reion'`).

Rather than hardcoding one monolithic template, `kits.reion` decomposes the multi-phase motion look into independent, composable building blocks backed by `blender2dkits.layout`, `blender2dkits.shape`, `blender2dkits.text`, `blender2dkits.stylefx` (`fx.photomosh`, `fx.ionization`, `fx.scanlines`), and the `blender2dkits.plugins` persistence contract (`k2d_plugins`, `k2d_plugin = 'reion@0.1.0'`).

```python
from blender2dkits import core, kits
from blender2dkits.kits import reion

kits.load_kit('reion')
sc = core.new_scene('reion_demo', 1, 90, 1280, 720, fps=30)
seq = reion.reion_motion_sequence('reion_seq', frame_size=(1280, 720), duration_scale=0.6)
core.render(sc, [1, 10, 36, 61, 78], 'out')
```

---

## Design Tokens, Font Probing & Timing

- **`DISSOLVE_FRAMES = 13`**: ~0.43 s linear cross-dissolve / fade window at 30 fps.
- **`MATRIX_STEP_FRAMES = 8`**: stepped dot-matrix reveal beat.
- **`HOLD_FRAMES = 45`**: 1.5 s editorial beat hold.
- **`REION_LIGHT`**: warm archive paper (`#ECECE9`), title halo (`#F1F1F1`), deep slate-ink (`#1F242F`), difference-ink (`#EFEFEC`), chapter watermark (`#DDDDDD`), muted grid (`#AEAEAB` / `#D5D5D3`), nebula core/mid (`#332F2F` / `#959392`), translucent petal light (`#E0DEDC`).
- **`REION_DARK`**: lifted charcoal CRT plate (`#2F2F2F`), white HUD ink (`#FFFFFF`), `scanline_period = 6.0` px, `scanline_depth = 0.24`, `grain_intensity = 0.85`.
- **`REION_MOSH`**: optical-glass `fx.photomosh` defaults (`intensity=1.0`, `chroma_shift=13.0` px, `glass_translucent=0.72`, `relief=1.2`, `wobble=4.0` px, `scan_shear=4.5` px, `smear=0.60`, `ghost_mix=0.32`) plus cyan/amber color tokens (`#77A0C6` / `#056DEE`, `#DDA976` / `#F97219`).
- **Font Probing (`resolve_reion_fonts`)**: `kits.reion` bundles **no** font files. `resolve_reion_fonts(editorial_font=None, acid_font=None, mono_font=None)` probes installed system/user fonts on Windows, macOS, and Linux for `'editorial'`, `'acid'`, and `'mono'` roles while filtering legacy OS fallback fonts and falling back to `text.any_font()`.

---

## Difference Bilingual Chapter Card (editorial_chapter_card)

**Use case**: Editorial section title cards over warm paper (`#ECECE9`) combining a subtle stacked watermark, vertical/horizontal barcode wipes, and an overlapping bilingual display lockup whose secondary serif strokes invert across primary heavy ink via `blend='difference'`.

```python
editorial_chapter_card(
    name, cn_title, en_title, *, watermark='EPOCH // 01', rect=(0, 0, 1920, 1080),
    palette=None, cn_font=None, en_font=None, mono_font=None, engine='auto',
    enter_frame=1, hold_frames=45, dissolve_frames=13, z=10, include_bg=True, collection=None,
)
```

| Parameter | Unit / Domain | Physical & Visual Role |
|---|---|---|
| `watermark` | `str` (`\n` lines) | Right-aligned stacked chapter marker at low-contrast `palette['watermark']` (`#DDDDDD`). |
| `dissolve_frames` | frames (`int`) | Linear group opacity ramp-in `[enter_frame, enter_frame + dissolve_frames]` and fade-out tail. |
| `include_bg` | `bool` | Keeps internal `#ECECE9` paper plate so `blend='difference'` on `en_title` blends deterministically even if mounted standalone. |

**Boundaries & limits**: With `include_bg=True` and no persistent base plate underneath, frame `enter_frame` starts at opacity `0.0` (renders transparent/black unless a paper layer sits below it); inside `reion_motion_sequence`, a `z=0` paper plate stays continuously visible from frame 1 so the chapter card dissolves onto warm paper without black opening frames.

```python
from blender2dkits import core, kits
from blender2dkits.kits import reion

kits.load_kit('reion')
sc = core.new_scene('chapter_only', 1, 30, 1280, 720, fps=30)
core.color_layer('paper', (0, 0, 1280, 720), reion.REION_LIGHT['paper'], z=0)
reion.editorial_chapter_card(
    'chap', '制作流程', 'Design Process', watermark='COSMIC\nEPOCH\n01',
    rect=(0, 0, 1280, 720), enter_frame=1, hold_frames=16, dissolve_frames=4, z=10,
)
core.render(sc, [1, 10, 24], 'out_chap')
```

---

## Perspective Fade Code Wall (perspective_code_wall)

**Use case**: Atmospheric monospace scientific source code backdrop receding slightly into 3D perspective on the left margin (`fx.corner_pin`), progressively fading out rightward before colliding with central display typography.

```python
perspective_code_wall(
    name, rect, *, code_lines=None, palette=None, mono_font=None, engine='auto',
    size_px=None, tilt_x=0.14, tilt_y=0.07, fade_right=0.92, enter_frame=1,
    reveal_frames=16, z=3, opacity=0.82, collection=None,
)
```

| Parameter | Unit / Domain | Physical & Visual Role |
|---|---|---|
| `tilt_x`, `tilt_y` | fraction of `w`, `h` | Y-axis perspective trapezoid squeeze (`upper_right` / `lower_right` inset and vertical pinch via `fx.corner_pin`). |
| `fade_right` | `0..1` | Horizontal `mask.gradient` cutoff position across `rect` width (`8%` start to `fade_right * w` zero alpha). |
| `reveal_frames` | frames (`int`) | Character-by-character typing duration via `text.type_on` (raster engine); mask attaches after `type_on` to keep `Opacity` socket wiring intact. |

**Boundaries & limits**: In `native` text mode (hosts lacking rasterizer dependencies), `type_on` is skipped and the wall reveals via group opacity; when no monospace font is found on the host, renders 24 staggered geometric proxy bars.

```python
from blender2dkits import core, kits
from blender2dkits.kits import reion

kits.load_kit('reion')
sc = core.new_scene('code_wall_only', 1, 24, 1280, 720, fps=30)
core.color_layer('paper', (0, 0, 1280, 720), reion.REION_LIGHT['paper'], z=0)
reion.perspective_code_wall(
    'cw', (0, 0, 620, 720), tilt_x=0.14, tilt_y=0.07,
    fade_right=0.90, enter_frame=1, reveal_frames=14, z=4,
)
core.render(sc, [1, 16], 'out_code')
```

---

## Modular Grid, Telemetry & Staggered Callouts

**Use case**: Clean Swiss modular grid lines (`layout.grid_layer` with `fade_x`), detection callout frames (`cv_callout_cluster`), and perimeter status strips + dual-axis barcodes (`telemetry_perimeter`).

```python
cv_callout_cluster(
    name, specs, *, frame_size=(1920, 1080), palette=None, mono_font=None,
    engine='auto', start_frame=1, stagger_every=3, trim_frames=8,
    line_width=1.25, z=15, collection=None,
)
telemetry_perimeter(
    name, *, frame_size=(1920, 1080), palette=None, mono_font=None,
    engine='auto', start_frame=1, reveal_frames=12,
    top_status=..., right_status=..., bottom_status=..., z=20, collection=None,
)
```

- **Normalized callout coordinates**: each item in `specs` accepts `{'rect': (x, y, w, h), 'label': str, 'corner': ...}`. Values `<= 1.05` scale automatically by `frame_size`.
- **Stagger & reveal**: each box draws in via `layout.key_reveal` with `stagger_every` spacing while its corner-anchored monospace label fades up independently.
- **Line-weight discipline**: keeping `grid_layer(..., line_width=1.4)` with `#AEAEAB` ink ensures subsequent compositor `fx.photomosh` / `fx.ionization` passes distinguish thin reference grids from thick display typography and leave grid lines unblackened.

```python
from blender2dkits import core, kits, layout
from blender2dkits.kits import reion

kits.load_kit('reion')
sc = core.new_scene('grid_hud_only', 1, 24, 1280, 720, fps=30)
core.color_layer('paper', (0, 0, 1280, 720), reion.REION_LIGHT['paper'], z=0)
layout.grid_layer('grid', (0, 0, 1280, 720), cols=7, rows=4, style='lines',
                  color=reion.REION_LIGHT['grid'], line_width=1.4, fade_x=(0.15, 1.0), z=2)
reion.cv_callout_cluster('cv', reion.DEFAULT_CALLOUTS, frame_size=(1280, 720), start_frame=2, z=8)
reion.telemetry_perimeter('peri', frame_size=(1280, 720), start_frame=4, z=12)
core.render(sc, [18], 'out_hud')
```

---

## Acid Geometry & Procedural Nebula

**Use case**: Sharp vector geometry (`acid_star_layer`, `petal_cross_layer`) paired with zero-asset procedural astronomy cloud textures (`nebula_plate_layer`) for light-on-dark or ink-on-paper scientific plates.

```python
acid_star_layer(name, center, size=90.0, *, concavity=0.22, rotation=0.0, color='#1F242F',
                tangent_crosshair=True, crosshair_scale=1.65, crosshair_width=1.2,
                crosshair_color=None, reveal=1.0, z=10, opacity=1.0, blend='normal', ...)
petal_cross_layer(name, center, size=100.0, *, petal_aspect=0.18, gap_ratio=0.14,
                  core_spikes=8, core_ratio=0.22, rotation=45.0, color='#1F242F', ...)
nebula_plate_layer(name, rect, *, seed=42, mode='negative', contrast=1.35, particle_density=1.0,
                   paper_color='#ECECE9', ink_color='#332F2F', core_tint='#585453', falloff=1.3,
                   resolution=(720, 720), z=2, opacity=1.0, blend='normal', ...)
```

- **Pure-NumPy fBM Nebula**: `_synth_nebula_rgba` builds multi-octave domain-warped fBM + ridged filaments + multi-scale starfield discs in pure NumPy (no Pillow dependency inside Blender) with sinusoidal edge feathering to prevent rectangular card seams. `mode='negative'` paints silver-halide ink over transparent alpha; `mode='positive'` emits cool-cyan to pure-white plasma.
- **Rigged construction crosshairs**: `acid_star_layer` sets `anim.rig(star, anchor=center)` and draws two 45-degree tangent lines whose `trim` animates cleanly via `shape.key_trim`.

**Boundaries & limits**: `nebula_plate_layer` bakes a static procedural RGBA array at construction (`resolution=(720, 720)` default) rather than animating internal turbulence per frame.

```python
from blender2dkits import anim, core, kits
from blender2dkits.kits import reion

kits.load_kit('reion')
sc = core.new_scene('acid_nebula_only', 1, 20, 1280, 720, fps=30)
core.color_layer('paper', (0, 0, 1280, 720), reion.REION_LIGHT['paper'], z=0)
reion.nebula_plate_layer('neb', (520, 40, 680, 640), seed=42, mode='negative', z=2)
reion.acid_star_layer('star', (360, 260), size=120.0, tangent_crosshair=True, z=6)
pet = reion.petal_cross_layer('pet', (860, 360), size=110.0, rotation=18.0, color='#E0DEDC', z=8)
anim.key_rotation(pet, 18.0, 1, curve='linear'); anim.key_rotation(pet, 63.0, 20)
core.render(sc, [1, 20], 'out_acid')
```

---

## Glass-Relief Prism & Directional Smear (mosh_effects / fx.photomosh)

**Use case**: Translucent refractive crystal typography, wide warm-amber / cool-cyan rainbow dispersion, directional horizontal color streaks, diagonal double-echo ghosting on terminal text, and organic liquid/scanline distortion over light archive layouts (`REION_LIGHT`) without blackening hairline grids or turning large dark nebula regions into flat white cutouts.

```python
mosh_effects(*, intensity=None, chroma_shift=None, glass_translucent=None,
             relief=None, wobble=None, scan_shear=None, smear=None,
             ghost_mix=None, seed=1, evolution=0.0, mix=1.0)
```

| Parameter | Default (`REION_MOSH`) | Optical Mechanism |
|---|---|---|
| `glass_translucent` | `0.72` (`0..1`) | Refractive crystal interior gated by multi-scale stroke detection (`_stroke_scale_mask`: bold isolated strokes refract semi-transparently; thin 1 px grids and wide smooth dark clouds remain unhollowed). |
| `chroma_shift` | `13.0` px | Wide 3-band warm-amber (`#F97219` / `#DDA976`) left and cool-cyan (`#056DEE` / `#77A0C6`) right rainbow dispersion offset. |
| `relief` | `1.2` (`0..4`) | Extend-safe translated gradient bevel shadow & specular rim (no `CompositorNodeBlur` border darkening). |
| `wobble`, `scan_shear` | `4.0`, `4.5` px | Smooth liquid sine/noise ripple plus intermittent 3 px horizontal scanline crack displacement driven by `evolution`. |
| `smear`, `ghost_mix` | `0.60`, `0.32` | Anisotropic 1D horizontal cyan/amber streak smear (`smear`) and upper-left offset chromatic ghost copy (`ghost_mix`). |

**Why `fx.photomosh` differs from `fx.ionization`**: `fx.photomosh` preserves nebula tonal smoke gradients and renders semi-transparent refractive glass interiors suited to sustained editorial study (28–32 frames at 0.6x scale), whereas `fx.ionization` delivers a sharper, opaque/high-contrast hollow + optional full-frame `flash_invert` strobe built strictly for 1–4 frame kinetic cut spikes.

```python
from blender2dkits import core, fx, kits
from blender2dkits.kits import reion

kits.load_kit('reion')
sc = core.new_scene('photomosh_only', 1, 24, 1280, 720, fps=30)
base = core.group('plate', [
    core.color_layer('bg', (0, 0, 1280, 720), reion.REION_LIGHT['paper'], z=0),
    reion.nebula_plate_layer('neb', (580, 60, 620, 600), seed=42, mode='negative', z=2),
    reion.acid_star_layer('st', (420, 320), size=110.0, color=reion.REION_LIGHT['ink'], z=4),
], z=1, effects=reion.mosh_effects(seed=5, evolution=30.0))
fx.of(base)[0].key('evolution', 0.0, 1, curve='linear'); fx.of(base)[0].key('evolution', 120.0, 24)
core.render(sc, [1, 12, 24], 'out_mosh')
```

---

## Ionization Flash & Flash-Cut Transitions (ionization_flash / ionization_transition)

**Use case**: Kinetic flash bursts and hard-cut scene transitions. Ionization reads strongest as an **optical strobe cut**: a crisp 1–2 frame `fx.ionization` flash-invert spike bridging into (or out of) an **extended (+50% longer) translucent `fx.photomosh` glass-refraction tail**.

```python
ionization_flash(
    target, frame, *, duration=9, peak_intensity=1.35, chroma_shift=13.0,
    glass_translucent=0.78, relief=1.2, wobble=4.2, scan_shear=5.0,
    smear=0.60, ghost_mix=0.32, invert_peak=False, seed=3,
    evolution_step=150.0, z=None, parent=None, name=None,
)
ionization_transition(
    scene_a, scene_b, frame, *, duration=15, cut_at=0.45, peak_intensity=1.40,
    chroma_shift=13.5, glass_translucent=0.78, incoming_glass=None,
    relief=1.25, wobble=4.5, scan_shear=5.5, smear=0.62, ghost_mix=0.35,
    invert_peak=True, seed=7, evolution_step=180.0, clip_visibility=True,
)
```

- **Why the +50% translucent window**: Extending defaults from `6`/`10` to `9`/`15` frames puts ~75–85% of the transition inside smooth, readable translucent glass refraction (`fx.photomosh`) while confining `fx.ionization` `flash_invert=1.0` strictly to `1–2` boundary frames (with `hollow=0.0` during invert so paper flips black while strokes flash glowing white instead of canceling).
- **Exact clean restoration**: Outside `[frame, frame + duration)`, `mix` cuts hard to `0.0`, producing `0.00` pixel error against clean pre/post frames. `ionization_transition` applies `core.visible(..., children='intersect')` so nested stagger animations inside `scene_a` and `scene_b` remain intact.
- **Dark-backdrop cuts**: When transitioning into dark scenes (`#2F2F2F`), pass `incoming_glass=0.0` (or low value) so dark backgrounds stay deep across the chromatic decay tail while incoming typography shimmers cleanly.

```python
from blender2dkits import core, kits
from blender2dkits.kits import reion

kits.load_kit('reion')
sc = core.new_scene('flash_cut_only', 1, 24, 1280, 720, fps=30)
shot_a = core.group('a', [
    core.color_layer('abg', (0, 0, 1280, 720), reion.REION_LIGHT['paper'], z=0),
    reion.acid_star_layer('ast', (640, 360), size=140.0, color=reion.REION_LIGHT['ink'], z=2),
], z=1)
shot_b = core.group('b', [
    core.color_layer('bbg', (0, 0, 1280, 720), reion.REION_DARK['paper'], z=0),
    reion.acid_star_layer('bst', (640, 360), size=140.0, color=reion.REION_DARK['ink'], z=2),
], z=2)
reion.ionization_transition(shot_a, shot_b, frame=4, duration=15, incoming_glass=0.0, invert_peak=True)
core.render(sc, [2, 10, 11, 14, 19], 'out_cut')
```

---

## Charcoal CRT Scanlines Mode (dark_effects)

**Use case**: Inverting a light-mode archival layout into a lifted charcoal film plate (`#2F2F2F`, never clipped `#000000`) with calibrated 6 px CRT horizontal scanlines and animated monochrome film grain.

```python
dark_effects(*, period_px=None, depth=None, grain_intensity=None, seed=7)
```

- **Pipeline**: `fx.invert(1.0)` -> `fx.levels(in_black=0.0, in_white=0.92, gamma=1.06, out_black=0.11, out_white=1.0)` -> `fx.scanlines(period_px=6.0, depth=0.24, waveform='sine')` -> `fx.film_grain(intensity=0.85, saturation=0.0, animated=1)`.
- **Transition discipline**: In `reion_motion_sequence`, the cut from `fx.photomosh` into `dark_effects` goes through a crisp 2-frame `fx.ionization(flash_invert=1.0, hollow=0.0)` strobe instead of a slow `0..1` opacity dissolve over `fx.invert` (which produces muddy flat 50% gray at the `0.5` midpoint).

```python
from blender2dkits import core, kits
from blender2dkits.kits import reion

kits.load_kit('reion')
sc = core.new_scene('dark_crt_only', 1, 10, 1280, 720, fps=30)
core.group('crt', [
    core.color_layer('bg', (0, 0, 1280, 720), reion.REION_LIGHT['paper'], z=0),
    reion.nebula_plate_layer('neb', (520, 60, 680, 600), seed=42, mode='negative', z=2),
    reion.acid_star_layer('st', (340, 360), size=120.0, color=reion.REION_LIGHT['ink'], z=4),
], z=1, effects=reion.dark_effects(seed=9))
core.render(sc, [1], 'out_dark')
```

---

## Full Motion Sequence & Reproducibility

`reion_motion_sequence` orchestrates all techniques above on a single persistent warm-paper base (`z=0` visible from frame 1 so `F0001` never starts black), shifting temporal weight toward the **translucent glass & `fx.photomosh` centerpiece** while tightening `fx.ionization` to sharp 4-frame entry/exit cut spikes.

```python
reion_motion_sequence(
    name='reion_seq', *, frame_size=(1920, 1080), start_frame=1, duration_scale=1.0,
    cn_title='再电离', en_title='REIONIZATION', sub_title='NGC 604',
    chapter_cn='制作流程', chapter_en='Design Process', watermark='EPOCH\n01',
    editorial_font=None, acid_font=None, mono_font=None, engine='auto', collection=None,
)
```

### Phase Frame Budget (`duration_scale=0.6`, 30 fps)

| Segment | Adjustment Layer / Effect | Frame Range | Share |
|---|---|---:|---:|
| Warm-Paper Chapter + Modular Build-Up | `paper` (`z=0`) + `chap` + `poster_grp` | F0001..F0037 (37 f) | 43.5% |
| Entry Ionization Spike | `spike_adj` (`fx.ionization`, `flash_invert=0`) | F0038..F0039 (2 f) | 2.4% |
| Translucent Glass Evolution (+50% Dwell) | `mosh_adj` (`fx.photomosh`, animated `glass_translucent` & `evolution`) | F0040..F0057 (18 f) | 21.2% |
| Settled Wide-Prism Mosh Hold | `mosh_adj` (`fx.photomosh`, hold + shimmer) | F0058..F0069 (12 f) | 14.1% |
| Invert Flash-Cut Strobe | `spike_adj` (`fx.ionization`, `flash_invert=1.0, hollow=0.0`) | F0070..F0071 (2 f) | 2.4% |
| Dark CRT 6 px Scanlines | `dark_adj` (`dark_effects`) | F0072..F0085 (14 f) | 16.5% |

- **`fx.photomosh` total**: 30 / 85 frames (**35.3%**) vs **`fx.ionization` cut spikes**: 4 / 85 frames (**4.7%**).

### Reproduction & Verification

```sh
python tools/run.py tests/kits_reion/run.py
python tools/run.py skill/examples/06_reion_motion_kit.py
```

- `tests/kits_reion/run.py` (`0 failures`, `37.22 s` on Blender 5.3.0): verifies kit registry discovery, `#ECECE9` paper color accuracy, concave acid-star cutout contrast (`mean=38.0` vs `235.0`), NumPy nebula range (`std=46.36, min=48.3`), `primitives.blend` cross-process reopen pixel parity (`MAE=0.000`), `ionization_flash` pre/post `max diff=0.00` + extended translucent tail (`> 1.5` delta), `ionization_transition` cut visibility/invert timing (`cut_frame=238.0`), `F0001` warm-paper opening (`meanL=235.8`), `fx.photomosh` nebula smoke preservation (`min=10.0, std=45.5`) + wide prism (`>20px=8.66%`), `flash_cut` invert strobe (`meanL=52.0`), and Dark CRT 6 px scanline modulation (`meanL=65.5, scanline_row_pp=35.71`).
- `skill/examples/06_reion_motion_kit.py` (`5 PASS, 0 FAIL`, `22.40 s`): verifies `F0001=235.8`, `F0007=230.2`, `F0036=211.4`, `F0061=207.9`, `F0078=65.0`.
- Clean ablation & animated WebP assets for documentation / PR previews live in `docs/notes/reion-photomosh-ablation.webp` and `docs/notes/reion-flash-cut.webp`.
