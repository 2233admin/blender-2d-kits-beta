# blender2dkits.tracefx

Optical translucent tracing paper effects in the Blender 5.3 compositor: backdrop Gaussian scattering, fill-opacity vellum veil independent of front ink, 3-scale cellulose fiber modulation, capillary ink bleed with wicking and edge pooling, halo-free ink extraction, reverse-side backprint and multi-sheet stacking, multi-depth holographic HUD typography, deckled paper edges, and print/scanner homogenize grading.

Quick links to standalone techniques:
- [Optical Paper Veil (`trace_paper`)](#optical-paper-veil-trace_paper)
- [Capillary Ink Bleed (`ink_bleed`)](#capillary-ink-bleed-ink_bleed)
- [Halo-Free Ink Extraction (`ink_extract`)](#halo-free-ink-extraction-ink_extract)
- [Double-Sided Backprint & Multi-Sheet Stacking (`trace_sheet`)](#double-sided-backprint--multi-sheet-stacking-trace_sheet)
- [Holographic Data HUD Typography (`holographic_hud`)](#holographic-data-hud-typography-holographic_hud)
- [Paper Edge & Homogenize Finishing (`paper_edge` / `homogenize`)](#paper-edge--homogenize-finishing-paper_edge--homogenize)
- [Mask Texture Swapping (`swap_mask_texture` / `tile_image`)](#mask-texture-swapping-swap_mask_texture--tile_image)

## Node groups, scale, and style presets

All reusable node groups live in `CompositorNodeTree` with `Input 1 = Image (Color)`, `Output 1 = Image (Color)`, `is_strip_modifier = True`, and `allow_usage_in_scene_compositor_effect = True`:

| helper | node group | role |
|---|---|---|
| `ensure_trace_group()` | `blender2dkits.trace_paper` | Backdrop blur, Fill-Opacity vellum veil + absorption, 3-scale cellulose fibers, satin wave, localized rotated/rounded/deckled SDF, cut-edge rim, drop shadow |
| `ensure_bleed_group()` | `blender2dkits.ink_bleed` | Ink softening, fractional capillary dilation, fiber wicking displacement, edge pigment pooling, pore breakup |
| `ensure_extract_group()` | `blender2dkits.ink_extract` | Premultiplied white-paper removal without halos (`soft_ink` / `threshold` / `line_valley`) |

- **`SCALE_PRESETS`**: `'s': 0.5`, `'m': 0.75`, `'l': 1.0`, `'xl': 1.6667`, `'auto': None` (`auto` resolves to `max(W, H) / 3000.0`). Sheet `bounds` always stay in frame px, while micro-parameters (`diffusion`, `fiber_scale`, `edge_roughness`, `line_sigma`, etc.) scale via `resolve_scale`. Note that `ink_bleed` applies a `720p` legibility floor `max(0.78, _eff_scale)` when `scale='auto'` so capillary ink bleed stays visible at `1280x720` and `1920x1080`.
- **`STYLE_PRESETS`**: `'clean_vellum'`, `'soft_ink_bleed'`, `'heavy_bleed'`, `'ghost_diffused'`, `'backlit_white'`, `'ribbed_satin'`, `'double_sided'`, `'holographic_hud'` (alias `'vellum_hud'`).

| registered `fx` id | stage | key parameters |
|---|---|---|
| `fx.trace_paper` | `comp` | `diffusion`, `paper_opacity`, `paper_color`, `absorption`, `fiber_strength`, `fiber_scale`, `ripple_amount`, `ripple_scale`, `box`, `angle`, `corner_radius`, `edge_roughness`, `rim_width`, `rim_strength`, `shadow_opacity`, `shadow_blur`, `fiber_tex`, `mask_map`, `preset`, `scale` |
| `fx.ink_bleed` | `comp` | `bleed_radius`, `bleed_spread`, `bleed_opacity`, `bleed_mode` (`normal`/`multiply`/`screen`), `ink_blur`, `edge_pooling`, `wicking`, `fiber_scale`, `fiber_breakup`, `bleed_color`, `fiber_tex`, `preset`, `scale` |
| `fx.ink_extract` | `comp` | `mode` (`soft_ink`/`threshold`/`line_valley`), `ink_color`, `black_point`, `white_point`, `gamma`, `level`, `softness`, `line_sigma`, `line_low`, `line_high`, `invert`, `keep_color`, `scale` |
| `fx.paper_edge` | `comp` | `roughness`, `scale`, `sharpness`, `evolution`, `rim_width`, `rim_strength`, `rim_color`, `shadow_dx`, `shadow_dy`, `shadow_blur`, `shadow_opacity`, `shadow_color` |
| `fx.homogenize` | `comp` | `variant` (`standard`/`high_contrast`), `black_lift`, `white_cap`, `contrast`, `grain_intensity`, `grain_size`, `grain_animated`, `soft_mix`, `soft_sigma`, `vignette`, `sharpen` |
| `fx.sheet_clip` | `comp` | `box`, `angle`, `corner_radius`, `edge_roughness`, `edge_scale`, `mask_map`, `flip_x`, `scale` |

---

## Optical Paper Veil (`trace_paper`)

Applies a physical translucent vellum overlay on a `comp.adjustment_layer(z=...)` or layer without touching surface layers placed at higher `z`.

- **When to use**: diffusing background photos, gradients, or lower text layers behind a frosted translucent sheet while keeping sheet bounds animated (`box_x`, `angle`, `diffusion`) and leaving pixels outside the sheet untouched.
- **Core parameters & physical model**:
  - `diffusion` (`px`, default `8.0`): calibrated Gaussian blur sigma over everything below the adjustment layer's `z`.
  - `paper_opacity` (`0..1`, default `0.55`): controls the translucent vellum veil blend (equivalent to Fill Opacity on paper) independently of front surface ink at `z + 0.1`.
  - `paper_color` (default `(0.910, 0.918, 0.937, 1.0)`), `absorption` (`0..1`, default `0.18`), `fiber_strength` (`0..1`, default `0.22`), `fiber_scale` (`px`, default `32.0`): modulates light transmitted through 3-scale procedural cellulose fibers (`70%` macro vellum clouds + mid-scale and fine crossed fibers) or an optional repeating `fiber_tex`.
  - `ripple_amount`, `ripple_scale` (`px`): optional horizontal satin wave undulation.
  - Localization: pass `box=(x, y, w, h)` (`use_box=1`), `angle`, `corner_radius`, `edge_roughness`, `rim_width`/`rim_strength`, and `shadow_opacity`/`shadow_blur`, or supply `mask_map`.
- **Limits & boundaries**:
  - `comp.adjustment_layer(z)` affects only layers strictly below `z`. If `shadow_opacity == 0`, pixels outside the sheet SDF have zero change (`MAE == 0`); nonzero `shadow_opacity` casts soft drop-shadow pixels outside the right/bottom edge.
  - Procedural fibers are generated natively; custom paper scans must be supplied by the caller via `fiber_tex` (no external textures are bundled).

```python
from blender2dkits import comp, core, fx, tracefx

sc = core.new_scene("veil_only", 1, 24, 1280, 720)
core.color_layer("bg", (0, 0, 1280, 720), "#10141c", z=0)
core.color_layer("mark", (180, 140, 420, 420), "#e04f3d", z=2)

veil = comp.adjustment_layer(
    "vellum_veil", z=20,
    effects=[fx.trace_paper(
        box=(120, 90, 960, 540), angle=-2.5, corner_radius=12.0,
        diffusion=12.0, paper_opacity=0.62, paper_color="#c7cac4", fiber_strength=0.40,
    )],
)
fx.of(veil)[0].key("diffusion", 3.0, 1, curve="ease-out")
fx.of(veil)[0].key("diffusion", 14.0, 24)
```

- **Measured (`tests/tracefx/run.py`)**: outside localized `box` (`shadow_opacity=0`) `MAE=(0.0000, 0.0000)`; dark `#000` backdrop lifted to `135.0`, `#FFF` capped to `235.0 (< 245)`; diffusion sigma calibrated `8.42 vs 8.0 px`; `paper_opacity` lifts backdrop (`62.33 -> 202.0`) while ink luminance remains invariant (`122.0 -> 124.03`); `scale='auto'` normalized sigma matches across resolutions (`[0.00396, 0.00403]`).

---

## Capillary Ink Bleed (`ink_bleed`)

Simulates printed or hand-inked pigment spreading laterally into paper fibers without leaving dark digital halos. Can be attached standalone to any text, shape, or alpha-extracted image layer via `fx.ink_bleed(...)` or `tracefx.trace_layer(...)`.

- **When to use**: making vector text, `layout` reticles, or crisp line drawings look optically printed on porous vellum rather than sharp vector overlays.
- **Core parameters & physical model**:
  - `bleed_radius` (`px`, default `4.0`) and `bleed_spread` (`px`, default `1.0`): fractional dilated Gaussian capillary halo outside strokes, composited via `bleed_mode` (`'normal'` | `'multiply'` | `'screen'`, controlled by `bleed_opacity`).
  - `wicking` (`px`, default `1.2`) and `fiber_scale` (`px`, default `24.0`): microscopic anisotropic displacement pulling pigment along cellulose fibers.
  - `edge_pooling` (`0..1`, default `0.15`): darkens pigment concentration along ink contours.
  - `ink_blur` (`px`, default `0.4`) and `fiber_breakup` (`0..1`, default `0.12`): softens core edges and introduces pore-level micro-transparency through strokes so underlying watermarks dimly show through.
- **`720p` / `1080p` scaling floor (`_eff_bleed_scale`)**: when `scale='auto'` (`0.0`), `ink_bleed` resolves `max(0.78, max(W, H) / 3000.0)` instead of shrinking linearly below `0.5` at `1280x720`, keeping capillary bleed and fiber wicking legible on HD deliverables. Pass a positive float `scale` (or `'s'`/`'m'`/`'l'`/`'xl'`) to override the floor.
- **Limits & boundaries**: expects clean premultiplied alpha around strokes; unextracted white-paper scans must pass through `fx.ink_extract` first, otherwise the paper rectangle itself bleeds. Very thin hairlines (`< 1.5 px`) with high `fiber_breakup` can break up into dots.

```python
from blender2dkits import core, fx, layout, tracefx  # noqa: F401

sc = core.new_scene("bleed_only", 1, 1, 1280, 720)
core.color_layer("paper_bg", (0, 0, 1280, 720), "#d7d9d4", z=0)
grid = layout.grid_layer("reticle", (160, 120, 960, 480), cols=5, rows=3, style="crosshairs", color="#ffffff", z=10)
grid.blend = "multiply"
fx.add(grid, fx.duotone("#272b28", "#272b28"))
fx.add(grid, fx.ink_bleed(preset="holographic_hud", bleed_radius=5.0, wicking=1.7, edge_pooling=0.24))
```

- **Measured (`tests/tracefx/run.py`)**: `ink_bleed` expands capillary halo outside stroke edges (`clean=236` vs `bled_b=213` adjacent blue channel); at `1280x720` with `scale='auto'`, `holographic_hud` shows measurable bleed `4 px` outside strokes (`133.7` vs `151.5`).

---

## Halo-Free Ink Extraction (`ink_extract`)

Extracts dark strokes or bright chalk markings from scanned paper images into clean premultiplied RGBA without milky white edge halos.

- **When to use**: importing scanned sketches, uneven phone photos of pen-on-paper diagrams, or printed schematics before compositing onto tracing sheets or applying `ink_bleed`.
- **Three extraction modes**:
  1. `soft_ink` (default): smooth ramp mapping luminance `<= black_point` (`0.15`) to opaque ink and `>= white_point` (`0.85`) to alpha `0.0` via exponent `gamma` (`1.0`). Best for evenly lit clean white paper with antialiased ink.
  2. `threshold`: crisp cutoff at `level` (`0.5`) with transition `softness` (`0.04`). Best for binary line diagrams and stamps.
  3. `line_valley`: divides pixel luminance by a blurred local background estimate `Gaussian(L, line_sigma)` and maps `1 - L / Gaussian(L, line_sigma)` across `[line_low, line_high]` (`0.05..0.18`). Best for unevenly shaded paper scans or gradient shadows across the page.
- **`keep_color` & `invert`**: set `keep_color=0` (default) to re-tint cleanly with `ink_color` (guaranteed `rgb = 0, a = 0` on paper pixels), or `keep_color=1` to preserve source ink hues; set `invert=1` to lift bright strokes off dark paper.
- **Limits & boundaries**: `line_valley` acts as a high-pass valley detector — solid filled dark shapes much wider than `~2 * line_sigma` lose opacity in their interior (raise `line_sigma` or use `soft_ink`/`threshold` for heavy solid fills).

```python
import numpy as np
from blender2dkits import core, fx, tracefx  # noqa: F401

sc = core.new_scene("extract_only", 1, 1, 640, 360)
core.color_layer("vellum", (0, 0, 640, 360), "#cfd2cc", z=0)
# Unevenly shaded synthetic paper scan with a dark stroke down the middle
scan = np.linspace(0.35, 0.95, 640, dtype=np.float32)[None, :, None] * np.ones((360, 1, 4), np.float32)
scan[175:185, 80:560, :3] *= 0.25
scan[..., 3] = 1.0
core.image_layer("diagram", rect=(0, 0, 640, 360), array=scan, z=10,
                 effects=[fx.ink_extract(mode="line_valley", line_sigma=12.0, ink_color="#272b28")])
```

- **Measured (`tests/tracefx/run.py`)**: all 3 modes produce `a=0.0, rgb=0.0` (zero halo) on bright paper and `a=255.0` on ink strokes; `line_valley` suppresses shaded background (`0.0`) while cleanly extracting dark strokes (`255.0`).

---

## Double-Sided Backprint & Multi-Sheet Stacking (`trace_sheet`)

High-level assembly builder returning `TraceSheet(name, veil, ink, backprint)` (`under`, `ghost`, `accent`, `glow` optional).

- **When to use**: assembling localized or full-frame vellum cards with reverse-side mirrored ink showing faintly underneath (`backprint`) and stacking multiple translucent sheets in ascending `z` so upper sheets doubly diffuse lower sheets.
- **Depth order & rules**:
  1. `.backprint` (`z - 0.1`): optional layers flipped horizontally and clipped to exact sheet SDF via `fx.sheet_clip(flip_x=True, ...)` + `fx.blur(backprint_blur, backprint_blur)` at `backprint_opacity`.
  2. `.ink` (`z + 0.1`): surface `content` layers built **before** the veil so `comp.adjustment_layer` does not capture surface ink. Applies `fx.duotone` (`mode='single_color'`), `fx.ink_bleed`, and `fx.sheet_clip`.
  3. `.veil` (`z`): `comp.adjustment_layer` carrying `fx.trace_paper`, diffusing everything below `z` (background + lower sheets + `backprint`).
  4. **Multi-sheet stacking**: calling `trace_sheet(..., z=20)` followed by `trace_sheet(..., z=40)` naturally creates second-pass optical double diffusion (`sigma_total ~ hypot(sigma_1, sigma_2)`).
- **Limits & boundaries**: `z` ordering is strict — overlapping sheets must increase monotonically in `z`. When `bounds` or `angle` is animated, key both `sheet.veil`'s `trace_paper` handle (`box_x`, `angle`) and the `fx.sheet_clip` handles on `.ink`/`.backprint` together (or parent transforms via `anim.rig`).

```python
from blender2dkits import core, tracefx

sc = core.new_scene("multi_sheet", 1, 1, 1280, 720)
core.color_layer("bg", (0, 0, 1280, 720), "#1c222b", z=0)

bp = core.color_layer("stamp_back", (260, 200, 140, 140), "#ffffff", z=10)
fg1 = core.color_layer("bar_1", (220, 260, 380, 48), "#ffffff", z=15)
s1 = tracefx.trace_sheet("sheet_lower", z=20, bounds=(140, 100, 580, 500), angle=-4.0,
                         content=[fg1], backprint=[bp], mode="single_color", preset="double_sided")

fg2 = core.color_layer("bar_2", (560, 300, 360, 44), "#ffffff", z=35)
s2 = tracefx.trace_sheet("sheet_upper", z=40, bounds=(480, 140, 560, 480), angle=3.0,
                         content=[fg2], mode="single_color", preset="clean_vellum")
```

- **Measured (`tests/tracefx/run.py`)**: `backprint` horizontally mirrors source geometry (`orig_pos=232, center=231, mirrored=160`); stacking a 2nd `trace_sheet` strictly widens blurred edge spread (`15.84 -> 19.15 px`).

---

## Holographic Data HUD Typography (`holographic_hud`)

Multi-depth telemetry data overlay built around the `'holographic_hud'` (alias `'vellum_hud'`) preset and designed specifically for holographic HUD data cards and typographic telemetry stacks rather than flat gray boxes. Works seamlessly with `layout` primitives (`grid_layer`, `frame_layer`, `ruler_layer`, `barcode_layer`) and `text.text_layer`.

- **4-depth plane structure (built strictly before `.veil` at `z`)**:
  - `sheet.under` (`z - 1.5`, `multiply`, `under_opacity=0.45`, `under_blur=7.0`): giant blurred background numerals / index codes seen deep beneath the sheet.
  - `sheet.ghost` (`z - 0.6`, `multiply`, `ghost_opacity=0.38`, `ghost_blur=3.8`): subtle mid-depth echo labels and alignment grids.
  - `sheet.veil` (`z`) + `sheet.ink` (`z + 0.1`): 3-scale organic mottled warm vellum (`#c7cac4`, `paper_opacity=0.66`, `diffusion=13.0`, `absorption=0.26`, `fiber_strength=0.44`) + charcoal surface typography (`#272b28`, 720p-floored `ink_bleed`).
  - `sheet.accent` (`z + 0.2`, `multiply`, `accent_opacity=0.88`, terracotta `#b65032`): callout frames, spec values, and connector paths with capillary bleed (`bleed_radius=3.5`).
  - `sheet.glow` (`z + 0.3`, `screen`, `glow_opacity=0.92`, pale luminescent `#eef2ed`): backlit glowing rings and lock seals (`bleed_radius=6.0`, `bleed_mode='screen'`).
- **Limits & boundaries**: relies on host system fonts (`text.any_font()`); no font files are bundled. To avoid visual overlap on dense HUDs, place `accent` callout boxes cleanly clear of hero titles and reticle borders, and verify frames with `readback` / rendered PNG inspection.

```python
from blender2dkits import core, layout, text, tracefx

sc = core.new_scene("hud_demo", 1, 1, 1280, 720)
core.color_layer("backdrop", (0, 0, 1280, 720), "#242c33", z=0)
fnt = text.any_font() or "Bfont"

u_num = text.text_layer("u_num", "(42)", font=fnt, size_px=260, x=240, y=380, color="#ffffff", z=5)
g_txt = text.text_layer("g_txt", "OPTICAL ENGINE", font=fnt, size_px=42, x=140, y=165, color="#ffffff", z=10)
s_hd  = text.text_layer("s_hd", "Trace-Paper", font=fnt, size_px=108, x=140, y=380, color="#ffffff", z=15)
a_box = layout.frame_layer("a_box", (780, 210, 300, 140), stroke="#ffffff", line_width=2.6, corner_radius=5.0, z=15)
gl_c  = core.ring_layer("gl_c", 960, 520, 46, 3.0, "#ffffff", z=15)

hud = tracefx.holographic_hud(
    "hud_main", z=20, bounds=(70, 50, 1140, 620), corner_radius=10.0,
    under_content=[u_num], ghost_content=[g_txt], ink_content=[s_hd],
    accent_content=[a_box], glow_content=[gl_c],
)
```

- **Measured (`tests/tracefx/run.py` Section 8b & `skill/examples/05_trace_paper.py`)**: mottled vellum lift `mean=147.9, std=4.98`; 720p-floor bleed 4px outside stroke `133.7 vs 151.5`; backlit glow ring pops at `240.7 vs 147.9`; full example `05_trace_paper` passes `4/4` (`vellum mean=131.4, std=18.23`, terracotta rule `(162.7, 126.2, 109.8)`, highlight cap `(154, 250)`, animated diffusion delta `0.472`).

---

## Paper Edge & Homogenize Finishing (`paper_edge` / `homogenize`)

Standalone tactile finishing passes that can run independently of `trace_sheet`:

- **`fx.paper_edge(...)`**: turns any flat cutout rectangle or artwork layer into a physical paper scrap by eroding deckled edges inward (`roughness`, `scale`, `sharpness`, `evolution`), adding a translucent paper-thickness rim highlight (`rim_width`, `rim_strength`, `rim_color`), and casting a soft drop shadow (`shadow_dx`, `shadow_dy`, `shadow_blur`, `shadow_opacity`). Uses `stylefx._roughen_edges_fx` internally, so torn deckle cuts stay strictly within `0..roughness` px inside the original matte (nothing grows outward except the drop shadow).
- **`fx.homogenize(...)`**: top-level print/scanner grading pass (`variant='standard'` or `'high_contrast'`) placed on a high-`z` `comp.adjustment_layer` (`z=80`). Rolls off pure white (`white_cap`, `0.90`/`0.94`), lifts deep blacks (`black_lift`, `0.06`/`0.04`), applies contrast + subtle optical softness (`soft_mix`, `soft_sigma`), static (`grain_animated=0`) or per-frame (`grain_animated=1`) film grain, vignette, and unsharp crispness (`sharpen`).
- **Limits & boundaries**: `homogenize` deliberately compresses `[0, 255]` so `#FFF` renders around `~230..242`; place `homogenize` above all sheets rather than inside an individual sheet if you want stacked cards to share consistent print paper tone.

```python
from blender2dkits import comp, core, fx, tracefx  # noqa: F401

sc = core.new_scene("edge_homogenize", 1, 1, 960, 540)
core.color_layer("desk", (0, 0, 960, 540), "#252932", z=0)
core.color_layer("scrap", (220, 120, 480, 280), "#d5d7d0", z=10,
                 effects=[fx.paper_edge(roughness=5.0, rim_strength=0.35, shadow_opacity=0.28)])
comp.adjustment_layer("print_finish", z=80, effects=[fx.homogenize(variant="high_contrast")])
```

- **Measured (`tests/tracefx/run.py`)**: `paper_edge` casts drop shadow below card (`mean_alpha=29.0`); `homogenize` lifts `#000` to `12` and caps `#FFF` at `240`.

---

## Mask Texture Swapping (`swap_mask_texture` / `tile_image`)

Swap procedural textures, grain maps, or cutout masks on live scenes without breaking animation curves or node sockets.

- **`swap_mask_texture(target, new_texture=None, *, slot='fiber_tex', path=None, array=None, channel=None, feather=0.0, tile_size=None)`**:
  - On a `mask.Mask` (`tile_image` / `image` mask), delegates directly to `mask.swap_image(...)`, replacing the packed image while keeping `Offset X`/`Y`, `Scale`, `Rotation`, `Levels`, and `Feather` keyframes untouched.
  - On a `TraceSheet`, `fx.Handle`, or layer/group, updates `slot='fiber_tex'` across `.veil` and `.ink` (or `slot='mask_map'` across `.veil`, `.ink`, `.backprint`) while preserving all `Param` curves (`diffusion`, `box_x`, `angle`, etc.).
- **Limits & boundaries**: when swapping a `tile_image` mask, keep seamless/tileable arrays or paths so wrap boundaries do not show seams (`mask.tile_image` supports wrap-padded `feather`). No paper scan packs are bundled.

```python
import numpy as np
from blender2dkits import core, tracefx

sc = core.new_scene("swap_tex", 1, 5, 640, 360)
core.color_layer("bg", (0, 0, 640, 360), "#181d26", z=0)
sheet = tracefx.trace_sheet("vellum", z=20, bounds=(60, 40, 520, 280))
sheet.paper.key("diffusion", 2.0, 1, curve="ease-out")
sheet.paper.key("diffusion", 12.0, 5)

tex_a = np.full((64, 64, 4), 0.5, dtype=np.float32)
tracefx.swap_mask_texture(sheet, tex_a, slot="fiber_tex")  # diffusion keys remain intact
```

- **Measured (`tests/tracefx/run.py`)**: `swap_mask_texture` preserves eased `diffusion` keyframes verbatim (`{'frames': [1, 5], 'values': [2.0, 12.0], 'curves': ['ease-out']}`); `mask.tile_image` with `follow=True` tracks layer translation (`diff=0.00`) and updates live via `swap_image`.
