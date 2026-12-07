# blender2dkits.halftone

Single-ink rotated-grid halftone screen (ported from the "HalftoneInk" of a production shot), as shader node groups. Dot radius
follows the tone read at each cell centre; at full ink the dots grow past touching and merge. All per pixel,
deterministic, no numpy pre-pass. Colours are CSS sRGB code values (nothing is converted).

The print variant of another shot (measured two-axis grid, per-cell radius/width LUTs, tone-dependent dot/gap colours) is not
covered; it needs per-frame measured maps.

## Node groups

Blender has no image socket, and a group cannot sample an image at a coordinate computed inside itself, so the effect
is two groups joined by one texture lookup (done by `halftone()`):

| Group | Inputs | Outputs |
|---|---|---|
| `blender2dkits.halftone_grid` | UV, Width, Height (px), Cell Size (px), Angle (deg) | Centre UV, Local |
| `blender2dkits.halftone` | Tone, Local, Threshold, Ink Amount, Dot Merge, Edge Low, Edge High, Ink Colour, Paper Colour | Colour, Coverage |

`ensure_halftone_grid_group()` / `ensure_halftone_group()` create them once and return the existing one on later calls.

## API

```python
halftone(tree, input_socket=None, *, tone_image, uv=None, size=(1920, 816), under_alpha=None,
         cell=3.84, angle=-30.0, threshold=0.02, ink=0.9, merge=1.52, edge=(-0.14, 0.10),
         ink_color=(0x6A/255, 0x67/255, 0xB6/255, 1), paper_color=(1, 1, 1, 1), filter='gpu') -> output_socket
```

| Parameter | Unit / range | Meaning |
|---|---|---|
| `input_socket` | colour socket, optional | Drawn over the screen where `under_alpha` is 1 (e.g. a continuous-tone image). None = dots on paper only. |
| `tone_image` | bpy Image, Non-Color | Grey tone map in picture space, 1 = paper, 0 = full ink. Read only at cell centres. |
| `uv` | vector socket | Picture-plane UV (0..1, v up); default: new Texture Coordinate UV. |
| `size` | px | Width, height of the picture the UV spans (pixel coordinates start at its top left). |
| `cell` | px | Screen pitch. |
| `angle` | degrees | Screen angle. |
| `threshold` | 0..1 | Ink (1 - tone) must exceed it for a dot. |
| `ink` | 0..1 | Maximum ink opacity. |
| `merge` | half-cells | Dot radius at full ink = `merge * ink^2`. Above sqrt(2) = 1.41 neighbouring dots fuse. |
| `edge` | half-cells | (low, high) of the smoothstep on `radius - distance`; sets edge softness. |
| `ink_color`, `paper_color` | RGBA, CSS sRGB | Dot and background colour. |
| `filter` | `'gpu'` (default, alias `'linear'`) or `'exact'` | How the tone map is read at the cell centre: one Image Texture `Linear` lookup (what the original port does), or `Graph.tex(..., interp='Exact')` (four nearest fetches + lerp, no mip selection). Anything else raises `ValueError`. |

Every numeric parameter may also be a socket. The return value is the colour socket (dots over paper, then
`input_socket` over that by `under_alpha`). Coverage is available from the `blender2dkits.halftone` node's second output.

## Filter: gpu vs exact
The tone lookup UV jumps from cell to cell, so with `'gpu'` the pixels of 2 x 2 quads that straddle a cell border can read a coarse mip
level of the tone map (details: `docs/core.md`, "Exact bilinear lookup"). Measured by `tests/platform_api` on a 160 x 100 layer, cell 4.5 px, angle -30,
random tone map, against a numpy implementation of the screen (an 8-bit render is 0.5 code from a float reference):

| tone map | filter | MAE (code) | max (code) | pixels off by > 2 code |
|---|---|---|---|---|
| 160 x 100 (picture size, 4.5 texels per jump) | gpu | 1.860 | 136.8 | 575 of 16000 (3.59 %) |
| 160 x 100 | exact | 0.057 | 0.7 | 0 |
| 32 x 20 (under 1 texel per jump: no mip effect) | gpu | 0.107 | 4.7 | 169 (1.06 %) |
| 32 x 20 | exact | 0.059 | 0.8 | 0 |

The default stays `'gpu'` because `tests/halftone` (the port of two production frames, MAE 0.0011) was matched with it. For a tone map at picture
resolution `'exact'` is the correct one; the 32 x 20 rows show the small remainder that is not mip related (probably the GPU's 8-bit bilinear
weights near steep dot edges; attributed by size, not isolated). A tone map is best passed as `core.data_image(...)` (float) or
`core.load_image(path)`; values above 1 are not meaningful for a tone map.

## Example

```python
import os, sys
sys.path.insert(0, os.environ["BL_LAB_ROOT"])
from blender2dkits import halftone

# inside a material node tree `p.tree` with uv socket `uv`:
tone = bpy.data.images.load("tone.png"); tone.colorspace_settings.name = "Non-Color"
col = halftone.halftone(p.tree, None, tone_image=tone, uv=uv, size=(1920, 816), cell=6, angle=45)
# feed `col` to an Emission shader
```

## Test

`python tools/run.py tests/halftone/run.py` rebuilds two frames of a private production port with the group and compares rows 132-947 with
its reference frames (skipped when that data is missing): MAE 0.0011 (target 0.1), 0.27-0.29 % of pixels differ (max 66-76 code values, at dot rims; float
operation order differs from the original node chain).
