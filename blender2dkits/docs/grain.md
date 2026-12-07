# blender2dkits.grain

SVG `<feTurbulence>` (the noise behind CSS / SVG grain overlays) as a numpy field and as a layer.

```python
from blender2dkits import core, grain
grain.set_cache_dir('out/grain')      # optional, see Cache
core.new_scene('demo', 1, 60, 1920, 1080)
core.color_layer('bg', (0, 0, 1920, 1080), '#406080', z=1)
grain.grain_layer('grain', (0, 0, 1920, 1080), 0.8, num_octaves=3, seed=4, type='fractalNoise',
                  monochrome=True, alpha=1.0, z=50, opacity=0.12, blend='overlay', animate=2)
```

## `turbulence(width, height, base_frequency, num_octaves=1, seed=0, type='turbulence', stitch_tiles=False, color_interpolation='linearRGB', origin=(0, 0), tile=None, sample_offset=0.0, emulate_8bit=False)`
Float RGBA array `[height, width, 4]`, straight (not premultiplied), 0..1 as displayed. Pure numpy, no Blender needed.
A numpy port of the reference C code of the SVG 1.1 / Filter Effects feTurbulence section: `setup_seed` and the Park-Miller LCG
(exact integer arithmetic), the four per-channel gradient tables and the shuffled lattice selector, `noise2` (s-curve, lerp,
lattice wrap when stitching), the octave sum (`abs` for `turbulence`, signed for `fractalNoise`, frequency x2 and amplitude /2 per
octave), the stitch frequency adjustment and wrap update per octave, `colorValue = (sum*255 + 255)/2` (fractalNoise) or `sum*255`
(turbulence), clamp. Channel order R, G, B, A, each with its own table. About 1.4 s for 1920x1080 with 4 octaves (all four channels).

- `base_frequency`: float or `(fx, fy)`, per user-space px. `seed`: integer (a non-integer is rounded to nearest, as Filter Effects
  says; SVG 1.1 truncated). `type`: `'turbulence'` | `'fractalNoise'`.
- **Sampling**: the sample point of pixel `(i, j)` is `(origin_x + i, origin_y + j)`: the pixel's top-left corner, not its centre
  (`sample_offset=0`). Measured against librsvg: corner sampling matches to rounding, centre sampling is off by 15 to 33 code values.
  `origin` is the user-space position of the array's top-left pixel (the filter region's x, y). `tile=(x, y, w, h)` is the stitching
  tile, default the whole array (the filter region).
- **Colour space**: the noise lives in `color-interpolation-filters`, default **`linearRGB`**: the clamped noise values are taken as
  linear light and encoded to sRGB (alpha untouched), so the default output is much brighter than the raw noise. `'sRGB'` uses the
  noise as is. linearRGB is the SVG default, which is also what CSS `filter: url(#f)` grain gets unless the filter sets
  `color-interpolation-filters="sRGB"`.
- `emulate_8bit=True`: a rendered SVG keeps its intermediate result as 8-bit premultiplied RGBA, so dark linearRGB noise is banded
  (a dark pixel at low alpha has only a few possible linear values before the sRGB encode). This reproduces it: noise rounded to
  8-bit straight RGBA, premultiplied and rounded, unpremultiplied and rounded, sRGB-encoded and rounded. Default False = the exact
  floating-point result of the spec formulas (what you want for grain).

`field(...)` = `turbulence` as the layer shows it: `uint8 [h, w, 4]`; adds `monochrome` (R channel copied to G and B) and `alpha`
(a constant replaces the noise alpha).

## `grain_layer(name, rect, base_frequency, ..., monochrome=False, alpha=None, animate=None, z=1, opacity=1, blend='normal', effects=None, collection=None, blur=None, soft=None, pixelate=None)`
Returns a `core.Layer`. The noise is baked 1:1 to an 8-bit RGBA PNG (`rect` width and height must be whole px) and shown on an
image plane through `core.image_layer`, so z, opacity, blend (all 16 CSS modes), `effects=` (fx stack), blur, masks
(`mask.add_mask`), groups, mattes, `key_opacity`, `show`, `key_position` all work as for any layer. The noise coordinates are
layer-local px (user space = `origin` + pixel index), so moving the rect does not change the pattern.

- `monochrome=True`: grey grain from the R channel. `alpha=1.0`: opaque. The usual grain overlay is monochrome, alpha 1,
  `blend='overlay'` or `'soft-light'`, opacity 0.05-0.2. Without them the layer is the raw feTurbulence RGBA (noise alpha).
- `animate`: film grain. `animate=N` re-seeds every N scene frames; `animate=dict(every=N, start=frame, seed_step=1)`: block
  `k = (frame - start) // every` (frames before `start` show block 0) uses `seed + k * seed_step`. One PNG per block is baked
  (`grain_<hash>_<k+1:05d>.png`, a numbered family) and shown by one Blender image datablock with `source='SEQUENCE'`; the
  image user's `frame_offset` is keyed per scene frame with constant keys (the same mechanism as `sequence.py`; written here so a
  block length N needs no duplicate files). It covers the scene's frame range at call time, so build the scene range first.
  `grain.block_seed(animate, seed, frame, frame_start)` gives the seed of a frame.
- `readback`: `k2d_kind = 'grain'` and `k2d_source` (JSON: width, height, base_frequency [fx, fy], num_octaves, type, stitch_tiles,
  color_interpolation, origin, tile, emulate_8bit, monochrome, alpha, seed, animate, rect, and for animated layers `files`).
  `readback.describe` reports them as `kind` and `source`. An animated layer's `frame_offset` keys also show up under `keys`
  as the raw data path.
- Save and reopen: the layer holds relative PNG paths, so keep the cache folder next to the .blend or move it with it.

## Cache
`grain.set_cache_dir(path)` before building layers; default `text.raster_dir() / 'grain'` (the place the text engine uses:
`RASTER_DIR`, else `<blend folder>/<blend name>_text/grain` once saved, else a temp folder). File names carry a hash of all
parameters (and seed), so a PNG is reused when nothing changed.

## librsvg comparison (what `tests/grain` measures)
Reference: `<filter filterUnits="userSpaceOnUse" x=0 y=0 width=W height=H color-interpolation-filters=...><feTurbulence .../>` on a
rect, rendered by Node + sharp (librsvg): 13 parameter sets (both types, 1-5 octaves, seeds 0 / 7 / 123 / -5 / 99999, base
frequencies 0.0137 to 0.9 incl. anisotropic and 0 on one axis, stitch on and off, both colour spaces, one 1920x1080). Errors are in
8-bit code values of the premultiplied colour (librsvg's output is premultiplied 8-bit, so straight colour at low alpha is not
comparable).

- Alpha, exact: 0 on 8 of 13 sets, 1 on the rest (a few pixels within 1e-3 of a .5 tie; librsvg is f32 and its ties go both ways,
  even at noise exactly 0).
- sRGB, exact float vs librsvg: premultiplied max 1.5 to 2.0, mean 0.26 to 0.34 (librsvg's own 8-bit premultiply).
- linearRGB, exact float vs librsvg: max 2.7 to 8.5, mean 0.4 to 0.6: the 8-bit linear banding of the render, not a port error.
- **`emulate_8bit=True`: premultiplied max 1 to 3, mean 0.001 to 0.074**, alpha max 1. No systematic error: the remaining
  differences are f32 vs f64 noise values landing on the other side of a rounding step.
- Sampling at the pixel centre instead of the corner: 15 to 33 code values off (rejected).

Discrepancies: none against the spec. Where the spec leaves room: a gradient vector of length 0 (probability 1 in 262144 per table
entry) divides by zero in the C code; here it is kept as a zero vector. Chromium was not compared (no browser was opened); its
Skia implementation uses f32 and may differ from librsvg by the same kind of one-step rounding.

## Test
`python tools/run.py tests/grain/run.py` (needs Node and sharp, as the raster text engine does): the librsvg comparison above,
the Blender layer against numpy (over black, over white for alpha, overlay at 0.5 over a gradient vs the W3C formula), animate
(`every=2`, and `every=3, start=2, seed_step=5`: frames show the expected seeds), `effects=`, rect mask, group opacity (static and
keyed), save + fresh-Blender reopen (identical renders), readback kind / source.
