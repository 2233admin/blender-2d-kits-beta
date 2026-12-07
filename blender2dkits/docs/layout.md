# SPDX-License-Identifier: GPL-3.0-or-later
# Layout grids, technical frames, brackets, rulers, barcodes and callouts
# (`blender2dkits.layout`).

`blender2dkits.layout` provides reusable 2D editorial and technical annotation
primitives in Blender screen pixels (top-left origin, `+y` down), built on
native procedural shader node groups (`blender2dkits.layout_grid`,
`blender2dkits.layout_frame`, `blender2dkits.layout_bracket`,
`blender2dkits.layout_ruler`, `blender2dkits.layout_dot`), `mask.bars_layer`, and
`shape.path_layer`.

Every layer supports `z`, `opacity`, `blend`, `parent` (a `bpy.types.Collection`,
`core.Group`, or parent `Layer`), and `effects`, and records `k2d_source` for
`readback.describe` and `.blend` save/reopen persistence.

## `Grid`

```python
g = layout.Grid(rect, cols=4, rows=4, gutter=(0.0, 0.0), margin=0.0)
```

Pure coordinate calculator (creates no Blender objects):

- `rect = (x, y, w, h)` in frame pixels.
- `gutter`: scalar or `(gx, gy)` spacing between adjacent cells.
- `margin`: scalar, `(mx, my)`, or `(left, top, right, bottom)` inner inset.
- `.col_x(col)` / `.row_y(row)`: boundary coordinate (`0 .. cols` / `0 .. rows`).
- `.cell(col, row, colspan=1, rowspan=1) -> (x, y, w, h)`
- `.point(col, row, anchor='top-left') -> (x, y)`: anchors `'top-left'`,
  `'top-center'`, `'top-right'`, `'center-left'`, `'center'`, `'center-right'`,
  `'bottom-left'`, `'bottom-center'`, `'bottom-right'`; `'top-left'` also accepts
  outer grid coordinates `col == cols` / `row == rows`.
- `.subgrid(col, row, colspan=1, rowspan=1, *, cols=2, rows=2, gutter=(0.0, 0.0), margin=0.0) -> Grid`

## Layer Builders

### Grid Layer

```python
layout.grid_layer(
    name, rect, cols=4, rows=4, *,
    style='lines', color='#999999', line_width=1.5,
    cross_size=10.0, dot_radius=2.0, border=False,
    fade_x=None, fade_y=None, reveal=1.0,
    z=1, opacity=1.0, blend='normal', parent=None, effects=None,
)
```

Builds a procedural editorial architecture grid (`blender2dkits.layout_grid`) inside `rect = (x, y, w, h)` px in a single shader pass without importing grid PNG overlays.

- `style='lines'`: evenly spaced column/row dividers inside `rect` (plus outer rectangle when `border=True`, linewidth in screen px).
- `style='crosshairs'` / `'dots'`: `cols * rows` lattice centered inside each cell (`cross_size` is the total `+` span in px; `dot_radius` is disc radius in px).
- `fade_x=(left_a, right_a)` / `fade_y=(top_a, bottom_a)`: linear alpha ramps across `rect` (`0..1`).
- `reveal`: `0..1` horizontal wipe across `rect`.
- **Boundary**: cell counts are fixed at build time (key `reveal` or `fade_x`/`fade_y`/layer transform rather than cell count); sub-1 px lines render anti-aliased softly.

```python
from blender2dkits import core, layout
sc = core.new_scene("grid_demo", 1, 24, width=1280, height=720)
g = layout.grid_layer("G", (80, 60, 1120, 600), cols=6, rows=4, style="lines",
                      color="#A4A2A0", line_width=1.5, border=True, fade_x=(0.2, 1.0), reveal=0.0)
layout.key_reveal(g, 0.0, 1, curve="ease-out"); layout.key_reveal(g, 1.0, 20)
```

### Frame Layer

```python
layout.frame_layer(
    name, rect, *, stroke='#1F242F', line_width=1.5, fill=None,
    corner_radius=0.0, trim=1.0,
    z=1, opacity=1.0, blend='normal', parent=None, effects=None,
)
```

Exact SDF rounded or sharp rectangle (`blender2dkits.layout_frame`) with 1 px pixel-accurate coverage along edges, optional interior `fill`, and clockwise perimeter draw-on `trim` (`0..1`) starting from top-left.

- **Boundary**: perimeter `trim` masks the border stroke cleanly down to `0` (`max pixel = 0` at `trim = 0`); optional `fill` renders immediately inside the rounded border unless opacity/reveal is keyed separately.

```python
from blender2dkits import core, layout
sc = core.new_scene("frame_demo", 1, 24, width=1280, height=720)
f = layout.frame_layer("Box", (120, 100, 420, 240), stroke="#1F242F", line_width=2.0, corner_radius=8.0, trim=0.0)
layout.key_reveal(f, 0.0, 1, curve="ease-in-out"); layout.key_reveal(f, 1.0, 18)
```

### Bracket Layer

```python
layout.bracket_layer(
    name, rect, *, color='#1F242F', line_width=2.0, arm_len=24.0, trim=1.0,
    z=1, opacity=1.0, blend='normal', parent=None, effects=None,
)
```

Four-corner viewfinder L-brackets (`blender2dkits.layout_bracket`) extending inward along `rect` edges by `arm_len` px; `trim` (`0..1`) draws arms symmetrically outward from all four corners simultaneously.

```python
from blender2dkits import core, layout
sc = core.new_scene("bracket_demo", 1, 24, width=1280, height=720)
br = layout.bracket_layer("Corners", (160, 120, 360, 220), arm_len=28.0, line_width=2.0, trim=0.0)
layout.key_reveal(br, 0.0, 1, curve="ease-out"); layout.key_reveal(br, 1.0, 16)
```

### Ruler Layer

```python
layout.ruler_layer(
    name, p1, p2, *, major_step=100.0, minor_div=5,
    major_len=14.0, minor_len=7.0, side=1,
    color='#1F242F', line_width=1.5, reveal=1.0,
    z=1, opacity=1.0, blend='normal', parent=None, effects=None,
)
```

Graduated ruler baseline from `p1` to `p2` at any orientation (`blender2dkits.layout_ruler`), anti-aliased along arbitrary diagonal angles via `core._strip`, with major ticks every `major_step` px and `minor_div` subdivisions. `side=1` projects ticks along `(-ty, tx)` (`+y` down on horizontal left-to-right baselines); `side=-1` flips ticks to the opposite side; `reveal` (`0..1`) wipes progressively from `p1` to `p2`.

- **Boundary**: tick spacing (`major_step`, `minor_div`) is baked to object coordinates at creation time (not keyed); `p1 == p2` is invalid.

```python
from blender2dkits import core, layout
sc = core.new_scene("ruler_demo", 1, 24, width=1280, height=720)
ru = layout.ruler_layer("Scale", (120, 560), (1160, 560), major_step=100.0, minor_div=5, side=1, reveal=0.0)
layout.key_reveal(ru, 0.0, 1, curve="ease-out"); layout.key_reveal(ru, 1.0, 20)
```

### Barcode Layer

```python
layout.barcode_layer(
    name, rect, *, orientation='horizontal', count=48, seed=1,
    color='#1F242F', duty=0.55, gap=0.25, reveal=1.0,
    z=1, opacity=1.0, blend='normal', parent=None, effects=None,
)
```

Deterministic pseudo-random stripe sequence built on `mask.bars_layer` supporting `orientation in ('horizontal', 'vertical')`, stripe count `count`, average fill `duty`, inter-bar spacing `gap`, reproducible `seed`, and directional wipe `reveal` (`0..1`).

- **Boundary**: encodes visual editorial barcodes rather than scannable EAN/Code128 data; individual stripe positions are fixed at layer creation.

```python
from blender2dkits import core, layout
sc = core.new_scene("barcode_demo", 1, 24, width=1280, height=720)
bc = layout.barcode_layer("Code", (80, 620, 320, 44), orientation="horizontal", count=48, seed=7, reveal=0.0)
layout.key_reveal(bc, 0.0, 1, curve="linear"); layout.key_reveal(bc, 1.0, 16)
```

### Callout Layer

```python
layout.callout_layer(
    name, start, elbow, end, *, color='#1F242F', line_width=1.5,
    dot_radius=4.0, ring=True, trim=1.0,
    z=1, opacity=1.0, blend='normal', parent=None, effects=None,
)
```

Returns a `core.Group` combining an anchor disc at `start`, optional concentric outer halo ring (`ring=True`), and `shape.path_layer` polyline (`start -> elbow -> end`, or direct two-point leader `start -> end` when `elbow=None`).

- **Boundary**: `key_reveal` animates leader draw-on `trim` (`0..1`), fading anchor ring visibility cleanly at `trim = 0` (`max pixel = 0` when `trim = 0`).

```python
from blender2dkits import core, layout
sc = core.new_scene("callout_demo", 1, 24, width=1280, height=720)
co = layout.callout_layer("Pin", (420, 360), (540, 220), (760, 220), dot_radius=4.5, ring=True, trim=0.0)
layout.key_reveal(co, 0.0, 1, curve="ease-out"); layout.key_reveal(co, 1.0, 18)
```

## Keyframing: `key_reveal`

```python
layout.key_reveal(layer, value, frame, curve=None)
```

Keyframes `reveal` or `trim` (`0..1`) uniformly across `grid_layer`,
`frame_layer`, `bracket_layer`, `ruler_layer`, `barcode_layer`, and
`callout_layer`, using the standard CSS easing rules (`k2d_anim_curves`) that
survive `.blend` save and reopen.

## Verification

`python tools/run.py tests/layout/run.py` exercises `Grid` cell/subgrid arithmetic and out-of-range `IndexError`, `grid_layer` lines/crosshairs/dots and `fade_x`/`fade_y`, `frame_layer` corners and `trim=0` zero output, `bracket_layer`, horizontal/flipped/diagonal `ruler_layer` ticks, `barcode_layer` seed determinism/direction/wipe, `callout_layer` polyline/ring/zero-trim behavior, and `.blend` save/reopen exact frame parity (`max diff 0`, `readback.describe` schema match).
