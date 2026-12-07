# blender2dkits.stretch

Pixel stretch (smear trails swept across an area) plus the row/band tear helpers of the tear and pull frames of a production shot.
Shader-tree helpers: socket in, socket out, no scene/camera/file creation. Colours are CSS sRGB code values
(images are loaded Non-Color, so the shader sees PNG byte / 255).

```python
import os, sys
sys.path.insert(0, os.environ["BL_LAB_ROOT"])
from blender2dkits import stretch
```

## Use the effects in a stack

```python
from blender2dkits import fx, stretch

table = [(12, 20, 36, 8), (12, 40, 24, 72, 30, -4)]
handles = fx.add(layer, [fx.band_tear(frame_table=table),
                         fx.pixel_sort(low=.25, high=.75),
                         fx.pixel_stretch(progress=0, jitter=.4)])
handles[-1].key("progress", 0, 12, curve="linear").key("progress", 1, 24)
```

- Use `fx.band_tear(dx=8, y0=20, y1=36)` for a continuous strip. Use a nonempty `frame_table` to replace the continuous strip with scheduled cuts. Supply integer rows `(frame, y0, y1, dx)` for full-width bands or `(frame, x0, y0, x1, y1, dx)` for rectangles. Use destination coordinates in frame pixels from the top left, with exclusive end bounds. Positive dx moves pixels right and wraps the source across the full frame. Rows apply only on their named frame. The last matching row wins in overlaps. Key `amount` to scale all offsets, or key `dx`, `y0` and `y1` for a continuous strip.
- Use `fx.pixel_sort(low=0, high=1, descending=0)` to sort the visible pixels inside the inclusive luma range in each row. Excluded pixels keep their positions. Equal ranks keep their order. Alpha travels with the colour. Key either bound or the integer direction flag. This bake effect ranks its input anew when the upstream image or parameters change.
- Use `fx.pixel_stretch(progress=.5, stretch=.6, direction_x=-1, direction_y=0)` to sweep the upstream image. Key progress, trail length, direction components or the row-noise controls listed below. The effect uses the frame dimensions, extends the edge texels and carries alpha through the same lookup. Gain changes RGB only.

Run `python tools/run.py tests/stretchfx/run.py` to check the stack on synthetic frames, including keyframe readback and saved-file reopen.

## Node group `blender2dkits.pixel_stretch`

`stretch.ensure_stretch_group()` returns it (built once). Pure math, no image inside, so it works with any sampler.
Per pixel it finds the sweep head, the trail length of the pixel's row (row hash + row-group hash), the stretched
tap and the brightness gain. "Along" is the pixel coordinate measured along Direction over the area span (0..1).
Defaults reproduce the smear frame of the original port (the first `tests/stretch` reference).

| Input | Default | Unit / range | Meaning |
|---|---|---|---|
| UV | (wire) | Blender UV, v up, 0..1 over the area | pixel being shaded |
| Direction | (-1, 0) | vector x,y in image space (y down), normalised inside | sweep direction; (-1,0) sweeps left |
| Progress | 0.488 | 0..1 | sweep position (eased inside; head starts/ends just outside the area) |
| Stretch | 0.626 | fraction of the span along Direction | trail length at mid sweep |
| Jitter | 0.65 | 0..1 | how much row/group noise shortens trails and varies gain |
| Rows | 540 | bands over the area height | row noise resolution |
| Groups | 60 | bands over the area height | coarse noise resolution |
| Row Weight / Group Weight | 0.6 / 0.4 | 0..1 | mix of the two noise layers |
| Jitter Depth | 0.6 | 0..1 | largest fraction of a trail Jitter can remove |
| Gain Jitter | 0.06 | multiplier amplitude | trail brightness variation (+-Gain Jitter/2 x Jitter x head arc) |
| Seed | 0 | added to row/group index | different noise pattern |
| Edge Width | 1e-4 | span fraction | softness of trail head and tail (1e-4 = hard) |
| Edge Margin | 0.002 | span fraction | extra head travel past the area at Progress 0 and 1 |
| Clamp Edges | 1 | 0 or 1 | 1: Tap clamped to the area; 0: raw value (image sampling with Extend gives the same picture) |
| Width, Height | 1920, 816 | px | size of the stretched area (a 1920x816 letterboxed picture area) |

| Output | Meaning |
|---|---|
| Tap | source position of the stretched sample in the "1 - along'" convention (for Direction (-1,0) this is the source u) |
| Tap UV | UV moved along Direction to the tap; sample an image here for the trail colour |
| Original | 1 keep the unstretched pixel, 0 inside the trail (smooth over Edge Width) |
| Gain | brightness multiplier for trail pixels |
| Along, Head, Length, Row | intermediates (pixel coordinate, head position, row trail length, row index) |

## Python API

- `stretch_nodes(tree, uv, **params) -> dict` instances the group, wires `uv`, sets/links params (values or sockets;
  names are the inputs in snake_case: `direction, progress, stretch, jitter, rows, groups, row_weight, group_weight,
  jitter_depth, gain_jitter, seed, edge_width, edge_margin, clamp_edges, width, height`). Returns outputs by lowercase name
  (`tap, tap_uv, original, gain, along, head, length, row`). Use this when your sampler is custom.
- `pixel_stretch(tree, uv, image, interpolation="Linear", **params) -> color socket` smears `image` (path, Image, or
  `sampler(tree, uv_socket) -> color_socket`): `mix(sample(tap_uv) * gain, sample(uv), original)`.
- `band_tear(tree, uv, image, shift_x, gain=None, center=None, target=None) -> color socket` hard per-row-band
  horizontal displacement: reads `image` at (`shift_x`, v) with Closest filtering. With `gain/center/target` it
  re-exposes: `clamp((src - center) * gain + target)` (the tear frame's strips). `shift_x` is a socket, usually a baked
  map of `(x - dx) % W` per band; the pull frame's held-column lookup is the same call without gain.
- `rank_sample(tree, px, image, order_image, dx, dy, radius, tap) -> (color, inside)` one tap of the 3-tap box
  filter over a luminance-ranked row (taps -1, 0, +1; sum and divide by the count).
- `image_sample(tree, uv, image, interpolation, extension) -> (color, alpha)`, `load_image(path_or_image)`.

### Numpy pre-passes (plain functions, no bpy)

Per-row sorting and quantiles need the whole row, which a pixel shader cannot do, so they are baked once:

- `rank_order_map(rgb, mask=None, key="luma", descending=False) -> int array (H, W)`: for each row, the source x of
  the pixel of each luminance rank among the masked pixels (stable ascending sort; unmasked pixels keep their x).
- `pack_index_map(values) -> uint8 (H, W, 3)`: 16-bit integers as R = low byte, G = high byte; save as PNG and give it to
  `rank_sample`. Only the index permutation is baked: the sampling and box filter stay live in the shader.

## Example

```python
import bpy
from blender2dkits import stretch

mat = bpy.data.materials.new("smear"); mat.use_nodes = True
tree = mat.node_tree
uv = tree.nodes.new("ShaderNodeTexCoord").outputs["UV"]
color = stretch.pixel_stretch(tree, uv, "//plate.png", direction=(-1, 0), progress=0.5, stretch=0.6,
                              jitter=0.65, width=1920, height=816)
emit = tree.nodes.new("ShaderNodeEmission")
tree.links.new(color, emit.inputs[0])
tree.links.new(emit.outputs[0], tree.nodes["Material Output"].inputs[0])
```

For animation key the group's Progress input (`tree.nodes[...].inputs["Progress"]` with constant interpolation for cuts).

## Test

`python tools/run.py tests/stretch/run.py` rebuilds three frames of a private production port (a smear, a tear and a pull frame)
using the helpers above (scene construction copied from that project's build scripts, read-only), renders to
`tests/stretch/out/` and compares rows 132-947 with its reference frames. Without that data the suite prints `RESULT: SKIPPED`.
Result: all three MAE 0.0000 (0 differing pixels). Also checks `rank_order_map`/`pack_index_map` and builds other directions.
`BLENDER2DKITS_CLAMP=1` runs the smear frame with Clamp Edges on (still identical).

## 实战避坑标记

横向拉伸或模糊过渡须使用边界复制填充（replicate / clamp）。检查位移最大帧的左右画框，零填充会把黑色采样拉成垂直暗边。
