# blender2dkits.pathops

After Effects shape-layer **path operators** as plain functions: SVG path data in, new SVG path data out. Give the result to
`shape.path_layer`. Pixel space, y down.

```python
from blender2dkits import core, shape, pathops
d = 'M100 100 H300 V200 H100 Z'
shape.path_layer('grown', pathops.offset_path(d, 12, join='round'), fill='#fc0', z=2)     # Offset Paths
shape.path_layer('soft', pathops.round_corners(d, 30), fill='#0cf', z=3)                   # Round Corners
shape.path_layer('zz', pathops.zig_zag('M100 300 H500', 8, 10), stroke='#fff', z=4)       # Zig Zag
pathops.wiggle_path_frames('wig', d, (1, 60), size=6, detail=4, wiggles_per_second=2,    # Wiggle Paths, animated
                           fill='#f0c', z=5)
```

## Why Python and not a live modifier
`shape.path_layer` flattens the path and bakes it once into distance-field images; the shader draws fill and stroke from them.
So a path operator has to change the path data **before** the bake. The operators here are Python geometry on the path data.
This is a deliberate exception to the "Blender-native first" rule: the baked path layer has no live geometry to modify. What a
person can still tweak in Blender: stroke width, trim, dashes and colours of each path layer (they stay keyable).

Animated operators (Wiggle Paths, or any operator with a changing parameter) become **one baked path layer per frame**, each shown
only on its own frame with `core.show` (`path_frames`, `wiggle_path_frames`).

Input: an SVG path string (all commands of `shape.parse_path`) or a list of `parse_path` segments. Curves are flattened with
`shape`'s flattener (`tolerance`, default 0.05 px) where the operator needs points.

## Offset Paths
`offset_path(d, amount, join='miter', miter_limit=4.0, fill_rule='nonzero', tolerance=0.05)` -> path data (`''` when nothing is
left).

| AE parameter | here |
|---|---|
| Amount | `amount` px; > 0 grows the filled area, < 0 shrinks it |
| Line Join | `join='miter' \| 'round' \| 'bevel'` |
| Miter Limit | `miter_limit` (SVG ratio miter length / width; a sharper corner falls back to bevel) |
| Copies / Copy Offset | not built in: concatenate `offset_path(d, a + k * step)` for k in range(copies) |

- Each closed contour is offset on its own (like AE: overlapping results overlap and the fill merges them).
- The outside of a contour comes from `fill_rule`, so a hole shrinks when the shape grows.
- Self-overlaps are removed like Clipper does it: the raw offset polygon goes through the corner points at inner joins; it is
  split at its self-intersections and only the pieces that separate positive winding from the rest are kept.
- A contour that shrinks past its own width disappears; a hole narrower than 2 × amount closes.
- An **open** subpath becomes the closed outline around it at distance |amount|: round caps for `'round'`, flat ends otherwise.
  AE does not document open paths; this follows Illustrator.
- The result is a polyline (curves are flattened first, round joins are polygon arcs within 0.005 px).

## Round Corners
`round_corners(d, radius)` -> path data.

| AE parameter | here |
|---|---|
| Radius | `radius` px: every corner between two straight segments becomes an SVG arc `A r r` |

- The arc's tangent points sit `radius × tan(turn / 2)` from the corner. If a segment is too short they are clamped (half the
  segment when both its ends are rounded, else the whole segment) and the radius shrinks to fit.
- Curved segments, and corners next to them, are kept as they are. Open ends are not corners.

## Zig Zag
`zig_zag(d, size, ridges, smooth=False, tolerance=0.05)` -> path data.

| AE parameter | here |
|---|---|
| Size | `size` px: each point moves this far (peak to valley = 2 × size; a guess) |
| Ridges per segment | `ridges`: extra points per segment, equal arc length along the segment |
| Points Corner / Smooth | `smooth=False` (polyline) / `True` (Catmull-Rom cubics through the points) |
| Size: Absolute / Relative | absolute only (px) |

All points, the vertices too, are pushed alternately +size / -size along the normal; the first point of each subpath goes to the
right of the path direction. At a vertex the normal is the bisector of the two segment normals.

## Wiggle Paths
`wiggle_path(d, size, detail, frame, fps=None, wiggles_per_second=2, seed=0, smooth=False, correlation=0.5, temporal_phase=0,
spatial_phase=0, tolerance=0.05)` -> path data of one frame.

| AE parameter | here |
|---|---|
| Size | `size` px: per-axis offset stays within ±size (typical peaks about 0.7 × size) |
| Detail | `detail`: extra points per segment |
| Points Corner / Smooth | `smooth=False / True` |
| Wiggles/Second | `wiggles_per_second`: one noise cell per wiggle |
| Correlation | `correlation` = percent / 100 (1 = all points move together, 0 = neighbours independent) |
| Temporal Phase / Spatial Phase | degrees, 360 = one noise cell |
| Random Seed | `seed` |

Noise: 2D gradient noise per axis, sampled at `u = 0.5 + i × (1 - correlation) + spatial_phase / 360` (point i along the path) and
`t = frame / fps × wiggles_per_second + temporal_phase / 360`. Same arguments give the same path. AE's own noise differs; size,
speed and correlation look the same.

## Animated paths: one layer per frame
| function | description |
|---|---|
| `path_frames(name, d_fn, frames, step=1, group=False, **path_kwargs)` | `frames=(first, last)`; for every `step`-th frame builds `shape.path_layer(f'{name}.f{frame:04d}', d_fn(frame), **path_kwargs)` and shows it on its frames only (`core.show`). Any operator: `d_fn=lambda f: pathops.offset_path(d, f * 0.5)` |
| `wiggle_path_frames(name, d, frames, size, detail, wiggles_per_second=2, seed=0, smooth=False, correlation=0.5, temporal_phase=0, spatial_phase=0, fps=None, step=1, group=False, **path_kwargs)` | Wiggle Paths over time. `size` may be a function of the frame (a keyed AE Size). Each layer records the call in `k2d_pathops` |

- `group=True` wraps the layers in `core.group(name, ...)` (one handle to move or fade them; a group is a precomp).
- Cost: one bake per frame. Use `step=2` (on twos) for long shots.
- Each layer carries `k2d_pathops_frame` (its frame).

## Helpers
`polygons(d, tol=0.05)` -> `[(points, closed)]` (flattened subpaths). `polygon_area(d, fill_rule='nonzero', tol=0.05)` -> filled
area in px² (signed-area sum; a test helper, not a clipper).

## Not supported
Pucker & Bloat, Twist, Merge Paths booleans beyond `fill_rule` / `core.matte` (see `docs/translate.md`). Offset Paths Copies is a
loop. Zig Zag relative size.

## Test (`tests/pathops/run.py`)
Closed forms: offset miter / bevel squares exact, round square area 1.5e-5 relative, circle radius 0.007 px, concave L-shape and hole
exact, open-line capsule, miter limit tip position 0.001 px; round corners area 4e-5 relative and length; zig zag exact points;
wiggle bounded, deterministic, rigid at correlation 1, smooth in time. Rendered coverage of offset and rounded layers within 0.02 %
of the closed-form area; a wiggle frame's coverage matches its polygon. Save + reopen without importing pathops.
