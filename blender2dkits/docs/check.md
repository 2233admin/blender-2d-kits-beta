# blender2dkits.check

Self-check for renders: read pixels, assert colours, find where things are (to a fraction of a pixel), compare with a
reference, follow a moving object against its easing formula, and make the review sheet / video for the human.
Pure numpy: works in Blender's Python and in plain Python (`python -c "from blender2dkits import check"`). PNGs are read with
`core.pixels` when bpy is present, otherwise with a built-in zlib reader (all PNG filters, 8/16 bit, gray / palette /
RGBA, not interlaced); they are written by a built-in writer. No PIL, no fonts (sheet labels use a built-in 5x7 bitmap
font: A-Z 0-9 and `. , : ; - _ / = + ( ) % # * < > | ! ? [ ] '`, upper-cased).

```python
import os, sys
sys.path.insert(0, os.environ["BL_LAB_ROOT"])
from blender2dkits import check
```

Conventions (same as core): code values 0..255; origin top left, y down; **pixel (i, j) covers the continuous square
[i, i+1) x [j, j+1)**, so every position `check` returns is directly comparable to a layer `rect` (a card at
`rect=(760, 390, 400, 300)` has `bbox.x0 == 760.0`, `x1 == 1160.0`). `png` arguments are paths or numpy arrays.

Every function returns plain JSON data: a `dict` with attribute access (`res.ok`, `bb.x0`) and a one-line `str()`.
Floats are rounded to 4 decimals. Two kinds: **Result** (has `ok`, `got`, `want`, `detail`, `skipped`; `str()` is
`PASS|FAIL|SKIP name: got ..., want ... (detail)`) and **probe records** (measurements, no `ok`, until you pass `want=`).

## Assertions
| call | checks |
|---|---|
| `pixel(png, x, y, want, tol=1)` | the code value at (x, y) equals `want` (`'#36c5f0'`, `(r,g,b)`, a gray number, or 4 values incl. alpha) within `tol` per channel (number or per-channel tuple). Outside the image: `IndexError` |
| `pixels_at(png, [(x, y, want), ...], tol=1)` | the 3-5 spot checks in one call; list of Results |
| `region(png, rect, want=None, stat='mean', tol=1)` | `rect=(x, y, w, h)`. `stat='mean'`: mean colour within tol. `'all'`: every pixel within tol (`got` = pixels outside, `first_bad` = where). `'max_dev'`: largest per-pixel deviation `<= tol` (from `want`, or from the region's own mean when `want=None`: a flatness test). `want=None, stat='mean'` returns statistics (mean/min/max/std) and no `ok` |
| `close(name, got, want, tol=0.5)` | any number(s): a measured position vs a formula |
| `diff(a, b, ..., max_mae=, max_pct=)` | with a threshold, a Result (below) |

## Geometry probes (where is it?)
| call | returns |
|---|---|
| `bbox(png, target, tol=2, rect=None, coverage=False, bg=None, want=None, px_tol=0.5)` | `Rec(found, x0, y0, x1, y1, w, h, cx, cy, count)`. `target` = colour (within `tol`), predicate `f(arr HxWx3) -> bool mask`, or a bool mask. Whole-pixel edges by default (x1 / y1 exclusive). `coverage=True`: **sub-pixel** edges from the anti-aliased boundary pixels for a colour target on a flat background (`bg` or the most common border colour); only pixels on the bg -> target colour line count, so other objects are ignored; exact for axis-aligned shapes (tested to 0.01 px). `want=(x0, y0, x1, y1)` turns it into a Result |
| `centroid(png, target, ..., coverage=False, want=(cx, cy))` | centre of mass (pixel centre = i + 0.5); `coverage=True` weights by anti-aliasing coverage |
| `edge(png, row=y or col=x, span=None, min_step=24, noise=2, which='first', want=pos)` | sub-pixel position of a colour step along one pixel row (scans x) or column (scans y); `which` = `'first'`, `'last'`, `'strongest'` or an index; `edges` lists all of them with from/to colours. Exact for anti-aliased and for blurred edges (50 % point). Needs one settled pixel on each side; a 1 px line: use `bbox` |

`rect=` limits the search and results stay in full-image coordinates. Nothing found is data (`found=False`), not an exception.

## Comparing
- `diff(a, b, tol=0, rect=None, heatmap_png=None, scale=64, max_mae=None, max_pct=None)`: `mae` (RGB, same number as `core.mae`),
  `rmse`, `max`, `pct_over` (% of pixels with any channel difference > tol), `channels` (MAE per r/g/b), `bias` (mean b - a per
  channel: positive = b brighter), `worst` (x, y). Sizes must match (`ValueError` otherwise). `heatmap_png` writes a heat map:
  black = identical, blue -> magenta -> orange -> white = difference up to `scale` code values (sqrt ramp, so one level shows).
  `heatmap(a, b, out_png, scale)` alone does the picture.
- `similarity(a, b, rect=None, align=0, min_score=None, map_png=None, tiles=8, scale='auto')`: **perceptual** similarity of `b`
  (our render) to `a` (the reference) as a percentage, for "does it look like the source" checks where pixel MAE is the wrong
  yardstick (a recreation of an AE / Resolve effect is a look-alike, 95-99 % is the goal). Parts, each 0..1: `structure` (mean
  SSIM of the luma, Gaussian sigma 1.5), `edges` (mean gradient-magnitude similarity, GMSD family; `gmsd` is its deviation),
  `color` (1 - mean CIE76 dE / 25; `de_mean`, `de_p95`). They fold into `100 * structure^0.4 * edges^0.3 * color^0.3`, once for
  the whole frame (`global`) and once per tile of a `tiles` x `tiles` grid (`worst_tile`, `worst_rect` in input px);
  **`score = (global + worst_tile) / 2`**, so one missing or wrong element pulls the score down even when the rest is right.
  `scale='auto'` area-averages both images to a short side of about 256 px first (Wang's viewing-distance rule: grain and
  sub-pixel edges count as much as the eye sees them at full-frame viewing); `scale=1` compares at full resolution (harsher).
  `align=n` searches the integer shift within +-n px that best lines `b` up with `a` (`shift`) and measures the overlap.
  `map_png` writes the per-pixel dissimilarity (1 - SSIM, same heat ramp). `min_score=95` makes it a Result.
  Calibration (tests/similarity, 1080p): identical 100; grain sd 6 ~97; a 1 px shift ~97; a sigma 1.5 blur ~96; brightness +6 ~96;
  a small hue shift on one card ~95; a missing bar or text row ~50-60; the card in the wrong colour ~30; unrelated images ~0.
  **It is a screening number, not a verdict:** always look at the `compare_sheet` (and `map_png`) too. A score above the bar
  with a visibly wrong frame means the frame is wrong.
- `compare_sheet(pairs, out_png, labels=None, cols=1, tile_w=640, zoom=None, frames=None, names=('ORIGINAL', 'RECREATION'))`:
  `pairs=[(reference, recreation), ...]`. **Always original / reference LEFT, recreation RIGHT.** Headers carry the name, the
  label (`labels[i]`, or `F####` from `frames[i]`, or the file stem) and the MAE. `cols` pairs per row. `zoom=(x, y, w, h)` (or one rect
  per pair) outlines the crop in magenta and adds nearest-neighbour enlarged crops below. The result's `pairs[i]` has the tile
  rects `[x, y, w, h]` (`left`, `right`, `zoom_left`, `zoom_right`) in sheet px.
- `contact_sheet(pngs, out_png, cols=4, labels=None, tile_w=320, frames=None)`: a grid for a quick look at many frames.
- `video(pngs, out_mp4, fps=30, max_mb=2)`: H.264 mp4 at most `max_mb` MB (re-encodes at lower bitrate / scale until it fits). Needs
  ffmpeg (`FFMPEG_EXE` or PATH, see `find_ffmpeg()`); without it the result is a SKIP (`skipped=True`, `ok=True`) with a clear message.

## Motion
- `track(pngs, target, tol=2, rect=None, coverage=False, bg=None, frames=None)`: list of `Rec(frame, found, x0, y0, x1, y1, cx, cy, mx, my, count)`,
  one per image (`cx, cy` = bbox centre, `mx, my` = centroid). `frame` = `frames[i]`, else the trailing digits of the file name (`F0010.png` -> 10), else
  the index. Use `coverage=True` for anti-aliased sub-pixel positions, `rect=` to look only where the object moves.
- `curve(keys, easing='linear')` -> `f(frame)`: the values `anim.ease(target, path, keys, curve)` produces (same CSS cubic-bezier
  maths; checked equal to `anim.cubic_bezier_value` to 1e-6 for every preset and custom curves). `easing` is one curve or one per segment
  (a list). It accepts every name the `curves` module accepts, so the curve you gave the animation can be given here as it is:
  the CSS names, the presets (`'ease-out-expo'`, `'cinema'`, `'pop'`, `'settle'`, ... and their no-dash aliases such as
  `'easeoutexpo'`), `(x1, y1, x2, y2)`, `'cubic-bezier(...)'`. With `curves.value` (the newer blender2dkits) it also takes the Blender
  native names (`'back-out'`, `'elastic-out'`, `'bounce-out'`, ...) and option forms (`('elastic-out', {'amplitude': 1})`), evaluated by
  `curves.value`; without it a native name raises `ValueError` and says so. An unknown name raises `ValueError: unknown curve ...`.
  The CSS names and four numbers evaluate exactly as before.
- `curve_error(trk, key, expected, tol=0.5)`: Result, max |measured - expected| over the frames in px. `key` is `'x0'`, `'y0'`, `'x1'`, `'y1'`,
  `'cx'`, `'cy'`, `'mx'` or `'my'`; `expected` is `f(frame)` or a list. A frame where the object was not found fails. Fields `max_err`,
  `worst_frame`, `measured`, `expected`, `errors`.

## Report: the pattern every script ends with
```python
r = check.Report('my scene', json='out/report.json')   # json optional
r.pixel(png, 960, 540, '#36c5f0')       # every function above that returns a Result / record is also a method: it runs and records it
r.add(check.pixel(png, 960, 540, '#36c5f0'))   # same thing, explicit; accepts a Result, a list of them, or a probe record (printed as INFO)
r.expect('layer count', len(rows) == 3, got=len(rows), want=3)
r.note('measured by eye: looks right')
r.exit()    # prints "my scene: 7 PASS, 0 FAIL, 1 SKIP -> out/report.json", writes the JSON, sys.exit(1) on any FAIL
```
`r.ok`, `r.failed`, `r.summary()`, `r.to_dict()`, `r.write_json(path)`, `r.assert_ok()`. Each check prints one line as it is added.

## Recipe: after every change
1. **Render key frames**, not everything: the first frame, the last, each cut, and 2-3 mid-motion frames (`core.render(sc, [1, 12, 24, 30], out)`).
2. **Probe 3-5 pixels** whose colour you know from the code: the background, the centre of the thing you changed, one place that must stay
   empty. `r.pixels_at(png, [(960, 540, '#36c5f0'), (20, 20, '#101418')])`.
3. **Check where the moving things are against the formula**: `trk = check.track(paths, '#ffffff', coverage=True, rect=(0, 0, 1920, 100))`,
   `r.curve_error(trk, 'x0', check.curve([(1, 100), (30, 900)], 'ease-out'), tol=0.6)`. For a static layout: `r.bbox(png, '#36c5f0', want=(760, 390, 1160, 690))`.
4. **Compare with the reference** when there is one: `r.diff(ref, mine, max_mae=1.0, heatmap_png='out/heat.png')`.
5. **Make the sheet for the human**: `r.compare_sheet([(ref_a, mine_a), (ref_b, mine_b)], 'out/sheet.png', frames=[879, 880], cols=1, zoom=(x, y, w, h))`
   (original left, recreation right), plus `r.contact_sheet(paths, 'out/contact.png')` or `r.video(paths, 'out/preview.mp4', fps=30)`.
6. `r.exit()`, and tell the human what you rendered, what passed, and what you did not check.

## Test
`python tools/run.py tests/check/run.py` (also runs under plain Python with numpy; the Blender part is then skipped): PNG reader (every filter,
RGBA, 16-bit, vs `core.pixels`), pixel / region tolerance edges, bbox / centroid / edge on an exact anti-aliased rectangle (error < 0.01 px) and a
blurred step, diff vs numpy, sheet layout (left / right, sizes, zoom, grid), a 5-frame eased track vs the formula (synthetic: 0.02 px; real Eevee
render: 0.34 px, the render rounds positions to whole pixels), Report exit codes and JSON, and a tiny real render with `core`.
`tests/check/example_minimal_with_check.py` is `skill/examples/01_minimal.py` rewritten with this module.
