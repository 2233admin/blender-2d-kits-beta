# SPDX-License-Identifier: GPL-3.0-or-later
"""blender2dkits.kits.analytical_grid -- Analytical industrial data graphic sub-techniques.

NumPy is the ONLY dependency, so every sub-technique runs identically in plain Python and in Blender background
Python. Lines are crisp, hard-edged pixel lines (nearest-pixel sampling, NOT anti-aliased): for finer lines draw on a
canvas ``k`` times larger and shrink it with ``downsample_box`` (box filter) afterwards. The glow is a separable box blur
applied twice (an approximate Gaussian).

Every sub-technique draws IN PLACE on a float32 [0,1] HxWx3 canvas that you own (the grid, orbit, ring, wireframes,
waveform, disc and callouts overwrite the pixels under their strokes; none of them fills the whole canvas). The colours in
the signatures are only the defaults of the source design (cool grey on charcoal): pass your own colours for another
picture, and ``alpha=`` (0..1) to mix a stroke with what is underneath. To composite the result yourself (over a photo,
with Screen / Add / Multiply) draw onto a transparent layer with ``draw_on_transparent`` and put it down with
``composite_rgba``.

Sub-techniques (each callable standalone on any float32 [0,1] HxWx3 canvas):
- ``render_ortho_local_grid``  : breathing-margin orthogonal grid with 5-cell major/minor hierarchy
- ``build_topo_contour_field`` : organic multi-octave elevation field + iso-contour extraction (``seed``, ``center``)
- ``draw_tilted_orbit_ring``   : tilted elliptical orbital ring with optional radial tick marks
- ``draw_negative_disc_anchor``: dark counterweight disc (default #030304 over charcoal #18191B) with concentric
                                 instrument rings + a bright core (every colour is a parameter)
- ``project_3d_points``        : lightweight perspective camera projection for 3D wireframes
- ``draw_wireframe_ridge``     : 3D twin-peak topographic ridge wireframe
- ``draw_wireframe_cube``      : 3D rotating perspective bounding cube wireframe
- ``draw_signal_waveform``     : expressive oscilloscope / calligraphy signal curve
- ``draw_fui_node_callouts``   : square anchor nodes, leader lines, short codes (5x7 bitmap font, capitals and digits only,
                                 see ``kits/_mono_font.py``) and a hollow dot matrix
- ``apply_additive_glow``      : fast separable Gaussian bloom composite for bright nodes/cores (``blend='add'|'screen'``)
- ``draw_on_transparent`` / ``composite_rgba`` / ``downsample_box`` : transparent-layer and compositing helpers
"""
import math
import numpy as np

from ._mono_font import draw_text_mono

__all__ = [
    'CHARCOAL_BG', 'PURE_BLACK_ANCHOR',
    'draw_line_aa', 'draw_circle_outline', 'draw_filled_disc',
    'render_ortho_local_grid', 'build_topo_contour_field', 'draw_tilted_orbit_ring',
    'draw_negative_disc_anchor', 'project_3d_points', 'build_ridge_mesh',
    'draw_wireframe_ridge', 'draw_wireframe_cube', 'draw_signal_waveform',
    'draw_fui_node_callouts', 'apply_additive_glow',
    'draw_on_transparent', 'composite_rgba', 'downsample_box',
    'PLUGIN', 'register',
]

CHARCOAL_BG = (24 / 255.0, 25 / 255.0, 27 / 255.0)
PURE_BLACK_ANCHOR = (3 / 255.0, 3 / 255.0, 4 / 255.0)

_CUBE_VERTS = np.array(
    [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1],  [1, -1, 1],  [1, 1, 1],  [-1, 1, 1],
    ],
    dtype=np.float32,
)
_CUBE_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def _col_f32(color) -> np.ndarray:
    c = np.asarray(color, dtype=np.float32)
    if c.shape != (3,):
        raise ValueError('expected RGB 3-tuple')
    return c / 255.0 if c.max() > 1.0 else c


def _alpha(alpha) -> float:
    return max(0.0, min(1.0, float(alpha)))


def _blend_mask(canvas, bx0, by0, mask, col, alpha):
    """Write ``col`` where ``mask`` (a bool patch whose top-left is (bx0, by0)) is set: overwrite at alpha 1, else mix once."""
    sub = canvas[by0:by0 + mask.shape[0], bx0:bx0 + mask.shape[1]]
    if alpha >= 0.999:
        sub[mask] = col
    else:
        sub[mask] = sub[mask] * (1.0 - alpha) + col * alpha


def _segment_samples(x0, y0, x1, y1):
    dist = math.hypot(x1 - x0, y1 - y0)
    steps = max(2, int(math.ceil(dist * 1.5)) + 1)
    return (np.rint(np.linspace(x0, x1, steps)).astype(np.int32),
            np.rint(np.linspace(y0, y1, steps)).astype(np.int32))


def _stroke_polyline(canvas, pts_x, pts_y, color, width, alpha):
    """Stroke the polyline (pts_x[i], pts_y[i]) as ONE mask, so overlapping samples and joints never blend twice."""
    H, W = canvas.shape[:2]
    xs_l, ys_l = [], []
    for i in range(len(pts_x) - 1):
        sx, sy = _segment_samples(float(pts_x[i]), float(pts_y[i]), float(pts_x[i + 1]), float(pts_y[i + 1]))
        xs_l.append(sx)
        ys_l.append(sy)
    if not xs_l:
        return
    xs, ys = np.concatenate(xs_l), np.concatenate(ys_l)
    r = max(0, (int(width) - 1) // 2)
    bx0, bx1 = max(0, int(xs.min()) - r), min(W - 1, int(xs.max()) + r)
    by0, by1 = max(0, int(ys.min()) - r), min(H - 1, int(ys.max()) + r)
    if bx0 > bx1 or by0 > by1:
        return
    mask = np.zeros((by1 - by0 + 1, bx1 - bx0 + 1), dtype=bool)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            xx, yy = xs + dx, ys + dy
            ok = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
            if np.any(ok):
                mask[yy[ok] - by0, xx[ok] - bx0] = True
    _blend_mask(canvas, bx0, by0, mask, _col_f32(color), _alpha(alpha))


def draw_line_aa(canvas: np.ndarray, p0, p1, color, *, width: int = 1, alpha: float = 1.0):
    """Draw a crisp, hard-edged segment on a float32 [0,1] HxWx3 canvas (vectorized dense sampling, nearest pixel).

    Despite the historical name the line is NOT anti-aliased; draw on a larger canvas and ``downsample_box`` it for soft
    edges. ``width`` counts odd pixel diameters: 1-2 -> 1 px, 3-4 -> 3 px, 5-6 -> 5 px. ``alpha`` mixes the stroke with
    the canvas (0 = nothing, 1 = overwrite); a wide stroke is blended once, not once per overlapping sample.
    """
    _stroke_polyline(canvas, (p0[0], p1[0]), (p0[1], p1[1]), color, width, alpha)


def draw_circle_outline(canvas: np.ndarray, cx: float, cy: float, radius: float, color, *, width: int = 1,
                        steps: int = 128, alpha: float = 1.0):
    if radius <= 0.5:
        return
    ang = np.linspace(0.0, 2.0 * math.pi, steps + 1, dtype=np.float32)
    _stroke_polyline(canvas, cx + radius * np.cos(ang), cy + radius * np.sin(ang), color, width, alpha)


def draw_filled_disc(canvas: np.ndarray, cx: float, cy: float, radius: float, color, *, alpha: float = 1.0):
    """Draw a solid disc with a 1 px soft edge onto a float32 [0,1] canvas; ``alpha`` scales the whole disc."""
    if radius <= 0.5:
        return
    H, W = canvas.shape[:2]
    x0 = max(0, int(math.floor(cx - radius - 2)))
    y0 = max(0, int(math.floor(cy - radius - 2)))
    x1 = min(W, int(math.ceil(cx + radius + 2)))
    y1 = min(H, int(math.ceil(cy + radius + 2)))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    cov = np.clip(radius + 0.5 - dist, 0.0, 1.0)[..., None]
    a = _alpha(alpha)
    if a < 0.999:
        cov = cov * a
    col = _col_f32(color)
    patch = canvas[y0:y1, x0:x1]
    canvas[y0:y1, x0:x1] = patch * (1.0 - cov) + col * cov


def _fill_rect(canvas, x0, y0, x1, y1, col, alpha):
    """Fill the pixel rectangle [x0:x1, y0:y1] (clipped) with ``col`` (a float32 RGB triple), mixed by ``alpha``."""
    H, W = canvas.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x0 >= x1 or y0 >= y1:
        return
    if alpha >= 0.999:
        canvas[y0:y1, x0:x1] = col
    else:
        canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1.0 - alpha) + col * alpha


# ---------------------------------------------------------
# Transparent-layer helpers (for compositing the drawings over anything)
# ---------------------------------------------------------

def draw_on_transparent(draw_fn, size, *args, **kwargs) -> np.ndarray:
    """Run any ``draw_*`` function on a transparent layer and return float32 straight-alpha RGBA (H, W, 4).

    ``draw_fn(canvas, *args, **kwargs)`` is called with a fresh HxWx3 canvas as its first argument (``size = (width,
    height)``); everything else is passed on, so ``draw_on_transparent(draw_wireframe_ridge, (1920, 1080), (1500, 540),
    rot_y=0.55, color=(255, 255, 255), alpha=0.8)`` gives the ridge alone. The layer is recovered by drawing once on
    black and once on white (exact for opaque strokes and for ``alpha`` < 1), so ``draw_fn`` must only write to the
    canvas it gets and must not read other state; a ``glow=`` buffer you pass in is written twice (same values).
    Put the layer on a picture with ``composite_rgba``.
    """
    w, h = int(size[0]), int(size[1])
    black = np.zeros((h, w, 3), dtype=np.float32)
    white = np.ones((h, w, 3), dtype=np.float32)
    draw_fn(black, *args, **kwargs)
    draw_fn(white, *args, **kwargs)
    a = np.clip(1.0 - (white - black).mean(axis=-1), 0.0, 1.0)
    rgb = np.where(a[..., None] > 1e-6, black / np.maximum(a[..., None], 1e-6), 0.0)
    out = np.empty((h, w, 4), dtype=np.float32)
    out[..., :3] = np.clip(rgb, 0.0, 1.0)
    out[..., 3] = a
    return out


def composite_rgba(canvas: np.ndarray, layer: np.ndarray, *, blend: str = 'normal', opacity: float = 1.0,
                   origin=(0, 0)) -> np.ndarray:
    """Composite a straight-alpha float32 RGBA ``layer`` onto the float32 RGB ``canvas`` IN PLACE and return it.

    ``blend``: ``'normal'``, ``'add'``, ``'screen'`` or ``'multiply'``; ``opacity`` scales the layer's alpha; ``origin``
    = (x, y) of the layer's top-left corner on the canvas (the layer may hang over the edge).
    """
    H, W = canvas.shape[:2]
    lh, lw = layer.shape[:2]
    ox, oy = int(origin[0]), int(origin[1])
    x0, y0, x1, y1 = max(0, ox), max(0, oy), min(W, ox + lw), min(H, oy + lh)
    if x0 >= x1 or y0 >= y1:
        return canvas
    sub = layer[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    a = (sub[..., 3:4] * _alpha(opacity)).astype(np.float32)
    src = sub[..., :3]
    dst = canvas[y0:y1, x0:x1]
    if blend == 'normal':
        res = dst * (1.0 - a) + src * a
    elif blend == 'add':
        res = dst + src * a
    elif blend == 'screen':
        res = 1.0 - (1.0 - dst) * (1.0 - src * a)
    elif blend == 'multiply':
        res = dst * (1.0 - a) + dst * src * a
    else:
        raise ValueError(f"blend must be 'normal', 'add', 'screen' or 'multiply' (got {blend!r})")
    canvas[y0:y1, x0:x1] = np.clip(res, 0.0, 1.0)
    return canvas


def downsample_box(img: np.ndarray, factor: int = 2) -> np.ndarray:
    """Shrink an HxWxC float image by an integer ``factor`` with a box filter (the way to get soft, thin lines: draw on a
    canvas ``factor`` times larger with ``width`` and radii scaled up, then call this). H and W are cropped to multiples."""
    f = int(factor)
    if f < 1:
        raise ValueError('factor must be >= 1')
    if f == 1:
        return img
    h, w = img.shape[0] // f * f, img.shape[1] // f * f
    a = img[:h, :w].astype(np.float32)
    return a.reshape(h // f, f, w // f, f, *img.shape[2:]).mean(axis=(1, 3)).astype(np.float32)


# ---------------------------------------------------------
# Sub-technique 1: Localized Orthogonal Engineering Grid
# ---------------------------------------------------------

def render_ortho_local_grid(canvas: np.ndarray, rect, *, cell: int = 26, major_every: int = 5,
                            reveal: float = 1.0, minor_color=(64, 67, 72),
                            major_color=(96, 100, 108), frame_color=(138, 142, 148),
                            minor_width: int = 1, major_width: int = 2, frame_width: int = 1,
                            alpha: float = 1.0):
    """Draw a breathing-margin orthogonal grid block with horizontal scan reveal.

    Draws only inside ``rect = (x0, y0, x1, y1)``; nothing outside it is touched. Colours are RGB 0..255 (or 0..1) and the
    defaults are a faint grey tuned for the charcoal source design, so pick lines that read on YOUR background (darker
    than a light picture, lighter than a dark one). Widths follow ``draw_line_aa`` (1-2 -> 1 px, 3-4 -> 3 px). ``alpha``
    mixes every line with the canvas. Animate ``reveal`` (0..1) after passing a time value through a curve.
    """
    x0, y0, x1, y1 = [int(v) for v in rect]
    if cell < 2 or x1 <= x0 or y1 <= y0:
        raise ValueError('invalid grid rect or cell size')
    cur_x1 = int(x0 + (x1 - x0) * max(0.0, min(1.0, reveal)))
    if cur_x1 <= x0 + 2:
        return
    for idx, x in enumerate(range(x0, cur_x1 + 1, cell)):
        is_maj = (major_every > 0 and idx % major_every == 0)
        draw_line_aa(canvas, (x, y0), (x, y1), major_color if is_maj else minor_color,
                     width=major_width if is_maj else minor_width, alpha=alpha)
    for idx, y in enumerate(range(y0, y1 + 1, cell)):
        is_maj = (major_every > 0 and idx % major_every == 0)
        draw_line_aa(canvas, (x0, y), (cur_x1, y), major_color if is_maj else minor_color,
                     width=major_width if is_maj else minor_width, alpha=alpha)
    for p0, p1 in [((x0, y0), (cur_x1, y0)), ((x0, y1), (cur_x1, y1)), ((x0, y0), (x0, y1)), ((cur_x1, y0), (cur_x1, y1))]:
        draw_line_aa(canvas, p0, p1, frame_color, width=frame_width, alpha=alpha)


# ---------------------------------------------------------
# Sub-technique 2 & 3: Organic Topographic Contours & Tilted Orbit
# ---------------------------------------------------------

def build_topo_contour_field(w: int, h: int, *, phase: float = 0.0, n_levels: int = 24,
                             thresh: float = 0.055, seed=None, center=(0.5, 0.5)) -> np.ndarray:
    """Return float32 [0,1] HxW iso-contour line intensity from multi-octave organic field.

    ``seed``: None keeps the original landscape; an int shifts the phase of every octave (a different, reproducible
    landscape for each seed). ``center``: (cx, cy) as fractions of width / height where the peak sits (default the middle).
    ``phase`` breathes the field over time; ``n_levels`` is the number of contour lines, ``thresh`` their thickness.
    The result is an intensity map: multiply it by a colour and add / screen it where you want it, it is not drawn on a canvas.
    """
    if w < 8 or h < 8 or n_levels < 1 or thresh <= 0:
        raise ValueError('invalid contour dimensions or level parameters')
    if seed is None:
        p1 = p2 = p3 = p4 = p5 = 0.0
    else:
        p1, p2, p3, p4, p5 = (float(v) for v in np.random.default_rng(int(seed)).uniform(0.0, 2.0 * math.pi, 5))
    cx, cy = float(center[0]), float(center[1])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / w - cx) * 2.0
    ny = (yy / h - cy) * 2.0
    r = np.sqrt((nx * 1.05) ** 2 + (ny * 1.15) ** 2)
    ang = np.arctan2(ny, nx)
    w1 = 0.22 * np.sin(3.0 * ang + 2.4 * r + phase + p1)
    w2 = 0.14 * np.cos(5.0 * ang - 3.6 * r - phase * 0.7 + p2)
    w3 = 0.09 * np.sin(7.0 * nx + 4.5 * ny + phase * 0.5 + p3)
    w4 = 0.07 * np.cos(9.0 * ny - 6.0 * nx - phase * 0.4 + p4)
    w5 = 0.05 * np.sin(13.0 * nx + 11.0 * ny + 1.2 + p5)
    elev = np.exp(-((r + w1 * 0.45 + w2 * 0.30) ** 2) * 1.45) + 0.18 * w3 + 0.14 * w4 + 0.08 * w5
    mask = np.clip(1.0 - np.maximum(0.0, (r + w1 * 0.5 + w2 * 0.3 - 0.72) / 0.28), 0.0, 1.0)
    field = elev * mask
    scaled = field * float(n_levels)
    frac = np.abs(scaled - np.round(scaled))
    line = np.clip(1.0 - frac / float(thresh), 0.0, 1.0)
    return (line * np.clip((field - 0.06) / 0.10, 0.0, 1.0)).astype(np.float32)


def draw_tilted_orbit_ring(canvas: np.ndarray, center, rx: float, ry: float, rot_deg: float,
                           color=None, *, width: int = 1, ticks: int = 0,
                           tick_len: float = 12.0, tick_phase: float = 0.0,
                           tick_color=None, alpha: float = 1.0):
    """Draw a tilted elliptical orbit with optional inner radial graduations.

    ``color`` None = the source grey (165, 168, 174). ``tick_color`` None = the source tick grey (145, 148, 154) when
    ``color`` is None, otherwise ``color`` x 0.88, so ticks follow a colour you choose. ``alpha`` mixes ring and ticks.
    """
    cx, cy = float(center[0]), float(center[1])
    ring_col = (165, 168, 174) if color is None else color
    if tick_color is None:
        tick_color = (145, 148, 154) if color is None else _col_f32(color) * 0.88
    rad = math.radians(rot_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    ang = np.linspace(0.0, 2.0 * math.pi, 161, dtype=np.float32)
    px, py = rx * np.cos(ang), ry * np.sin(ang)
    xs = cx + px * ca - py * sa
    ys = cy + px * sa + py * ca
    _stroke_polyline(canvas, xs, ys, ring_col, width, alpha)
    if ticks > 0:
        for m in range(ticks):
            a = 2.0 * math.pi * m / ticks + tick_phase
            p1x, p1y = rx * math.cos(a), ry * math.sin(a)
            p2x, p2y = max(1.0, rx - tick_len) * math.cos(a), max(1.0, ry - tick_len * 0.65) * math.sin(a)
            draw_line_aa(
                canvas,
                (cx + p1x * ca - p1y * sa, cy + p1x * sa + p1y * ca),
                (cx + p2x * ca - p2y * sa, cy + p2x * sa + p2y * ca),
                tick_color, width=1, alpha=alpha,
            )


# ---------------------------------------------------------
# Sub-technique 4: Heavy Pure-Black Counterweight Disc Anchor
# ---------------------------------------------------------

_DEFAULT_INNER_RINGS = ((0.74, (36, 38, 42)), (0.46, (58, 60, 66)), (0.28, (92, 96, 104)))


def draw_negative_disc_anchor(canvas: np.ndarray, glow: np.ndarray | None, center, radius: float,
                              *, core_ratio: float = 0.13, disc_color=PURE_BLACK_ANCHOR,
                              ring_color=(105, 108, 114), inner_rings=_DEFAULT_INNER_RINGS,
                              core_color=(250, 252, 255), glow_color=(235, 240, 248), alpha: float = 1.0):
    """Suppress busy background lines with a solid disc + concentric rings + a bright core.

    The default is a near-black disc (``disc_color``) with grey rings and an off-white core, made for a charcoal
    background: on a light picture pass a light ``disc_color`` and darker rings / core, or pass ``alpha`` < 1 to tint
    rather than blank what is behind. ``inner_rings`` = ((radius fraction, colour), ...) (``()`` = none). ``glow`` is an
    optional same-size buffer that receives a disc of ``glow_color`` (feed it to ``apply_additive_glow``).
    """
    cx, cy = float(center[0]), float(center[1])
    if radius <= 2.0:
        return
    a = _alpha(alpha)
    draw_filled_disc(canvas, cx, cy, radius, disc_color, alpha=a)
    draw_circle_outline(canvas, cx, cy, radius, ring_color, width=1, alpha=a)
    for frac, col in inner_rings:
        draw_circle_outline(canvas, cx, cy, radius * frac, col, width=1, alpha=a)
    core_r = max(2.0, radius * float(core_ratio))
    draw_filled_disc(canvas, cx, cy, core_r, core_color, alpha=a)
    if glow is not None:
        draw_filled_disc(glow, cx, cy, core_r * 2.1, glow_color, alpha=a)


# ---------------------------------------------------------
# Sub-technique 5: Real 3D Perspective Wireframe Ridge & Cubes
# ---------------------------------------------------------

def project_3d_points(pts, *, rot_y: float, rot_x: float, cam_dist: float, center, scale: float):
    """Project (N, 3) 3D points to 2D screen coordinates (sx, sy, depth)."""
    p = np.asarray(pts, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError('pts must have shape (N, 3)')
    cy_a, sy_a = math.cos(rot_y), math.sin(rot_y)
    cx_a, sx_a = math.cos(rot_x), math.sin(rot_x)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    x1 = x * cy_a + z * sy_a
    z1 = -x * sy_a + z * cy_a
    y2 = y * cx_a - z1 * sx_a
    z2 = y * sx_a + z1 * cx_a
    f = float(scale) / np.maximum(float(cam_dist) - z2, 0.5)
    return float(center[0]) + x1 * f, float(center[1]) - y2 * f, z2


def build_ridge_mesh(nu: int = 28, nv: int = 24):
    u = np.linspace(-1.45, 1.45, nu, dtype=np.float32)
    v = np.linspace(-1.15, 1.15, nv, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    p1 = 1.05 * np.exp(-((uu + 0.18) ** 2 * 1.9 + (vv - 0.08) ** 2 * 2.8))
    p2 = 0.55 * np.exp(-((uu - 0.55) ** 2 * 3.2 + (vv + 0.25) ** 2 * 3.5))
    ripple = 0.07 * np.sin(uu * 6.5) * np.cos(vv * 7.0) * np.exp(-(uu ** 2 + vv ** 2) * 0.8)
    return uu, vv, (p1 + p2 + ripple - 0.22).astype(np.float32)


def draw_wireframe_ridge(canvas: np.ndarray, center, *, scale: float = 950.0, rot_y: float = 0.45,
                         rot_x: float = 0.48, height_scale: float = 1.0, nu: int = 26, nv: int = 22,
                         color=None, cross_color=None, shade: bool = True, width: int = 1,
                         cam_dist: float = 5.2, alpha: float = 1.0):
    """Draw the twin-peak ridge wireframe.

    ``color`` None = the source's cool grey ramp (rows get brighter toward the viewer, 135..210) and (128, 132, 138)
    cross lines. With a ``color`` every row uses it, dimmed along the same ramp when ``shade`` (set ``shade=False`` for a
    flat colour); ``cross_color`` None = ``color`` x 0.61 (the source ratio of cross to row lines).
    """
    uu, vv, hh = build_ridge_mesh(nu, nv)
    h_scaled = hh * float(height_scale)
    rows, cols = uu.shape
    base = None if color is None else _col_f32(color)
    cross = (128, 132, 138) if (color is None and cross_color is None) else (
        _col_f32(cross_color) if cross_color is not None else base * 0.61)
    for i in range(rows):
        pts = np.stack([uu[i], h_scaled[i], vv[i]], axis=-1)
        sx, sy, _ = project_3d_points(pts, rot_y=rot_y, rot_x=rot_x, cam_dist=cam_dist, center=center, scale=scale)
        bright = int(135 + 75 * (i / max(1, rows - 1)))
        if base is None:
            col = (bright, bright + 2, bright + 6)
        else:
            col = base * (bright / 210.0) if shade else base
        _stroke_polyline(canvas, sx, sy, col, width, alpha)
    for j in range(0, cols, 2):
        pts = np.stack([uu[:, j], h_scaled[:, j], vv[:, j]], axis=-1)
        sx, sy, _ = project_3d_points(pts, rot_y=rot_y, rot_x=rot_x, cam_dist=cam_dist, center=center, scale=scale)
        _stroke_polyline(canvas, sx, sy, cross, width, alpha)


def draw_wireframe_cube(canvas: np.ndarray, center, *, size: float = 0.42, scale: float = 900.0,
                        rot_y: float = 0.35, rot_x: float = 0.28, color=(205, 210, 218),
                        width: int = 1, cam_dist: float = 4.4, alpha: float = 1.0):
    """Project and draw a 3D wireframe bounding cube; return projected (8, 2) screen vertices."""
    sx, sy, _ = project_3d_points(_CUBE_VERTS * float(size), rot_y=rot_y, rot_x=rot_x,
                                  cam_dist=cam_dist, center=center, scale=scale)
    for a, b in _CUBE_EDGES:
        draw_line_aa(canvas, (sx[a], sy[a]), (sx[b], sy[b]), color, width=width, alpha=alpha)
    return np.stack([sx, sy], axis=-1)


# ---------------------------------------------------------
# Sub-technique 6: Signal Waveform, FUI Nodes & Additive Glow
# ---------------------------------------------------------

def draw_signal_waveform(canvas: np.ndarray, p0, p1, *, phase: float = 0.0, reveal: float = 1.0,
                         amplitude: float = 42.0, color=(238, 242, 246), width: int = 1, alpha: float = 1.0):
    """Draw an organic oscilloscope / calligraphic signal curve from ``p0`` to ``p1`` (``reveal`` 0..1 draws it on)."""
    n = max(2, int(140 * max(0.0, min(1.0, reveal))))
    u = np.linspace(0.0, 1.0, 140, dtype=np.float32)[:n]
    xs = float(p0[0]) + u * (float(p1[0]) - float(p0[0]))
    base_y = float(p0[1]) + u * (float(p1[1]) - float(p0[1]))
    spike = (
        amplitude * np.sin(u * 23.0 + phase * 2.2) * np.exp(-((u - 0.36) ** 2) * 35.0)
        + amplitude * 1.35 * np.cos(u * 31.0 - phase * 2.8) * np.exp(-((u - 0.58) ** 2) * 42.0)
        + amplitude * 0.38 * np.sin(u * 14.0 + phase * 1.4)
    )
    ys = base_y + spike
    _stroke_polyline(canvas, xs, ys, color, width, alpha)


def draw_fui_node_callouts(canvas: np.ndarray, glow: np.ndarray | None, nodes, edges, *,
                           codes=(), dot_matrix_origin=None, reveal: float = 1.0, node_size: int = 10,
                           line_color=(195, 200, 208), node_color=(246, 248, 250), glow_color=(225, 232, 242),
                           code_color=(240, 243, 248), dot_color=(195, 200, 206), line_width: int = 1,
                           dot_matrix_shape=(2, 4), dot_pitch: float = 24.0, dot_radius: float = 7.5,
                           alpha: float = 1.0):
    """Draw leader lines, square anchor nodes, short codes and a hollow dot matrix.

    Every colour defaults to the near-white of the source design (made for a dark ground); pass your own for another
    picture. ``codes`` = ((text, (x, y), scale), ...) in the built-in 5x7 bitmap font (capitals, digits and ``. , : - _ + =
    * / # % @ " ( ) < >`` only; anything else is skipped, see ``kits/_mono_font.py``). ``dot_matrix_shape`` = (rows, cols).
    ``glow`` (optional buffer) receives ``glow_color`` squares at the nodes for ``apply_additive_glow``; ``alpha`` mixes the
    strokes, nodes, codes and dots with the canvas (and scales the glow squares).
    """
    rev = max(0.0, min(1.0, float(reveal)))
    a = _alpha(alpha)
    for ea, eb in edges:
        x0, y0 = nodes[ea]
        x1, y1 = nodes[eb]
        draw_line_aa(canvas, (x0, y0), (x0 + (x1 - x0) * rev, y0 + (y1 - y0) * rev), line_color,
                     width=line_width, alpha=a)
    r = max(2, int(node_size) // 2)
    if rev > 0.3:
        ncol, gcol = _col_f32(node_color), _col_f32(glow_color)
        for nx, ny in nodes:
            ix, iy = int(round(nx)), int(round(ny))
            _fill_rect(canvas, ix - r, iy - r, ix + r + 1, iy + r + 1, ncol, a)
            if glow is not None:
                gr = r + 4
                _fill_rect(glow, ix - gr, iy - gr, ix + gr + 1, iy + gr + 1, gcol * a, 1.0)
    for text, (tx, ty), sc in codes:
        draw_text_mono(canvas, int(tx), int(ty), text, code_color, scale=sc, alpha=a)
    if dot_matrix_origin is not None:
        ox, oy = dot_matrix_origin
        for row in range(int(dot_matrix_shape[0])):
            for col in range(int(dot_matrix_shape[1])):
                draw_circle_outline(canvas, ox + col * dot_pitch, oy + row * dot_pitch, dot_radius, dot_color,
                                    width=1, steps=36, alpha=a)


def apply_additive_glow(canvas: np.ndarray, glow: np.ndarray, *, radius: int = 12, strength: float = 0.65,
                        blend: str = 'add') -> np.ndarray:
    """Blur ``glow`` (two separable box passes, an approximate Gaussian) and combine it with ``canvas``; returns a new array.

    ``blend='add'`` (default) adds the bloom, which clips to white on a bright canvas; ``'screen'`` composites it as
    1 - (1 - canvas)(1 - bloom), which never overexposes and suits mid-tone and light pictures.
    """
    if canvas.shape != glow.shape:
        raise ValueError('canvas and glow must share the same shape')
    if blend not in ('add', 'screen'):
        raise ValueError(f"blend must be 'add' or 'screen' (got {blend!r})")
    out = glow.astype(np.float32, copy=False)
    r = max(0, int(radius))
    if r > 0:
        n = 2 * r + 1
        for _ in range(2):
            for axis in (0, 1):
                pads = [(0, 0), (0, 0), (0, 0)]
                pads[axis] = (r + 1, r)
                s = np.pad(out, pads, mode='edge').swapaxes(axis, 0).cumsum(0, dtype=np.float64)
                out = ((s[n:] - s[:-n]) / n).astype(np.float32).swapaxes(axis, 0)
    if blend == 'screen':
        return np.clip(1.0 - (1.0 - canvas) * (1.0 - np.clip(out * float(strength), 0.0, 1.0)), 0.0, 1.0).astype(np.float32)
    return np.clip(canvas + out * float(strength), 0.0, 1.0).astype(np.float32)


PLUGIN = {
    'id': 'analytical_grid',
    'version': '1.0.0',
    'min_toolkit': '0.1.0',
    'effects': [],
    'layers': [
        'render_ortho_local_grid', 'build_topo_contour_field', 'draw_negative_disc_anchor',
        'draw_wireframe_ridge', 'draw_wireframe_cube', 'draw_fui_node_callouts',
    ],
    'doc': 'Analytical industrial data graphic kit (local ortho grid, topo contours, disc anchor, 3D wireframe projection & FUI callouts; colours and alpha are parameters)',
}


def register():
    return PLUGIN
