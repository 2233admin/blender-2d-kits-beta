# SPDX-License-Identifier: GPL-3.0-or-later
"""blender2dkits.kits.analytical_grid -- Analytical industrial data graphic sub-techniques.

NumPy is the ONLY dependency so every sub-technique runs identically in plain
Python and Blender background Python (with built-in 2x supersampled crisp line
drawing and separable glow).

Sub-techniques (each callable standalone on any float32 [0,1] HxWx3 canvas):
- ``render_ortho_local_grid``  : breathing-margin orthogonal grid with 5-cell major/minor hierarchy
- ``build_topo_contour_field`` : organic multi-octave elevation field + iso-contour extraction
- ``draw_tilted_orbit_ring``   : tilted elliptical orbital ring with optional radial tick marks
- ``draw_negative_disc_anchor``: pure-black (#030304) counterweight disc over charcoal (#18191B)
                                 with concentric dark instrument rings + glowing white core
- ``project_3d_points``        : lightweight perspective camera projection for 3D wireframes
- ``draw_wireframe_ridge``     : 3D twin-peak topographic ridge wireframe
- ``draw_wireframe_cube``      : 3D rotating perspective bounding cube wireframe
- ``draw_signal_waveform``     : expressive oscilloscope / calligraphy signal curve
- ``draw_fui_node_callouts``   : glowing white square anchor nodes, leader lines, Fxx codes & 2x4 dot matrix
- ``apply_additive_glow``      : fast separable Gaussian bloom composite for bright nodes/cores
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


def draw_line_aa(canvas: np.ndarray, p0, p1, color, *, width: int = 1, alpha: float = 1.0):
    """Draw a crisp segment on float32 [0,1] HxWx3 canvas using vectorized dense sampling."""
    H, W = canvas.shape[:2]
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dist = math.hypot(x1 - x0, y1 - y0)
    steps = max(2, int(math.ceil(dist * 1.5)) + 1)
    xs = np.rint(np.linspace(x0, x1, steps)).astype(np.int32)
    ys = np.rint(np.linspace(y0, y1, steps)).astype(np.int32)
    col = _col_f32(color)
    r = max(0, (int(width) - 1) // 2)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            xx, yy = xs + dx, ys + dy
            ok = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
            if not np.any(ok):
                continue
            if alpha >= 0.999:
                canvas[yy[ok], xx[ok]] = col
            else:
                canvas[yy[ok], xx[ok]] = canvas[yy[ok], xx[ok]] * (1.0 - alpha) + col * alpha


def draw_circle_outline(canvas: np.ndarray, cx: float, cy: float, radius: float, color, *, width: int = 1, steps: int = 128):
    if radius <= 0.5:
        return
    ang = np.linspace(0.0, 2.0 * math.pi, steps + 1, dtype=np.float32)
    pts = list(zip((cx + radius * np.cos(ang)).tolist(), (cy + radius * np.sin(ang)).tolist()))
    for a, b in zip(pts[:-1], pts[1:]):
        draw_line_aa(canvas, a, b, color, width=width)


def draw_filled_disc(canvas: np.ndarray, cx: float, cy: float, radius: float, color):
    """Draw an anti-aliased solid filled disc onto float32 [0,1] canvas."""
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
    col = _col_f32(color)
    patch = canvas[y0:y1, x0:x1]
    canvas[y0:y1, x0:x1] = patch * (1.0 - cov) + col * cov


# ---------------------------------------------------------
# Sub-technique 1: Localized Orthogonal Engineering Grid
# ---------------------------------------------------------

def render_ortho_local_grid(canvas: np.ndarray, rect, *, cell: int = 26, major_every: int = 5,
                            reveal: float = 1.0, minor_color=(64, 67, 72),
                            major_color=(96, 100, 108), frame_color=(138, 142, 148)):
    """Draw a breathing-margin orthogonal grid block with horizontal scan reveal."""
    x0, y0, x1, y1 = [int(v) for v in rect]
    if cell < 2 or x1 <= x0 or y1 <= y0:
        raise ValueError('invalid grid rect or cell size')
    cur_x1 = int(x0 + (x1 - x0) * max(0.0, min(1.0, reveal)))
    if cur_x1 <= x0 + 2:
        return
    for idx, x in enumerate(range(x0, cur_x1 + 1, cell)):
        is_maj = (major_every > 0 and idx % major_every == 0)
        draw_line_aa(canvas, (x, y0), (x, y1), major_color if is_maj else minor_color, width=2 if is_maj else 1)
    for idx, y in enumerate(range(y0, y1 + 1, cell)):
        is_maj = (major_every > 0 and idx % major_every == 0)
        draw_line_aa(canvas, (x0, y), (cur_x1, y), major_color if is_maj else minor_color, width=2 if is_maj else 1)
    for p0, p1 in [((x0, y0), (cur_x1, y0)), ((x0, y1), (cur_x1, y1)), ((x0, y0), (x0, y1)), ((cur_x1, y0), (cur_x1, y1))]:
        draw_line_aa(canvas, p0, p1, frame_color, width=1)


# ---------------------------------------------------------
# Sub-technique 2 & 3: Organic Topographic Contours & Tilted Orbit
# ---------------------------------------------------------

def build_topo_contour_field(w: int, h: int, *, phase: float = 0.0, n_levels: int = 24,
                             thresh: float = 0.055) -> np.ndarray:
    """Return float32 [0,1] HxW iso-contour line intensity from multi-octave organic field."""
    if w < 8 or h < 8 or n_levels < 1 or thresh <= 0:
        raise ValueError('invalid contour dimensions or level parameters')
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / w - 0.5) * 2.0
    ny = (yy / h - 0.5) * 2.0
    r = np.sqrt((nx * 1.05) ** 2 + (ny * 1.15) ** 2)
    ang = np.arctan2(ny, nx)
    w1 = 0.22 * np.sin(3.0 * ang + 2.4 * r + phase)
    w2 = 0.14 * np.cos(5.0 * ang - 3.6 * r - phase * 0.7)
    w3 = 0.09 * np.sin(7.0 * nx + 4.5 * ny + phase * 0.5)
    w4 = 0.07 * np.cos(9.0 * ny - 6.0 * nx - phase * 0.4)
    w5 = 0.05 * np.sin(13.0 * nx + 11.0 * ny + 1.2)
    elev = np.exp(-((r + w1 * 0.45 + w2 * 0.30) ** 2) * 1.45) + 0.18 * w3 + 0.14 * w4 + 0.08 * w5
    mask = np.clip(1.0 - np.maximum(0.0, (r + w1 * 0.5 + w2 * 0.3 - 0.72) / 0.28), 0.0, 1.0)
    field = elev * mask
    scaled = field * float(n_levels)
    frac = np.abs(scaled - np.round(scaled))
    line = np.clip(1.0 - frac / float(thresh), 0.0, 1.0)
    return (line * np.clip((field - 0.06) / 0.10, 0.0, 1.0)).astype(np.float32)


def draw_tilted_orbit_ring(canvas: np.ndarray, center, rx: float, ry: float, rot_deg: float,
                           color=(165, 168, 174), *, width: int = 1, ticks: int = 0,
                           tick_len: float = 12.0, tick_phase: float = 0.0):
    """Draw a tilted elliptical orbit with optional inner radial graduations."""
    cx, cy = float(center[0]), float(center[1])
    rad = math.radians(rot_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    ang = np.linspace(0.0, 2.0 * math.pi, 161, dtype=np.float32)
    px, py = rx * np.cos(ang), ry * np.sin(ang)
    xs = cx + px * ca - py * sa
    ys = cy + px * sa + py * ca
    for i in range(len(ang) - 1):
        draw_line_aa(canvas, (xs[i], ys[i]), (xs[i + 1], ys[i + 1]), color, width=width)
    if ticks > 0:
        for m in range(ticks):
            a = 2.0 * math.pi * m / ticks + tick_phase
            p1x, p1y = rx * math.cos(a), ry * math.sin(a)
            p2x, p2y = max(1.0, rx - tick_len) * math.cos(a), max(1.0, ry - tick_len * 0.65) * math.cos(a) * 0 + max(1.0, ry - tick_len * 0.65) * math.sin(a)
            draw_line_aa(
                canvas,
                (cx + p1x * ca - p1y * sa, cy + p1x * sa + p1y * ca),
                (cx + p2x * ca - p2y * sa, cy + p2x * sa + p2y * ca),
                (145, 148, 154), width=1,
            )


# ---------------------------------------------------------
# Sub-technique 4: Heavy Pure-Black Counterweight Disc Anchor
# ---------------------------------------------------------

def draw_negative_disc_anchor(canvas: np.ndarray, glow: np.ndarray | None, center, radius: float,
                              *, core_ratio: float = 0.13, disc_color=PURE_BLACK_ANCHOR):
    """Suppress busy background lines with a pure-black solid disc + concentric dark rings + bright white core."""
    cx, cy = float(center[0]), float(center[1])
    if radius <= 2.0:
        return
    draw_filled_disc(canvas, cx, cy, radius, disc_color)
    draw_circle_outline(canvas, cx, cy, radius, (105, 108, 114), width=1)
    for frac, col in ((0.74, (36, 38, 42)), (0.46, (58, 60, 66)), (0.28, (92, 96, 104))):
        draw_circle_outline(canvas, cx, cy, radius * frac, col, width=1)
    core_r = max(2.0, radius * float(core_ratio))
    draw_filled_disc(canvas, cx, cy, core_r, (250, 252, 255))
    if glow is not None:
        draw_filled_disc(glow, cx, cy, core_r * 2.1, (235, 240, 248))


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
                         rot_x: float = 0.48, height_scale: float = 1.0, nu: int = 26, nv: int = 22):
    uu, vv, hh = build_ridge_mesh(nu, nv)
    h_scaled = hh * float(height_scale)
    rows, cols = uu.shape
    for i in range(rows):
        pts = np.stack([uu[i], h_scaled[i], vv[i]], axis=-1)
        sx, sy, _ = project_3d_points(pts, rot_y=rot_y, rot_x=rot_x, cam_dist=5.2, center=center, scale=scale)
        bright = int(135 + 75 * (i / max(1, rows - 1)))
        for k in range(cols - 1):
            draw_line_aa(canvas, (sx[k], sy[k]), (sx[k + 1], sy[k + 1]), (bright, bright + 2, bright + 6))
    for j in range(0, cols, 2):
        pts = np.stack([uu[:, j], h_scaled[:, j], vv[:, j]], axis=-1)
        sx, sy, _ = project_3d_points(pts, rot_y=rot_y, rot_x=rot_x, cam_dist=5.2, center=center, scale=scale)
        for k in range(rows - 1):
            draw_line_aa(canvas, (sx[k], sy[k]), (sx[k + 1], sy[k + 1]), (128, 132, 138))


def draw_wireframe_cube(canvas: np.ndarray, center, *, size: float = 0.42, scale: float = 900.0,
                        rot_y: float = 0.35, rot_x: float = 0.28, color=(205, 210, 218)):
    """Project and draw a 3D wireframe bounding cube; return projected (8, 2) screen vertices."""
    sx, sy, _ = project_3d_points(_CUBE_VERTS * float(size), rot_y=rot_y, rot_x=rot_x,
                                  cam_dist=4.4, center=center, scale=scale)
    for a, b in _CUBE_EDGES:
        draw_line_aa(canvas, (sx[a], sy[a]), (sx[b], sy[b]), color, width=1)
    return np.stack([sx, sy], axis=-1)


# ---------------------------------------------------------
# Sub-technique 6: Signal Waveform, FUI Nodes & Additive Glow
# ---------------------------------------------------------

def draw_signal_waveform(canvas: np.ndarray, p0, p1, *, phase: float = 0.0, reveal: float = 1.0,
                         amplitude: float = 42.0, color=(238, 242, 246)):
    """Draw an organic oscilloscope / calligraphic signal curve across a dark anchor."""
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
    for i in range(n - 1):
        draw_line_aa(canvas, (xs[i], ys[i]), (xs[i + 1], ys[i + 1]), color, width=1)


def draw_fui_node_callouts(canvas: np.ndarray, glow: np.ndarray | None, nodes, edges, *,
                           codes=(), dot_matrix_origin=None, reveal: float = 1.0, node_size: int = 10):
    """Draw crisp leader lines, glowing white square anchor nodes, Fxx codes, and 2x4 hollow dot matrix."""
    rev = max(0.0, min(1.0, float(reveal)))
    for a, b in edges:
        x0, y0 = nodes[a]
        x1, y1 = nodes[b]
        draw_line_aa(canvas, (x0, y0), (x0 + (x1 - x0) * rev, y0 + (y1 - y0) * rev), (195, 200, 208), width=1)
    H, W = canvas.shape[:2]
    r = max(2, int(node_size) // 2)
    if rev > 0.3:
        for nx, ny in nodes:
            ix, iy = int(round(nx)), int(round(ny))
            canvas[max(0, iy - r):min(H, iy + r + 1), max(0, ix - r):min(W, ix + r + 1)] = (246 / 255.0, 248 / 255.0, 250 / 255.0)
            if glow is not None:
                gr = r + 4
                glow[max(0, iy - gr):min(H, iy + gr + 1), max(0, ix - gr):min(W, ix + gr + 1)] = (225 / 255.0, 232 / 255.0, 242 / 255.0)
    for text, (tx, ty), sc in codes:
        draw_text_mono(canvas, int(tx), int(ty), text, (240, 243, 248), scale=sc)
    if dot_matrix_origin is not None:
        ox, oy = dot_matrix_origin
        for row in range(2):
            for col in range(4):
                draw_circle_outline(canvas, ox + col * 24, oy + row * 24, 7.5, (195, 200, 206), width=1, steps=36)


def apply_additive_glow(canvas: np.ndarray, glow: np.ndarray, *, radius: int = 12, strength: float = 0.65) -> np.ndarray:
    """Two-pass separable box-approximated Gaussian bloom added to float32 [0,1] canvas."""
    if canvas.shape != glow.shape:
        raise ValueError('canvas and glow must share the same shape')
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
    'doc': 'Analytical industrial data graphic kit (local ortho grid, topo contours, pure-black disc anchor, 3D wireframe projection & FUI callouts)',
}


def register():
    return PLUGIN
