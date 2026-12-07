# SPDX-License-Identifier: GPL-3.0-or-later
"""blender2dkits.kits.inspection_boxes -- Multi-pass local inspection windows (Specimen style).

NumPy is the ONLY dependency so every sub-technique runs identically in plain
Python and Blender background Python.  Companion Blender pass materials live in
``blender2dkits.kits.inspection_boxes (Blender pass helpers)``.

Sub-techniques (each callable standalone or composed via ``compose_inspection_boxes``):
- ``compute_tri_edge``       : coverage + relative depth + facing-dot 3-channel edge detector
- ``compute_dual_halo``      : separable fast dual-radius outer halo for X-ray / silhouette
- ``look_xray_fresnel``      : Fresnel shell + dual halo teal/cyan/white X-ray pass
- ``look_thermal_6stop``     : 6-stop thermal ramp driven by directional lit + facing
- ``look_wire_bipolar``      : dark/light bipolar UV wireframe + tri-channel edges
- ``look_halftone_45deg``    : 45-degree rotated paper-and-ink halftone dots
- ``look_bayer_dot_dither``  : 4x4 ordered Bayer matrix circular dot dither
- ``look_ascii_density``     : 16-level monospace ASCII density matrix (no external fonts)
- ``look_silhouette_halo``   : crisp white silhouette with edge cut + exponential halo
- ``look_duotone_block``     : 4 high-contrast duotone flat block palettes with edge cutout
- ``look_scan_glitch``       : horizontal band tear + RGB split + 3px scanlines
- ``look_pixels_mosaic``     : chunky pixel mosaic (+ optional negative & animated sparkles)
- ``look_scan_bright`` / ``look_smoke_tint`` : bright scanline / dark smoked window
- ``compose_inspection_boxes`` : strict Z-order box compositing with 0.09s white flash,
                                 1px border, corner L-ticks and monospace telemetry
"""
from dataclasses import dataclass
import numpy as np

from ._mono_font import build_ascii_atlas, draw_text_mono

__all__ = [
    'BoxSpec', 'LOOK_NAMES',
    'compute_tri_edge', 'compute_dual_halo',
    'look_xray_fresnel', 'look_thermal_6stop', 'look_wire_bipolar',
    'look_halftone_45deg', 'look_bayer_dot_dither', 'look_ascii_density',
    'look_silhouette_halo', 'look_duotone_block', 'look_scan_glitch',
    'look_pixels_mosaic', 'look_scan_bright', 'look_smoke_tint',
    'apply_box_look', 'compose_inspection_boxes',
    'ensure_info_pass_material', 'ensure_detail_pass_material', 'apply_pass_override',
    'PLUGIN', 'register',
]

LOOK_NAMES = (
    'xray', 'thermal', 'wire', 'halftone', 'dither', 'ascii',
    'silhouette', 'block', 'glitch', 'pixels', 'negative', 'scan', 'smoke', 'color',
)


@dataclass(frozen=True)
class BoxSpec:
    """Single floating inspection window specification in pixel coordinates."""
    box_id: int
    mode: str
    x: int
    y: int
    w: int
    h: int
    seed: float = 0.5
    opacity: float = 1.0
    flash: float = 0.0
    label: str | None = None


def _hex_rgb(val: int) -> np.ndarray:
    return np.array([(val >> 16) & 255, (val >> 8) & 255, val & 255], dtype=np.float32) / 255.0


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _to_rgb_f32(img) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim != 3 or a.shape[2] != 3 or not a.size:
        raise ValueError('expected nonempty HxWx3 RGB array')
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    return np.clip(a.astype(np.float32), 0.0, 1.0)


def _to_plane_f32(plane, shape_hw) -> np.ndarray:
    a = np.asarray(plane)
    if a.shape != shape_hw:
        raise ValueError(f'expected 2D plane of shape {shape_hw}, got {a.shape}')
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    return np.clip(a.astype(np.float32), 0.0, 1.0)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def _box_blur_2d(a: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return a.astype(np.float32, copy=True)
    n = 2 * radius + 1
    out = a.astype(np.float32, copy=False)
    for axis in (0, 1):
        pads = [(0, 0), (0, 0)]
        pads[axis] = (radius + 1, radius)
        s = np.pad(out, pads, mode='edge').swapaxes(axis, 0).cumsum(0, dtype=np.float64)
        out = ((s[n:] - s[:-n]) / n).astype(np.float32).swapaxes(axis, 0)
    return out


_BAYER_4 = (
    np.array(
        [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
        dtype=np.float32,
    ) + 0.5
) / 16.0

_THERMAL_STOPS = np.stack(
    [_hex_rgb(c) for c in (0x1C0D9E, 0x3A1CF2, 0x9A22D6, 0xFF2A74, 0xFF5A0A, 0xFFD000)],
    axis=0,
)

_BLOCK_PAIRS = (
    (_hex_rgb(0xF6C400), _hex_rgb(0x1D2A78)),
    (_hex_rgb(0x1D2A78), _hex_rgb(0xF6C400)),
    (_hex_rgb(0xC8102E), _hex_rgb(0xF3A6E4)),
    (_hex_rgb(0xE98FDC), _hex_rgb(0xC8102E)),
)

_ASCII_ATLAS = build_ascii_atlas(" .:-=+*#%@MWB08@")


# ---------------------------------------------------------
# Sub-techniques 1 & 2: Multi-pass edge & dual-scale halo
# ---------------------------------------------------------

def compute_tri_edge(coverage, depth, facing) -> np.ndarray:
    """Three-channel structural edge detector (Specimen shader_03.wgsl edgeAt port).

    Combines coverage gradient, relative depth discontinuity, and surface facing
    discontinuity so internal occlusions between overlapping 3D objects stay crisp.
    """
    cov = np.asarray(coverage, dtype=np.float32)
    dep = np.asarray(depth, dtype=np.float32)
    fac = np.asarray(facing, dtype=np.float32)
    if cov.ndim != 2 or dep.shape != cov.shape or fac.shape != cov.shape:
        raise ValueError('coverage, depth and facing must share the same 2D shape')

    def _nbrs(m):
        p = np.pad(m, 1, mode='edge')
        return p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1]

    cl, cr, cu, cd = _nbrs(cov)
    dl, dr, du, dd = _nbrs(dep)
    fl, fr, fu, fd = _nbrs(fac)

    cov_e = np.abs(cl - cr) + np.abs(cu - cd)
    near = np.minimum(np.minimum(dl, dr), np.minimum(du, dd))
    cmin = np.minimum(np.minimum(cl, cr), np.minimum(cu, cd))
    dep_e = (np.abs(dl - dr) + np.abs(du - dd)) / np.maximum(near, 0.015) * cmin
    fac_e = (np.abs(fl - fr) + np.abs(fu - fd)) * cov

    return np.clip(
        cov_e * 1.4
        + _smoothstep(0.018, 0.055, dep_e)
        + _smoothstep(0.28, 0.72, fac_e) * 0.65,
        0.0,
        1.0,
    ).astype(np.float32)


def compute_dual_halo(coverage, *, r_inner: int = 6, r_outer: int = 18) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass separable box-approximated Gaussian halos from coverage mask."""
    cov = np.asarray(coverage, dtype=np.float32)
    if cov.ndim != 2 or r_inner < 0 or r_outer < 0:
        raise ValueError('expected 2D coverage and non-negative radii')
    h1 = _box_blur_2d(_box_blur_2d(cov, r_inner), r_inner)
    h2 = _box_blur_2d(_box_blur_2d(cov, r_outer), r_outer)
    return h1, h2


# ---------------------------------------------------------
# Sub-techniques 3..12: Standalone per-look operators
# ---------------------------------------------------------

def look_xray_fresnel(cov, facing, edge, halo_in, halo_out, *, stripes=None) -> np.ndarray:
    """Fresnel shell X-ray pass (#0B5D63 -> #63E3E6 -> #EEFFFE) with outer glow."""
    inner = edge * _smoothstep(0.6, 1.0, cov)
    veins = (stripes * cov) if stripes is not None else 0.0
    shell = np.power(1.0 - np.clip(facing, 0.0, 1.0), 1.4)
    body = cov * (0.16 + 0.80 * shell)
    halo = (1.0 - cov) * (halo_in * 0.75 + halo_out * 0.90)
    light = np.clip(body * (1.0 - inner * 0.5 - veins * 0.16) + halo + edge * (1.0 - cov) * 0.5, 0.0, 1.0)
    teal, cyan, white = _hex_rgb(0x0B5D63), _hex_rgb(0x63E3E6), _hex_rgb(0xEEFFFE)
    t0 = _smoothstep(0.0, 0.30, light)[..., None]
    t1 = _smoothstep(0.25, 0.62, light)[..., None]
    t2 = _smoothstep(0.45, 0.85, light)[..., None]
    col = teal * t0
    col = col * (1.0 - t1) + cyan * t1
    return np.clip(col * (1.0 - t2) + white * t2, 0.0, 1.0).astype(np.float32)


def look_thermal_6stop(cov, lit, facing) -> np.ndarray:
    """6-stop infrared thermal LUT driven by directional illumination and facing."""
    bh = cov.shape[0]
    heat = 0.05 + np.power(np.clip(lit, 0.0, 1.0), 1.25) * 0.68 + np.clip(facing, 0.0, 1.0) * 0.08
    ground = np.linspace(0.76, 0.96, bh, dtype=np.float32)[:, None]
    val = ground * (1.0 - cov) + heat * cov
    pos = np.clip(val, 0.0, 1.0) * 5.0
    idx = np.minimum(np.floor(pos).astype(np.int32), 4)
    frac = np.clip(pos - idx, 0.0, 1.0)[..., None]
    return (_THERMAL_STOPS[idx] * (1.0 - frac) + _THERMAL_STOPS[idx + 1] * frac).astype(np.float32)


def look_wire_bipolar(cov, wire_grid, edge, *, dark: bool = True) -> np.ndarray:
    """Bipolar technical wireframe (dark ground/white wire OR light ground/grey wire)."""
    lines = np.clip(wire_grid * cov * 0.82 + edge * 1.15, 0.0, 1.0)[..., None]
    mono = (0.035 * (1.0 - lines) + 0.92 * lines) if dark else (0.955 * (1.0 - lines) + 0.32 * lines)
    return np.repeat(mono, 3, axis=2).astype(np.float32)


def look_halftone_45deg(beauty_full, *, origin_xy=(0, 0), size_hw=None, cell: float = 7.0) -> np.ndarray:
    """45-degree rotated round-dot halftone (#EFEDE6 warm paper + #1D1D1F ink)."""
    if cell <= 0:
        raise ValueError('cell must be > 0')
    H, W = beauty_full.shape[:2]
    x0, y0 = origin_xy
    bh, bw = size_hw if size_hw is not None else (H - y0, W - x0)
    yy, xx = np.mgrid[y0:y0 + bh, x0:x0 + bw].astype(np.float32)
    rot_x = (xx + yy) * 0.70710678 / cell
    rot_y = (yy - xx) * 0.70710678 / cell
    cx = (np.floor(rot_x) + 0.5) * cell
    cy = (np.floor(rot_y) + 0.5) * cell
    bx = np.clip(np.round((cx - cy) * 0.70710678).astype(np.int32), 0, W - 1)
    by = np.clip(np.round((cx + cy) * 0.70710678).astype(np.int32), 0, H - 1)
    darkness = _smoothstep(0.18, 0.88, 1.0 - _luminance(beauty_full[by, bx]))
    radius = np.sqrt(np.clip(darkness * 1.15, 0.0, 1.0)) * 0.60
    dist = np.sqrt((rot_x - np.floor(rot_x) - 0.5) ** 2 + (rot_y - np.floor(rot_y) - 0.5) ** 2)
    e = 0.8 / cell
    ink = (1.0 - _smoothstep(radius - e, radius + e, dist))[..., None]
    return (_hex_rgb(0xEFEDE6) * (1.0 - ink) + _hex_rgb(0x1D1D1F) * ink).astype(np.float32)


def look_bayer_dot_dither(beauty_crop, *, lit_crop=None, size: int = 5, lo: float = 0.05, hi: float = 0.58) -> np.ndarray:
    """4x4 ordered Bayer matrix circular-dot dither calibrated for high-key subjects."""
    if size < 2:
        raise ValueError('size must be >= 2')
    bh, bw = beauty_crop.shape[:2]
    yy, xx = np.mgrid[0:bh, 0:bw]
    cy, cx = yy // size, xx // size
    sy = np.minimum(cy * size + size // 2, bh - 1)
    sx = np.minimum(cx * size + size // 2, bw - 1)
    lum = _luminance(beauty_crop[sy, sx])
    val = _smoothstep(lo, hi, 1.0 - lum)
    if lit_crop is not None:
        val = val * 0.75 + (1.0 - lit_crop[sy, sx]) * 0.25
    is_on = val > _BAYER_4[cy % 4, cx % 4]
    dist = np.sqrt(((xx % size + 0.5) / size - 0.5) ** 2 + ((yy % size + 0.5) / size - 0.5) ** 2)
    dot = 1.0 - _smoothstep(0.28, 0.44, dist)
    out = np.where(is_on, 0.04 + 0.91 * dot, 0.04)
    return np.repeat(out[..., None], 3, axis=2).astype(np.float32)


def look_ascii_density(beauty_crop, *, lit_crop=None, scale: int = 1, lo: float = 0.04, hi: float = 0.55) -> np.ndarray:
    """16-level monospace ASCII density pass using built-in NumPy glyph atlas."""
    if scale < 1:
        raise ValueError('scale must be >= 1')
    bh, bw = beauty_crop.shape[:2]
    gh, gw = _ASCII_ATLAS.shape[1] * scale, _ASCII_ATLAS.shape[2] * scale
    yy, xx = np.mgrid[0:bh, 0:bw]
    cy, cx = yy // gh, xx // gw
    sy = np.minimum(cy * gh + gh // 2, bh - 1)
    sx = np.minimum(cx * gw + gw // 2, bw - 1)
    lum = _luminance(beauty_crop[sy, sx])
    val = _smoothstep(lo, hi, 1.0 - lum)
    if lit_crop is not None:
        val = np.clip(val * 0.72 + (1.0 - lit_crop[sy, sx]) * 0.32, 0.0, 0.999)
    idx = np.clip((val * len(_ASCII_ATLAS)).astype(np.int32), 0, len(_ASCII_ATLAS) - 1)
    glyph = _ASCII_ATLAS[idx, (yy % gh) // scale, (xx % gw) // scale][..., None]
    fg = np.array([0.86, 0.95, 0.94], dtype=np.float32)
    return (0.05 * (1.0 - glyph) + fg * glyph).astype(np.float32)


def look_silhouette_halo(cov, facing, edge, halo_in) -> np.ndarray:
    """Pure white silhouette with dark internal edge cut and exponential outer glow."""
    body = cov * (0.94 + 0.05 * np.clip(facing, 0.0, 1.0)) * (1.0 - edge * cov * 0.55)
    halo = (1.0 - np.exp(-halo_in * 2.2)) * 0.58
    return np.repeat(np.maximum(body, halo)[..., None], 3, axis=2).astype(np.float32)


def look_duotone_block(cov, edge, *, palette_idx: int = 0) -> np.ndarray:
    """High-contrast 2-colour flat silhouette block with background-cutout inner edge."""
    back, front = _BLOCK_PAIRS[int(palette_idx) % len(_BLOCK_PAIRS)]
    col = back * (1.0 - cov[..., None]) + front * cov[..., None]
    cut = (edge * cov * 0.85)[..., None]
    return (col * (1.0 - cut) + back * cut).astype(np.float32)


def look_scan_glitch(beauty_full, *, origin_xy=(0, 0), size_hw=None, frame_idx: int = 0,
                     seed: float = 0.5, band_h: int = 14, split_px: int = 6) -> np.ndarray:
    """Horizontal band tear + horizontal RGB channel split + 3px scanlines."""
    H, W = beauty_full.shape[:2]
    x0, y0 = origin_xy
    bh, bw = size_hw if size_hw is not None else (H - y0, W - x0)
    bands = np.arange(bh) // max(1, band_h)
    rng = np.random.default_rng(int(seed * 997) + (frame_idx // 3) * 31)
    chances = rng.random(int(bands[-1]) + 1)
    shifts = np.where(chances > 0.78, ((chances - 0.78) * 260.0).astype(np.int32), 0)
    row_shift = shifts[bands]
    xx = np.arange(bw)[None, :] + x0
    ry = (np.arange(bh) + y0)[:, None]
    rx = np.clip(xx + row_shift[:, None] + split_px, 0, W - 1)
    gx = np.clip(xx + row_shift[:, None], 0, W - 1)
    bx = np.clip(xx + row_shift[:, None] - split_px, 0, W - 1)
    out = np.stack([beauty_full[ry, rx, 0], beauty_full[ry, gx, 1], beauty_full[ry, bx, 2]], axis=-1)
    scan = np.where((np.arange(bh) % 3) == 0, 0.88, 1.0)[:, None, None]
    tint = np.array([0.92, 1.0, 1.04], dtype=np.float32)
    return np.clip(out * tint * scan, 0.0, 1.0).astype(np.float32)


def look_pixels_mosaic(beauty_crop, *, cov_crop=None, size: int = 11, negative: bool = False,
                       frame_idx: int = 0, seed: float = 0.5) -> np.ndarray:
    """Chunky pixel mosaic with optional inverted tone and animated cyan/yellow sparkles."""
    if size < 2:
        raise ValueError('size must be >= 2')
    bh, bw = beauty_crop.shape[:2]
    yy, xx = np.mgrid[0:bh, 0:bw]
    cy, cx = yy // size, xx // size
    sy = np.minimum(cy * size + size // 2, bh - 1)
    sx = np.minimum(cx * size + size // 2, bw - 1)
    if negative:
        val = 0.16 + 0.82 * np.power(_smoothstep(0.22, 0.95, 1.0 - _luminance(beauty_crop[sy, sx])), 1.45)
        out = np.repeat(val[..., None], 3, axis=2)
    else:
        out = beauty_crop[sy, sx].copy()
    if cov_crop is not None:
        rng = np.random.default_rng(int(seed * 1000) + (frame_idx // 5) * 17)
        gh, gw = bh // size + 1, bw // size + 1
        sp = rng.random((gh, gw)) < 0.025
        hue = rng.random((gh, gw)) > 0.5
        sp_m = sp[cy, cx] & (cov_crop[sy, sx] > 0.5)
        sp_c = np.where(hue[cy, cx][..., None], _hex_rgb(0x6FD3E0), _hex_rgb(0xD8E04A))
        out = np.where(sp_m[..., None], sp_c, out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def look_scan_bright(beauty_crop) -> np.ndarray:
    """High-key bright wash + 3px horizontal scanlines."""
    bh = beauty_crop.shape[0]
    scan = np.where((np.arange(bh) % 3) == 0, 0.88, 1.0)[:, None, None]
    return np.clip((beauty_crop * 0.42 + 0.58) * scan, 0.0, 1.0).astype(np.float32)


def look_smoke_tint(beauty_crop) -> np.ndarray:
    """Smoked neutral attenuation window."""
    return np.clip(beauty_crop * 0.46 + 0.03, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------
# Dispatcher + Z-order Inspection Window Compositor
# ---------------------------------------------------------

def apply_box_look(mode: str, beauty, *, box_slice, cov=None, depth=None, facing=None,
                   stripes=None, wire_grid=None, lit=None, edge=None, halo_in=None,
                   halo_out=None, frame_idx: int = 0, seed: float = 0.5) -> np.ndarray:
    """Apply a single named look inside ``box_slice=(x0, y0, x1, y1)``."""
    if mode not in LOOK_NAMES:
        raise ValueError(f'unknown look {mode!r}; expected one of {LOOK_NAMES}')
    x0, y0, x1, y1 = box_slice
    b_crop = beauty[y0:y1, x0:x1]
    bh, bw = b_crop.shape[:2]

    def _sl(arr, default_val=0.0):
        return arr[y0:y1, x0:x1] if arr is not None else np.full((bh, bw), default_val, dtype=np.float32)

    if mode == 'xray':
        return look_xray_fresnel(_sl(cov, 1.0), _sl(facing, 0.5), _sl(edge), _sl(halo_in), _sl(halo_out),
                                 stripes=_sl(stripes) if stripes is not None else None)
    if mode == 'thermal':
        return look_thermal_6stop(_sl(cov, 1.0), _sl(lit, 0.5), _sl(facing, 0.5))
    if mode == 'wire':
        return look_wire_bipolar(_sl(cov, 1.0), _sl(wire_grid), _sl(edge), dark=(seed > 0.5))
    if mode == 'halftone':
        return look_halftone_45deg(beauty, origin_xy=(x0, y0), size_hw=(bh, bw))
    if mode == 'dither':
        return look_bayer_dot_dither(b_crop, lit_crop=_sl(lit) if lit is not None else None)
    if mode == 'ascii':
        return look_ascii_density(b_crop, lit_crop=_sl(lit) if lit is not None else None)
    if mode == 'silhouette':
        return look_silhouette_halo(_sl(cov, 1.0), _sl(facing, 0.5), _sl(edge), _sl(halo_in))
    if mode == 'block':
        return look_duotone_block(_sl(cov, 1.0), _sl(edge), palette_idx=int(seed * 4.0))
    if mode == 'glitch':
        return look_scan_glitch(beauty, origin_xy=(x0, y0), size_hw=(bh, bw), frame_idx=frame_idx, seed=seed)
    if mode == 'pixels':
        return look_pixels_mosaic(b_crop, cov_crop=_sl(cov, 1.0), negative=False, frame_idx=frame_idx, seed=seed)
    if mode == 'negative':
        return look_pixels_mosaic(b_crop, cov_crop=_sl(cov, 1.0), size=12, negative=True, frame_idx=frame_idx, seed=seed)
    if mode == 'scan':
        return look_scan_bright(b_crop)
    if mode == 'smoke':
        return look_smoke_tint(b_crop)
    return b_crop.copy()


def _draw_box_chrome(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, label: str | None):
    """Draw 1px crisp dark border, 2px corner L-ticks, and bottom-left monospace label."""
    H, W = canvas.shape[:2]
    border = np.array([26 / 255.0, 28 / 255.0, 34 / 255.0], dtype=np.float32)
    tick_c = np.array([12 / 255.0, 14 / 255.0, 18 / 255.0], dtype=np.float32)

    canvas[y0, x0:x1] = border
    canvas[y1 - 1, x0:x1] = border
    canvas[y0:y1, x0] = border
    canvas[y0:y1, x1 - 1] = border

    t = min(7, (x1 - x0) // 3, (y1 - y0) // 3)
    if t >= 2:
        # Four L-shaped corner ticks (2px thick)
        canvas[y0:min(y0 + 2, H), x0:x0 + t] = tick_c
        canvas[y0:y0 + t, x0:min(x0 + 2, W)] = tick_c
        canvas[y0:min(y0 + 2, H), x1 - t:x1] = tick_c
        canvas[y0:y0 + t, max(0, x1 - 2):x1] = tick_c
        canvas[max(0, y1 - 2):y1, x0:x0 + t] = tick_c
        canvas[y1 - t:y1, x0:min(x0 + 2, W)] = tick_c
        canvas[max(0, y1 - 2):y1, x1 - t:x1] = tick_c
        canvas[y1 - t:y1, max(0, x1 - 2):x1] = tick_c

    if label:
        draw_text_mono(canvas, x0 + 2, y1 + 4, label, (28, 32, 40), scale=1)


def compose_inspection_boxes(beauty, boxes, *, cov=None, depth=None, facing=None,
                             stripes=None, wire_grid=None, lit=None,
                             frame_idx: int = 0, grain_strength: float = 0.018,
                             draw_chrome: bool = True) -> np.ndarray:
    """Composite floating multi-pass boxes in strict Z-order onto ``beauty`` (returns uint8 RGB).

    Each later box cleanly occludes earlier boxes AND their borders/labels.
    """
    b = _to_rgb_f32(beauty)
    H, W = b.shape[:2]
    cov_f = _to_plane_f32(cov, (H, W)) if cov is not None else np.ones((H, W), dtype=np.float32)
    dep_f = _to_plane_f32(depth, (H, W)) if depth is not None else np.full((H, W), 0.5, dtype=np.float32)
    fac_f = _to_plane_f32(facing, (H, W)) if facing is not None else np.full((H, W), 0.5, dtype=np.float32)
    str_f = _to_plane_f32(stripes, (H, W)) if stripes is not None else None
    wir_f = _to_plane_f32(wire_grid, (H, W)) if wire_grid is not None else np.zeros((H, W), dtype=np.float32)
    lit_f = _to_plane_f32(lit, (H, W)) if lit is not None else _luminance(b)

    edge = compute_tri_edge(cov_f, dep_f, fac_f)
    halo_in, halo_out = compute_dual_halo(cov_f)

    rng = np.random.default_rng(frame_idx * 131 + 7)
    grain = (rng.random((H, W, 1), dtype=np.float32) - 0.5) * float(grain_strength) if grain_strength > 0 else 0.0
    out = np.clip(b + grain, 0.0, 1.0)

    for spec in boxes:
        x0 = max(0, int(spec.x))
        y0 = max(0, int(spec.y))
        x1 = min(W, int(spec.x + spec.w))
        y1 = min(H, int(spec.y + spec.h))
        if x1 - x0 < 2 or y1 - y0 < 2 or spec.opacity <= 0.0:
            continue
        boxed = apply_box_look(
            spec.mode, b, box_slice=(x0, y0, x1, y1),
            cov=cov_f, depth=dep_f, facing=fac_f, stripes=str_f,
            wire_grid=wir_f, lit=lit_f, edge=edge, halo_in=halo_in, halo_out=halo_out,
            frame_idx=frame_idx, seed=spec.seed,
        )
        flash = float(np.clip(spec.flash, 0.0, 1.0))
        if flash > 0.0:
            boxed = boxed * (1.0 - flash * 0.85) + 0.95 * (flash * 0.85)
        g_slice = grain[y0:y1, x0:x1] if isinstance(grain, np.ndarray) else 0.0
        boxed = np.clip(boxed + g_slice, 0.0, 1.0)
        op = float(np.clip(spec.opacity, 0.0, 1.0))
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - op) + boxed * op
        if draw_chrome and op >= 0.2:
            lbl = spec.label
            if lbl is None and (x1 - x0) >= 120:
                lbl = f"#{spec.box_id:02d} {spec.mode} {x1 - x0}x{y1 - y0}\nx {x0:04d} y {y0:04d}"
            _draw_box_chrome(out, x0, y0, x1, y1, lbl)

    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


# --- Blender 3D 1-sample G-Buffer pass helpers (lazy bpy) ---


def ensure_info_pass_material(name: str = 'k2d.info_pass', *, depth_min: float = 5.5,
                              depth_max: float = 13.0):
    """Create or update a 1-sample Info-pass Emission material (R=depth, G=kind, B=facing)."""
    if depth_max <= depth_min:
        raise ValueError('depth_max must be greater than depth_min')
    import bpy
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    ns, ls = nt.nodes, nt.links
    ns.clear()

    out = ns.new('ShaderNodeOutputMaterial')
    em = ns.new('ShaderNodeEmission')
    comb = ns.new('ShaderNodeCombineColor')
    geom = ns.new('ShaderNodeNewGeometry')
    cam = ns.new('ShaderNodeCameraData')
    obj = ns.new('ShaderNodeObjectInfo')

    dot_n = ns.new('ShaderNodeVectorMath')
    dot_n.operation = 'DOT_PRODUCT'
    ls.new(geom.outputs['Normal'], dot_n.inputs[0])
    ls.new(geom.outputs['Incoming'], dot_n.inputs[1])

    clamp_f = ns.new('ShaderNodeClamp')
    ls.new(dot_n.outputs['Value'], clamp_f.inputs['Value'])

    map_z = ns.new('ShaderNodeMapRange')
    map_z.inputs['From Min'].default_value = float(depth_min)
    map_z.inputs['From Max'].default_value = float(depth_max)
    map_z.inputs['To Min'].default_value = 0.0
    map_z.inputs['To Max'].default_value = 1.0
    map_z.clamp = True
    ls.new(cam.outputs['View Z Depth'], map_z.inputs['Value'])

    ls.new(map_z.outputs['Result'], comb.inputs['Red'])
    ls.new(obj.outputs['Random'], comb.inputs['Green'])
    ls.new(clamp_f.outputs['Result'], comb.inputs['Blue'])
    ls.new(comb.outputs['Color'], em.inputs['Color'])
    ls.new(em.outputs['Emission'], out.inputs['Surface'])
    return mat


def ensure_detail_pass_material(name: str = 'k2d.detail_pass', *, u_freq: float = 16.0,
                                v_freq: float = 10.0, wire_thickness: float = 0.045,
                                stripe_freq: float = 4.0, stripe_thickness: float = 0.12,
                                light_dir=(0.55, -0.45, 0.70)):
    """Create or update a 1-sample Detail-pass Emission material (R=stripes, G=wire, B=lit)."""
    import bpy
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    ns, ls = nt.nodes, nt.links
    ns.clear()

    out = ns.new('ShaderNodeOutputMaterial')
    em = ns.new('ShaderNodeEmission')
    comb = ns.new('ShaderNodeCombineColor')
    tc = ns.new('ShaderNodeTexCoord')
    sep_uv = ns.new('ShaderNodeSeparateXYZ')
    ls.new(tc.outputs['UV'], sep_uv.inputs['Vector'])

    def _grid(sock, freq, thick):
        m = ns.new('ShaderNodeMath'); m.operation = 'MULTIPLY'; m.inputs[1].default_value = float(freq)
        ls.new(sock, m.inputs[0])
        fr = ns.new('ShaderNodeMath'); fr.operation = 'FRACT'
        ls.new(m.outputs['Value'], fr.inputs[0])
        sb = ns.new('ShaderNodeMath'); sb.operation = 'SUBTRACT'; sb.inputs[1].default_value = 0.5
        ls.new(fr.outputs['Value'], sb.inputs[0])
        ab = ns.new('ShaderNodeMath'); ab.operation = 'ABSOLUTE'
        ls.new(sb.outputs['Value'], ab.inputs[0])
        gt = ns.new('ShaderNodeMath'); gt.operation = 'GREATER_THAN'; gt.inputs[1].default_value = 0.5 - float(thick)
        ls.new(ab.outputs['Value'], gt.inputs[0])
        return gt.outputs['Value']

    u_line = _grid(sep_uv.outputs['X'], u_freq, wire_thickness)
    v_line = _grid(sep_uv.outputs['Y'], v_freq, wire_thickness)
    w_max = ns.new('ShaderNodeMath'); w_max.operation = 'MAXIMUM'
    ls.new(u_line, w_max.inputs[0])
    ls.new(v_line, w_max.inputs[1])

    sep_gen = ns.new('ShaderNodeSeparateXYZ')
    ls.new(tc.outputs['Generated'], sep_gen.inputs['Vector'])
    stripe = _grid(sep_gen.outputs['Z'], stripe_freq, stripe_thickness)

    geom = ns.new('ShaderNodeNewGeometry')
    ldot = ns.new('ShaderNodeVectorMath'); ldot.operation = 'DOT_PRODUCT'
    ldot.inputs[1].default_value = tuple(float(v) for v in light_dir)
    ls.new(geom.outputs['Normal'], ldot.inputs[0])

    lmap = ns.new('ShaderNodeMapRange')
    lmap.inputs['From Min'].default_value = -0.5
    lmap.inputs['From Max'].default_value = 1.0
    lmap.inputs['To Min'].default_value = 0.05
    lmap.inputs['To Max'].default_value = 1.0
    lmap.clamp = True
    ls.new(ldot.outputs['Value'], lmap.inputs['Value'])

    ls.new(stripe, comb.inputs['Red'])
    ls.new(w_max.outputs['Value'], comb.inputs['Green'])
    ls.new(lmap.outputs['Result'], comb.inputs['Blue'])
    ls.new(comb.outputs['Color'], em.inputs['Color'])
    ls.new(em.outputs['Emission'], out.inputs['Surface'])
    return mat


def apply_pass_override(objects, material):
    """Assign ``material`` to slot 0 of every mesh object and return a restore map."""
    saved = {}
    for obj in objects:
        if obj.type != 'MESH' or obj.data is None:
            continue
        mats = obj.data.materials
        saved[obj] = list(mats)
        if len(mats) == 0:
            mats.append(material)
        else:
            mats[0] = material
    return saved


PLUGIN = {
    'id': 'inspection_boxes',
    'version': '1.0.0',
    'min_toolkit': '0.1.0',
    'effects': [],
    'layers': ['compose_inspection_boxes', 'ensure_info_pass_material', 'ensure_detail_pass_material'],
    'doc': 'Multi-pass screen-space inspection windows (tri-edge, 13 looks, Z-order white-flash compose & Blender G-buffer pass materials)',
}


def register():
    return PLUGIN
