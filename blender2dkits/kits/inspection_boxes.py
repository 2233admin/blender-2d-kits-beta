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
from dataclasses import dataclass, field
import warnings

import numpy as np

from ._layer_out import OUTPUTS, check_output, paint_to_layer
from ._mono_font import build_ascii_atlas, draw_text_mono

__all__ = [
    'BoxSpec', 'LOOK_NAMES', 'BLEND_MODES', 'OUTPUTS',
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

BLEND_MODES = (
    'normal', 'screen', 'multiply', 'overlay', 'add', 'soft_light',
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
    blend_mode: str = 'normal'
    look_kwargs: dict | None = field(default=None, hash=False)
    border_color: object = field(default=None, hash=False)
    border_alpha: float = 1.0
    show_border: bool = True
    show_ticks: bool = True
    show_label: bool = True
    feather_px: int = 0


def _hex_rgb(val: int) -> np.ndarray:
    return np.array([(val >> 16) & 255, (val >> 8) & 255, val & 255], dtype=np.float32) / 255.0


def _parse_rgb(color) -> np.ndarray:
    """Parse '#RRGGBB', '#RGB', 0xRRGGBB, or (r, g, b) in [0, 1] float / [0, 255] int to float32 RGB."""
    if isinstance(color, str):
        s = color.strip()
        if s.startswith('#'):
            h = s[1:]
            if len(h) == 3:
                h = ''.join(ch * 2 for ch in h)
            if len(h) != 6:
                raise ValueError(f'invalid hex color string: {color!r}')
            try:
                return _hex_rgb(int(h, 16))
            except ValueError as exc:
                raise ValueError(f'invalid hex color string: {color!r}') from exc
        if s.lower().startswith('0x'):
            try:
                val = int(s, 16)
            except ValueError as exc:
                raise ValueError(f'invalid hex color string: {color!r}') from exc
            if val < 0 or val > 0xFFFFFF:
                raise ValueError(f'hex color out of range: {color!r}')
            return _hex_rgb(val)
        raise ValueError(f'unsupported color string: {color!r}')
    if isinstance(color, (int, np.integer)) and not isinstance(color, bool):
        val = int(color)
        if val < 0 or val > 0xFFFFFF:
            raise ValueError(f'hex color out of range: {color!r}')
        return _hex_rgb(val)
    arr = np.asarray(color)
    if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f'expected RGB color (#RRGGBB, 0xRRGGBB, or 3-tuple), got {color!r}')
    if not np.isfinite(arr).all():
        raise ValueError(f'color contains non-finite values: {color!r}')
    if arr.dtype == np.uint8 or float(np.max(arr)) > 1.0:
        rgb = arr.astype(np.float32) / 255.0
    else:
        rgb = arr.astype(np.float32)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def _blend_rgb(base: np.ndarray, src: np.ndarray, mode: str) -> np.ndarray:
    """Blend float32 [0, 1] RGB ``src`` over ``base`` using the named blend mode."""
    if mode == 'normal':
        return src
    if mode == 'screen':
        return 1.0 - (1.0 - base) * (1.0 - src)
    if mode == 'multiply':
        return base * src
    if mode == 'overlay':
        return np.where(base < 0.5, 2.0 * base * src, 1.0 - 2.0 * (1.0 - base) * (1.0 - src))
    if mode == 'add':
        return np.clip(base + src, 0.0, 1.0)
    if mode == 'soft_light':
        d = np.where(
            base <= 0.25,
            ((16.0 * base - 12.0) * base + 4.0) * base,
            np.sqrt(np.maximum(base, 0.0)),
        )
        return np.clip(
            np.where(
                src <= 0.5,
                base - (1.0 - 2.0 * src) * base * (1.0 - base),
                base + (2.0 * src - 1.0) * (d - base),
            ),
            0.0,
            1.0,
        )
    raise ValueError(f'unknown blend_mode {mode!r}; expected one of {BLEND_MODES}')


def _feather_mask(bh: int, bw: int, feather_px: int):
    """Smoothstep rectangular edge feather mask in [0, 1] of shape (bh, bw, 1), or 1.0 when disabled."""
    if feather_px < 0:
        raise ValueError('feather_px must be >= 0')
    if feather_px == 0:
        return 1.0
    fy = min(float(feather_px), max(1.0, (bh - 1) * 0.5))
    fx = min(float(feather_px), max(1.0, (bw - 1) * 0.5))
    dy = np.minimum(np.arange(bh, dtype=np.float32), np.arange(bh - 1, -1, -1, dtype=np.float32))
    dx = np.minimum(np.arange(bw, dtype=np.float32), np.arange(bw - 1, -1, -1, dtype=np.float32))
    ry = _smoothstep(0.0, fy, dy)
    rx = _smoothstep(0.0, fx, dx)
    return (ry[:, None] * rx[None, :])[..., None].astype(np.float32)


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

def look_xray_fresnel(cov, facing, edge, halo_in, halo_out, *,
                      stripes=None, palette=None, shell_gamma: float = 1.4) -> np.ndarray:
    """Fresnel shell X-ray pass (default #0B5D63 -> #63E3E6 -> #EEFFFE) with outer glow."""
    if shell_gamma <= 0:
        raise ValueError('shell_gamma must be > 0')
    inner = edge * _smoothstep(0.6, 1.0, cov)
    veins = (stripes * cov) if stripes is not None else 0.0
    shell = np.power(1.0 - np.clip(facing, 0.0, 1.0), float(shell_gamma))
    body = cov * (0.16 + 0.80 * shell)
    halo = (1.0 - cov) * (halo_in * 0.75 + halo_out * 0.90)
    light = np.clip(body * (1.0 - inner * 0.5 - veins * 0.16) + halo + edge * (1.0 - cov) * 0.5, 0.0, 1.0)
    if palette is None:
        low, mid, hi = _hex_rgb(0x0B5D63), _hex_rgb(0x63E3E6), _hex_rgb(0xEEFFFE)
    else:
        pal = tuple(palette)
        if len(pal) != 3:
            raise ValueError('palette must contain exactly 3 colors (low, mid, hi)')
        low, mid, hi = _parse_rgb(pal[0]), _parse_rgb(pal[1]), _parse_rgb(pal[2])
    t0 = _smoothstep(0.0, 0.30, light)[..., None]
    t1 = _smoothstep(0.25, 0.62, light)[..., None]
    t2 = _smoothstep(0.45, 0.85, light)[..., None]
    col = low * t0
    col = col * (1.0 - t1) + mid * t1
    return np.clip(col * (1.0 - t2) + hi * t2, 0.0, 1.0).astype(np.float32)


def look_thermal_6stop(cov, lit, facing, *, stops=None, bg_gradient=(0.76, 0.96),
                       ground_mode: str = 'ramp', return_alpha: bool = False):
    """Multi-stop thermal LUT (default 6-stop infrared) driven by directional illumination and facing.

    ``ground_mode='ramp'`` (default) paints the area outside the subject with the top->bottom ``bg_gradient`` ramp, which
    reads as the orange-yellow end of the LUT.  ``ground_mode='transparent'`` leaves the ground out: the colour comes from
    the subject only and ``return_alpha=True`` is required, returning ``(rgb, alpha=cov)`` so the box shows whatever is
    below it outside the subject (``apply_box_look`` / ``compose_inspection_boxes`` do this for you).
    """
    if ground_mode not in ('ramp', 'transparent'):
        raise ValueError("ground_mode must be 'ramp' or 'transparent'")
    if ground_mode == 'transparent' and not return_alpha:
        raise ValueError("ground_mode='transparent' needs return_alpha=True (the ground is returned as alpha = 0)")
    if stops is None:
        lut = _THERMAL_STOPS
    else:
        parsed = [_parse_rgb(c) for c in stops]
        if len(parsed) < 2:
            raise ValueError('stops must contain at least 2 colors')
        lut = np.stack(parsed, axis=0)
    bg_g = tuple(bg_gradient)
    if len(bg_g) != 2:
        raise ValueError('bg_gradient must contain 2 values (top, bottom)')
    bh = cov.shape[0]
    heat = 0.05 + np.power(np.clip(lit, 0.0, 1.0), 1.25) * 0.68 + np.clip(facing, 0.0, 1.0) * 0.08
    if ground_mode == 'transparent':
        val = heat
    else:
        ground = np.linspace(float(bg_g[0]), float(bg_g[1]), bh, dtype=np.float32)[:, None]
        val = ground * (1.0 - cov) + heat * cov
    seg = lut.shape[0] - 1
    pos = np.clip(val, 0.0, 1.0) * float(seg)
    idx = np.minimum(np.floor(pos).astype(np.int32), seg - 1)
    frac = np.clip(pos - idx, 0.0, 1.0)[..., None]
    rgb = (lut[idx] * (1.0 - frac) + lut[idx + 1] * frac).astype(np.float32)
    if return_alpha:
        alpha = np.clip(cov, 0.0, 1.0).astype(np.float32) if ground_mode == 'transparent' else None
        return rgb, alpha
    return rgb


def look_wire_bipolar(cov, wire_grid, edge, *, dark: bool = True,
                      bg_color=None, line_color=None,
                      grid_weight: float = 0.82, edge_weight: float = 1.15) -> np.ndarray:
    """Bipolar technical wireframe (default dark/white or light/grey; customizable bg & line RGB)."""
    lines = np.clip(wire_grid * cov * float(grid_weight) + edge * float(edge_weight), 0.0, 1.0)[..., None]
    if bg_color is None and line_color is None:
        mono = (0.035 * (1.0 - lines) + 0.92 * lines) if dark else (0.955 * (1.0 - lines) + 0.32 * lines)
        return np.repeat(mono, 3, axis=2).astype(np.float32)
    bg_def = np.full(3, 0.035 if dark else 0.955, dtype=np.float32)
    ln_def = np.full(3, 0.92 if dark else 0.32, dtype=np.float32)
    bg = bg_def if bg_color is None else _parse_rgb(bg_color)
    ln = ln_def if line_color is None else _parse_rgb(line_color)
    return np.clip(bg * (1.0 - lines) + ln * lines, 0.0, 1.0).astype(np.float32)


def look_halftone_45deg(beauty_full, *, origin_xy=(0, 0), size_hw=None, cell: float = 7.0,
                        paper_color=None, ink_color=None, dot_scale: float = 1.15) -> np.ndarray:
    """45-degree rotated round-dot halftone (default #EFEDE6 warm paper + #1D1D1F ink)."""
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
    radius = np.sqrt(np.clip(darkness * float(dot_scale), 0.0, 1.0)) * 0.60
    dist = np.sqrt((rot_x - np.floor(rot_x) - 0.5) ** 2 + (rot_y - np.floor(rot_y) - 0.5) ** 2)
    e = 0.8 / cell
    ink = (1.0 - _smoothstep(radius - e, radius + e, dist))[..., None]
    paper = _hex_rgb(0xEFEDE6) if paper_color is None else _parse_rgb(paper_color)
    ink_c = _hex_rgb(0x1D1D1F) if ink_color is None else _parse_rgb(ink_color)
    return (paper * (1.0 - ink) + ink_c * ink).astype(np.float32)


def look_bayer_dot_dither(beauty_crop, *, lit_crop=None, size: int = 5,
                          lo: float = 0.05, hi: float = 0.58,
                          bg_color=None, fg_color=None) -> np.ndarray:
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
    if bg_color is None and fg_color is None:
        out = np.where(is_on, 0.04 + 0.91 * dot, 0.04)
        return np.repeat(out[..., None], 3, axis=2).astype(np.float32)
    bg = np.full(3, 0.04, dtype=np.float32) if bg_color is None else _parse_rgb(bg_color)
    fg = np.full(3, 0.95, dtype=np.float32) if fg_color is None else _parse_rgb(fg_color)
    w = np.where(is_on, dot, 0.0)[..., None]
    return np.clip(bg * (1.0 - w) + fg * w, 0.0, 1.0).astype(np.float32)


def look_ascii_density(beauty_crop, *, lit_crop=None, scale: int = 1,
                       lo: float = 0.04, hi: float = 0.55,
                       bg_color=None, fg_color=None) -> np.ndarray:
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
    bg = 0.05 if bg_color is None else _parse_rgb(bg_color)
    fg = np.array([0.86, 0.95, 0.94], dtype=np.float32) if fg_color is None else _parse_rgb(fg_color)
    return (bg * (1.0 - glyph) + fg * glyph).astype(np.float32)


def look_silhouette_halo(cov, facing, edge, halo_in, *,
                         bg_color=None, fg_color=None, halo_color=None) -> np.ndarray:
    """Silhouette with internal edge cut and exponential outer glow (customizable bg/fg/halo RGB)."""
    body = cov * (0.94 + 0.05 * np.clip(facing, 0.0, 1.0)) * (1.0 - edge * cov * 0.55)
    halo = (1.0 - np.exp(-halo_in * 2.2)) * 0.58
    if bg_color is None and fg_color is None and halo_color is None:
        return np.repeat(np.maximum(body, halo)[..., None], 3, axis=2).astype(np.float32)
    bg = np.zeros(3, dtype=np.float32) if bg_color is None else _parse_rgb(bg_color)
    fg = np.ones(3, dtype=np.float32) if fg_color is None else _parse_rgb(fg_color)
    hc = fg if halo_color is None else _parse_rgb(halo_color)
    cov_w = np.clip(cov, 0.0, 1.0)[..., None]
    fg_or_halo = hc * (1.0 - cov_w) + fg * cov_w
    w = np.clip(np.maximum(body, halo), 0.0, 1.0)[..., None]
    return np.clip(bg * (1.0 - w) + fg_or_halo * w, 0.0, 1.0).astype(np.float32)


def look_duotone_block(cov, edge, *, palette_idx: int = 0, palette=None) -> np.ndarray:
    """High-contrast 2-colour flat silhouette block with background-cutout inner edge."""
    if palette is None:
        back, front = _BLOCK_PAIRS[int(palette_idx) % len(_BLOCK_PAIRS)]
    else:
        pal = tuple(palette)
        if len(pal) != 2:
            raise ValueError('palette must contain 2 colors (back_color, front_color)')
        back, front = _parse_rgb(pal[0]), _parse_rgb(pal[1])
    col = back * (1.0 - cov[..., None]) + front * cov[..., None]
    cut = (edge * cov * 0.85)[..., None]
    return (col * (1.0 - cut) + back * cut).astype(np.float32)


def look_scan_glitch(beauty_full, *, origin_xy=(0, 0), size_hw=None, frame_idx: int = 0,
                     seed: float = 0.5, band_h: int = 14, split_px: int = 6,
                     tint=None, scan_dim: float = 0.88,
                     tear_chance: float = 0.22, tear_gain: float = 260.0) -> np.ndarray:
    """Horizontal band tear + horizontal RGB channel split + 3px scanlines.

    ``tear_chance`` is the share of bands that tear (0 = none); ``tear_gain`` scales the tear distance
    (default ``0.22`` / ``260.0`` give tears of up to ~57 px).  ``split_px=0`` turns the RGB split off.
    """
    if not 0.0 <= tear_chance <= 1.0:
        raise ValueError('tear_chance must be in [0, 1]')
    H, W = beauty_full.shape[:2]
    x0, y0 = origin_xy
    bh, bw = size_hw if size_hw is not None else (H - y0, W - x0)
    bands = np.arange(bh) // max(1, band_h)
    rng = np.random.default_rng(int(seed * 997) + (frame_idx // 3) * 31)
    chances = rng.random(int(bands[-1]) + 1)
    thr = 1.0 - float(tear_chance)
    shifts = np.where(chances > thr, ((chances - thr) * float(tear_gain)).astype(np.int32), 0)
    row_shift = shifts[bands]
    xx = np.arange(bw)[None, :] + x0
    ry = (np.arange(bh) + y0)[:, None]
    rx = np.clip(xx + row_shift[:, None] + split_px, 0, W - 1)
    gx = np.clip(xx + row_shift[:, None], 0, W - 1)
    bx = np.clip(xx + row_shift[:, None] - split_px, 0, W - 1)
    out = np.stack([beauty_full[ry, rx, 0], beauty_full[ry, gx, 1], beauty_full[ry, bx, 2]], axis=-1)
    scan = np.where((np.arange(bh) % 3) == 0, float(scan_dim), 1.0)[:, None, None]
    tint_rgb = np.array([0.92, 1.0, 1.04], dtype=np.float32) if tint is None else _parse_rgb(tint)
    return np.clip(out * tint_rgb * scan, 0.0, 1.0).astype(np.float32)


def look_pixels_mosaic(beauty_crop, *, cov_crop=None, size: int = 11, negative: bool = False,
                       frame_idx: int = 0, seed: float = 0.5,
                       sparkle_colors=None, tint=None, sparkle_density: float = 0.025) -> np.ndarray:
    """Chunky pixel mosaic with optional inverted tone and animated sparkles.

    ``sparkle_density`` is the share of mosaic cells that sparkle (default 0.025); ``sparkle_colors=()`` turns them off.
    """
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
    if tint is not None:
        out = out * _parse_rgb(tint)
    if cov_crop is not None:
        if sparkle_colors is None:
            sp_list = [_hex_rgb(0x6FD3E0), _hex_rgb(0xD8E04A)]
        else:
            sp_list = [_parse_rgb(c) for c in sparkle_colors]
        if sp_list:
            rng = np.random.default_rng(int(seed * 1000) + (frame_idx // 5) * 17)
            gh, gw = bh // size + 1, bw // size + 1
            sp = rng.random((gh, gw)) < float(sparkle_density)
            sp_m = sp[cy, cx] & (cov_crop[sy, sx] > 0.5)
            if len(sp_list) == 2:
                hue = rng.random((gh, gw)) > 0.5
                sp_c = np.where(hue[cy, cx][..., None], sp_list[0], sp_list[1])
            elif len(sp_list) == 1:
                sp_c = sp_list[0]
            else:
                sp_lut = np.stack(sp_list, axis=0)
                hue_idx = np.minimum((rng.random((gh, gw)) * len(sp_list)).astype(np.int32), len(sp_list) - 1)
                sp_c = sp_lut[hue_idx[cy, cx]]
            out = np.where(sp_m[..., None], sp_c, out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def look_scan_bright(beauty_crop, *, lift: float = 0.58, scan_dim: float = 0.88, tint=None) -> np.ndarray:
    """High-key bright wash + 3px horizontal scanlines."""
    bh = beauty_crop.shape[0]
    scan = np.where((np.arange(bh) % 3) == 0, float(scan_dim), 1.0)[:, None, None]
    l_val = float(lift)
    out = beauty_crop * (1.0 - l_val) + l_val
    if tint is not None:
        out = out * _parse_rgb(tint)
    return np.clip(out * scan, 0.0, 1.0).astype(np.float32)


def look_smoke_tint(beauty_crop, *, scale: float = 0.46, bias: float = 0.03, tint=None) -> np.ndarray:
    """Smoked neutral attenuation window (optional RGB tint)."""
    out = beauty_crop * float(scale) + float(bias)
    if tint is not None:
        out = out * _parse_rgb(tint)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------
# Dispatcher + Z-order Inspection Window Compositor
# ---------------------------------------------------------

def apply_box_look(mode: str, beauty, *, box_slice, cov=None, depth=None, facing=None,
                   stripes=None, wire_grid=None, lit=None, edge=None, halo_in=None,
                   halo_out=None, frame_idx: int = 0, seed: float = 0.5,
                   look_kwargs=None, return_alpha: bool = False):
    """Apply a single named look inside ``box_slice=(x0, y0, x1, y1)``.

    ``seed`` has three jobs here (all overridable through ``look_kwargs``): ``wire`` -> ``dark = seed > 0.5``;
    ``block`` -> ``palette_idx = int(seed * 4)``; ``glitch`` / ``pixels`` / ``negative`` -> the random seed.
    ``return_alpha=True`` returns ``(rgb, alpha_or_None)``; alpha is only not None for ``thermal`` with
    ``ground_mode='transparent'`` (the ground outside the subject is transparent).
    """
    rgb, alpha = _apply_look(mode, beauty, box_slice=box_slice, cov=cov, depth=depth, facing=facing,
                             stripes=stripes, wire_grid=wire_grid, lit=lit, edge=edge, halo_in=halo_in,
                             halo_out=halo_out, frame_idx=frame_idx, seed=seed, look_kwargs=look_kwargs)
    return (rgb, alpha) if return_alpha else rgb


def _apply_look(mode: str, beauty, *, box_slice, cov=None, depth=None, facing=None,
                stripes=None, wire_grid=None, lit=None, edge=None, halo_in=None,
                halo_out=None, frame_idx: int = 0, seed: float = 0.5,
                look_kwargs=None):
    """Dispatch one look; returns ``(rgb, alpha_or_None)``."""
    if mode not in LOOK_NAMES:
        raise ValueError(f'unknown look {mode!r}; expected one of {LOOK_NAMES}')
    x0, y0, x1, y1 = box_slice
    b_crop = beauty[y0:y1, x0:x1]
    bh, bw = b_crop.shape[:2]
    kw = dict(look_kwargs) if look_kwargs else {}

    def _sl(arr, default_val=0.0):
        return arr[y0:y1, x0:x1] if arr is not None else np.full((bh, bw), default_val, dtype=np.float32)

    if mode == 'xray':
        kw.setdefault('stripes', _sl(stripes) if stripes is not None else None)
        return look_xray_fresnel(_sl(cov, 1.0), _sl(facing, 0.5), _sl(edge), _sl(halo_in), _sl(halo_out), **kw), None
    if mode == 'thermal':
        if kw.get('ground_mode') == 'transparent':
            return look_thermal_6stop(_sl(cov, 1.0), _sl(lit, 0.5), _sl(facing, 0.5), return_alpha=True, **kw)
        return look_thermal_6stop(_sl(cov, 1.0), _sl(lit, 0.5), _sl(facing, 0.5), **kw), None
    if mode == 'wire':
        kw.setdefault('dark', seed > 0.5)
        return look_wire_bipolar(_sl(cov, 1.0), _sl(wire_grid), _sl(edge), **kw), None
    if mode == 'halftone':
        kw.setdefault('origin_xy', (x0, y0))
        kw.setdefault('size_hw', (bh, bw))
        return look_halftone_45deg(beauty, **kw), None
    if mode == 'dither':
        kw.setdefault('lit_crop', _sl(lit) if lit is not None else None)
        return look_bayer_dot_dither(b_crop, **kw), None
    if mode == 'ascii':
        kw.setdefault('lit_crop', _sl(lit) if lit is not None else None)
        return look_ascii_density(b_crop, **kw), None
    if mode == 'silhouette':
        return look_silhouette_halo(_sl(cov, 1.0), _sl(facing, 0.5), _sl(edge), _sl(halo_in), **kw), None
    if mode == 'block':
        kw.setdefault('palette_idx', int(seed * 4.0))
        return look_duotone_block(_sl(cov, 1.0), _sl(edge), **kw), None
    if mode == 'glitch':
        kw.setdefault('origin_xy', (x0, y0))
        kw.setdefault('size_hw', (bh, bw))
        kw.setdefault('frame_idx', frame_idx)
        kw.setdefault('seed', seed)
        return look_scan_glitch(beauty, **kw), None
    if mode == 'pixels':
        kw.setdefault('cov_crop', _sl(cov, 1.0))
        kw.setdefault('negative', False)
        kw.setdefault('frame_idx', frame_idx)
        kw.setdefault('seed', seed)
        return look_pixels_mosaic(b_crop, **kw), None
    if mode == 'negative':
        kw.setdefault('cov_crop', _sl(cov, 1.0))
        kw.setdefault('size', 12)
        kw.setdefault('negative', True)
        kw.setdefault('frame_idx', frame_idx)
        kw.setdefault('seed', seed)
        return look_pixels_mosaic(b_crop, **kw), None
    if mode == 'scan':
        return look_scan_bright(b_crop, **kw), None
    if mode == 'smoke':
        return look_smoke_tint(b_crop, **kw), None
    if 'tint' in kw and kw['tint'] is not None:
        return np.clip(b_crop * _parse_rgb(kw['tint']), 0.0, 1.0).astype(np.float32), None
    return b_crop.copy(), None


def _draw_box_chrome(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, label: str | None, *,
                     border_color=None, border_alpha: float = 1.0,
                     show_border: bool = True, show_ticks: bool = True):
    """Draw 1px border, 2px corner L-ticks, and bottom-left monospace label with optional color/alpha."""
    b_alpha = float(np.clip(border_alpha, 0.0, 1.0))
    if b_alpha <= 0.0:
        return
    H, W = canvas.shape[:2]
    if border_color is None:
        border = np.array([26 / 255.0, 28 / 255.0, 34 / 255.0], dtype=np.float32)
        tick_c = np.array([12 / 255.0, 14 / 255.0, 18 / 255.0], dtype=np.float32)
        label_c = (28, 32, 40)
    else:
        bc = _parse_rgb(border_color)
        border = bc
        tick_c = bc
        label_c = bc

    t = min(7, (x1 - x0) // 3, (y1 - y0) // 3)

    if b_alpha >= 1.0:
        if show_border:
            canvas[y0, x0:x1] = border
            canvas[y1 - 1, x0:x1] = border
            canvas[y0:y1, x0] = border
            canvas[y0:y1, x1 - 1] = border
        if show_ticks and t >= 2:
            # Four L-shaped corner ticks (2px thick)
            canvas[y0:min(y0 + 2, H), x0:x0 + t] = tick_c
            canvas[y0:y0 + t, x0:min(x0 + 2, W)] = tick_c
            canvas[y0:min(y0 + 2, H), x1 - t:x1] = tick_c
            canvas[y0:y0 + t, max(0, x1 - 2):x1] = tick_c
            canvas[max(0, y1 - 2):y1, x0:x0 + t] = tick_c
            canvas[y1 - t:y1, x0:min(x0 + 2, W)] = tick_c
            canvas[max(0, y1 - 2):y1, x1 - t:x1] = tick_c
            canvas[y1 - t:y1, max(0, x1 - 2):x1] = tick_c
    elif show_border or (show_ticks and t >= 2):
        bh, bw = y1 - y0, x1 - x0
        b_mask = np.zeros((bh, bw), dtype=bool)
        t_mask = np.zeros((bh, bw), dtype=bool)
        if show_border:
            b_mask[0, :] = True
            b_mask[-1, :] = True
            b_mask[:, 0] = True
            b_mask[:, -1] = True
        if show_ticks and t >= 2:
            t_mask[0:min(2, bh), 0:t] = True
            t_mask[0:t, 0:min(2, bw)] = True
            t_mask[0:min(2, bh), bw - t:bw] = True
            t_mask[0:t, max(0, bw - 2):bw] = True
            t_mask[max(0, bh - 2):bh, 0:t] = True
            t_mask[bh - t:bh, 0:min(2, bw)] = True
            t_mask[max(0, bh - 2):bh, bw - t:bw] = True
            t_mask[bh - t:bh, max(0, bw - 2):bw] = True
        patch = canvas[y0:y1, x0:x1]
        only_b = b_mask & ~t_mask
        if only_b.any():
            patch[only_b] = patch[only_b] * (1.0 - b_alpha) + border * b_alpha
        if t_mask.any():
            patch[t_mask] = patch[t_mask] * (1.0 - b_alpha) + tick_c * b_alpha

    if label:
        lx0, ly0 = x0 + 2, y1 + 4
        if b_alpha >= 1.0:
            draw_text_mono(canvas, lx0, ly0, label, label_c, scale=1)
        else:
            lines = str(label).splitlines()
            if lines:
                text_w = max(len(line) for line in lines) * 6
                text_h = len(lines) * 9
                cx0, cy0 = max(0, lx0), max(0, ly0)
                cx1, cy1 = min(W, lx0 + text_w), min(H, ly0 + text_h)
                if cx1 > cx0 and cy1 > cy0:
                    tmp = canvas[cy0:cy1, cx0:cx1].copy()
                    draw_text_mono(tmp, lx0 - cx0, ly0 - cy0, label, label_c, scale=1)
                    canvas[cy0:cy1, cx0:cx1] = canvas[cy0:cy1, cx0:cx1] * (1.0 - b_alpha) + tmp * b_alpha


# Auxiliary buffers each look reads; a missing one silently becomes a flat default (e.g. cov = 1 everywhere).
_LOOK_BUFFERS = {
    'xray': ('cov', 'facing'), 'thermal': ('cov', 'facing'), 'wire': ('cov', 'wire_grid'),
    'silhouette': ('cov', 'facing'), 'block': ('cov',), 'pixels': ('cov',), 'negative': ('cov',),
}


def compose_inspection_boxes(beauty, boxes, *, cov=None, depth=None, facing=None,
                             stripes=None, wire_grid=None, lit=None,
                             frame_idx: int = 0, grain_strength: float = 0.018,
                             draw_chrome: bool = True,
                             default_blend_mode: str = 'normal',
                             palette_overrides=None,
                             border_color=None,
                             grain_scope: str = 'frame', grain_seed=None,
                             flash_color=None, auto_label: bool = True,
                             strict_buffers: bool = False,
                             output: str = 'frame'):
    """Composite floating multi-pass boxes in strict Z-order onto ``beauty``.

    Each later box cleanly occludes earlier boxes AND their borders/labels.
    ``default_blend_mode`` applies to boxes whose ``blend_mode`` is ``'normal'`` (or ``None``).
    ``palette_overrides`` maps mode names (e.g. ``'wire'``) to default ``look_kwargs`` dicts.

    ``grain_strength`` is white noise added to the picture; ``grain_scope='frame'`` (default) adds it to the whole frame
    (the picture outside the boxes changes too), ``'boxes'`` only inside the boxes.  ``grain_seed=None`` re-seeds every
    ``frame_idx`` (moving grain); an int gives static grain.  ``flash_color`` tints the white flash (default near white),
    ``auto_label=False`` drops the automatic ``#01 wire 280x300`` debug label (a ``BoxSpec.label`` is still drawn).
    A look that needs a buffer you did not pass (``cov`` / ``facing`` / ``wire_grid``) emits a ``UserWarning`` (flat default
    is used); ``strict_buffers=True`` raises ``ValueError`` instead.

    ``output``: ``'frame'`` (default) returns uint8 RGB with the boxes baked into ``beauty``.  ``'layer'`` returns
    only the boxes as a straight-alpha uint8 HxWx4 layer (use it with ``core.image_layer(name, array=layer, blend=...)``);
    ``'mask'`` returns the layer's alpha as float32 HxW.  Layer / mask output ignores every ``blend_mode`` (always normal),
    grain only inside the boxes, and uses ``beauty`` just as the picture the looks sample.
    """
    if default_blend_mode not in BLEND_MODES:
        raise ValueError(f'unknown default_blend_mode {default_blend_mode!r}; expected one of {BLEND_MODES}')
    if border_color is not None:
        _parse_rgb(border_color)
    if grain_scope not in ('frame', 'boxes'):
        raise ValueError("grain_scope must be 'frame' or 'boxes'")
    output = check_output(output)
    flash_rgb = 0.95 if flash_color is None else _parse_rgb(flash_color)

    b = _to_rgb_f32(beauty)
    H, W = b.shape[:2]
    cov_f = _to_plane_f32(cov, (H, W)) if cov is not None else np.ones((H, W), dtype=np.float32)
    dep_f = _to_plane_f32(depth, (H, W)) if depth is not None else np.full((H, W), 0.5, dtype=np.float32)
    fac_f = _to_plane_f32(facing, (H, W)) if facing is not None else np.full((H, W), 0.5, dtype=np.float32)
    str_f = _to_plane_f32(stripes, (H, W)) if stripes is not None else None
    wir_f = _to_plane_f32(wire_grid, (H, W)) if wire_grid is not None else np.zeros((H, W), dtype=np.float32)
    lit_f = _to_plane_f32(lit, (H, W)) if lit is not None else _luminance(b)

    given = {'cov': cov is not None, 'depth': depth is not None, 'facing': facing is not None,
             'wire_grid': wire_grid is not None}
    warned = set()
    for spec in boxes:
        for buf in _LOOK_BUFFERS.get(spec.mode, ()):
            if not given[buf] and (spec.mode, buf) not in warned:
                warned.add((spec.mode, buf))
                fallback = '1.0 everywhere' if buf == 'cov' else '0.5 everywhere' if buf == 'facing' else 'no wire lines'
                msg = (f"look {spec.mode!r} needs the {buf!r} buffer; it was not passed, so a flat default "
                       f"is used ({fallback})")
                if strict_buffers:
                    raise ValueError(msg)
                warnings.warn(msg, UserWarning, stacklevel=2)

    edge = compute_tri_edge(cov_f, dep_f, fac_f)
    halo_in, halo_out = compute_dual_halo(cov_f)

    seed_val = frame_idx * 131 + 7 if grain_seed is None else int(grain_seed)
    rng = np.random.default_rng(seed_val)
    grain = (rng.random((H, W, 1), dtype=np.float32) - 0.5) * float(grain_strength) if grain_strength > 0 else 0.0
    layer_mode = output != 'frame'
    frame_grain = grain_scope == 'frame' and not layer_mode

    # Render every box look once (they do not depend on the canvas), then paint them in Z-order.
    jobs = []
    for spec in boxes:
        x0 = max(0, int(spec.x))
        y0 = max(0, int(spec.y))
        x1 = min(W, int(spec.x + spec.w))
        y1 = min(H, int(spec.y + spec.h))
        if x1 - x0 < 2 or y1 - y0 < 2 or spec.opacity <= 0.0:
            continue
        merged_kw = {}
        if palette_overrides and spec.mode in palette_overrides and palette_overrides[spec.mode] is not None:
            merged_kw.update(dict(palette_overrides[spec.mode]))
        if spec.look_kwargs is not None:
            merged_kw.update(dict(spec.look_kwargs))
        boxed, look_alpha = _apply_look(
            spec.mode, b, box_slice=(x0, y0, x1, y1),
            cov=cov_f, depth=dep_f, facing=fac_f, stripes=str_f,
            wire_grid=wir_f, lit=lit_f, edge=edge, halo_in=halo_in, halo_out=halo_out,
            frame_idx=frame_idx, seed=spec.seed,
            look_kwargs=merged_kw or None,
        )
        flash = float(np.clip(spec.flash, 0.0, 1.0))
        if flash > 0.0:
            boxed = boxed * (1.0 - flash * 0.85) + flash_rgb * (flash * 0.85)
        g_slice = grain[y0:y1, x0:x1] if isinstance(grain, np.ndarray) else 0.0
        boxed = np.clip(boxed + g_slice, 0.0, 1.0)
        jobs.append((spec, x0, y0, x1, y1, boxed, look_alpha))

    def _paint(canvas):
        out = canvas.copy()
        for spec, x0, y0, x1, y1, boxed, look_alpha in jobs:
            op = float(np.clip(spec.opacity, 0.0, 1.0))
            bm = default_blend_mode if (spec.blend_mode is None or spec.blend_mode == 'normal') else spec.blend_mode
            if layer_mode:
                bm = 'normal'
            base_patch = out[y0:y1, x0:x1]
            blended = _blend_rgb(base_patch, boxed, bm)
            f_mask = _feather_mask(y1 - y0, x1 - x0, int(spec.feather_px))
            alpha = op * f_mask
            if look_alpha is not None:
                alpha = alpha * np.clip(look_alpha, 0.0, 1.0)[..., None]
            out[y0:y1, x0:x1] = base_patch * (1.0 - alpha) + blended * alpha
            if draw_chrome and op >= 0.2 and (spec.show_border or spec.show_ticks or spec.show_label):
                lbl = None
                if spec.show_label:
                    lbl = spec.label
                    if lbl is None and auto_label and (x1 - x0) >= 120:
                        lbl = f"#{spec.box_id:02d} {spec.mode} {x1 - x0}x{y1 - y0}\nx {x0:04d} y {y0:04d}"
                eff_bc = spec.border_color if spec.border_color is not None else border_color
                _draw_box_chrome(
                    out, x0, y0, x1, y1, lbl,
                    border_color=eff_bc,
                    border_alpha=spec.border_alpha,
                    show_border=bool(spec.show_border),
                    show_ticks=bool(spec.show_ticks),
                )
        return out

    if layer_mode:
        return paint_to_layer(_paint, H, W, output)
    base = np.clip(b + grain, 0.0, 1.0) if frame_grain else b
    return np.clip(np.rint(_paint(base) * 255.0), 0, 255).astype(np.uint8)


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
    'doc': 'Multi-pass screen-space inspection windows (tri-edge, 14 looks, Z-order white-flash compose & Blender G-buffer pass materials)',
}


def register():
    return PLUGIN
