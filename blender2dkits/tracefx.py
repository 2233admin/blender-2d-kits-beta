# SPDX-License-Identifier: GPL-3.0-or-later
"""blender2dkits.tracefx - optical translucent tracing paper, ink bleed, scan extraction, and multi-sheet stacking.

See ``docs/tracefx.md`` for presets, node-group contracts, and multi-sheet stacking rules.
"""
from __future__ import annotations

import json
import math

import bpy

from . import blur, comp, core, fx, gradefx, lookfx, mask, stylefx
from .dissolvefx import _name as _tex_name, _resolve as _tex_resolve
from .distortfx import _map_uv
from .fx import Param

IDS = ('trace_paper', 'ink_bleed', 'ink_extract', 'paper_edge', 'homogenize', 'sheet_clip')
__all__ = [
    'IDS', 'SCALE_PRESETS', 'STYLE_PRESETS', 'TraceSheet',
    'resolve_scale', 'ensure_trace_group', 'ensure_bleed_group', 'ensure_extract_group',
    'trace_sheet', 'trace_layer', 'holographic_hud', 'swap_mask_texture',
]

SCALE_PRESETS = {'s': 0.5, 'm': 0.75, 'l': 1.0, 'xl': 1.6667, 'auto': None}

STYLE_PRESETS = {
    'clean_vellum': {
        'paper_opacity': 0.50, 'diffusion': 8.0, 'paper_color': '#e8eaef', 'absorption': 0.14,
        'fiber_strength': 0.16, 'fiber_scale': 30.0, 'ripple_amount': 0.0, 'ripple_scale': 85.0,
        'bleed_radius': 0.8, 'bleed_spread': 0.4, 'bleed_opacity': 0.30, 'bleed_mode': 'multiply',
        'ink_blur': 0.2, 'edge_pooling': 0.10, 'wicking': 0.4, 'fiber_breakup': 0.08,
        'ink_opacity': 0.94, 'ink_color': '#181a1f',
        'rim_width': 1.5, 'rim_strength': 0.28, 'shadow_blur': 6.0, 'shadow_opacity': 0.18,
    },
    'soft_ink_bleed': {
        'paper_opacity': 0.58, 'diffusion': 12.0, 'paper_color': '#e8eaef', 'absorption': 0.18,
        'fiber_strength': 0.22, 'fiber_scale': 32.0, 'ripple_amount': 0.0, 'ripple_scale': 85.0,
        'bleed_radius': 4.5, 'bleed_spread': 1.0, 'bleed_opacity': 0.50, 'bleed_mode': 'multiply',
        'ink_blur': 0.4, 'edge_pooling': 0.18, 'wicking': 1.4, 'fiber_breakup': 0.12,
        'ink_opacity': 0.92, 'ink_color': '#1f3a8a',
        'rim_width': 2.0, 'rim_strength': 0.32, 'shadow_blur': 8.0, 'shadow_opacity': 0.22,
    },
    'heavy_bleed': {
        'paper_opacity': 0.65, 'diffusion': 18.0, 'paper_color': '#e4e7ec', 'absorption': 0.24,
        'fiber_strength': 0.30, 'fiber_scale': 36.0, 'ripple_amount': 0.0, 'ripple_scale': 85.0,
        'bleed_radius': 8.0, 'bleed_spread': 2.0, 'bleed_opacity': 0.62, 'bleed_mode': 'multiply',
        'ink_blur': 0.8, 'edge_pooling': 0.35, 'wicking': 2.2, 'fiber_breakup': 0.18,
        'ink_opacity': 0.90, 'ink_color': '#1b4d3e',
        'rim_width': 2.0, 'rim_strength': 0.35, 'shadow_blur': 10.0, 'shadow_opacity': 0.26,
    },
    'ghost_diffused': {
        'paper_opacity': 0.72, 'diffusion': 20.0, 'paper_color': '#e7e9ee', 'absorption': 0.20,
        'fiber_strength': 0.26, 'fiber_scale': 34.0, 'ripple_amount': 0.0, 'ripple_scale': 85.0,
        'bleed_radius': 6.0, 'bleed_spread': 1.0, 'bleed_opacity': 0.40, 'bleed_mode': 'multiply',
        'ink_blur': 5.0, 'edge_pooling': 0.08, 'wicking': 1.0, 'fiber_breakup': 0.16,
        'ink_opacity': 0.55, 'ink_color': '#232730',
        'rim_width': 2.0, 'rim_strength': 0.25, 'shadow_blur': 10.0, 'shadow_opacity': 0.20,
    },
    'backlit_white': {
        'paper_opacity': 0.62, 'diffusion': 14.0, 'paper_color': '#181b24', 'absorption': 0.15,
        'fiber_strength': 0.20, 'fiber_scale': 30.0, 'ripple_amount': 0.0, 'ripple_scale': 85.0,
        'bleed_radius': 6.0, 'bleed_spread': 1.2, 'bleed_opacity': 0.65, 'bleed_mode': 'screen',
        'ink_blur': 0.5, 'edge_pooling': 0.0, 'wicking': 1.2, 'fiber_breakup': 0.10,
        'ink_opacity': 0.95, 'ink_color': '#f2f4f0',
        'rim_width': 2.0, 'rim_strength': 0.22, 'shadow_blur': 8.0, 'shadow_opacity': 0.0,
    },
    'ribbed_satin': {
        'paper_opacity': 0.60, 'diffusion': 14.0, 'paper_color': '#e8eaef', 'absorption': 0.18,
        'fiber_strength': 0.24, 'fiber_scale': 28.0, 'ripple_amount': 0.45, 'ripple_scale': 85.0,
        'bleed_radius': 3.5, 'bleed_spread': 0.8, 'bleed_opacity': 0.45, 'bleed_mode': 'multiply',
        'ink_blur': 0.4, 'edge_pooling': 0.15, 'wicking': 1.0, 'fiber_breakup': 0.14,
        'ink_opacity': 0.92, 'ink_color': '#1d2432',
        'rim_width': 2.0, 'rim_strength': 0.34, 'shadow_blur': 8.0, 'shadow_opacity': 0.22,
    },
    'double_sided': {
        'paper_opacity': 0.56, 'diffusion': 11.0, 'paper_color': '#e9ebef', 'absorption': 0.18,
        'fiber_strength': 0.22, 'fiber_scale': 32.0, 'ripple_amount': 0.0, 'ripple_scale': 85.0,
        'bleed_radius': 4.0, 'bleed_spread': 1.0, 'bleed_opacity': 0.48, 'bleed_mode': 'multiply',
        'ink_blur': 0.4, 'edge_pooling': 0.16, 'wicking': 1.2, 'fiber_breakup': 0.12,
        'ink_opacity': 0.92, 'ink_color': '#1a1e26',
        'rim_width': 2.0, 'rim_strength': 0.32, 'shadow_blur': 8.0, 'shadow_opacity': 0.22,
        'backprint_blur': 3.5, 'backprint_opacity': 0.28,
    },
    'holographic_hud': {
        'paper_opacity': 0.66, 'diffusion': 13.0, 'paper_color': '#c7cac4', 'absorption': 0.26,
        'fiber_strength': 0.44, 'fiber_scale': 38.0, 'ripple_amount': 0.04, 'ripple_scale': 110.0,
        'bleed_radius': 5.0, 'bleed_spread': 1.6, 'bleed_opacity': 0.68, 'bleed_mode': 'multiply',
        'ink_blur': 0.65, 'edge_pooling': 0.24, 'wicking': 1.7, 'fiber_breakup': 0.24,
        'ink_opacity': 0.84, 'ink_color': '#272b28',
        'rim_width': 2.0, 'rim_strength': 0.22, 'shadow_blur': 10.0, 'shadow_opacity': 0.20,
    },
    'airy_veil': {
        'paper_opacity': 0.22, 'diffusion': 6.5, 'paper_color': '#e8f2fc', 'absorption': 0.08,
        'fiber_strength': 0.14, 'fiber_scale': 30.0, 'ripple_amount': 0.0, 'ripple_scale': 85.0,
        'bleed_radius': 1.2, 'bleed_spread': 0.4, 'bleed_opacity': 0.26, 'bleed_mode': 'multiply',
        'ink_blur': 0.2, 'edge_pooling': 0.08, 'wicking': 0.5, 'fiber_breakup': 0.06,
        'ink_opacity': 0.88, 'ink_color': '#1d2d44',
        'rim_width': 1.2, 'rim_strength': 0.18, 'shadow_blur': 6.0, 'shadow_opacity': 0.10,
    },
    'tinted_glass_veil': {
        'paper_opacity': 0.28, 'diffusion': 9.0, 'paper_color': '#d6e8fa', 'absorption': 0.10,
        'fiber_strength': 0.12, 'fiber_scale': 34.0, 'ripple_amount': 0.18, 'ripple_scale': 95.0,
        'bleed_radius': 1.6, 'bleed_spread': 0.5, 'bleed_opacity': 0.30, 'bleed_mode': 'multiply',
        'ink_blur': 0.25, 'edge_pooling': 0.10, 'wicking': 0.6, 'fiber_breakup': 0.08,
        'ink_opacity': 0.90, 'ink_color': '#18304d',
        'rim_width': 1.5, 'rim_strength': 0.22, 'shadow_blur': 7.0, 'shadow_opacity': 0.12,
    },
}

_PRESET_ALIASES = {'vellum_hud': 'holographic_hud'}
_GROUP_VERSION = 3
_BLEED_MODES = ('normal', 'multiply', 'screen')
_PAPER_BLENDS = ('normal', 'multiply', 'screen', 'overlay')
_PAPER_OUTPUTS = ('composite', 'veil', 'mask')
_EXTRACT_MODES = ('soft_ink', 'threshold', 'line_valley')
_HOMOGENIZE_VARIANTS = {
    'standard': {'black_lift': 0.06, 'white_cap': 0.90, 'contrast': 12.0, 'grain_intensity': 0.30,
                 'grain_size': 1.2, 'soft_mix': 0.08, 'soft_sigma': 2.0, 'vignette': 0.12, 'sharpen': 14.0},
    'high_contrast': {'black_lift': 0.04, 'white_cap': 0.94, 'contrast': 32.0, 'grain_intensity': 0.35,
                      'grain_size': 1.2, 'soft_mix': 0.06, 'soft_sigma': 1.8, 'vignette': 0.16, 'sharpen': 18.0},
    # Light touch for pictures that already have their own grade: barely lifts blacks / caps whites, faint grain,
    # no softness, no vignette, no sharpening.
    'subtle': {'black_lift': 0.015, 'white_cap': 0.985, 'contrast': 4.0, 'grain_intensity': 0.12,
               'grain_size': 1.2, 'soft_mix': 0.0, 'soft_sigma': 1.0, 'vignette': 0.0, 'sharpen': 0.0},
}


def resolve_scale(scale='auto', width=1920, height=1080):
    """Resolve `scale` ('s'|'m'|'l'|'xl'|'auto' or float) to a resolution-normalized pixel multiplier."""
    if scale is None or scale == 'auto' or (fx._is_num(scale) and float(scale) <= 0.0):
        return max(float(width), float(height), 1.0) / 3000.0
    if isinstance(scale, str):
        key = scale.strip().lower()
        if key not in SCALE_PRESETS:
            raise ValueError(f'scale must be one of {tuple(SCALE_PRESETS)} or a positive number (got {scale!r})')
        val = SCALE_PRESETS[key]
        return max(float(width), float(height), 1.0) / 3000.0 if val is None else float(val)
    val = float(scale)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f'scale must be positive and finite (got {scale!r})')
    return val


def _scale_arg(scale):
    """Store 'auto' as 0.0 in Param stacks so `_build` resolves against final scene dimensions."""
    if scale is None or (isinstance(scale, str) and scale.strip().lower() == 'auto'):
        return 0.0
    if isinstance(scale, str):
        key = scale.strip().lower()
        if key not in SCALE_PRESETS:
            raise ValueError(f'scale must be one of {tuple(SCALE_PRESETS)} or a positive number (got {scale!r})')
        return 0.0 if SCALE_PRESETS[key] is None else float(SCALE_PRESETS[key])
    val = float(scale)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f'scale must be positive and finite (got {scale!r})')
    return val


def _eff_scale(p, ctx):
    return max(float(ctx.width), float(ctx.height), 1.0) / 3000.0 if p['scale'] <= 0.0 else float(p['scale'])


def _eff_bleed_scale(p, ctx):
    """Keep capillary ink bleed legible at 720p/1080p when scale='auto' instead of shrinking it away."""
    return max(0.78, _eff_scale(p, ctx)) if p['scale'] <= 0.0 else float(p['scale'])


def _resolve_preset_name(preset):
    name = str(preset).strip().lower().replace('-', '_').replace(' ', '_')
    name = _PRESET_ALIASES.get(name, name)
    if name not in STYLE_PRESETS:
        raise ValueError(f'preset must be one of {tuple(STYLE_PRESETS)} (got {preset!r})')
    return name


def _preset_kw(preset, kw, keys):
    out = {}
    if preset is not None:
        name = _resolve_preset_name(preset)
        for k in keys:
            if k in STYLE_PRESETS[name]:
                out[k] = STYLE_PRESETS[name][k]
    out.update(kw)
    return out


def _group_flags(ng):
    if hasattr(ng, 'is_strip_modifier'):
        ng.is_strip_modifier = True
    if hasattr(ng, 'allow_usage_in_scene_compositor_effect'):
        ng.allow_usage_in_scene_compositor_effect = True


def _new_comp_group(name, specs):
    """Create or reuse a versioned Blender 5.3 CompositorNodeTree group (`Image` -> `Image`)."""
    ng = bpy.data.node_groups.get(name)
    if ng is not None and ng.get('k2d_version') == _GROUP_VERSION:
        _group_flags(ng)
        return ng, None, None, None
    if ng is not None:
        ng.name = name + '.old'
    ng = bpy.data.node_groups.new(name, 'CompositorNodeTree')
    ng['k2d_version'] = _GROUP_VERSION
    _group_flags(ng)
    s_in = ng.interface.new_socket(name='Image', in_out='INPUT', socket_type='NodeSocketColor')
    s_in.default_value = (0.0, 0.0, 0.0, 1.0)
    for spec in specs:
        nm, typ, default = spec[0], spec[1], spec[2]
        sock = ng.interface.new_socket(name=nm, in_out='INPUT', socket_type=typ)
        sock.default_value = default
        if typ == 'NodeSocketFloat' and len(spec) >= 5:
            sock.min_value, sock.max_value = spec[3], spec[4]
    ng.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    g = core.Graph(ng)
    gi = g.node('NodeGroupInput')
    go = g.node('NodeGroupOutput')
    return ng, g, gi.outputs, go


def _mix_rgba(g, a, b, fac):
    if fx._is_num(fac):
        if fac == 0:
            return a
        if fac == 1:
            return b
    return g.join_color(*(g.lerp(ca, cb, fac) for ca, cb in zip(g.split_color(a), g.split_color(b))))


def _screen_xy(g, img, H):
    """Top-left screen pixel coordinates (x right, y down), supporting numeric or socket `H`."""
    co = g.node('CompositorNodeImageCoordinates', 'Pixel coords')
    core.put(g.tree, co.inputs[0], img)
    xyz = g.node('ShaderNodeSeparateXYZ')
    g.tree.links.new(co.outputs['Pixel'], xyz.inputs[0])
    px = g.op('ADD', xyz.outputs[0], 0.5)
    py = g.op('SUBTRACT', g.op('SUBTRACT', H, 0.5), xyz.outputs[1])
    return px, py


def _smooth01(g, t):
    t = g.clamp01(t)
    return g.op('MULTIPLY', g.sqr(t), g.op('SUBTRACT', 3.0, g.op('MULTIPLY', t, 2.0)))


def _gate(g, x):
    return g.clamp01(g.op('MULTIPLY', x, 1e6))


def _gauss(g, sock, sigma):
    """Calibrated Gaussian with hard zero bypass when `sigma` is a socket equal to 0."""
    if fx._is_num(sigma):
        return blur.gaussian(g.tree, sock, sigma) if sigma > 0 else sock
    blurred = blur.gaussian_calibrated(g.tree, sock, sigma)
    return _mix_rgba(g, sock, blurred, _gate(g, sigma))


def _gray(g, ch):
    return g.join_color(ch, ch, ch, 1.0)


def _fbm(g, vx, vy, w, detail, roughness, label):
    n = fx._fbm_node(g, label)
    n.inputs['Detail'].default_value = detail
    n.inputs['Roughness'].default_value = roughness
    core.put(g.tree, n.inputs['Vector'], g._xyz(vx, vy))
    core.put(g.tree, n.inputs['W'], w)
    return n.outputs['Factor']


def _rotated_box_coords(g, px, py, bx, by, bw, bh, angle_deg):
    cx = g.op('ADD', bx, g.op('MULTIPLY', bw, 0.5))
    cy = g.op('ADD', by, g.op('MULTIPLY', bh, 0.5))
    dx, dy = g.op('SUBTRACT', px, cx), g.op('SUBTRACT', py, cy)
    rad = g.op('RADIANS', angle_deg)
    ca, sa = g.op('COSINE', rad), g.op('SINE', rad)
    lx = g.op('ADD', g.op('MULTIPLY', dx, ca), g.op('MULTIPLY', dy, sa))
    ly = g.op('SUBTRACT', g.op('MULTIPLY', dy, ca), g.op('MULTIPLY', dx, sa))
    return lx, ly, cx, cy


def _sheet_mask_sdf(g, img, px, py, use_box, bx, by, bw, bh, radius, angle, roughness, rough_scale, evolution,
                    mask_rgba):
    """Compute localized sheet mask M in 0..1 (rounded rotated box + 4D fBM edge + external Mask input)."""
    lx, ly, _, _ = _rotated_box_coords(g, px, py, bx, by, bw, bh, angle)
    half_min = g.op('MULTIPLY', g.op('MINIMUM', bw, bh), 0.5)
    r = g.op('MAXIMUM', g.op('MINIMUM', radius, half_min), 0.0)
    hw = g.op('MAXIMUM', g.op('SUBTRACT', g.op('MULTIPLY', bw, 0.5), r), 0.0)
    hh = g.op('MAXIMUM', g.op('SUBTRACT', g.op('MULTIPLY', bh, 0.5), r), 0.0)
    qx = g.op('SUBTRACT', g.op('ABSOLUTE', lx), hw)
    qy = g.op('SUBTRACT', g.op('ABSOLUTE', ly), hh)
    out = g.op('SQRT', g.op('ADD', g.sqr(g.op('MAXIMUM', qx, 0.0)), g.sqr(g.op('MAXIMUM', qy, 0.0))))
    inner = g.op('MINIMUM', g.op('MAXIMUM', qx, qy), 0.0)
    sd = g.op('SUBTRACT', g.op('ADD', out, inner), r)

    inv_s = g.op('DIVIDE', 1.0, g.op('MAXIMUM', rough_scale, 1.0))
    n = _fbm(g, g.op('MULTIPLY', px, inv_s), g.op('MULTIPLY', py, inv_s),
             g.op('MULTIPLY', evolution, 0.01), 2.5, 0.55, 'Edge roughness')
    sd_rough = g.op('ADD', sd, g.op('MULTIPLY', g.op('SUBTRACT', n, 0.5), g.op('MULTIPLY', roughness, 2.0)))
    m_box = g.clamp01(g.op('SUBTRACT', 0.5, sd_rough))
    m_use = g.lerp(1.0, m_box, g.clamp01(use_box))

    mr, mg, mb, ma = g.split_color(mask_rgba)
    m_ext = g.clamp01(g.op('MULTIPLY', fx._luma(fx._M(g), mr, mg, mb), ma))
    return g.op('MULTIPLY', m_use, m_ext)


def _fiber_noise(g, px, py, fiber_scale, seed, label):
    """Three-scale organic vellum mottling (macro pools + mid patches + crossed cellulose fibers), centered on 0.5."""
    inv = g.op('DIVIDE', 1.0, g.op('MAXIMUM', fiber_scale, 0.5))
    sx, sy = g.op('MULTIPLY', px, inv), g.op('MULTIPLY', py, inv)
    # Two crossed stretched axes emulate woven paper fibers; macro/mid octaves produce cloudy vellum mottling.
    u1 = g.op('ADD', g.op('MULTIPLY', sx, 0.866), g.op('MULTIPLY', sy, 0.5))
    v1 = g.op('SUBTRACT', g.op('MULTIPLY', sy, 0.866), g.op('MULTIPLY', sx, 0.5))
    f1 = _fbm(g, g.op('MULTIPLY', u1, 2.4), g.op('MULTIPLY', v1, 0.60), seed, 2.0, 0.65, label + ' A')
    f2 = _fbm(g, g.op('MULTIPLY', u1, 0.60), g.op('MULTIPLY', v1, 2.4), g.op('ADD', seed, 17.3), 2.0, 0.65, label + ' B')
    f_mid = _fbm(g, g.op('MULTIPLY', sx, 0.42), g.op('MULTIPLY', sy, 0.42), g.op('ADD', seed, 41.7), 2.0, 0.55, label + ' mid')
    f_mac = _fbm(g, g.op('MULTIPLY', sx, 0.14), g.op('MULTIPLY', sy, 0.14), g.op('ADD', seed, 73.1), 1.5, 0.45, label + ' macro')
    fine = g.op('MULTIPLY', g.op('ADD', f1, f2), 0.5)
    cloud = g.lerp(f_mid, f_mac, 0.50)
    return g.lerp(fine, cloud, 0.70)


# ---------------------------------------------------------------- reusable Blender 5.3 node groups

def ensure_trace_group():
    """``blender2dkits.trace_paper``: optical vellum scattering, fill-opacity veil, fiber/ripple texture, cutout SDF, rim & shadow.

    Two switches (group sockets ``Paper Blend`` / ``Output Mode``): the paper colour can combine with the backdrop by
    ``normal`` (default, replaces) / ``multiply`` / ``screen`` / ``overlay``; and the output can be the ``composite``
    (default: the backdrop seen through the sheet), the ``veil`` alone (premultiplied RGBA: paper colour x ``Paper Opacity``
    inside the sheet shape plus its shadow, transparent elsewhere, no backdrop) or the sheet ``mask`` (grey, alpha 1).
    """
    specs = [
        ('Mask', 'NodeSocketColor', (1.0, 1.0, 1.0, 1.0)),
        ('Texture', 'NodeSocketColor', (0.5, 0.5, 0.5, 1.0)),
        ('Paper Color', 'NodeSocketColor', (0.910, 0.918, 0.937, 1.0)),
        ('Shadow Color', 'NodeSocketColor', (0.04, 0.05, 0.08, 1.0)),
        ('Frame W', 'NodeSocketFloat', 1920.0, 1.0, 1e5),
        ('Frame H', 'NodeSocketFloat', 1080.0, 1.0, 1e5),
        ('Diffusion', 'NodeSocketFloat', 8.0, 0.0, 500.0),
        ('Paper Opacity', 'NodeSocketFloat', 0.55, 0.0, 1.0),
        ('Absorption', 'NodeSocketFloat', 0.18, 0.0, 1.0),
        ('Fiber Strength', 'NodeSocketFloat', 0.22, 0.0, 1.0),
        ('Fiber Scale', 'NodeSocketFloat', 32.0, 0.5, 2000.0),
        ('Use Texture', 'NodeSocketFloat', 0.0, 0.0, 1.0),
        ('Ripple Amount', 'NodeSocketFloat', 0.0, 0.0, 1.0),
        ('Ripple Scale', 'NodeSocketFloat', 85.0, 1.0, 2000.0),
        ('Use Box', 'NodeSocketFloat', 0.0, 0.0, 1.0),
        ('Box X', 'NodeSocketFloat', 0.0, -1e5, 1e5),
        ('Box Y', 'NodeSocketFloat', 0.0, -1e5, 1e5),
        ('Box W', 'NodeSocketFloat', 1920.0, 0.0, 1e5),
        ('Box H', 'NodeSocketFloat', 1080.0, 0.0, 1e5),
        ('Corner Radius', 'NodeSocketFloat', 0.0, 0.0, 1e4),
        ('Angle', 'NodeSocketFloat', 0.0, -3600.0, 3600.0),
        ('Edge Roughness', 'NodeSocketFloat', 0.0, 0.0, 500.0),
        ('Edge Scale', 'NodeSocketFloat', 35.0, 1.0, 2000.0),
        ('Evolution', 'NodeSocketFloat', 0.0, -1e5, 1e5),
        ('Rim Width', 'NodeSocketFloat', 2.0, 0.0, 200.0),
        ('Rim Strength', 'NodeSocketFloat', 0.0, 0.0, 2.0),
        ('Shadow Opacity', 'NodeSocketFloat', 0.0, 0.0, 1.0),
        ('Shadow Blur', 'NodeSocketFloat', 8.0, 0.0, 500.0),
        ('Shadow DX', 'NodeSocketFloat', 4.0, -2000.0, 2000.0),
        ('Shadow DY', 'NodeSocketFloat', 8.0, -2000.0, 2000.0),
        ('Paper Blend', 'NodeSocketFloat', 0.0, 0.0, 3.0),
        ('Output Mode', 'NodeSocketFloat', 0.0, 0.0, 2.0),
    ]
    ng, g, i, go = _new_comp_group('blender2dkits.trace_paper', specs)
    if g is None:
        return ng

    m = fx._M(g)
    img = i['Image']
    px, py = _screen_xy(g, img, i['Frame H'])
    M = _sheet_mask_sdf(g, img, px, py, i['Use Box'], i['Box X'], i['Box Y'], i['Box W'], i['Box H'],
                        i['Corner Radius'], i['Angle'], i['Edge Roughness'], i['Edge Scale'],
                        i['Evolution'], i['Mask'])

    # 1. Optical diffusion of backdrop
    diffused = _gauss(g, img, i['Diffusion'])
    dr, dg, db, da = g.split_color(diffused)

    # 2. Fiber + satin horizontal ripple modulation
    tr, tg, tb, _ = g.split_color(i['Texture'])
    tex_val = fx._luma(m, tr, tg, tb)
    proc_val = _fiber_noise(g, px, py, i['Fiber Scale'], i['Evolution'], 'Paper fiber')
    fiber_val = g.lerp(proc_val, tex_val, g.clamp01(i['Use Texture']))
    fiber_delta = g.op('MULTIPLY', g.op('SUBTRACT', fiber_val, 0.5), g.op('MULTIPLY', i['Fiber Strength'], 0.56))

    warp_n = _fbm(g, g.op('DIVIDE', px, g.op('MAXIMUM', g.op('MULTIPLY', i['Ripple Scale'], 2.0), 1.0)),
                  g.op('DIVIDE', py, g.op('MAXIMUM', i['Ripple Scale'], 1.0)),
                  g.op('ADD', i['Evolution'], 7.1), 1.5, 0.5, 'Ripple warp')
    phase_y = g.op('ADD', py, g.op('MULTIPLY', g.op('SUBTRACT', warp_n, 0.5), g.op('MULTIPLY', i['Ripple Scale'], 0.45)))
    wave = g.op('SINE', g.op('MULTIPLY', g.op('DIVIDE', phase_y, g.op('MAXIMUM', i['Ripple Scale'], 1.0)), 2.0 * math.pi))
    ripple_delta = g.op('MULTIPLY', wave, g.op('MULTIPLY', i['Ripple Amount'], 0.14))

    # 3. Translucent vellum optical veil + fiber absorption (premultiplied invariant preserved)
    pr, pg, pb, _ = g.split_color(i['Paper Color'])
    po = g.clamp01(i['Paper Opacity'])
    one_m_po = g.op('SUBTRACT', 1.0, po)
    beta = g.clamp01(i['Absorption'])
    fiber_block = g.op('ADD', 0.25, g.op('MULTIPLY', 0.75, g.op('SUBTRACT', 1.0, fiber_val)))
    trans_base = g.op('MULTIPLY', one_m_po, g.op('SUBTRACT', 1.0, g.op('MULTIPLY', g.op('MULTIPLY', po, beta), fiber_block)))

    # Paper blend (socket 'Paper Blend': 0 normal, 1 multiply, 2 screen, 3 overlay): how the paper colour meets the
    # (diffused) backdrop.  Normal weights are exactly 0, so the default arithmetic is untouched; where the backdrop is
    # transparent the blend falls back to normal.
    pbm = i['Paper Blend']
    w_mul = g.op('MULTIPLY', g.op('GREATER_THAN', pbm, 0.5), g.op('LESS_THAN', pbm, 1.5))
    w_scr = g.op('MULTIPLY', g.op('GREATER_THAN', pbm, 1.5), g.op('LESS_THAN', pbm, 2.5))
    w_ovl = g.op('GREATER_THAN', pbm, 2.5)
    w_any = g.op('ADD', w_mul, g.op('ADD', w_scr, w_ovl))
    da_safe = g.op('MAXIMUM', da, 1e-4)

    paper_rgb = []
    sheet_rgb = []
    film_rgb = []
    for ch_p, ch_d in zip((pr, pg, pb), (dr, dg, db)):
        pc = g.clamp01(g.op('ADD', ch_p, g.op('ADD', fiber_delta, ripple_delta)))
        paper_rgb.append(pc)
        ds = g.clamp01(g.op('DIVIDE', ch_d, da_safe))
        bl_mul = g.op('MULTIPLY', pc, ds)
        bl_scr = g.op('SUBTRACT', 1.0, g.op('MULTIPLY', g.op('SUBTRACT', 1.0, pc), g.op('SUBTRACT', 1.0, ds)))
        bl_ovl_hi = g.op('SUBTRACT', 1.0, g.op('MULTIPLY', 2.0, g.op('MULTIPLY', g.op('SUBTRACT', 1.0, ds),
                                                                      g.op('SUBTRACT', 1.0, pc))))
        bl_ovl = g.lerp(bl_ovl_hi, g.op('MULTIPLY', 2.0, bl_mul), g.op('LESS_THAN', ds, 0.5))
        bl = g.op('ADD', g.op('MULTIPLY', w_mul, bl_mul),
                  g.op('ADD', g.op('MULTIPLY', w_scr, bl_scr), g.op('MULTIPLY', w_ovl, bl_ovl)))
        pt = g.op('ADD', g.op('MULTIPLY', pc, g.op('SUBTRACT', 1.0, g.op('MULTIPLY', w_any, da))),
                  g.op('MULTIPLY', bl, da))
        c_out = g.clamp01(g.op('ADD', g.op('MULTIPLY', pt, po), g.op('MULTIPLY', ch_d, trans_base)))
        sheet_rgb.append(c_out)
        film_rgb.append(g.op('MULTIPLY', pc, po))
    sheet_a = g.clamp01(g.op('ADD', po, g.op('MULTIPLY', da, one_m_po)))

    # 4. Inner rim edge highlight on localized sheets
    rim_sigma = g.op('MAXIMUM', g.op('MULTIPLY', i['Rim Width'], 0.5), 0.5)
    m_blur = g.split_color(_gauss(g, _gray(g, M), rim_sigma))[0]
    rim = g.op('MULTIPLY', g.op('MULTIPLY', g.clamp01(g.op('MULTIPLY', g.op('SUBTRACT', M, m_blur), 2.5)), M),
               g.op('MULTIPLY', g.clamp01(g.op('MULTIPLY', i['Rim Strength'], 0.45)), _gate(g, i['Rim Strength'])))
    sheet_rgb = [g.op('MINIMUM', g.lerp(c, g.op('MULTIPLY', pc, sheet_a), rim), sheet_a)
                 for c, pc in zip(sheet_rgb, paper_rgb)]
    sheet_rgba = g.join_color(*sheet_rgb, sheet_a)

    # 5. Cast drop shadow outside the localized sheet onto backdrop
    zero = g.op('MULTIPLY', M, 0.0)
    sh_tr = g.node('CompositorNodeTranslate', 'Shadow offset')
    core.put(g.tree, sh_tr.inputs[0], _gray(g, M))
    core.put(g.tree, sh_tr.inputs['X'], i['Shadow DX'])
    core.put(g.tree, sh_tr.inputs['Y'], g.op('MULTIPLY', i['Shadow DY'], -1.0))
    sh_tr.inputs['Interpolation'].default_value = 'Bilinear'
    sh_real = g.op('ADD', zero, g.split_color(sh_tr.outputs[0])[0])
    sh_blur = g.split_color(_gauss(g, _gray(g, sh_real), i['Shadow Blur']))[0]
    sr, sg, sb, sa = g.split_color(i['Shadow Color'])
    sh_alpha = g.clamp01(g.op('MULTIPLY', sh_blur,
                              g.op('MULTIPLY', g.clamp01(i['Shadow Opacity']), g.op('MULTIPLY', sa, g.op('SUBTRACT', 1.0, M)))))
    sh_rgba = g.join_color(g.op('MULTIPLY', sr, sh_alpha), g.op('MULTIPLY', sg, sh_alpha),
                           g.op('MULTIPLY', sb, sh_alpha), sh_alpha)
    ao = g.node('CompositorNodeAlphaOver', 'Shadow over backdrop')
    core.put(g.tree, ao.inputs[0], img)
    core.put(g.tree, ao.inputs[1], sh_rgba)
    core.put(g.tree, ao.inputs[2], _gate(g, i['Shadow Opacity']))
    under_rgba = ao.outputs[0]

    final = _mix_rgba(g, under_rgba, sheet_rgba, M)

    # Output mode (socket 'Output Mode': 0 composite, 1 veil layer alone, 2 mask): the weights are exactly 0 for composite.
    om = i['Output Mode']
    w_veil = g.op('MULTIPLY', g.op('GREATER_THAN', om, 0.5), g.op('LESS_THAN', om, 1.5))
    w_mask = g.op('GREATER_THAN', om, 1.5)
    film_a = g.clamp01(g.op('MULTIPLY', po, M))
    one_m_fa = g.op('SUBTRACT', 1.0, film_a)
    sh_r, sh_g, sh_b, sh_a = g.split_color(sh_rgba)
    veil_rgba = g.join_color(g.op('ADD', g.op('MULTIPLY', film_rgb[0], M), g.op('MULTIPLY', sh_r, one_m_fa)),
                             g.op('ADD', g.op('MULTIPLY', film_rgb[1], M), g.op('MULTIPLY', sh_g, one_m_fa)),
                             g.op('ADD', g.op('MULTIPLY', film_rgb[2], M), g.op('MULTIPLY', sh_b, one_m_fa)),
                             g.clamp01(g.op('ADD', film_a, g.op('MULTIPLY', sh_a, one_m_fa))))
    final = _mix_rgba(g, final, veil_rgba, w_veil)
    final = _mix_rgba(g, final, g.join_color(M, M, M, 1.0), w_mask)
    core.put(g.tree, go.inputs[0], final)
    g.arrange()
    return ng


def ensure_bleed_group():
    """``blender2dkits.ink_bleed``: ink capillary spread, fiber wicking displacement, edge pooling, and breakup."""
    specs = [
        ('Texture', 'NodeSocketColor', (0.5, 0.5, 0.5, 1.0)),
        ('Bleed Color', 'NodeSocketColor', (0.0, 0.0, 0.0, 0.0)),
        ('Frame W', 'NodeSocketFloat', 1920.0, 1.0, 1e5),
        ('Frame H', 'NodeSocketFloat', 1080.0, 1.0, 1e5),
        ('Bleed Radius', 'NodeSocketFloat', 4.0, 0.0, 200.0),
        ('Bleed Spread', 'NodeSocketFloat', 1.0, 0.0, 100.0),
        ('Bleed Opacity', 'NodeSocketFloat', 0.45, 0.0, 1.0),
        ('Bleed Mode', 'NodeSocketFloat', 1.0, 0.0, 2.0),
        ('Ink Blur', 'NodeSocketFloat', 0.4, 0.0, 100.0),
        ('Edge Pooling', 'NodeSocketFloat', 0.15, 0.0, 1.0),
        ('Wicking', 'NodeSocketFloat', 1.2, 0.0, 50.0),
        ('Fiber Scale', 'NodeSocketFloat', 24.0, 0.5, 1000.0),
        ('Fiber Breakup', 'NodeSocketFloat', 0.12, 0.0, 1.0),
        ('Seed', 'NodeSocketFloat', 0.0, -1e4, 1e4),
        ('Use Texture', 'NodeSocketFloat', 0.0, 0.0, 1.0),
        ('Core Darken', 'NodeSocketFloat', 0.22, 0.0, 1.0),
        ('Pool Depth', 'NodeSocketFloat', 0.45, 0.0, 1.0),
    ]
    ng, g, i, go = _new_comp_group('blender2dkits.ink_bleed', specs)
    if g is None:
        return ng

    m = fx._M(g)
    img = i['Image']
    px, py = _screen_xy(g, img, i['Frame H'])

    # Paper fiber field for wicking & pore breakup
    tr, tg, tb, _ = g.split_color(i['Texture'])
    tex_val = fx._luma(m, tr, tg, tb)
    n1 = _fiber_noise(g, px, py, i['Fiber Scale'], i['Seed'], 'Wicking')
    inv_f = g.op('DIVIDE', 1.0, g.op('MAXIMUM', i['Fiber Scale'], 0.5))
    n2 = _fbm(g, g.op('ADD', g.op('MULTIPLY', px, inv_f), 37.1),
              g.op('ADD', g.op('MULTIPLY', py, inv_f), 17.7),
              g.op('ADD', i['Seed'], 11.3), 2.0, 0.65, 'Wicking Y')
    fx_val = g.lerp(n1, tex_val, g.clamp01(i['Use Texture']))
    fy_val = g.lerp(n2, tex_val, g.clamp01(i['Use Texture']))

    def displace(src, amp, label):
        dx = g.op('MULTIPLY', g.op('SUBTRACT', fx_val, 0.5), g.op('MULTIPLY', amp, 2.0))
        dy = g.op('MULTIPLY', g.op('SUBTRACT', fy_val, 0.5), g.op('MULTIPLY', amp, -2.0))
        d = g.node('CompositorNodeDisplace', label)
        core.put(g.tree, d.inputs[0], src)
        core.put(g.tree, d.inputs['Displacement'], g._xyz(dx, dy))
        d.inputs['Interpolation'].default_value = 'Bilinear'
        d.inputs['Extension X'].default_value = 'Clip'
        d.inputs['Extension Y'].default_value = 'Clip'
        return _mix_rgba(g, src, d.outputs[0], _gate(g, amp))

    # 1. Core ink softness + gentle wicking + edge pooling + pore breakup
    core_soft = _gauss(g, img, i['Ink Blur'])
    core_wick = displace(core_soft, g.op('MULTIPLY', i['Wicking'], 0.25), 'Core wicking')
    cr, cg, cb, ca = g.split_color(fx._straight(g, core_wick, 'Bleed core straight'))

    inner_a = g.split_color(_gauss(g, _gray(g, ca), 1.5))[0]
    pool_band = g.op('MULTIPLY', g.clamp01(g.op('MULTIPLY', g.op('SUBTRACT', ca, inner_a), 3.0)), ca)
    pool_mul = g.op('SUBTRACT', 1.0, g.op('MULTIPLY', g.clamp01(i['Edge Pooling']), g.op('MULTIPLY', i['Pool Depth'], pool_band)))
    cr = g.op('MULTIPLY', cr, pool_mul)
    cg = g.op('MULTIPLY', cg, pool_mul)
    cb = g.op('MULTIPLY', cb, pool_mul)

    pore = g.clamp01(g.op('MULTIPLY', g.op('SUBTRACT', 0.62, fx_val), 2.5))
    ca = g.op('MULTIPLY', ca, g.op('SUBTRACT', 1.0, g.op('MULTIPLY', g.clamp01(i['Fiber Breakup']), g.op('MULTIPLY', 0.45, pore))))
    core_pm = fx._premul(g, g.join_color(cr, cg, cb, ca), 'Bleed core premul')
    core_r, core_g, core_b, core_a = g.split_color(core_pm)

    # 2. Expanded bleed halo: continuous fractional dilation on alpha + smooth dilated RGB
    _, _, _, ia_raw = g.split_color(img)
    sp = g.op('MAXIMUM', i['Bleed Spread'], 0.0)
    sp_f = g.op('FLOOR', sp)
    sp_fr = g.op('SUBTRACT', sp, sp_f)
    dil_f = stylefx._morph(g, ia_raw, sp_f, 'Bleed spread floor')
    dil_c = stylefx._morph(g, ia_raw, g.op('ADD', sp_f, 1.0), 'Bleed spread ceil')
    sp_a = g.lerp(dil_f, dil_c, sp_fr)

    col_src = _gauss(g, img, g.op('ADD', g.op('MULTIPLY', sp, 0.6), 0.5))
    sr, sg, sb, sa = g.split_color(col_src)
    sa_safe = g.op('MAXIMUM', sa, 1e-4)
    er, eg, eb = g.op('DIVIDE', sr, sa_safe), g.op('DIVIDE', sg, sa_safe), g.op('DIVIDE', sb, sa_safe)

    br, bg_c, bb, ba = g.split_color(i['Bleed Color'])
    ba_cl = g.clamp01(ba)
    hr = g.clamp01(g.lerp(er, br, ba_cl))
    hg = g.clamp01(g.lerp(eg, bg_c, ba_cl))
    hb = g.clamp01(g.lerp(eb, bb, ba_cl))
    halo_raw = fx._premul(g, g.join_color(hr, hg, hb, sp_a), 'Bleed halo premul')
    halo_wick = displace(halo_raw, i['Wicking'], 'Halo wicking')
    halo_blur = _gauss(g, halo_wick, i['Bleed Radius'])
    hbr, hbg, hbb, hba = g.split_color(halo_blur)
    hop = g.clamp01(i['Bleed Opacity'])
    halo_r, halo_g, halo_b, halo_a = (g.op('MULTIPLY', ch, hop) for ch in (hbr, hbg, hbb, hba))

    # 3. Composite core over bleed halo (normal / multiply darken / screen luminescence)
    is_mul = g.op('MULTIPLY', g.op('GREATER_THAN', i['Bleed Mode'], 0.5),
                  g.op('LESS_THAN', i['Bleed Mode'], 1.5))
    is_scr = g.op('GREATER_THAN', i['Bleed Mode'], 1.5)
    core_shade = g.op('SUBTRACT', 1.0, g.op('MULTIPLY', is_mul, g.op('MULTIPLY', i['Core Darken'], halo_a)))
    one_m_ca = g.op('SUBTRACT', 1.0, core_a)
    out_a = g.clamp01(g.op('ADD', core_a, g.op('MULTIPLY', halo_a, one_m_ca)))
    out_rgb = []
    for cc, hc in zip((core_r, core_g, core_b), (halo_r, halo_g, halo_b)):
        dark_core = g.op('MULTIPLY', cc, core_shade)
        normal_comp = g.op('ADD', dark_core, g.op('MULTIPLY', hc, one_m_ca))
        screen_comp = g.op('SUBTRACT', g.op('ADD', dark_core, hc), g.op('MULTIPLY', dark_core, hc))
        out_rgb.append(g.op('MINIMUM', g.lerp(normal_comp, screen_comp, is_scr), out_a))

    out_rgba = g.join_color(*out_rgb, out_a)
    core.put(g.tree, go.inputs[0], out_rgba)
    g.arrange()
    return ng


def ensure_extract_group():
    """``blender2dkits.ink_extract``: white-paper-free ink alpha extraction (`soft_ink` | `threshold` | `line_valley`)."""
    specs = [
        ('Ink Color', 'NodeSocketColor', (0.094, 0.102, 0.122, 1.0)),
        ('Mode', 'NodeSocketFloat', 0.0, 0.0, 2.0),
        ('Black Point', 'NodeSocketFloat', 0.15, 0.0, 1.0),
        ('White Point', 'NodeSocketFloat', 0.85, 0.0, 1.0),
        ('Gamma', 'NodeSocketFloat', 1.0, 0.1, 5.0),
        ('Level', 'NodeSocketFloat', 0.5, 0.0, 1.0),
        ('Softness', 'NodeSocketFloat', 0.04, 0.0, 1.0),
        ('Line Sigma', 'NodeSocketFloat', 8.0, 0.5, 200.0),
        ('Line Low', 'NodeSocketFloat', 0.05, 0.0, 1.0),
        ('Line High', 'NodeSocketFloat', 0.18, 0.0, 1.0),
        ('Invert', 'NodeSocketFloat', 0.0, 0.0, 1.0),
        ('Keep Color', 'NodeSocketFloat', 0.0, 0.0, 1.0),
    ]
    ng, g, i, go = _new_comp_group('blender2dkits.ink_extract', specs)
    if g is None:
        return ng

    m = fx._M(g)
    r, gg, b, a_in = g.split_color(fx._straight(g, i['Image'], 'Extract straight'))
    L = g.clamp01(fx._luma(m, r, gg, b))
    inv = g.clamp01(i['Invert'])

    # Mode 0: soft_ink (smooth black/white levels + gamma)
    span_s = g.op('MAXIMUM', g.op('SUBTRACT', i['White Point'], i['Black Point']), 1e-4)
    t_dark = g.clamp01(g.op('DIVIDE', g.op('SUBTRACT', i['White Point'], L), span_s))
    t_lite = g.clamp01(g.op('DIVIDE', g.op('SUBTRACT', L, i['Black Point']), span_s))
    t_soft = g.lerp(t_dark, t_lite, inv)
    a_soft = g.op('MULTIPLY', g.op('POWER', g.op('MAXIMUM', t_soft, 1e-6), i['Gamma']), g.op('GREATER_THAN', t_soft, 1e-6))

    # Mode 1: threshold (smoothstep edge about Level)
    half = g.op('MAXIMUM', g.op('MULTIPLY', i['Softness'], 0.5), 1e-4)
    u_dark = g.clamp01(g.op('DIVIDE', g.op('SUBTRACT', g.op('ADD', i['Level'], half), L), g.op('MULTIPLY', half, 2.0)))
    u_lite = g.clamp01(g.op('DIVIDE', g.op('SUBTRACT', L, g.op('SUBTRACT', i['Level'], half)), g.op('MULTIPLY', half, 2.0)))
    a_thresh = _smooth01(g, g.lerp(u_dark, u_lite, inv))

    # Mode 2: line_valley (Color-Dodge local dark-valley extraction)
    L_blur = g.split_color(_gauss(g, _gray(g, L), i['Line Sigma']))[0]
    v_dark = g.clamp01(g.op('SUBTRACT', 1.0, g.op('DIVIDE', L, g.op('MAXIMUM', L_blur, 1e-4))))
    v_lite = g.clamp01(g.op('DIVIDE', g.op('SUBTRACT', L, L_blur), g.op('MAXIMUM', g.op('SUBTRACT', 1.0, L_blur), 1e-4)))
    v_line = g.lerp(v_dark, v_lite, inv)
    l_span = g.op('MAXIMUM', g.op('SUBTRACT', i['Line High'], i['Line Low']), 1e-4)
    a_line = _smooth01(g, g.op('DIVIDE', g.op('SUBTRACT', v_line, i['Line Low']), l_span))

    w0 = g.op('LESS_THAN', i['Mode'], 0.5)
    w2 = g.op('GREATER_THAN', i['Mode'], 1.5)
    w1 = g.clamp01(g.op('SUBTRACT', 1.0, g.op('ADD', w0, w2)))
    a_ext = g.clamp01(g.op('ADD', g.op('MULTIPLY', w0, a_soft),
                           g.op('ADD', g.op('MULTIPLY', w1, a_thresh), g.op('MULTIPLY', w2, a_line))))

    ir, ig, ib, ia = g.split_color(i['Ink Color'])
    keep = g.clamp01(i['Keep Color'])
    out_a = g.clamp01(g.op('MULTIPLY', a_in, g.op('MULTIPLY', a_ext, g.lerp(ia, 1.0, keep))))
    out_r, out_g, out_b = g.lerp(ir, r, keep), g.lerp(ig, gg, keep), g.lerp(ib, b, keep)
    out = fx._premul(g, g.join_color(out_r, out_g, out_b, out_a), 'Extract premul')
    core.put(g.tree, go.inputs[0], out)
    g.arrange()
    return ng


# ---------------------------------------------------------------- external texture sampling helpers

def _sample_repeat_tex(g, img, tex_name, scale_mult, ctx, label):
    im = _tex_resolve(tex_name)
    src = g.node('CompositorNodeImage', label + ' source')
    src.image = im
    px, py = _screen_xy(g, img, float(ctx.height))
    tw = max(float(im.size[0]), 1.0) * scale_mult
    th = max(float(im.size[1]), 1.0) * scale_mult
    u = g.op('FLOORED_MODULO', g.op('DIVIDE', px, tw), 1.0)
    v = g.op('FLOORED_MODULO', g.op('SUBTRACT', 1.0, g.op('DIVIDE', py, th)), 1.0)
    cz = g.node('ShaderNodeCombineXYZ', label + ' UV')
    core.put(g.tree, cz.inputs[0], u)
    core.put(g.tree, cz.inputs[1], v)
    cz.inputs[2].default_value = 1.0
    mu = g.node('CompositorNodeMapUV', label)
    core.put(g.tree, mu.inputs[0], src.outputs[0])
    core.put(g.tree, mu.inputs['UV'], cz.outputs[0])
    mu.inputs['Interpolation'].default_value = 'Bilinear'
    mu.inputs['Extension X'].default_value = 'Repeat'
    mu.inputs['Extension Y'].default_value = 'Repeat'
    return mu.outputs[0]


def _sample_mask_map(g, img, mask_name, use_box, bx, by, bw, bh, angle, ctx, label):
    im = _tex_resolve(mask_name)
    src = g.node('CompositorNodeImage', label + ' source')
    src.image = im
    px, py = _screen_xy(g, img, float(ctx.height))
    if use_box:
        lx, ly, _, _ = _rotated_box_coords(g, px, py, bx, by, bw, bh, angle)
        u = g.op('ADD', g.op('DIVIDE', lx, g.op('MAXIMUM', bw, 1.0)), 0.5)
        v = g.op('SUBTRACT', 0.5, g.op('DIVIDE', ly, g.op('MAXIMUM', bh, 1.0)))
    else:
        u = g.op('DIVIDE', px, float(ctx.width))
        v = g.op('SUBTRACT', 1.0, g.op('DIVIDE', py, float(ctx.height)))
    cz = g.node('ShaderNodeCombineXYZ', label + ' UV')
    core.put(g.tree, cz.inputs[0], u)
    core.put(g.tree, cz.inputs[1], v)
    cz.inputs[2].default_value = 1.0
    mu = g.node('CompositorNodeMapUV', label)
    core.put(g.tree, mu.inputs[0], src.outputs[0])
    core.put(g.tree, mu.inputs['UV'], cz.outputs[0])
    mu.inputs['Interpolation'].default_value = 'Bilinear'
    mu.inputs['Extension X'].default_value = 'Clip'
    mu.inputs['Extension Y'].default_value = 'Clip'
    return mu.outputs[0]


def _norm_tex(v):
    if v is None or (isinstance(v, str) and not v):
        return ''
    return _tex_name(v)


def _scale_param(g, val, s):
    if fx._is_num(val):
        return float(val) * s
    return g.op('MULTIPLY', val, s)


# ---------------------------------------------------------------- registered fx effects

def _trace_paper_factory(preset=None, box=None, scale='auto', fiber_tex=None, mask_map=None, **kw):
    keys = ('diffusion', 'paper_opacity', 'paper_color', 'absorption', 'fiber_strength', 'fiber_scale',
            'ripple_amount', 'ripple_scale', 'rim_width', 'rim_strength', 'shadow_blur', 'shadow_opacity')
    merged = _preset_kw(preset, kw, keys)
    if box is not None:
        bx, by, bw, bh = box
        merged.update(use_box=1, box_x=bx, box_y=by, box_w=bw, box_h=bh)
    merged['scale'] = _scale_arg(scale)
    if fiber_tex is not None:
        merged['fiber_tex'] = _tex_name(fiber_tex)
    if mask_map is not None:
        merged['mask_map'] = _tex_name(mask_map)
    return merged


@fx.register('trace_paper', 'comp',
             [Param('diffusion', 8.0, 'px', (0.0, None), 'optical Gaussian blur sigma behind the sheet'),
              Param('paper_opacity', 0.55, '', (0.0, 1.0), 'translucent vellum veil strength (Fill Opacity equivalent)'),
              Param('paper_color', (0.910, 0.918, 0.937, 1.0), '', (None, None), 'vellum paper tint', keyable=False, type='color'),
              Param('absorption', 0.18, '', (0.0, 1.0), 'cellulose fiber light absorption through sheet'),
              Param('fiber_strength', 0.22, '', (0.0, 1.0), 'paper fiber contrast modulation'),
              Param('fiber_scale', 32.0, 'px', (0.5, None), 'fiber feature cell size in px'),
              Param('ripple_amount', 0.0, '', (0.0, 1.0), 'horizontal satin wave modulation'),
              Param('ripple_scale', 85.0, 'px', (1.0, None), 'satin wave wavelength in px'),
              Param('use_box', 0, '', (0, 1), '1 = localized cutout sheet, 0 = full frame', keyable=False, type='int'),
              Param('box_x', 0.0, 'px', (None, None), 'sheet top-left x in frame px'),
              Param('box_y', 0.0, 'px', (None, None), 'sheet top-left y in frame px'),
              Param('box_w', 1920.0, 'px', (0.0, None), 'sheet width in px'),
              Param('box_h', 1080.0, 'px', (0.0, None), 'sheet height in px'),
              Param('corner_radius', 0.0, 'px', (0.0, None), 'sheet corner radius in px'),
              Param('angle', 0.0, 'deg', (None, None), 'sheet clockwise rotation in degrees'),
              Param('edge_roughness', 0.0, 'px', (0.0, None), 'torn / deckled sheet border roughness in px'),
              Param('edge_scale', 35.0, 'px', (1.0, None), 'deckle noise cell size in px'),
              Param('evolution', 0.0, '', (None, None), 'procedural fiber / deckle seed & animation evolution'),
              Param('rim_width', 2.0, 'px', (0.0, None), 'cut-edge paper thickness highlight width'),
              Param('rim_strength', 0.0, '', (0.0, 2.0), 'cut-edge paper highlight intensity'),
              Param('shadow_opacity', 0.0, '', (0.0, 1.0), 'drop shadow opacity beneath localized sheet'),
              Param('shadow_blur', 8.0, 'px', (0.0, None), 'drop shadow blur sigma in px'),
              Param('shadow_dx', 4.0, 'px', (None, None), 'drop shadow horizontal offset (+ right)'),
              Param('shadow_dy', 8.0, 'px', (None, None), 'drop shadow vertical offset (+ down)'),
              Param('shadow_color', (0.04, 0.05, 0.08, 1.0), '', (None, None), 'drop shadow tint', keyable=False, type='color'),
              Param('scale', 0.0, '', (0.0, None), 'pixel scale multiplier (0 = auto max(W,H)/3000)', keyable=False),
              Param('fiber_tex', '', '', (None, None), 'optional tileable fiber texture (path, name, or ndarray)',
                    keyable=False, type='data', normalize=_norm_tex),
              Param('mask_map', '', '', (None, None), 'optional sheet cutout mask image (path, name, or ndarray)',
                    keyable=False, type='data', normalize=_norm_tex),
              Param('paper_blend', 'normal', '', (None, None),
                    'how the paper colour meets the backdrop: normal | multiply | screen | overlay',
                    keyable=False, type='data', normalize=fx._choice('paper_blend', _PAPER_BLENDS)),
              Param('output', 'composite', '', (None, None),
                    'composite (backdrop seen through the sheet) | veil (premultiplied paper film + shadow alone, transparent '
                    'elsewhere) | mask (sheet shape, grey)',
                    keyable=False, type='data', normalize=fx._choice('output', _PAPER_OUTPUTS))],
             'Translucent optical tracing paper pass backed by node group blender2dkits.trace_paper.',
             factory=_trace_paper_factory)
def _trace_paper_fx(g, img, p, ctx):
    s = _eff_scale(p, ctx)
    node = g.node('CompositorNodeGroup', 'Trace Paper')
    node.node_tree = ensure_trace_group()
    core.put(g.tree, node.inputs['Image'], img)
    core.put(g.tree, node.inputs['Frame W'], float(ctx.width))
    core.put(g.tree, node.inputs['Frame H'], float(ctx.height))
    core.put(g.tree, node.inputs['Paper Color'], p['paper_color'])
    core.put(g.tree, node.inputs['Shadow Color'], p['shadow_color'])
    core.put(g.tree, node.inputs['Paper Blend'], float(_PAPER_BLENDS.index(p['paper_blend'])))
    core.put(g.tree, node.inputs['Output Mode'], float(_PAPER_OUTPUTS.index(p['output'])))

    scaled_map = {
        'Diffusion': p['diffusion'], 'Fiber Scale': p['fiber_scale'], 'Ripple Scale': p['ripple_scale'],
        'Edge Roughness': p['edge_roughness'], 'Edge Scale': p['edge_scale'],
        'Rim Width': p['rim_width'], 'Shadow Blur': p['shadow_blur'],
        'Shadow DX': p['shadow_dx'], 'Shadow DY': p['shadow_dy'],
    }
    for sock_name, val in scaled_map.items():
        core.put(g.tree, node.inputs[sock_name], _scale_param(g, val, s))

    direct_map = {
        'Paper Opacity': p['paper_opacity'], 'Absorption': p['absorption'],
        'Fiber Strength': p['fiber_strength'], 'Ripple Amount': p['ripple_amount'],
        'Use Box': float(p['use_box']), 'Box X': p['box_x'], 'Box Y': p['box_y'],
        'Box W': p['box_w'], 'Box H': p['box_h'], 'Corner Radius': p['corner_radius'],
        'Angle': p['angle'], 'Evolution': p['evolution'],
        'Rim Strength': p['rim_strength'], 'Shadow Opacity': p['shadow_opacity'],
    }
    for sock_name, val in direct_map.items():
        core.put(g.tree, node.inputs[sock_name], val)

    if p['fiber_tex']:
        tex_sock = _sample_repeat_tex(g, img, p['fiber_tex'], s, ctx, 'Paper fiber texture')
        core.put(g.tree, node.inputs['Texture'], tex_sock)
        core.put(g.tree, node.inputs['Use Texture'], 1.0)
    else:
        core.put(g.tree, node.inputs['Use Texture'], 0.0)

    if p['mask_map']:
        msk_sock = _sample_mask_map(g, img, p['mask_map'], bool(p['use_box']), p['box_x'], p['box_y'],
                                    p['box_w'], p['box_h'], p['angle'], ctx, 'Paper mask map')
        core.put(g.tree, node.inputs['Mask'], msk_sock)

    return node.outputs['Image']


def _ink_bleed_factory(preset=None, scale='auto', fiber_tex=None, bleed_mode=None, **kw):
    keys = ('bleed_radius', 'bleed_spread', 'bleed_opacity', 'bleed_mode', 'ink_blur',
            'edge_pooling', 'wicking', 'fiber_scale', 'fiber_breakup')
    merged = _preset_kw(preset, kw, keys)
    if bleed_mode is not None:
        merged['bleed_mode'] = bleed_mode
    mode = str(merged.get('bleed_mode', 'multiply')).strip().lower()
    if mode not in _BLEED_MODES:
        raise ValueError(f'bleed_mode must be one of {_BLEED_MODES} (got {mode!r})')
    merged['bleed_mode'] = mode
    merged['scale'] = _scale_arg(scale)
    if fiber_tex is not None:
        merged['fiber_tex'] = _tex_name(fiber_tex)
    return merged


@fx.register('ink_bleed', 'comp',
             [Param('bleed_radius', 4.0, 'px', (0.0, None), 'outer capillary bleed Gaussian sigma in px'),
              Param('bleed_spread', 1.0, 'px', (0.0, None), 'pre-blur ink spread distance in px'),
              Param('bleed_opacity', 0.45, '', (0.0, 1.0), 'bleed halo opacity'),
              Param('bleed_mode', 'multiply', '', (None, None), 'halo blend: normal | multiply | screen',
                    keyable=False, type='data', normalize=fx._choice('bleed_mode', _BLEED_MODES)),
              Param('ink_blur', 0.4, 'px', (0.0, None), 'core ink softening on paper'),
              Param('edge_pooling', 0.15, '', (0.0, 1.0), 'pigment contour pooling darkening'),
              Param('wicking', 1.2, 'px', (0.0, None), 'microscopic fiber wicking displacement in px'),
              Param('fiber_scale', 24.0, 'px', (0.5, None), 'wicking / breakup noise scale in px'),
              Param('fiber_breakup', 0.12, '', (0.0, 1.0), 'paper pore alpha breakup inside strokes'),
              Param('bleed_color', (0.0, 0.0, 0.0, 0.0), '', (None, None), 'optional override color (alpha=0 uses ink RGB)', keyable=False, type='color'),
              Param('seed', 0.0, '', (None, None), 'procedural noise seed'),
              Param('scale', 0.0, '', (0.0, None), 'pixel scale multiplier (0 = auto max(W,H)/3000)', keyable=False),
              Param('fiber_tex', '', '', (None, None), 'optional fiber texture',
                    keyable=False, type='data', normalize=_norm_tex),
              Param('core_darken', 0.22, '', (0.0, 1.0), 'multiply mode: how much the stroke core darkens under the halo'),
              Param('pool_depth', 0.45, '', (0.0, 1.0), 'how dark the pooled pigment contour gets at edge_pooling = 1')],
             'Physical paper ink bleed and fiber wicking backed by node group blender2dkits.ink_bleed.',
             factory=_ink_bleed_factory)
def _ink_bleed_fx(g, img, p, ctx):
    s = _eff_bleed_scale(p, ctx)
    node = g.node('CompositorNodeGroup', 'Ink Bleed')
    node.node_tree = ensure_bleed_group()
    core.put(g.tree, node.inputs['Image'], img)
    core.put(g.tree, node.inputs['Frame W'], float(ctx.width))
    core.put(g.tree, node.inputs['Frame H'], float(ctx.height))
    core.put(g.tree, node.inputs['Bleed Color'], p['bleed_color'])
    core.put(g.tree, node.inputs['Bleed Mode'], float(_BLEED_MODES.index(p['bleed_mode'])))

    for sock_name, val in (('Bleed Radius', p['bleed_radius']), ('Bleed Spread', p['bleed_spread']),
                           ('Ink Blur', p['ink_blur']), ('Wicking', p['wicking']),
                           ('Fiber Scale', p['fiber_scale'])):
        core.put(g.tree, node.inputs[sock_name], _scale_param(g, val, s))

    for sock_name, val in (('Bleed Opacity', p['bleed_opacity']), ('Edge Pooling', p['edge_pooling']),
                           ('Fiber Breakup', p['fiber_breakup']), ('Seed', p['seed']),
                           ('Core Darken', p['core_darken']), ('Pool Depth', p['pool_depth'])):
        core.put(g.tree, node.inputs[sock_name], val)

    if p['fiber_tex']:
        tex_sock = _sample_repeat_tex(g, img, p['fiber_tex'], s, ctx, 'Ink fiber texture')
        core.put(g.tree, node.inputs['Texture'], tex_sock)
        core.put(g.tree, node.inputs['Use Texture'], 1.0)
    else:
        core.put(g.tree, node.inputs['Use Texture'], 0.0)
    return node.outputs['Image']


def _ink_extract_factory(mode='soft_ink', scale='auto', invert=False, keep_color=False, **kw):
    m = str(mode).strip().lower()
    if m not in _EXTRACT_MODES:
        raise ValueError(f'mode must be one of {_EXTRACT_MODES} (got {mode!r})')
    return dict(mode=m, scale=_scale_arg(scale), invert=int(bool(invert)), keep_color=int(bool(keep_color)), **kw)


@fx.register('ink_extract', 'comp',
             [Param('mode', 'soft_ink', '', (None, None), 'soft_ink | threshold | line_valley',
                    keyable=False, type='data', normalize=fx._choice('mode', _EXTRACT_MODES)),
              Param('ink_color', (0.094, 0.102, 0.122, 1.0), '', (None, None), 'monochrome output ink tint', keyable=False, type='color'),
              Param('black_point', 0.15, '', (0.0, 1.0), 'luminance <= black_point reaches opaque ink (soft_ink)'),
              Param('white_point', 0.85, '', (0.0, 1.0), 'luminance >= white_point reaches transparent alpha 0 (soft_ink)'),
              Param('gamma', 1.0, '', (0.1, 5.0), 'alpha response curve exponent (soft_ink)'),
              Param('level', 0.5, '', (0.0, 1.0), 'cutoff luminance (threshold)'),
              Param('softness', 0.04, '', (0.0, 1.0), 'edge transition width (threshold)'),
              Param('line_sigma', 8.0, 'px', (0.5, None), 'local paper illumination Gaussian sigma (line_valley)'),
              Param('line_low', 0.05, '', (0.0, 1.0), 'valley noise floor (line_valley)'),
              Param('line_high', 0.18, '', (0.0, 1.0), 'valley full opacity level (line_valley)'),
              Param('invert', 0, '', (0, 1), '1 = extract light lines from dark scan, 0 = dark ink from light paper', keyable=False, type='int'),
              Param('keep_color', 0, '', (0, 1), '1 = keep source RGB colors, 0 = tint with ink_color', keyable=False, type='int'),
              Param('scale', 0.0, '', (0.0, None), 'pixel scale multiplier for line_sigma (0 = auto)', keyable=False)],
             'Extract ink/linework from paper scans without background white halos (blender2dkits.ink_extract).',
             factory=_ink_extract_factory)
def _ink_extract_fx(g, img, p, ctx):
    s = _eff_scale(p, ctx)
    node = g.node('CompositorNodeGroup', 'Ink Extract')
    node.node_tree = ensure_extract_group()
    core.put(g.tree, node.inputs['Image'], img)
    core.put(g.tree, node.inputs['Ink Color'], p['ink_color'])
    core.put(g.tree, node.inputs['Mode'], float(_EXTRACT_MODES.index(p['mode'])))
    core.put(g.tree, node.inputs['Line Sigma'], _scale_param(g, p['line_sigma'], s))
    for sock_name, key in (('Black Point', 'black_point'), ('White Point', 'white_point'), ('Gamma', 'gamma'),
                           ('Level', 'level'), ('Softness', 'softness'), ('Line Low', 'line_low'),
                           ('Line High', 'line_high')):
        core.put(g.tree, node.inputs[sock_name], p[key])
    core.put(g.tree, node.inputs['Invert'], float(p['invert']))
    core.put(g.tree, node.inputs['Keep Color'], float(p['keep_color']))
    return node.outputs['Image']


@fx.register('paper_edge', 'comp',
             [Param('roughness', 4.0, 'px', (0.0, None), 'deckled border roughness depth in px'),
              Param('scale', 35.0, 'px', (1.0, None), 'deckle noise scale in px'),
              Param('sharpness', 2.0, '', (0.01, 10.0), 'cut-edge sharpness'),
              Param('evolution', 0.0, 'deg', (None, None), 'noise evolution'),
              Param('rim_width', 2.0, 'px', (0.0, None), 'inner paper edge highlight width in px'),
              Param('rim_strength', 0.35, '', (0.0, 2.0), 'inner rim highlight intensity'),
              Param('rim_color', (1.0, 1.0, 1.0, 1.0), '', (None, None), 'paper edge highlight tint', keyable=False, type='color'),
              Param('shadow_dx', 4.0, 'px', (None, None), 'cast shadow horizontal offset (+ right)'),
              Param('shadow_dy', 8.0, 'px', (None, None), 'cast shadow vertical offset (+ down)'),
              Param('shadow_blur', 8.0, 'px', (0.0, None), 'cast shadow Gaussian sigma in px'),
              Param('shadow_opacity', 0.25, '', (0.0, 1.0), 'cast shadow opacity'),
              Param('shadow_color', (0.04, 0.05, 0.08, 1.0), '', (None, None), 'cast shadow tint', keyable=False, type='color')],
             'Paper cutout edge generator: deckled alpha border, translucent cut-edge rim highlight, and soft drop shadow.')
def _paper_edge_fx(g, img, p, ctx):
    cur = stylefx._roughen_edges_fx(g, img, {
        'border': p['roughness'], 'sharpness': p['sharpness'],
        'scale': g.op('DIVIDE', p['scale'], stylefx.ROUGH_PX_PER_SCALE) if not fx._is_num(p['scale'])
        else max(1.0, float(p['scale']) / stylefx.ROUGH_PX_PER_SCALE),
        'complexity': 2.5, 'evolution': p['evolution'], 'influence': 1.0, 'offset_x': 0.0, 'offset_y': 0.0,
    }, ctx)
    rs = p['rim_strength']
    if not (fx._is_num(rs) and rs == 0.0):
        r, gg, b, a = g.split_color(cur)
        sig = g.op('MAXIMUM', g.op('MULTIPLY', p['rim_width'], 0.5), 0.5) if not fx._is_num(p['rim_width']) \
            else max(float(p['rim_width']) * 0.5, 0.5)
        a_blur = g.split_color(_gauss(g, _gray(g, a), sig))[0]
        rim = g.op('MULTIPLY', g.op('MULTIPLY', g.clamp01(g.op('MULTIPLY', g.op('SUBTRACT', a, a_blur), 2.5)), a),
                   g.clamp01(g.op('MULTIPLY', rs, 0.5)))
        rr, rg, rb, ra = p['rim_color']
        w = g.op('MULTIPLY', rim, ra)
        cur = g.join_color(*(g.op('MINIMUM', g.lerp(c, g.op('MULTIPLY', rc, a), w), a)
                             for c, rc in zip((r, gg, b), (rr, rg, rb))), a)
    so = p['shadow_opacity']
    if not (fx._is_num(so) and so == 0.0):
        cur = fx._shadow_under(g, cur, p['shadow_dx'], p['shadow_dy'], p['shadow_blur'], p['shadow_color'], so)
    return cur


def _homogenize_factory(variant='high_contrast', grain_animated=False, **kw):
    v = str(variant).strip().lower().replace('-', '_').replace(' ', '_')
    if v not in _HOMOGENIZE_VARIANTS:
        raise ValueError(f'variant must be one of {tuple(_HOMOGENIZE_VARIANTS)} (got {variant!r})')
    merged = dict(_HOMOGENIZE_VARIANTS[v])
    merged.update(kw)
    merged['variant'] = v
    merged['grain_animated'] = int(bool(grain_animated))
    return merged


@fx.register('homogenize', 'comp',
             [Param('variant', 'high_contrast', '', (None, None), 'standard | high_contrast | subtle',
                    keyable=False, type='data', normalize=fx._choice('variant', tuple(_HOMOGENIZE_VARIANTS))),
              Param('black_lift', 0.04, '', (0.0, 0.3), 'minimum output black code value'),
              Param('white_cap', 0.94, '', (0.6, 1.0), 'maximum output white code value'),
              Param('contrast', 32.0, '', (-100.0, 100.0), 'tonal midtone contrast (-100..100)'),
              Param('grain_intensity', 0.35, '', (0.0, 3.0), 'paper/film grain strength'),
              Param('grain_size', 1.2, 'px', (0.05, None), 'grain cell size in px'),
              Param('grain_animated', 0, '', (0, 1), '0 = static paper texture, 1 = per-frame grain', keyable=False, type='int'),
              Param('soft_mix', 0.06, '', (0.0, 1.0), 'optical halation/softness mix'),
              Param('soft_sigma', 1.8, 'px', (0.0, None), 'optical softness sigma in px'),
              Param('vignette', 0.16, '', (0.0, 1.0), 'corner darkening vignette amount'),
              Param('sharpen', 18.0, '', (0.0, 100.0), 'unsharp crispness recovery %'),
              Param('vignette_radius', 0.55, '', (0.0, 2.0), 'vignette radius (fraction of the half diagonal)'),
              Param('vignette_softness', 0.55, '', (0.0, 2.0), 'vignette falloff width'),
              Param('vignette_color', (0.02, 0.02, 0.03, 1.0), '', (None, None), 'vignette colour (default near black)',
                    keyable=False, type='color'),
              Param('grain_seed', 0.0, '', (None, None), 'film grain seed'),
              Param('sharpen_radius', 1.0, 'px', (0.0, None), 'unsharp radius'),
              Param('sharpen_threshold', 2.0, '', (0.0, 100.0), 'unsharp threshold')],
             'Top-level print/scanner homogenize pass: lifted blacks, rolled-off whites, soft halo, static paper grain, vignette & sharpen.',
             factory=_homogenize_factory)
def _homogenize_fx(g, img, p, ctx):
    r, gg, b, a = g.split_color(fx._straight(g, img, 'Homogenize straight'))
    cf = g.op('ADD', 1.0, g.op('MULTIPLY', p['contrast'], 0.0045))
    bl = p['black_lift']
    span = g.op('SUBTRACT', p['white_cap'], bl)
    rgb = []
    for ch in (r, gg, b):
        c1 = g.clamp01(g.op('ADD', g.op('MULTIPLY', g.op('SUBTRACT', ch, 0.5), cf), 0.5))
        rgb.append(g.clamp01(g.op('ADD', bl, g.op('MULTIPLY', c1, span))))
    cur = fx._premul(g, g.join_color(*rgb, a), 'Homogenize premul')

    if not (fx._is_num(p['soft_mix']) and p['soft_mix'] == 0.0) and not (fx._is_num(p['soft_sigma']) and p['soft_sigma'] == 0.0):
        cur = _mix_rgba(g, cur, _gauss(g, cur, p['soft_sigma']), g.clamp01(p['soft_mix']))

    cur = lookfx._film_grain_fx(g, cur, {
        'intensity': p['grain_intensity'], 'size': p['grain_size'], 'softness': 0.0, 'saturation': 0.0,
        'shadows': 1.0, 'midtones': 1.0, 'highlights': 1.0, 'seed': p['grain_seed'], 'animated': int(p['grain_animated']),
    }, ctx)
    cur = fx._vignette_fx(g, cur, {
        'amount': p['vignette'], 'radius': p['vignette_radius'], 'softness': p['vignette_softness'],
        'color': p['vignette_color'], 'center_x': 0.5, 'center_y': 0.5,
    }, ctx)
    cur = gradefx._unsharp_fx(g, cur, {'amount': p['sharpen'], 'radius': p['sharpen_radius'],
                                       'threshold': p['sharpen_threshold']}, ctx)
    return cur


def _sheet_clip_factory(box=None, scale='auto', mask_map=None, flip_x=False, **kw):
    merged = dict(kw)
    if box is not None:
        bx, by, bw, bh = box
        merged.update(use_box=1, box_x=bx, box_y=by, box_w=bw, box_h=bh)
    merged['scale'] = _scale_arg(scale)
    merged['flip_x'] = int(bool(flip_x))
    if mask_map is not None:
        merged['mask_map'] = _tex_name(mask_map)
    return merged


@fx.register('sheet_clip', 'comp',
             [Param('use_box', 0, '', (0, 1), '1 = clip to box SDF, 0 = mask_map/frame only', keyable=False, type='int'),
              Param('box_x', 0.0, 'px', (None, None), 'sheet top-left x in frame px'),
              Param('box_y', 0.0, 'px', (None, None), 'sheet top-left y in frame px'),
              Param('box_w', 1920.0, 'px', (0.0, None), 'sheet width in px'),
              Param('box_h', 1080.0, 'px', (0.0, None), 'sheet height in px'),
              Param('corner_radius', 0.0, 'px', (0.0, None), 'sheet corner radius in px'),
              Param('angle', 0.0, 'deg', (None, None), 'sheet clockwise rotation in degrees'),
              Param('edge_roughness', 0.0, 'px', (0.0, None), 'deckled border roughness in px'),
              Param('edge_scale', 35.0, 'px', (1.0, None), 'deckle noise scale in px'),
              Param('evolution', 0.0, '', (None, None), 'noise evolution'),
              Param('flip_x', 0, '', (0, 1), '1 = mirror horizontally inside the sheet plane (for backprint)', keyable=False, type='int'),
              Param('scale', 0.0, '', (0.0, None), 'pixel scale multiplier (0 = auto)', keyable=False),
              Param('mask_map', '', '', (None, None), 'optional sheet cutout mask image',
                    keyable=False, type='data', normalize=_norm_tex)],
             'Clip content/backprint layers cleanly to the exact rotated/deckled SDF boundary of a trace_sheet.',
             factory=_sheet_clip_factory)
def _sheet_clip_fx(g, img, p, ctx):
    s = _eff_scale(p, ctx)
    W, H = float(ctx.width), float(ctx.height)
    px, py = _screen_xy(g, img, H)
    cur = img
    if p['flip_x']:
        bx, by, bw, bh = (p['box_x'], p['box_y'], p['box_w'], p['box_h']) if p['use_box'] else (0.0, 0.0, W, H)
        lx, ly, cx, cy = _rotated_box_coords(g, px, py, bx, by, bw, bh, p['angle'])
        rad = g.op('RADIANS', p['angle'])
        ca, sa = g.op('COSINE', rad), g.op('SINE', rad)
        nx = g.op('MULTIPLY', lx, -1.0)
        sx = g.op('ADD', cx, g.op('SUBTRACT', g.op('MULTIPLY', nx, ca), g.op('MULTIPLY', ly, sa)))
        sy = g.op('ADD', cy, g.op('ADD', g.op('MULTIPLY', nx, sa), g.op('MULTIPLY', ly, ca)))
        cur = _map_uv(g, img, sx, sy, W, H, mask=1.0, label='Backprint mirror')

    msk_rgba = (1.0, 1.0, 1.0, 1.0)
    if p['mask_map']:
        msk_rgba = _sample_mask_map(g, cur, p['mask_map'], bool(p['use_box']), p['box_x'], p['box_y'],
                                    p['box_w'], p['box_h'], p['angle'], ctx, 'Sheet clip mask map')
    M = _sheet_mask_sdf(g, img, px, py, float(p['use_box']), p['box_x'], p['box_y'], p['box_w'], p['box_h'],
                        p['corner_radius'], p['angle'], _scale_param(g, p['edge_roughness'], s),
                        _scale_param(g, p['edge_scale'], s), p['evolution'], msk_rgba)
    return g.join_color(*(g.op('MULTIPLY', ch, M) for ch in g.split_color(cur)))


# ---------------------------------------------------------------- high-level sheet & layer workflows

class TraceSheet:
    """Handle returned by `trace_sheet` / `holographic_hud`: `.veil`, `.ink`, `.backprint`, `.paper`, `.bleed`."""

    def __init__(self, name, veil, ink=None, backprint=None, under=None, ghost=None, accent=None, glow=None):
        self.name = name
        self.veil = veil
        self.ink = ink
        self.backprint = backprint
        self.under = under
        self.ghost = ghost
        self.accent = accent
        self.glow = glow

    @property
    def paper(self):
        """`fx.Handle` for the `trace_paper` effect on `.veil`."""
        return next(h for h in fx.of(self.veil) if h.id == 'trace_paper')

    @property
    def bleed(self):
        """`fx.Handle` for the `ink_bleed` effect on `.ink`, or None when the sheet has no front ink."""
        if self.ink is None:
            return None
        return next((h for h in fx.of(self.ink) if h.id == 'ink_bleed'), None)

    @property
    def z(self):
        return float(self.veil.obj['k2d_z'])


def _is_light_ink(color) -> bool:
    """True for an ink colour whose sRGB luma is above 0.55: multiplying such ink over a backdrop barely shows."""
    r, g, b, _ = fx.parse_color(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55


def _ink_blend(b_mode, mode, icol):
    """Default blend of the ink group: screen for screen-bleed presets; for single-colour ink multiply, except a LIGHT ink
    (multiply would make it disappear) which stays normal."""
    if b_mode == 'screen':
        return 'screen'
    if mode == 'single_color':
        return 'normal' if _is_light_ink(icol) else 'multiply'
    return 'normal'


def _as_layer_list(items):
    if items is None:
        return []
    if isinstance(items, (core.Layer, core.Group, bpy.types.Object)):
        return [items]
    return list(items)


def _attach_to_parent(group, parent):
    if parent is None:
        return
    pobj = comp._o(parent)
    comp._detach(group.obj)
    comp._attach(group.obj, pobj)


def trace_sheet(name='trace_sheet', z=20, bounds=None, angle=0.0, corner_radius=0.0, content=None,
                mode='full_color', ink_color=None, preset='soft_ink_bleed', scale='auto',
                paper_opacity=None, diffusion=None, bleed=None, paper_color=None, absorption=None,
                fiber_strength=None, fiber_scale=None, fiber_tex=None, mask_map=None, paper_edge=None,
                ripple_amount=None, ripple_scale=None, backprint=None, backprint_blur=None,
                backprint_opacity=None, ink_opacity=None, ink_blend=None, evolution=0.0, parent=None,
                paper_blend=None):
    """Build an optical tracing paper sheet (`comp.adjustment_layer` + optional `backprint` + `content` ink group).

    `bounds`: `(x, y, w, h)` px for a local sheet (`angle`, `corner_radius`, `paper_edge`, `mask_map`); **None = the whole
    frame**, a full-bleed veil that diffuses everything below it (use a light preset / low `paper_opacity` on bright pictures).
    `mode`: `'single_color'` tints `content` uniformly to `ink_color` (default: the preset's ink, `#1f3a8a` navy for the default
    `'soft_ink_bleed'`); `'full_color'` keeps source hues.
    `ink_blend`: blend of the ink group; default `multiply` for single-colour dark ink, `normal` for a light `ink_color`
    (multiply would make light ink vanish), `screen` for screen-bleed presets such as `'backlit_white'`.
    `paper_blend`: `'normal'` (default) | `'multiply'` | `'screen'` | `'overlay'`, how the paper colour meets the backdrop.
    `paper_edge`: dict with `roughness`, `scale`, `rim_width`, `rim_strength`, `shadow_blur`, `shadow_opacity`, `shadow_dx`,
    `shadow_dy`, `shadow_color` (the drop-shadow offset / colour can only be set here).
    Multiple `trace_sheet` calls ordered by increasing `z` automatically stack through `comp.adjustment_layer`.
    """
    if mode not in ('single_color', 'full_color'):
        raise ValueError(f"mode must be 'single_color' or 'full_color' (got {mode!r})")
    p_def = dict(STYLE_PRESETS[_resolve_preset_name(preset)]) if preset is not None else {}

    edge = dict(paper_edge or {})
    sc_arg = _scale_arg(scale)
    clip_kw = dict(box=bounds, corner_radius=float(corner_radius), angle=float(angle),
                   edge_roughness=float(edge.get('roughness', 0.0)),
                   edge_scale=float(edge.get('scale', 35.0)),
                   evolution=float(evolution), mask_map=mask_map, scale=scale)

    bp_layers = _as_layer_list(backprint)
    bp_grp = None
    if bp_layers:
        bp_op = float(backprint_opacity if backprint_opacity is not None else p_def.get('backprint_opacity', 0.28))
        bp_bl = float(backprint_blur if backprint_blur is not None else p_def.get('backprint_blur', 3.5))
        bp_effs = [fx.sheet_clip(flip_x=True, **clip_kw)]
        if bp_bl > 0:
            bp_effs.append(fx.blur(bp_bl, bp_bl))
        bp_grp = core.group(f'{name}.backprint', bp_layers, z=float(z) - 0.1, opacity=bp_op, effects=bp_effs)
        _attach_to_parent(bp_grp, parent)

    front_layers = _as_layer_list(content)
    ink_grp = None
    if front_layers:
        icol = ink_color if ink_color is not None else p_def.get('ink_color', '#181a1f')
        b_mode = p_def.get('bleed_mode', 'multiply')
        eff_blend = ink_blend or _ink_blend(b_mode, mode, icol)
        eff_ink_op = float(ink_opacity if ink_opacity is not None else p_def.get('ink_opacity', 0.92))
        ink_effs = []
        if mode == 'single_color':
            ink_effs.append(fx.duotone(icol, icol))
        bleed_kw = dict(preset=preset, scale=scale, fiber_tex=fiber_tex, bleed_mode=b_mode)
        if bleed is not None:
            bleed_kw['bleed_radius'] = float(bleed)
        ink_effs.append(fx.ink_bleed(**bleed_kw))
        if bounds is not None or mask_map is not None:
            ink_effs.append(fx.sheet_clip(flip_x=False, **clip_kw))
        # Group front ink at z + 0.1 BEFORE building the adjustment layer at z so veil does not capture front_layers.
        ink_grp = core.group(f'{name}.ink', front_layers, z=float(z) + 0.1, opacity=eff_ink_op,
                             blend=eff_blend, effects=ink_effs)
        _attach_to_parent(ink_grp, parent)

    paper_kw = dict(
        preset=preset, scale=scale, box=bounds,
        corner_radius=float(corner_radius), angle=float(angle), evolution=float(evolution),
        fiber_tex=fiber_tex, mask_map=mask_map,
        edge_roughness=float(edge.get('roughness', 0.0)),
        edge_scale=float(edge.get('scale', 35.0)),
        rim_width=float(edge.get('rim_width', p_def.get('rim_width', 2.0))),
        rim_strength=float(edge.get('rim_strength', p_def.get('rim_strength', 0.0) if bounds is not None else 0.0)),
        shadow_blur=float(edge.get('shadow_blur', p_def.get('shadow_blur', 8.0))),
        shadow_opacity=float(edge.get('shadow_opacity', p_def.get('shadow_opacity', 0.0) if bounds is not None else 0.0)),
        shadow_dx=float(edge.get('shadow_dx', 4.0)),
        shadow_dy=float(edge.get('shadow_dy', 8.0)),
    )
    if 'shadow_color' in edge:
        paper_kw['shadow_color'] = edge['shadow_color']
    if paper_blend is not None:
        paper_kw['paper_blend'] = paper_blend
    for arg_name, val in (('paper_opacity', paper_opacity), ('diffusion', diffusion), ('paper_color', paper_color),
                          ('absorption', absorption), ('fiber_strength', fiber_strength),
                          ('fiber_scale', fiber_scale), ('ripple_amount', ripple_amount), ('ripple_scale', ripple_scale)):
        if val is not None:
            paper_kw[arg_name] = val

    veil = comp.adjustment_layer(f'{name}.veil', z=float(z), effects=[fx.trace_paper(**paper_kw)], parent=parent)
    return TraceSheet(name, veil, ink_grp, bp_grp)


def trace_layer(target_or_path, rect=None, z=1, name=None, mode='single_color', extract=None,
                ink_color=None, preset='soft_ink_bleed', scale='auto', opacity=1.0,
                blend=None, bleed=None, extract_kw=None, bleed_kw=None, tint=None):
    """Apply optical paper ink extraction + bleed to an existing layer/group or create an image layer first.

    Defaults repaint the layer: `mode='single_color'` flattens EVERY colour of the layer to one ink (`fx.duotone(ink, ink)`),
    the ink is the preset's (`#1f3a8a` navy for the default `'soft_ink_bleed'`, `#181a1f` for `'clean_vellum'`) unless
    `ink_color` is given, and a layer it creates is blended `multiply` (normal for a light ink).  To keep the layer's own colours
    pass `tint=False` (or `mode='full_color'`): only the bleed is added, and a created layer is blended `normal`.
    `tint=None` (default) means `tint = (mode == 'single_color')`.  `blend` overrides the blend of a layer created here.
    Returns the `fx.Handle` of the added `ink_bleed` effect on the layer.
    """
    if mode not in ('single_color', 'full_color'):
        raise ValueError(f"mode must be 'single_color' or 'full_color' (got {mode!r})")
    p_def = dict(STYLE_PRESETS[_resolve_preset_name(preset)]) if preset is not None else {}
    icol = ink_color if ink_color is not None else p_def.get('ink_color', '#181a1f')
    b_mode = p_def.get('bleed_mode', 'multiply')
    do_tint = (mode == 'single_color') if tint is None else bool(tint)

    if isinstance(target_or_path, (core.Layer, core.Group)):
        layer = target_or_path
    else:
        sc = bpy.context.scene
        if rect is None:
            rect = (0, 0, sc.render.resolution_x, sc.render.resolution_y)
        src_kw = dict(array=target_or_path) if hasattr(target_or_path, 'dtype') else dict(path=target_or_path)
        eff_blend = blend or _ink_blend(b_mode, 'single_color' if do_tint else 'full_color', icol)
        layer = core.image_layer(name or 'TraceLayer', rect=rect, z=z, opacity=opacity, blend=eff_blend, **src_kw)

    effs = []
    if extract:
        ex_mode = 'soft_ink' if extract is True else str(extract)
        ex_kw = dict(mode=ex_mode, ink_color=icol, keep_color=(mode == 'full_color'), scale=scale)
        ex_kw.update(extract_kw or {})
        effs.append(fx.ink_extract(**ex_kw))
    elif do_tint:
        effs.append(fx.duotone(icol, icol))

    bl_kw = dict(preset=preset, scale=scale, bleed_mode=b_mode)
    if bleed is not None:
        bl_kw['bleed_radius'] = float(bleed)
    bl_kw.update(bleed_kw or {})
    effs.append(fx.ink_bleed(**bl_kw))
    return fx.add(layer, effs)[-1]


def _hud_plane(name, items, z, opacity, blend, effs, clip_kw, parent):
    layers = _as_layer_list(items)
    if not layers:
        return None
    if clip_kw is not None:
        effs = list(effs) + [fx.sheet_clip(flip_x=False, **clip_kw)]
    grp = core.group(name, layers, z=float(z), opacity=float(opacity), blend=blend, effects=effs)
    _attach_to_parent(grp, parent)
    return grp


def holographic_hud(name='hud', z=20, bounds=None, angle=0.0, corner_radius=0.0,
                    under_content=None, ghost_content=None, ink_content=None,
                    accent_content=None, glow_content=None,
                    ink_color='#272b28', accent_color='#b65032', glow_color='#eef2ed',
                    preset='holographic_hud', scale='auto', paper_opacity=None,
                    diffusion=None, bleed=None, fiber_strength=None,
                    under_opacity=0.45, under_blur=7.0, ghost_opacity=0.38, ghost_blur=3.8,
                    accent_opacity=0.88, glow_opacity=0.92, backprint=None,
                    paper_edge=None, evolution=0.0, parent=None,
                    paper_color=None, absorption=None, fiber_scale=None, paper_blend=None,
                    ink_opacity=None, ink_blend=None, tint_planes=True, under_color=None, ghost_color=None,
                    under_blend='multiply', ghost_blend='multiply', accent_blend='multiply', glow_blend='screen',
                    accent_bleed=None, glow_bleed=None):
    """Multi-depth vellum holographic HUD assembly (`under_content` -> `ghost_content` -> paper veil -> bled surface
    `ink_content` + rust `accent_content` + backlit screen `glow_content`). Compatible with `layout` layers.

    Defaults are the original warm-vellum look: paper `#c7cac4` at 0.66 opacity (`paper_opacity`, `paper_color`,
    `absorption`, `fiber_scale`, `fiber_strength`, `paper_blend` are passed to the sheet), charcoal ink `#272b28`, terracotta
    accent `#b65032`, pale glow `#eef2ed`.  Pass `ink_color` / `accent_color` / `glow_color` / `paper_color` taken from the
    picture; on a bright picture also lower `paper_opacity` and use `preset='airy_veil'`.
    `tint_planes=False` keeps the source colours of the under / ghost planes and the accent / glow planes (otherwise each
    plane is flattened to one colour: `under_color` / `ghost_color` default to `ink_color`).  `under_blend`, `ghost_blend`,
    `accent_blend`, `glow_blend` set the plane blend modes; `ink_opacity` / `ink_blend` the front ink group;
    `accent_bleed` / `glow_bleed` are dicts of `fx.ink_bleed` parameters merged over the plane's defaults
    (`bleed_radius=3.5 ... ` / `bleed_radius=6.0 ...`).
    """
    edge = dict(paper_edge or {})
    clip_kw = None if bounds is None else dict(
        box=bounds, corner_radius=float(corner_radius), angle=float(angle),
        edge_roughness=float(edge.get('roughness', 0.0)),
        edge_scale=float(edge.get('scale', 35.0)),
        evolution=float(evolution), scale=scale,
    )

    ucol = under_color if under_color is not None else ink_color
    gcol = ghost_color if ghost_color is not None else ink_color
    u_effs = ([fx.duotone(ucol, ucol)] if tint_planes else []) + ([fx.blur(float(under_blur), float(under_blur))] if under_blur > 0 else [])
    g_effs = ([fx.duotone(gcol, gcol)] if tint_planes else []) + ([fx.blur(float(ghost_blur), float(ghost_blur))] if ghost_blur > 0 else [])
    under_grp = _hud_plane(f'{name}.under', under_content, float(z) - 1.5, under_opacity, under_blend, u_effs, clip_kw, parent)
    ghost_grp = _hud_plane(f'{name}.ghost', ghost_content, float(z) - 0.6, ghost_opacity, ghost_blend, g_effs, clip_kw, parent)

    # Create z > z surface planes BEFORE trace_sheet so comp.adjustment_layer(z) does not capture accent/glow items.
    a_bleed = dict(preset=preset, scale=scale, bleed_radius=3.5, bleed_spread=1.0,
                   bleed_opacity=0.58, ink_blur=0.55, wicking=1.2, bleed_mode='multiply')
    a_bleed.update(accent_bleed or {})
    g_bleed = dict(preset='backlit_white', scale=scale, bleed_radius=6.0, bleed_spread=1.2,
                   bleed_opacity=0.72, ink_blur=0.5, wicking=0.8, bleed_mode='screen')
    g_bleed.update(glow_bleed or {})
    a_effs = ([fx.duotone(accent_color, accent_color)] if tint_planes else []) + [fx.ink_bleed(**a_bleed)]
    gl_effs = ([fx.duotone(glow_color, glow_color)] if tint_planes else []) + [fx.ink_bleed(**g_bleed)]
    accent_grp = _hud_plane(f'{name}.accent', accent_content, float(z) + 0.2, accent_opacity, accent_blend, a_effs, clip_kw, parent)
    glow_grp = _hud_plane(f'{name}.glow', glow_content, float(z) + 0.3, glow_opacity, glow_blend, gl_effs, clip_kw, parent)

    sheet = trace_sheet(
        name=name, z=z, bounds=bounds, angle=angle, corner_radius=corner_radius,
        content=ink_content, mode='single_color', ink_color=ink_color, preset=preset,
        scale=scale, paper_opacity=paper_opacity, diffusion=diffusion, bleed=bleed,
        fiber_strength=fiber_strength, backprint=backprint, paper_edge=paper_edge,
        evolution=evolution, parent=parent, paper_color=paper_color, absorption=absorption,
        fiber_scale=fiber_scale, paper_blend=paper_blend, ink_opacity=ink_opacity, ink_blend=ink_blend,
    )
    sheet.under = under_grp
    sheet.ghost = ghost_grp
    sheet.accent = accent_grp
    sheet.glow = glow_grp
    return sheet


def swap_mask_texture(target, new_texture=None, *, slot='fiber_tex', path=None, array=None,
                      channel=None, feather=0.0, tile_size=None):
    """Replace a mask, fiber, or cutout texture on a `mask.Mask`, `TraceSheet`, `fx.Handle`, layer, or group."""
    if isinstance(target, mask.Mask) or isinstance(target, bpy.types.ShaderNodeGroup):
        if new_texture is not None and path is None and array is None:
            if hasattr(new_texture, 'dtype'):
                array = new_texture
            else:
                path = new_texture
        return mask.swap_image(target, path=path, array=array, channel=channel, feather=feather, tile_size=tile_size)

    src_tex = new_texture if new_texture is not None else (array if array is not None else path)
    if src_tex is None:
        raise ValueError('swap_mask_texture needs new_texture, path, or array')
    tex_ref = _tex_name(src_tex)

    if isinstance(target, TraceSheet):
        objs = [target.veil.obj]
        if slot == 'fiber_tex' and target.ink is not None:
            objs.append(target.ink.obj)
        if slot == 'mask_map':
            for grp in (target.ink, target.backprint):
                if grp is not None:
                    objs.append(grp.obj)
        for obj in objs:
            _set_stack_data_param(obj, slot, tex_ref)
        return target

    if isinstance(target, fx.Handle):
        _set_stack_data_param(target.obj, slot, tex_ref, index=target.index)
        return target

    o = core._obj(target)
    if fx.PROP in o:
        _set_stack_data_param(o, slot, tex_ref)
        return target
    return mask.swap_image(target, path=path if not hasattr(src_tex, 'dtype') else None,
                           array=src_tex if hasattr(src_tex, 'dtype') else None,
                           channel=channel, feather=feather, tile_size=tile_size)


def _set_stack_data_param(obj, key, value, index=None):
    rows = json.loads(obj.get(fx.PROP, '[]'))
    changed = False
    for idx, row in enumerate(rows):
        if index is not None and idx != index:
            continue
        if key in row.get('params', {}):
            row['params'][key] = value
            obj[fx._pname(idx, key)] = json.dumps(value)
            changed = True
    if not changed:
        raise ValueError(f'{obj.name!r} has no effect parameter {key!r} to swap')
    obj[fx.PROP] = json.dumps(rows)
