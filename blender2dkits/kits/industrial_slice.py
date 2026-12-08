# SPDX-License-Identifier: GPL-3.0-or-later
"""blender2dkits.kits.industrial_slice -- Industrial metal studio + single-hue data slices + code marquee bars.

Inspired by Ticcle's "Into Clarity" (Graphic Realism / Industrial Motion).
Split into independent Blender 3D lighting/geometry sub-techniques (lazy ``bpy``)
AND pure-NumPy 2D data-slice & marquee sub-techniques:

Blender 3D sub-techniques:
- ``setup_cam_ray_metal_world`` : separates clean medium-grey camera backdrop from
                                  high-contrast white reflection strips via Light Path -> Is Camera Ray
- ``apply_precision_bevel``     : adds clean industrial chamfer Bevel modifier + smooth shading
- ``create_3d_wire_frame``      : creates thin emission 3D spatial reference wireframe rectangles

Pure-NumPy 2D sub-techniques (zero external dependencies):
- ``apply_cobalt_data_slice``   : single-hue electric data slice (ascii_blue / scan_blue / solid_cobalt)
                                  with customizable accent colour, edge enhancement & 0.09s white flash
- ``compose_data_slices``       : paste multiple SliceSpec boxes with 1px crisp white border & top tag
- ``draw_code_marquee_bars``    : top & bottom counter-scrolling live pseudo-code execution header/footer bars
"""
from dataclasses import dataclass
import numpy as np

from ._layer_out import OUTPUTS, check_output, paint_to_layer
from ._mono_font import build_ascii_atlas, draw_text_mono

__all__ = [
    'SliceSpec', 'SLICE_MODES', 'SLICE_MODE_ALIASES', 'BLEND_MODES', 'OUTPUTS',
    'setup_cam_ray_metal_world', 'apply_precision_bevel', 'create_3d_wire_frame',
    'apply_cobalt_data_slice', 'compose_data_slices', 'draw_code_marquee_bars',
    'PLUGIN', 'register',
]

SLICE_MODES = ('ascii_blue', 'scan_blue', 'solid_cobalt')
# The mode names say "blue" / "cobalt" for the original look; the hue is whatever ``accent_rgb`` is, so the neutral aliases
# are accepted everywhere a mode is.
SLICE_MODE_ALIASES = {'ascii': 'ascii_blue', 'scan': 'scan_blue', 'solid': 'solid_cobalt'}
BLEND_MODES = ('normal', 'screen', 'multiply', 'overlay', 'add')
_GLYPH_ATLAS = build_ascii_atlas(" .:x+*#X01@%WM")


def _parse_rgb(color) -> np.ndarray:
    """Parse ``#RGB`` / ``#RRGGBB`` / ``#RRGGBBAA`` hex or ``(r, g, b)`` (0..1 or 0..255) into float32 [0, 1]."""
    if isinstance(color, str):
        s = color.strip()
        if s.startswith('#'):
            s = s[1:]
        if len(s) == 3:
            s = ''.join(ch * 2 for ch in s)
        elif len(s) == 8:
            s = s[:6]
        if len(s) != 6:
            raise ValueError(f'invalid hex color {color!r}')
        try:
            r = int(s[0:2], 16) / 255.0
            g = int(s[2:4], 16) / 255.0
            b = int(s[4:6], 16) / 255.0
        except ValueError as exc:
            raise ValueError(f'invalid hex color {color!r}') from exc
        return np.array([r, g, b], dtype=np.float32)

    arr = np.asarray(color, dtype=np.float32).reshape(-1)
    if arr.size == 4:
        arr = arr[:3]
    elif arr.size != 3:
        raise ValueError(f'expected RGB 3-tuple or hex string, got {color!r}')
    if float(arr.max()) > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _blend_rgb(base: np.ndarray, fg: np.ndarray, mode: str) -> np.ndarray:
    """Blend float32 [0, 1] ``fg`` onto ``base`` using the given blend mode."""
    m = str(mode).strip().lower()
    if m == 'normal':
        return fg
    if m == 'screen':
        return 1.0 - (1.0 - base) * (1.0 - fg)
    if m == 'multiply':
        return base * fg
    if m == 'overlay':
        return np.where(base < 0.5, 2.0 * base * fg, 1.0 - 2.0 * (1.0 - base) * (1.0 - fg))
    if m == 'add':
        return np.clip(base + fg, 0.0, 1.0)
    raise ValueError(f'unknown blend_mode {mode!r}; expected one of {BLEND_MODES}')


@dataclass(frozen=True)
class SliceSpec:
    """Single electric data-slice box specification."""
    tag: str
    mode: str
    x: int
    y: int
    w: int
    h: int
    flash: float = 0.0
    opacity: float = 1.0
    blend_mode: str = 'normal'
    border_color: object = None
    show_border: bool = True
    feather_px: int = 0
    deep_rgb: object = None
    highlight_rgb: object = None
    accent_rgb: object = None


def _require_bpy():
    import bpy
    return bpy


# ---------------------------------------------------------
# Blender 3D sub-techniques
# ---------------------------------------------------------

def setup_cam_ray_metal_world(scene, *, cam_grey=(0.115, 0.120, 0.128),
                              strip_strength: float = 2.4, strip_pos: float = 0.68,
                              strip_color=(1.0, 1.0, 1.0), ramp_dark=(0.02, 0.022, 0.026),
                              ramp_mid=(0.12, 0.125, 0.135), ramp_top=(0.10, 0.105, 0.115),
                              replace_world: bool = True):
    """Split World shading via ``Light Path -> Is Camera Ray``.

    The camera sees a calm neutral industrial grey backdrop (``cam_grey``) while metallic surfaces reflect a sharp
    high-contrast studio strip: ``strip_color`` at ``strip_pos``, fading to ``ramp_mid`` / ``ramp_top`` / ``ramp_dark``
    (a warm or tinted strip needs ``strip_color``; the ramp stays near-black so the strip reads as a light).

    ``replace_world=True`` (default) REBUILDS the scene's current World: the node tree of ``scene.world`` is cleared
    (everything you built there is lost) and replaced.  ``replace_world=False`` leaves the current World datablock
    untouched, builds the setup in a new World datablock and assigns that to the scene (``scene.world = old_world`` goes
    back; the previous world's name is stored in ``world['k2d_previous_world']``).
    """
    bpy = _require_bpy()
    prev = scene.world
    if replace_world:
        world = prev or bpy.data.worlds.new('k2d.industrial_metal_world')
    else:
        world = bpy.data.worlds.new('k2d.industrial_metal_world')
        if prev is not None:
            world['k2d_previous_world'] = prev.name
    scene.world = world
    world.use_nodes = True
    wn, wl = world.node_tree.nodes, world.node_tree.links
    wn.clear()

    w_out = wn.new('ShaderNodeOutputWorld')
    w_mix = wn.new('ShaderNodeMixShader')
    w_lp = wn.new('ShaderNodeLightPath')

    w_cam = wn.new('ShaderNodeBackground')
    cg = tuple(float(v) for v in _parse_rgb(cam_grey))
    w_cam.inputs['Color'].default_value = (*cg, 1.0)
    w_cam.inputs['Strength'].default_value = 1.0

    def _rgba(c):
        return (*(float(v) for v in _parse_rgb(c)), 1.0)

    w_ref = wn.new('ShaderNodeBackground')
    tc = wn.new('ShaderNodeTexCoord')
    sep = wn.new('ShaderNodeSeparateXYZ')
    wl.new(tc.outputs['Generated'], sep.inputs['Vector'])
    ramp = wn.new('ShaderNodeValToRGB')
    cr = ramp.color_ramp
    cr.elements[0].position, cr.elements[0].color = 0.0, _rgba(ramp_dark)
    cr.elements[1].position, cr.elements[1].color = 0.45, _rgba(ramp_mid)
    e_hi = cr.elements.new(float(strip_pos))
    e_hi.color = _rgba(strip_color)
    e_top = cr.elements.new(min(0.98, float(strip_pos) + 0.18))
    e_top.color = _rgba(ramp_top)
    wl.new(sep.outputs['Z'], ramp.inputs['Fac'])
    wl.new(ramp.outputs['Color'], w_ref.inputs['Color'])
    w_ref.inputs['Strength'].default_value = float(strip_strength)

    wl.new(w_lp.outputs['Is Camera Ray'], w_mix.inputs['Fac'])
    wl.new(w_ref.outputs['Background'], w_mix.inputs[1])
    wl.new(w_cam.outputs['Background'], w_mix.inputs[2])
    wl.new(w_mix.outputs['Shader'], w_out.inputs['Surface'])
    return world


def apply_precision_bevel(obj, *, width: float = 0.015, segments: int = 2, smooth: bool = True):
    """Attach a crisp precision chamfer Bevel modifier and smooth shading to catch specular edges."""
    if obj.type != 'MESH' or obj.data is None:
        raise ValueError('expected a Blender MESH object')
    bev = obj.modifiers.get('k2d.Chamfer') or obj.modifiers.new(name='k2d.Chamfer', type='BEVEL')
    bev.width = float(width)
    bev.segments = int(segments)
    if smooth:
        for poly in obj.data.polygons:
            poly.use_smooth = True
    return bev


def create_3d_wire_frame(center, size_xy, *, thickness: float = 0.010, parent=None,
                         color=(0.72, 0.75, 0.80), strength: float = 0.75, material=None) -> list:
    """Create a 3D spatial reference wireframe rectangle sharing real 3D camera perspective.

    The four bars share one emission material.  With the default ``color`` / ``strength`` that is ``k2d.guide_hairline``
    (reused by every default frame); any other ``color`` / ``strength`` gets its own ``k2d.guide_hairline.<hex>.<strength>``
    material, so frames drawn earlier keep their colour.  Pass ``material=`` (a bpy material) to use your own.
    """
    bpy = _require_bpy()
    wc = tuple(float(v) for v in _parse_rgb(color))
    if material is not None:
        mat = material
    else:
        default_look = wc == tuple(float(v) for v in _parse_rgb((0.72, 0.75, 0.80))) and float(strength) == 0.75
        hexc = ''.join(f'{int(round(v * 255)):02x}' for v in wc)
        name = 'k2d.guide_hairline' if default_look else f'k2d.guide_hairline.{hexc}.{float(strength):g}'
        mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        mat.use_nodes = True
        ns, ls = mat.node_tree.nodes, mat.node_tree.links
        ns.clear()
        out = ns.new('ShaderNodeOutputMaterial')
        em = ns.new('ShaderNodeEmission')
        em.inputs['Color'].default_value = (*wc, 1.0)
        em.inputs['Strength'].default_value = float(strength)
        ls.new(em.outputs['Emission'], out.inputs['Surface'])

    cx, cy, cz = center
    sx, sy = size_xy
    bars = (
        ((cx, cy - sy / 2.0, cz), (sx, thickness, thickness)),
        ((cx, cy + sy / 2.0, cz), (sx, thickness, thickness)),
        ((cx - sx / 2.0, cy, cz), (thickness, sy, thickness)),
        ((cx + sx / 2.0, cy, cz), (thickness, sy, thickness)),
    )
    objs = []
    for loc, sc in bars:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        b = bpy.context.active_object
        b.scale = sc
        if parent is not None:
            b.parent = parent
        b.data.materials.append(mat)
        objs.append(b)
    return objs


# ---------------------------------------------------------
# Pure-NumPy 2D data-slice & code marquee sub-techniques
# ---------------------------------------------------------

def apply_cobalt_data_slice(crop_rgb, *, mode: str = 'ascii_blue',
                            accent_rgb=(0.14, 0.17, 0.94), flash: float = 0.0,
                            deep_rgb=None, highlight_rgb=None, flash_color=None) -> np.ndarray:
    """Transform an RGB crop into a single-hue high-contrast technical data slice (float32 [0,1]).

    The hue is ``accent_rgb`` (default electric cobalt; the ``*_blue`` / ``*_cobalt`` names are historical, the aliases
    ``'ascii'`` / ``'scan'`` / ``'solid'`` are accepted).  ``deep_rgb`` is the dark end (default: ``accent_rgb`` times a
    blue-biased multiplier ``(0.36, 0.41, 0.66)``, which reads fine for blues but shifts a red / yellow accent toward
    purple / green: pass ``deep_rgb`` for non-blue accents), ``highlight_rgb`` the edge / glyph / specular colour (default cold
    white), ``flash_color`` the colour of the ``flash`` blend (default near white).  All colours accept ``#RRGGBB`` hex
    strings or 0..1 / 0..255 RGB tuples.
    """
    mode = SLICE_MODE_ALIASES.get(mode, mode)
    if mode not in SLICE_MODES:
        raise ValueError(f'unknown mode {mode!r}; expected one of {SLICE_MODES}')
    arr = np.asarray(crop_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or not arr.size:
        raise ValueError('expected nonempty HxWx3 RGB crop')
    f32 = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.clip(arr.astype(np.float32), 0.0, 1.0)
    bh, bw = f32.shape[:2]

    lum = f32[..., 0] * 0.299 + f32[..., 1] * 0.587 + f32[..., 2] * 0.114
    p = np.pad(lum, 1, mode='edge')
    edge = np.clip((np.abs(p[1:-1, 2:] - p[1:-1, :-2]) + np.abs(p[2:, 1:-1] - p[:-2, 1:-1])) * 3.8, 0.0, 1.0)

    acc = _parse_rgb(accent_rgb)
    deep = _parse_rgb(deep_rgb) if deep_rgb is not None else acc * np.array([0.36, 0.41, 0.66], dtype=np.float32)
    ice = _parse_rgb(highlight_rgb) if highlight_rgb is not None else np.array([0.94, 0.96, 1.00], dtype=np.float32)

    if mode == 'ascii_blue':
        hi = np.clip((lum - 0.32) / 0.55, 0.0, 1.0)
        col = deep * (1.0 - hi[..., None]) + acc * hi[..., None]
        col = col * (1.0 - edge[..., None] * 0.70) + ice * (edge[..., None] * 0.85)
        gh, gw = _GLYPH_ATLAS.shape[1], _GLYPH_ATLAS.shape[2]
        yy, xx = np.mgrid[0:bh, 0:bw]
        sy = np.minimum((yy // gh) * gh + gh // 2, bh - 1)
        sx = np.minimum((xx // gw) * gw + gw // 2, bw - 1)
        cell_v = np.clip((lum[sy, sx] - 0.28) / 0.62, 0.0, 0.999)
        g_idx = np.clip((cell_v * len(_GLYPH_ATLAS)).astype(np.int32), 0, len(_GLYPH_ATLAS) - 1)
        glyph = _GLYPH_ATLAS[g_idx, yy % gh, xx % gw][..., None]
        mask = (lum[sy, sx] > 0.44)[..., None].astype(np.float32)
        out = np.clip(col * (1.0 - glyph * mask * 0.85) + ice * (glyph * mask * 0.95), 0.0, 1.0)
    elif mode == 'scan_blue':
        scan = np.where((np.arange(bh) % 3) == 0, 0.80, 1.0)[:, None, None]
        inv = np.clip(1.15 - lum * 1.15, 0.0, 1.0)
        col = acc * (1.0 - inv[..., None] * 0.55) + deep * (inv[..., None] * 0.55)
        col = col * (1.0 - edge[..., None] * 0.65) + ice * (edge[..., None] * 0.90)
        spec = np.clip((lum - 0.62) / 0.28, 0.0, 1.0)[..., None]
        col = col * (1.0 - spec * 0.75) + ice * (spec * 0.95)
        out = np.clip(col * scan, 0.0, 1.0)
    else:
        out = np.clip(acc * 0.82 + f32 * 0.28 + edge[..., None] * ice * 0.65, 0.0, 1.0)

    fl = float(np.clip(flash, 0.0, 1.0))
    if fl > 0.0:
        fc = 0.96 if flash_color is None else _parse_rgb(flash_color)
        out = out * (1.0 - fl * 0.80) + fc * (fl * 0.80)
    return out.astype(np.float32)


def compose_data_slices(frame_rgb, slices, *, accent_rgb=(0.14, 0.17, 0.94),
                        opacity: float = 1.0, blend_mode: str = 'normal',
                        border_color=None, show_border: bool = True,
                        feather_px: int = 0, deep_rgb=None, highlight_rgb=None,
                        tag_color=None, show_tag: bool = True,
                        tag_template: str = '{tag} // {w}X{h}', flash_color=None,
                        output: str = 'frame'):
    """Composite a list of ``SliceSpec`` boxes with optional blend mode, opacity, feathering, border & tag.

    Every ``SliceSpec`` field overrides the function-level argument of the same name when it is set (``opacity``
    multiplies, ``blend_mode`` wins unless ``'normal'``, ``show_border`` must be true in both, ``feather_px`` wins when
    > 0, ``border_color`` / ``deep_rgb`` / ``highlight_rgb`` / ``accent_rgb`` win when not None).  The tag above each box
    reads ``tag_template.format(tag=..., w=..., h=...)``; ``show_tag=False`` hides it.

    ``output='frame'`` (default) returns ``frame_rgb`` with the slices baked in (same dtype as the input).
    ``'layer'`` returns just the slices as straight-alpha RGBA (uint8 for a uint8 input, else float32) for
    ``core.image_layer(name, array=layer, blend=...)``; ``'mask'`` returns the alpha as float32 HxW.  Layer / mask
    output ignores ``blend_mode`` (always normal); ``frame_rgb`` is then only the picture the slices sample.
    """
    arr = np.asarray(frame_rgb)
    is_u8 = arr.dtype == np.uint8
    base = arr.astype(np.float32) / 255.0 if is_u8 else np.clip(arr.astype(np.float32), 0.0, 1.0)
    H, W = base.shape[:2]
    output = check_output(output)
    layer_mode = output != 'frame'
    g_blend = str(blend_mode).strip().lower()
    if g_blend not in BLEND_MODES:
        raise ValueError(f'unknown blend_mode {blend_mode!r}; expected one of {BLEND_MODES}')
    g_op = float(np.clip(opacity, 0.0, 1.0))
    default_border = np.array([232 / 255.0, 236 / 255.0, 248 / 255.0], dtype=np.float32)
    default_tag = np.array([208 / 255.0, 212 / 255.0, 222 / 255.0], dtype=np.float32)

    jobs = []
    for s in slices:
        x0 = max(0, int(s.x))
        y0 = max(0, int(s.y))
        x1 = min(W, int(s.x + s.w))
        y1 = min(H, int(s.y + s.h))
        sw, sh = x1 - x0, y1 - y0
        if sw < 3 or sh < 3:
            continue

        s_op = float(np.clip(s.opacity, 0.0, 1.0))
        eff_op = g_op * s_op
        if eff_op <= 0.0:
            continue
        s_blend = str(s.blend_mode).strip().lower()
        if s_blend not in BLEND_MODES:
            raise ValueError(f'unknown blend_mode {s.blend_mode!r}; expected one of {BLEND_MODES}')
        eff_blend = 'normal' if layer_mode else (s_blend if s_blend != 'normal' else g_blend)
        eff_show_border = bool(show_border) and bool(s.show_border)
        eff_feather = int(s.feather_px) if int(s.feather_px) > 0 else max(0, int(feather_px))
        eff_acc = s.accent_rgb if s.accent_rgb is not None else accent_rgb
        eff_deep = s.deep_rgb if s.deep_rgb is not None else deep_rgb
        eff_hi = s.highlight_rgb if s.highlight_rgb is not None else highlight_rgb
        eff_border_spec = s.border_color if s.border_color is not None else border_color

        patch = apply_cobalt_data_slice(
            base[y0:y1, x0:x1], mode=s.mode, accent_rgb=eff_acc, flash=s.flash,
            deep_rgb=eff_deep, highlight_rgb=eff_hi, flash_color=flash_color,
        )
        jobs.append((s, x0, y0, x1, y1, sw, sh, patch, eff_op, eff_blend, eff_show_border, eff_feather, eff_border_spec))

    def _paint(canvas):
        out = canvas.copy()
        for s, x0, y0, x1, y1, sw, sh, patch, eff_op, eff_blend, eff_show_border, eff_feather, eff_border_spec in jobs:
            if eff_blend == 'normal' and eff_feather == 0 and eff_op >= 0.9999:
                out[y0:y1, x0:x1] = patch
            else:
                dst = out[y0:y1, x0:x1]
                blended = _blend_rgb(dst, patch, eff_blend)
                if eff_feather > 0:
                    dy = np.minimum(np.arange(sh), np.arange(sh - 1, -1, -1)).astype(np.float32)
                    dx = np.minimum(np.arange(sw), np.arange(sw - 1, -1, -1)).astype(np.float32)
                    dist = np.minimum(dy[:, None], dx[None, :])
                    t = np.clip(dist / float(eff_feather), 0.0, 1.0)
                    alpha = (t * t * (3.0 - 2.0 * t))[..., None] * eff_op
                else:
                    alpha = eff_op
                out[y0:y1, x0:x1] = np.clip(dst * (1.0 - alpha) + blended * alpha, 0.0, 1.0)

            if eff_show_border:
                bcol = _parse_rgb(eff_border_spec) if eff_border_spec is not None else default_border
                if eff_op >= 0.9999:
                    out[y0, x0:x1] = bcol
                    out[y1 - 1, x0:x1] = bcol
                    out[y0:y1, x0] = bcol
                    out[y0:y1, x1 - 1] = bcol
                else:
                    bmask = np.zeros((sh, sw), dtype=bool)
                    bmask[0, :] = True
                    bmask[-1, :] = True
                    bmask[:, 0] = True
                    bmask[:, -1] = True
                    roi = out[y0:y1, x0:x1]
                    roi[bmask] = roi[bmask] * (1.0 - eff_op) + bcol * eff_op

            if show_tag and sw >= 60 and y0 >= 11:
                tcol = _parse_rgb(tag_color) if tag_color is not None else default_tag
                label = tag_template.format(tag=s.tag, w=sw, h=sh)
                if eff_op >= 0.9999:
                    draw_text_mono(out, x0 + 2, y0 - 10, label, tcol, scale=1)
                else:
                    ty0, ty1 = max(0, y0 - 10), min(H, y0)
                    strip = out[ty0:ty1, x0:x1].copy()
                    draw_text_mono(strip, 2, (y0 - 10) - ty0, label, tcol, scale=1)
                    out[ty0:ty1, x0:x1] = out[ty0:ty1, x0:x1] * (1.0 - eff_op) + strip * eff_op
        return out

    if layer_mode:
        return paint_to_layer(_paint, H, W, output, as_u8=is_u8)
    out = _paint(base)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8) if is_u8 else out


def draw_code_marquee_bars(frame_rgb, text: str, *, bar_h: int = 34, scroll_px: int = 0,
                           scale: int = 2, bar_color=None, text_color=None,
                           opacity: float = 1.0, position: str = 'both',
                           blend_mode: str = 'normal', bar_colors=None, text_colors=None,
                           rule_color=None, default_text: str = ' / CLARITY / PART_04 / >>> ',
                           output: str = 'frame') -> np.ndarray:
    """Draw counter-scrolling technical code-execution marquee bars at top, bottom, or both edges.

    ``position`` accepts ``'both' | 'top' | 'bottom'``. Colours accept ``#RRGGBB`` hex or 0..1 / 0..255 RGB tuples.
    Default look is two opaque dark-grey bars with light text and a grey rule on the inner edge: pass ``bar_color`` (one
    colour for both bars) or ``bar_colors=(top, bottom)``, ``text_color`` / ``text_colors=(top, bottom)``, ``rule_color``,
    ``opacity`` (< 1 lets the picture show through) and ``blend_mode`` to fit the frame.  An empty ``text`` falls back to
    ``default_text``.  The built-in 5x7 font only has upper-case letters, digits and ``. , : - _ + = * / # % @ " ( ) < >``:
    lower-case is drawn as upper-case, every other character (``! ? [ ] | ; ' &``, CJK ...) is silently skipped.

    ``output='frame'`` (default) returns the frame with the bars baked in (same dtype as the input); ``'layer'`` returns just
    the bars as straight-alpha RGBA (uint8 for a uint8 input, else float32) for ``core.image_layer(name, array=layer,
    blend=...)``; ``'mask'`` returns the alpha as float32 HxW.  Layer / mask output ignores ``blend_mode`` (always normal)
    and only uses ``frame_rgb`` for its size.
    """
    arr = np.asarray(frame_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError('expected HxWx3 RGB array')
    pos = str(position).strip().lower()
    if pos not in ('both', 'top', 'bottom'):
        raise ValueError(f"unknown position {position!r}; expected 'both', 'top', or 'bottom'")
    bmode = str(blend_mode).strip().lower()
    if bmode not in BLEND_MODES:
        raise ValueError(f'unknown blend_mode {blend_mode!r}; expected one of {BLEND_MODES}')
    output = check_output(output)
    layer_mode = output != 'frame'
    if layer_mode:
        bmode = 'normal'

    is_u8 = arr.dtype == np.uint8
    base = arr.astype(np.float32) / 255.0 if is_u8 else np.clip(arr.astype(np.float32), 0.0, 1.0).copy()
    op = float(np.clip(opacity, 0.0, 1.0))
    H, W = base.shape[:2]
    if op <= 0.0 and not layer_mode:
        return np.clip(np.rint(base * 255.0), 0, 255).astype(np.uint8) if is_u8 else base

    bh = max(12, min(int(bar_h), H // 4))

    def _pair(single, pair, name):
        if pair is not None:
            pair = tuple(pair)
            if len(pair) != 2:
                raise ValueError(f'{name} must be a (top, bottom) pair')
            return _parse_rgb(pair[0]), _parse_rgb(pair[1])
        if single is not None:
            c = _parse_rgb(single)
            return c, c
        return None, None

    top_tc, bot_tc = _pair(text_color, text_colors, 'text_colors')
    if top_tc is None:
        top_tc = np.array([216 / 255.0, 220 / 255.0, 228 / 255.0], dtype=np.float32)
        bot_tc = np.array([204 / 255.0, 208 / 255.0, 216 / 255.0], dtype=np.float32)
    top_bg, bot_bg = _pair(bar_color, bar_colors, 'bar_colors')
    if top_bg is not None:
        div_top = np.clip(top_bg * 0.65 + top_tc * 0.35, 0.0, 1.0).astype(np.float32)
        div_bot = np.clip(bot_bg * 0.65 + (top_tc if bar_colors is None else bot_tc) * 0.35, 0.0, 1.0).astype(np.float32)
    else:
        top_bg = np.array([38 / 255.0, 40 / 255.0, 44 / 255.0], dtype=np.float32)
        bot_bg = np.array([34 / 255.0, 36 / 255.0, 40 / 255.0], dtype=np.float32)
        div_top = div_bot = np.array([96 / 255.0, 100 / 255.0, 108 / 255.0], dtype=np.float32)
    if rule_color is not None:
        div_top = div_bot = _parse_rgb(rule_color)

    unit = str(text) or str(default_text)
    period = max(1, len(unit) * 6 * int(scale))
    reps = (W // period) + 4
    full = unit * reps
    off = int(scroll_px) % period
    ty_top = max(2, (bh - 7 * int(scale)) // 2)

    def _paint(canvas):
        out = canvas.copy()

        def _apply_strip(y_start, y_end, strip):
            if bmode == 'normal' and op >= 0.9999:
                out[y_start:y_end, :] = strip
            else:
                dst = out[y_start:y_end, :]
                blended = _blend_rgb(dst, strip, bmode)
                out[y_start:y_end, :] = np.clip(dst * (1.0 - op) + blended * op, 0.0, 1.0)

        if pos in ('both', 'top'):
            strip_top = np.empty((bh + 1, W, 3), dtype=np.float32)
            strip_top[:bh, :] = top_bg
            strip_top[bh, :] = div_top
            draw_text_mono(strip_top[:bh, :], -off, ty_top, full, top_tc, scale=int(scale))
            _apply_strip(0, bh + 1, strip_top)

        if pos in ('both', 'bottom'):
            strip_bot = np.empty((bh + 1, W, 3), dtype=np.float32)
            strip_bot[0, :] = div_bot
            strip_bot[1:, :] = bot_bg
            draw_text_mono(strip_bot[1:, :], off - period, ty_top, full, bot_tc, scale=int(scale))
            _apply_strip(H - bh - 1, H, strip_bot)
        return out

    if layer_mode:
        return paint_to_layer(_paint, H, W, output, as_u8=is_u8)
    out = _paint(base)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8) if is_u8 else out


PLUGIN = {
    'id': 'industrial_slice',
    'version': '1.0.0',
    'min_toolkit': '0.1.0',
    'effects': [],
    'layers': [
        'setup_cam_ray_metal_world', 'apply_precision_bevel', 'create_3d_wire_frame',
        'compose_data_slices', 'draw_code_marquee_bars',
    ],
    'doc': 'Industrial metal studio (Is Camera Ray split), precision bevel, 3D reference wireframes, single-hue data slices & counter-scrolling code marquee bars',
}


def register():
    return PLUGIN
