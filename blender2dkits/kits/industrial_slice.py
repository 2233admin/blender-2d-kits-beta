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

from ._mono_font import build_ascii_atlas, draw_text_mono

__all__ = [
    'SliceSpec', 'SLICE_MODES',
    'setup_cam_ray_metal_world', 'apply_precision_bevel', 'create_3d_wire_frame',
    'apply_cobalt_data_slice', 'compose_data_slices', 'draw_code_marquee_bars',
    'PLUGIN', 'register',
]

SLICE_MODES = ('ascii_blue', 'scan_blue', 'solid_cobalt')
_GLYPH_ATLAS = build_ascii_atlas(" .:x+*#X01@%WM")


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


def _require_bpy():
    import bpy
    return bpy


# ---------------------------------------------------------
# Blender 3D sub-techniques
# ---------------------------------------------------------

def setup_cam_ray_metal_world(scene, *, cam_grey=(0.115, 0.120, 0.128),
                              strip_strength: float = 2.4, strip_pos: float = 0.68):
    """Split World shading via ``Light Path -> Is Camera Ray``.

    The camera sees a calm neutral industrial grey backdrop while metallic
    surfaces reflect a sharp high-contrast white studio strip light.
    """
    bpy = _require_bpy()
    world = scene.world or bpy.data.worlds.new('k2d.industrial_metal_world')
    scene.world = world
    world.use_nodes = True
    wn, wl = world.node_tree.nodes, world.node_tree.links
    wn.clear()

    w_out = wn.new('ShaderNodeOutputWorld')
    w_mix = wn.new('ShaderNodeMixShader')
    w_lp = wn.new('ShaderNodeLightPath')

    w_cam = wn.new('ShaderNodeBackground')
    w_cam.inputs['Color'].default_value = (*cam_grey, 1.0)
    w_cam.inputs['Strength'].default_value = 1.0

    w_ref = wn.new('ShaderNodeBackground')
    tc = wn.new('ShaderNodeTexCoord')
    sep = wn.new('ShaderNodeSeparateXYZ')
    wl.new(tc.outputs['Generated'], sep.inputs['Vector'])
    ramp = wn.new('ShaderNodeValToRGB')
    cr = ramp.color_ramp
    cr.elements[0].position, cr.elements[0].color = 0.0, (0.02, 0.022, 0.026, 1.0)
    cr.elements[1].position, cr.elements[1].color = 0.45, (0.12, 0.125, 0.135, 1.0)
    e_hi = cr.elements.new(float(strip_pos))
    e_hi.color = (1.0, 1.0, 1.0, 1.0)
    e_top = cr.elements.new(min(0.98, float(strip_pos) + 0.18))
    e_top.color = (0.10, 0.105, 0.115, 1.0)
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
                         color=(0.72, 0.75, 0.80), strength: float = 0.75) -> list:
    """Create a 3D spatial reference wireframe rectangle sharing real 3D camera perspective."""
    bpy = _require_bpy()
    mat = bpy.data.materials.get('k2d.guide_hairline') or bpy.data.materials.new('k2d.guide_hairline')
    mat.use_nodes = True
    ns, ls = mat.node_tree.nodes, mat.node_tree.links
    ns.clear()
    out = ns.new('ShaderNodeOutputMaterial')
    em = ns.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = (*color, 1.0)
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
                            accent_rgb=(0.14, 0.17, 0.94), flash: float = 0.0) -> np.ndarray:
    """Transform an RGB crop into a single-hue high-contrast technical data slice (float32 [0,1])."""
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

    acc = np.asarray(accent_rgb, dtype=np.float32)
    if acc.max() > 1.0:
        acc = acc / 255.0
    deep = acc * np.array([0.36, 0.41, 0.66], dtype=np.float32)
    ice = np.array([0.94, 0.96, 1.00], dtype=np.float32)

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
        out = out * (1.0 - fl * 0.80) + 0.96 * (fl * 0.80)
    return out.astype(np.float32)


def compose_data_slices(frame_rgb, slices, *, accent_rgb=(0.14, 0.17, 0.94)) -> np.ndarray:
    """Composite a list of ``SliceSpec`` boxes with 1px white border and top micro-tag (uint8 RGB)."""
    arr = np.asarray(frame_rgb)
    is_u8 = arr.dtype == np.uint8
    base = arr.astype(np.float32) / 255.0 if is_u8 else np.clip(arr.astype(np.float32), 0.0, 1.0)
    out = base.copy()
    H, W = out.shape[:2]
    border = np.array([232 / 255.0, 236 / 255.0, 248 / 255.0], dtype=np.float32)

    for s in slices:
        x0 = max(0, int(s.x))
        y0 = max(0, int(s.y))
        x1 = min(W, int(s.x + s.w))
        y1 = min(H, int(s.y + s.h))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        out[y0:y1, x0:x1] = apply_cobalt_data_slice(base[y0:y1, x0:x1], mode=s.mode, accent_rgb=accent_rgb, flash=s.flash)
        out[y0, x0:x1] = border
        out[y1 - 1, x0:x1] = border
        out[y0:y1, x0] = border
        out[y0:y1, x1 - 1] = border
        if (x1 - x0) >= 60 and y0 >= 11:
            draw_text_mono(out, x0 + 2, y0 - 10, f"{s.tag} // {x1 - x0}X{y1 - y0}", (208, 212, 222), scale=1)

    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8) if is_u8 else out


def draw_code_marquee_bars(frame_rgb, text: str, *, bar_h: int = 34, scroll_px: int = 0,
                           scale: int = 2) -> np.ndarray:
    """Draw counter-scrolling dark technical code-execution marquee bars at top and bottom edges."""
    arr = np.asarray(frame_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError('expected HxWx3 RGB array')
    is_u8 = arr.dtype == np.uint8
    out = arr.astype(np.float32) / 255.0 if is_u8 else arr.astype(np.float32).copy()
    H, W = out.shape[:2]
    bh = max(12, min(int(bar_h), H // 4))

    out[:bh, :] = (38 / 255.0, 40 / 255.0, 44 / 255.0)
    out[H - bh:, :] = (34 / 255.0, 36 / 255.0, 40 / 255.0)
    out[bh, :] = (96 / 255.0, 100 / 255.0, 108 / 255.0)
    out[H - bh - 1, :] = (96 / 255.0, 100 / 255.0, 108 / 255.0)

    unit = str(text) or ' / CLARITY / PART_04 / >>> '
    period = max(1, len(unit) * 6 * int(scale))
    reps = (W // period) + 4
    full = unit * reps
    off = int(scroll_px) % period
    ty_top = max(2, (bh - 7 * int(scale)) // 2)
    ty_bot = H - bh + ty_top

    draw_text_mono(out, -off, ty_top, full, (216, 220, 228), scale=int(scale))
    draw_text_mono(out, off - period, ty_bot, full, (204, 208, 216), scale=int(scale))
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
