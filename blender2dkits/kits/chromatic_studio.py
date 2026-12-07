# SPDX-License-Identifier: GPL-3.0-or-later
"""blender2dkits.kits.chromatic_studio -- High-key studio + single-axis chromatic dispersion + hard material clash.

Inspired by Spot Studio x Felipe Pantone (Prisma Scissura / Ultradynaism).
Split into independent Blender 3D sub-techniques (lazy ``bpy`` import) AND
pure-NumPy 2D finishing sub-techniques so each piece can be mixed freely:

Blender 3D sub-techniques:
- ``setup_highkey_caustic_studio``  : bright silver-white studio world, reflective floor & colored bounce lights
- ``create_single_axis_spectrum``   : horizontal full-spectrum (or custom-palette) emission band
- ``create_moire_diamond_bar``      : 45/-45 deg black-and-white Op-Art diamond lattice bar
- ``build_acetate_clash_materials`` : vivid solid / yellow acetate / frosted glass / zero-specular matte black
- ``create_acetate_slice_array``    : equidistant angled thin-sheet array (acetate stack)

Pure-NumPy 2D finishing sub-techniques (usable without bpy):
- ``apply_floor_caustic_wash``      : restrained multi-lobe chromatic floor reflection wash on bright pixels
- ``draw_precision_1px_punct``      : minimal 1px studio crosshair, 3-colour triangulation wire, arrow & frame bar
"""
import math
import numpy as np

from .analytical_grid import draw_line_aa, draw_filled_disc

__all__ = [
    'DEFAULT_SPECTRUM_STOPS',
    'setup_highkey_caustic_studio', 'create_single_axis_spectrum',
    'create_moire_diamond_bar', 'build_acetate_clash_materials',
    'create_acetate_slice_array',
    'apply_floor_caustic_wash', 'draw_precision_1px_punct',
    'PLUGIN', 'register',
]

# Black -> Electric Violet -> Crimson -> Chrome Yellow -> Pure White -> Cyan -> Cobalt -> Black
DEFAULT_SPECTRUM_STOPS = (
    (0.00, (0.003, 0.003, 0.005, 1.0)),
    (0.28, (0.003, 0.003, 0.005, 1.0)),
    (0.36, (0.34, 0.02, 0.86, 1.0)),
    (0.42, (0.98, 0.03, 0.14, 1.0)),
    (0.49, (1.00, 0.72, 0.01, 1.0)),
    (0.57, (0.98, 0.99, 1.00, 1.0)),
    (0.65, (0.03, 0.82, 0.98, 1.0)),
    (0.75, (0.02, 0.12, 0.90, 1.0)),
    (0.84, (0.004, 0.004, 0.006, 1.0)),
    (1.00, (0.004, 0.004, 0.006, 1.0)),
)


def _require_bpy():
    import bpy
    return bpy


# ---------------------------------------------------------
# Blender 3D sub-techniques
# ---------------------------------------------------------

def setup_highkey_caustic_studio(scene, *, bg_color=(0.78, 0.79, 0.82), floor_z: float = -1.65,
                                 floor_roughness: float = 0.36,
                                 bounce_lights=None):
    """Configure high-key silver-white studio world, reflective floor, softboxes & colored floor bounces."""
    bpy = _require_bpy()
    world = scene.world or bpy.data.worlds.new('k2d.highkey_world')
    scene.world = world
    world.use_nodes = True
    wn, wl = world.node_tree.nodes, world.node_tree.links
    wn.clear()
    w_out = wn.new('ShaderNodeOutputWorld')
    w_bg = wn.new('ShaderNodeBackground')
    w_bg.inputs['Color'].default_value = (*bg_color, 1.0)
    w_bg.inputs['Strength'].default_value = 0.92
    wl.new(w_bg.outputs['Background'], w_out.inputs['Surface'])

    # Reflective studio floor catching subtle chromatic bounce
    bpy.ops.mesh.primitive_plane_add(size=60.0, location=(0.0, 2.0, float(floor_z)))
    floor = bpy.context.active_object
    floor.name = 'k2d.highkey_floor'
    fmat = bpy.data.materials.new('k2d.highkey_floor_mat')
    fmat.use_nodes = True
    fn, fl = fmat.node_tree.nodes, fmat.node_tree.links
    fn.clear()
    fout = fn.new('ShaderNodeOutputMaterial')
    bsdf = fn.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = (bg_color[0] * 0.97, bg_color[1] * 0.97, bg_color[2] * 0.98, 1.0)
    bsdf.inputs['Roughness'].default_value = float(floor_roughness)
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.45
    fl.new(bsdf.outputs['BSDF'], fout.inputs['Surface'])
    floor.data.materials.append(fmat)

    def _area(name, loc, rot_deg, energy, size, col):
        ld = bpy.data.lights.new(name, type='AREA')
        ld.energy, ld.size, ld.color = float(energy), float(size), col
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lo)
        return lo

    lights = [
        _area('k2d.top_softbox', (0.0, -2.0, 8.5), (15, 0, 0), 550.0, 14.0, (1.0, 1.0, 1.0)),
        _area('k2d.front_fill', (-4.0, -9.0, 3.0), (75, 0, -25), 220.0, 10.0, (0.97, 0.98, 1.0)),
    ]
    if bounce_lights is None:
        bounce_lights = (
            ('k2d.bounce_violet', (-3.8, -0.5, 0.2), 30.0, 2.0, (0.45, 0.12, 1.0)),
            ('k2d.bounce_magenta', (-2.8, -0.5, 0.2), 42.0, 2.2, (1.0, 0.12, 0.55)),
            ('k2d.bounce_amber', (-1.1, -0.5, 0.2), 48.0, 2.2, (1.0, 0.72, 0.04)),
            ('k2d.bounce_cyan', (1.4, -0.5, 0.2), 52.0, 2.6, (0.04, 0.78, 1.0)),
        )
    for name, loc, energy, size, col in bounce_lights:
        lights.append(_area(name, loc, (95, 0, 0), energy, size, col))
    return {'world': world, 'floor': floor, 'lights': lights}


def create_single_axis_spectrum(name: str = 'k2d.spectrum_band', *, location=(-1.45, 0.35, 0.12),
                                width: float = 11.2, height: float = 0.46,
                                stops=DEFAULT_SPECTRUM_STOPS, strength: float = 1.25):
    """Create a horizontal single-axis high-saturation dispersion band (returns (obj, shift_socket))."""
    if len(stops) < 2:
        raise ValueError('stops must contain at least 2 (pos, rgba) entries')
    bpy = _require_bpy()
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (float(width), float(height), 1.0)
    obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)

    mat = bpy.data.materials.new(f'{name}_mat')
    mat.use_nodes = True
    ns, ls = mat.node_tree.nodes, mat.node_tree.links
    ns.clear()
    out = ns.new('ShaderNodeOutputMaterial')
    em = ns.new('ShaderNodeEmission')
    em.inputs['Strength'].default_value = float(strength)
    tc = ns.new('ShaderNodeTexCoord')
    sep = ns.new('ShaderNodeSeparateXYZ')
    ls.new(tc.outputs['Generated'], sep.inputs['Vector'])
    shift = ns.new('ShaderNodeMath')
    shift.operation = 'ADD'
    shift.inputs[1].default_value = 0.0
    ls.new(sep.outputs['X'], shift.inputs[0])

    ramp = ns.new('ShaderNodeValToRGB')
    cr = ramp.color_ramp
    cr.interpolation = 'LINEAR'
    cr.elements[0].position, cr.elements[0].color = stops[0]
    cr.elements[1].position, cr.elements[1].color = stops[-1]
    for pos, col in stops[1:-1]:
        e = cr.elements.new(float(pos))
        e.color = col
    ls.new(shift.outputs['Value'], ramp.inputs['Fac'])
    ls.new(ramp.outputs['Color'], em.inputs['Color'])
    ls.new(em.outputs['Emission'], out.inputs['Surface'])
    obj.data.materials.append(mat)
    return obj, shift.inputs[1]


def create_moire_diamond_bar(name: str = 'k2d.moire_bar', *, location=(-2.0, 0.25, -0.22),
                             width: float = 5.2, height: float = 0.24,
                             freq_x: float = 34.0, freq_y: float = 2.2, line_thresh: float = 0.44):
    """Create an Op-Art 45/-45 degree crisp black-ground white-diamond lattice strip."""
    bpy = _require_bpy()
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (float(width), float(height), 1.0)
    obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)

    mat = bpy.data.materials.new(f'{name}_mat')
    mat.use_nodes = True
    ns, ls = mat.node_tree.nodes, mat.node_tree.links
    ns.clear()
    out = ns.new('ShaderNodeOutputMaterial')
    em = ns.new('ShaderNodeEmission')
    tc = ns.new('ShaderNodeTexCoord')
    sep = ns.new('ShaderNodeSeparateXYZ')
    ls.new(tc.outputs['UV'], sep.inputs['Vector'])

    def _diag(sgn):
        mx = ns.new('ShaderNodeMath'); mx.operation = 'MULTIPLY'; mx.inputs[1].default_value = float(freq_x)
        ls.new(sep.outputs['X'], mx.inputs[0])
        my = ns.new('ShaderNodeMath'); my.operation = 'MULTIPLY'; my.inputs[1].default_value = float(freq_y) * sgn
        ls.new(sep.outputs['Y'], my.inputs[0])
        ad = ns.new('ShaderNodeMath'); ad.operation = 'ADD'
        ls.new(mx.outputs['Value'], ad.inputs[0]); ls.new(my.outputs['Value'], ad.inputs[1])
        fr = ns.new('ShaderNodeMath'); fr.operation = 'FRACT'
        ls.new(ad.outputs['Value'], fr.inputs[0])
        sb = ns.new('ShaderNodeMath'); sb.operation = 'SUBTRACT'; sb.inputs[1].default_value = 0.5
        ls.new(fr.outputs['Value'], sb.inputs[0])
        ab = ns.new('ShaderNodeMath'); ab.operation = 'ABSOLUTE'
        ls.new(sb.outputs['Value'], ab.inputs[0])
        gt = ns.new('ShaderNodeMath'); gt.operation = 'GREATER_THAN'; gt.inputs[1].default_value = float(line_thresh)
        ls.new(ab.outputs['Value'], gt.inputs[0])
        return gt.outputs['Value']

    dm = ns.new('ShaderNodeMath'); dm.operation = 'MAXIMUM'
    ls.new(_diag(1.0), dm.inputs[0]); ls.new(_diag(-1.0), dm.inputs[1])
    mix = ns.new('ShaderNodeMix'); mix.data_type = 'RGBA'
    mix.inputs[6].default_value = (0.008, 0.008, 0.010, 1.0)
    mix.inputs[7].default_value = (0.72, 0.75, 0.78, 1.0)
    ls.new(dm.outputs['Value'], mix.inputs[0])
    ls.new(mix.outputs[2], em.inputs['Color'])
    ls.new(em.outputs['Emission'], out.inputs['Surface'])
    obj.data.materials.append(mat)
    return obj


def build_acetate_clash_materials() -> dict:
    """Build the 4 contrasting high-key studio materials (solid / acetate / frosted / zero-spec black)."""
    bpy = _require_bpy()

    def _p(name, rgb, rough=0.22, metallic=0.0, alpha=1.0, spec=None):
        m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        m.use_nodes = True
        ns, ls = m.node_tree.nodes, m.node_tree.links
        ns.clear()
        out = ns.new('ShaderNodeOutputMaterial')
        bsdf = ns.new('ShaderNodeBsdfPrincipled')
        bsdf.inputs['Base Color'].default_value = (*rgb, 1.0)
        bsdf.inputs['Roughness'].default_value = float(rough)
        bsdf.inputs['Metallic'].default_value = float(metallic)
        if 'Alpha' in bsdf.inputs:
            bsdf.inputs['Alpha'].default_value = float(alpha)
        if spec is not None and 'Specular IOR Level' in bsdf.inputs:
            bsdf.inputs['Specular IOR Level'].default_value = float(spec)
        ls.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
        if alpha < 0.99 and hasattr(m, 'blend_method'):
            m.blend_method = 'BLEND'
        return m

    return {
        'red': _p('k2d.cs_red', (0.96, 0.04, 0.05), rough=0.28),
        'yellow_acetate': _p('k2d.cs_yellow', (1.00, 0.76, 0.02), rough=0.18),
        'frosted_white': _p('k2d.cs_frost_w', (0.94, 0.96, 0.98), rough=0.25, alpha=0.82),
        'frosted_cyan': _p('k2d.cs_frost_c', (0.68, 0.95, 0.99), rough=0.16, alpha=0.72),
        'cyan': _p('k2d.cs_cyan', (0.02, 0.72, 0.96), rough=0.20),
        'cobalt': _p('k2d.cs_cobalt', (0.015, 0.16, 0.62), rough=0.22),
        'matte_black': _p('k2d.cs_black', (0.002, 0.002, 0.003), rough=0.92, spec=0.02),
        'dark_steel': _p('k2d.cs_steel', (0.14, 0.15, 0.18), rough=0.14, metallic=0.95),
    }


def create_acetate_slice_array(count: int = 7, *, origin=(-2.60, -0.82, -0.26),
                               step=(0.13, 0.09, 0.03), scale=(0.045, 0.56, 0.76),
                               rot_deg=(8, -12, -38), material=None) -> list:
    """Create an equidistant angled thin-sheet array inspired by layered colored acetate."""
    if count < 1:
        raise ValueError('count must be >= 1')
    bpy = _require_bpy()
    objs = []
    for i in range(count):
        loc = (origin[0] + i * step[0], origin[1] + i * step[1], origin[2] + i * step[2])
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        sl = bpy.context.active_object
        sl.name = f'k2d.acetate_slice_{i:02d}'
        sl.scale = scale
        sl.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        if material is not None:
            sl.data.materials.append(material)
        objs.append(sl)
    return objs


# ---------------------------------------------------------
# Pure-NumPy 2D finishing sub-techniques (no bpy required)
# ---------------------------------------------------------

def apply_floor_caustic_wash(frame_rgb, *, shift_px: float = 0.0, strength: float = 1.0) -> np.ndarray:
    """Blend restrained multi-lobe prismatic floor reflections onto bright studio pixels (uint8 RGB)."""
    arr = np.asarray(frame_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError('expected HxWx3 RGB array')
    f32 = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.clip(arr.astype(np.float32), 0.0, 1.0)
    H, W = f32.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx + float(shift_px)) / float(W)
    ny = yy / float(H)
    vy = np.exp(-((ny - 0.78) ** 2) / 0.048)

    lobes = (
        (0.22, 0.018, (0.85, 0.45, 0.95), 0.14),
        (0.36, 0.016, (1.00, 0.75, 0.20), 0.14),
        (0.56, 0.022, (0.15, 0.85, 1.00), 0.13),
        (0.70, 0.020, (0.25, 0.45, 0.98), 0.11),
    )
    wash_rgb = np.zeros((H, W, 3), dtype=np.float32)
    wash_w = np.zeros((H, W, 1), dtype=np.float32)
    for cx, var, col, gain in lobes:
        w = (np.exp(-((nx - cx) ** 2) / var) * vy * (gain * float(strength)))[..., None]
        wash_rgb += w * np.array(col, dtype=np.float32)
        wash_w += w

    bright_mask = np.clip((f32.min(axis=2) - 0.55) / 0.35, 0.0, 1.0)[..., None]
    eff_w = np.clip(wash_w * bright_mask, 0.0, 0.35)
    target = wash_rgb / np.maximum(wash_w, 1e-6)
    out = np.clip(f32 * (1.0 - eff_w) + target * eff_w, 0.0, 1.0)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8) if arr.dtype == np.uint8 else out


def draw_precision_1px_punct(frame_rgb, *, crosshair_xy=(1585, 632), arm: int = 24,
                             tri_points=((795, 385), (875, 398), (798, 412), (882, 468)),
                             arrow_xy=(1375, 626), arrow_len: int = 75,
                             white_bar_rect=(420, 675, 725, 686)) -> np.ndarray:
    """Draw minimal 1px studio crosshair, 3-colour triangulation wire, arrow & white frame bar."""
    arr = np.asarray(frame_rgb)
    is_u8 = arr.dtype == np.uint8
    canvas = arr.astype(np.float32) / 255.0 if is_u8 else arr.astype(np.float32).copy()

    if tri_points is not None and len(tri_points) == 4:
        p0, p1, p2, p3 = tri_points
        draw_line_aa(canvas, p0, p1, (22, 130, 215), width=2)
        draw_line_aa(canvas, p2, p1, (24, 175, 118), width=2)
        draw_line_aa(canvas, p1, p3, (215, 38, 42), width=2)
        for pt, col in ((p0, (22, 130, 215)), (p1, (24, 150, 200)), (p2, (24, 175, 118))):
            draw_filled_disc(canvas, pt[0], pt[1], 3.5, col)

    if crosshair_xy is not None:
        cx, cy = crosshair_xy
        draw_line_aa(canvas, (cx - arm, cy), (cx + arm, cy), (65, 70, 78), width=1)
        draw_line_aa(canvas, (cx, cy - arm), (cx, cy + arm), (65, 70, 78), width=1)

    if arrow_xy is not None:
        ax, ay = arrow_xy
        draw_line_aa(canvas, (ax, ay), (ax + arrow_len, ay), (25, 28, 34), width=2)
        draw_line_aa(canvas, (ax + arrow_len - 8, ay - 4), (ax + arrow_len + 2, ay), (25, 28, 34), width=2)
        draw_line_aa(canvas, (ax + arrow_len - 8, ay + 4), (ax + arrow_len + 2, ay), (25, 28, 34), width=2)

    if white_bar_rect is not None:
        x0, y0, x1, y1 = white_bar_rect
        for a, b in (((x0, y0), (x1, y0)), ((x0, y1), (x1, y1)), ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))):
            draw_line_aa(canvas, a, b, (245, 247, 250), width=1)

    return np.clip(np.rint(canvas * 255.0), 0, 255).astype(np.uint8) if is_u8 else canvas


PLUGIN = {
    'id': 'chromatic_studio',
    'version': '1.0.0',
    'min_toolkit': '0.1.0',
    'effects': [],
    'layers': [
        'setup_highkey_caustic_studio', 'create_single_axis_spectrum', 'create_moire_diamond_bar',
        'create_acetate_slice_array', 'apply_floor_caustic_wash', 'draw_precision_1px_punct',
    ],
    'doc': 'High-key studio lighting, single-axis chromatic dispersion band, Op-Art diamond bar, layered acetate clash materials & 1px graphic punctuation',
}


def register():
    return PLUGIN
