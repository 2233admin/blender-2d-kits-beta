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

from ._layer_out import BLEND_MODES, OUTPUTS, blend_rgb, check_output, paint_to_layer
from .analytical_grid import draw_line_aa, draw_filled_disc

__all__ = [
    'DEFAULT_SPECTRUM_STOPS', 'DEFAULT_ACETATE_PALETTES', 'DEFAULT_CAUSTIC_LOBES',
    'setup_highkey_caustic_studio', 'create_single_axis_spectrum',
    'create_moire_diamond_bar', 'build_acetate_clash_materials',
    'create_acetate_slice_array',
    'apply_floor_caustic_wash', 'draw_precision_1px_punct',
    'PUNCT_REFERENCE_FRAME', 'PUNCT_REFERENCE_LAYOUT', 'BLEND_MODES', 'OUTPUTS',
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

DEFAULT_ACETATE_PALETTES = {
    'red': {'name': 'k2d.cs_red', 'color': (0.96, 0.04, 0.05), 'rough': 0.28},
    'yellow_acetate': {'name': 'k2d.cs_yellow', 'color': (1.00, 0.76, 0.02), 'rough': 0.18},
    'frosted_white': {'name': 'k2d.cs_frost_w', 'color': (0.94, 0.96, 0.98), 'rough': 0.25, 'alpha': 0.82},
    'frosted_cyan': {'name': 'k2d.cs_frost_c', 'color': (0.68, 0.95, 0.99), 'rough': 0.16, 'alpha': 0.72},
    'cyan': {'name': 'k2d.cs_cyan', 'color': (0.02, 0.72, 0.96), 'rough': 0.20},
    'cobalt': {'name': 'k2d.cs_cobalt', 'color': (0.015, 0.16, 0.62), 'rough': 0.22},
    'matte_black': {'name': 'k2d.cs_black', 'color': (0.002, 0.002, 0.003), 'rough': 0.92, 'spec': 0.02},
    'dark_steel': {'name': 'k2d.cs_steel', 'color': (0.14, 0.15, 0.18), 'rough': 0.14, 'metallic': 0.95},
}

DEFAULT_CAUSTIC_LOBES = (
    (0.22, 0.018, (0.85, 0.45, 0.95), 0.14),
    (0.36, 0.016, (1.00, 0.75, 0.20), 0.14),
    (0.56, 0.022, (0.15, 0.85, 1.00), 0.13),
    (0.70, 0.020, (0.25, 0.45, 0.98), 0.11),
)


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
            return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32) / 255.0
        except ValueError as exc:
            raise ValueError(f'invalid hex color {color!r}') from exc

    arr = np.asarray(color, dtype=np.float32).reshape(-1)
    if arr.size == 4:
        arr = arr[:3]
    elif arr.size != 3:
        raise ValueError(f'expected RGB 3-tuple or hex string, got {color!r}')
    if float(arr.max()) > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _parse_rgba(color, default_alpha: float = 1.0) -> tuple:
    """Parse hex or RGB/RGBA tuple (0..1 or 0..255) into a 4-tuple of Python floats in [0, 1]."""
    if isinstance(color, str):
        s = color.strip().lstrip('#')
        alpha = float(default_alpha)
        if len(s) == 8:
            alpha = int(s[6:8], 16) / 255.0
        rgb = _parse_rgb(color)
        return (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(np.clip(alpha, 0.0, 1.0)))

    arr = np.asarray(color, dtype=np.float32).reshape(-1)
    if arr.size == 4:
        scale = 255.0 if float(arr.max()) > 1.0 else 1.0
        arr = np.clip(arr / scale, 0.0, 1.0)
        return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))
    rgb = _parse_rgb(color)
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(np.clip(default_alpha, 0.0, 1.0)))


def _require_bpy():
    import bpy
    return bpy


# ---------------------------------------------------------
# Blender 3D sub-techniques
# ---------------------------------------------------------

def setup_highkey_caustic_studio(scene, *, bg_color=(0.78, 0.79, 0.82), floor_z: float = -1.65,
                                 floor_roughness: float = 0.36,
                                 bounce_lights=None, bg_strength: float = 0.92,
                                 floor_color=None, softbox_energy: float = 550.0,
                                 fill_energy: float = 220.0, replace_world: bool = True,
                                 add_floor: bool = True, floor_size: float = 60.0,
                                 add_lights: bool = True):
    """Configure high-key studio world, reflective floor, softboxes & customizable floor bounce lights.

    Side effects on the scene: it builds a flat-colour World (``bg_color`` x ``bg_strength``); with ``add_floor=True`` it
    adds a ``floor_size`` metre (default 60 m) reflective plane at ``floor_z``; with ``add_lights=True`` it adds a top
    softbox and a front fill; and it adds the ``bounce_lights`` (default violet / magenta / amber / cyan floor bounces,
    pass ``()`` for none, or your own ``(name, loc, energy, size, color)`` tuples to match the picture's palette).

    ``replace_world=True`` (default) REBUILDS the scene's current World: the node tree of ``scene.world`` is cleared
    (everything you built there is lost) and replaced.  ``replace_world=False`` leaves the current World datablock
    untouched, builds the flat world in a new World datablock and assigns that to the scene (``scene.world = old_world``
    goes back; the previous world's name is stored in ``world['k2d_previous_world']``).
    Returns ``{'world', 'floor' (None without a floor), 'lights'}``.
    """
    bpy = _require_bpy()
    bg = tuple(float(v) for v in _parse_rgb(bg_color))
    fl_col = (
        tuple(float(v) for v in _parse_rgb(floor_color))
        if floor_color is not None
        else (bg[0] * 0.97, bg[1] * 0.97, bg[2] * 0.98)
    )
    prev = scene.world
    if replace_world:
        world = prev or bpy.data.worlds.new('k2d.highkey_world')
    else:
        world = bpy.data.worlds.new('k2d.highkey_world')
        if prev is not None:
            world['k2d_previous_world'] = prev.name
    scene.world = world
    world.use_nodes = True
    wn, wl = world.node_tree.nodes, world.node_tree.links
    wn.clear()
    w_out = wn.new('ShaderNodeOutputWorld')
    w_bg = wn.new('ShaderNodeBackground')
    w_bg.inputs['Color'].default_value = (*bg, 1.0)
    w_bg.inputs['Strength'].default_value = float(bg_strength)
    wl.new(w_bg.outputs['Background'], w_out.inputs['Surface'])

    # Reflective studio floor catching subtle chromatic bounce
    floor = None
    if add_floor:
        bpy.ops.mesh.primitive_plane_add(size=float(floor_size), location=(0.0, 2.0, float(floor_z)))
        floor = bpy.context.active_object
        floor.name = 'k2d.highkey_floor'
        fmat = bpy.data.materials.new('k2d.highkey_floor_mat')
        fmat.use_nodes = True
        fn, fl = fmat.node_tree.nodes, fmat.node_tree.links
        fn.clear()
        fout = fn.new('ShaderNodeOutputMaterial')
        bsdf = fn.new('ShaderNodeBsdfPrincipled')
        bsdf.inputs['Base Color'].default_value = (*fl_col, 1.0)
        bsdf.inputs['Roughness'].default_value = float(floor_roughness)
        if 'Specular IOR Level' in bsdf.inputs:
            bsdf.inputs['Specular IOR Level'].default_value = 0.45
        fl.new(bsdf.outputs['BSDF'], fout.inputs['Surface'])
        floor.data.materials.append(fmat)

    def _area(name, loc, rot_deg, energy, size, col):
        ld = bpy.data.lights.new(name, type='AREA')
        ld.energy, ld.size = float(energy), float(size)
        ld.color = tuple(float(v) for v in _parse_rgb(col))
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lo)
        return lo

    lights = []
    if add_lights:
        lights.append(_area('k2d.top_softbox', (0.0, -2.0, 8.5), (15, 0, 0), softbox_energy, 14.0, (1.0, 1.0, 1.0)))
        lights.append(_area('k2d.front_fill', (-4.0, -9.0, 3.0), (75, 0, -25), fill_energy, 10.0, (0.97, 0.98, 1.0)))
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
                                stops=None, strength: float = 1.25,
                                rotation_deg=(90.0, 0.0, 0.0), interpolation: str = 'LINEAR'):
    """Create a horizontal single-axis dispersion band (returns (obj, shift_socket)).

    ``stops`` accepts ``(pos, color)`` pairs where ``color`` can be ``#RRGGBB``,
    0..1/0..255 RGB, or RGBA. Pass ``stops=None`` for ``DEFAULT_SPECTRUM_STOPS``.
    """
    eff_stops = DEFAULT_SPECTRUM_STOPS if stops is None else tuple(stops)
    if len(eff_stops) < 2:
        raise ValueError('stops must contain at least 2 (pos, color) entries')
    norm_stops = [(float(pos), _parse_rgba(col)) for pos, col in eff_stops]
    bpy = _require_bpy()
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (float(width), float(height), 1.0)
    obj.rotation_euler = tuple(math.radians(a) for a in rotation_deg)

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
    cr.interpolation = str(interpolation)
    cr.elements[0].position, cr.elements[0].color = norm_stops[0]
    cr.elements[1].position, cr.elements[1].color = norm_stops[-1]
    for pos, col in norm_stops[1:-1]:
        e = cr.elements.new(pos)
        e.color = col
    ls.new(shift.outputs['Value'], ramp.inputs['Fac'])
    ls.new(ramp.outputs['Color'], em.inputs['Color'])
    ls.new(em.outputs['Emission'], out.inputs['Surface'])
    obj.data.materials.append(mat)
    return obj, shift.inputs[1]


def create_moire_diamond_bar(name: str = 'k2d.moire_bar', *, location=(-2.0, 0.25, -0.22),
                             width: float = 5.2, height: float = 0.24,
                             freq_x: float = 34.0, freq_y: float = 2.2, line_thresh: float = 0.44,
                             bg_color=(0.008, 0.008, 0.010), line_color=(0.72, 0.75, 0.78),
                             strength: float = 1.0):
    """Create an Op-Art 45/-45 degree crisp diamond lattice strip with customizable colors & emission."""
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
    mix.inputs[6].default_value = _parse_rgba(bg_color)
    mix.inputs[7].default_value = _parse_rgba(line_color)
    ls.new(dm.outputs['Value'], mix.inputs[0])
    ls.new(mix.outputs[2], em.inputs['Color'])
    ls.new(em.outputs['Emission'], out.inputs['Surface'])
    obj.data.materials.append(mat)
    return obj


def build_acetate_clash_materials(palettes=None, *, include_defaults: bool = True,
                                  prefix: str = 'k2d.cs_') -> dict:
    """Build contrasting high-key studio materials with optional custom palette overrides.

    ``palettes`` may be ``None`` (returns the 8 calibrated default materials) or a ``dict``
    mapping material keys to either a color (``#RRGGBB`` / RGB tuple) or a spec dict
    ``{'color': ..., 'rough': 0.22, 'metallic': 0.0, 'alpha': 1.0, 'spec': None}``.
    When ``include_defaults=True`` (default), custom entries override or extend the defaults.
    """
    bpy = _require_bpy()

    def _p(name, rgb, rough=0.22, metallic=0.0, alpha=1.0, spec=None):
        m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        m.use_nodes = True
        ns, ls = m.node_tree.nodes, m.node_tree.links
        ns.clear()
        out = ns.new('ShaderNodeOutputMaterial')
        bsdf = ns.new('ShaderNodeBsdfPrincipled')
        col = tuple(float(v) for v in _parse_rgb(rgb))
        bsdf.inputs['Base Color'].default_value = (*col, 1.0)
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

    specs = {}
    if include_defaults or palettes is None:
        for k, v in DEFAULT_ACETATE_PALETTES.items():
            specs[k] = dict(v)

    if palettes is not None:
        for k, entry in palettes.items():
            base = dict(specs.get(k, {}))
            if isinstance(entry, dict):
                merged = dict(base)
                merged.update(entry)
                if 'rgb' in entry and 'color' not in entry:
                    merged['color'] = entry['rgb']
                if 'roughness' in entry and 'rough' not in entry:
                    merged['rough'] = entry['roughness']
                specs[k] = merged
            else:
                base['color'] = entry
                specs[k] = base

    out_mats = {}
    for k, s in specs.items():
        if 'color' not in s:
            raise ValueError(f'palette entry {k!r} must specify color')
        default_mat_name = s.get('name') if prefix == 'k2d.cs_' else None
        mat_name = default_mat_name or f'{prefix}{k}'
        out_mats[k] = _p(
            mat_name,
            s['color'],
            rough=s.get('rough', 0.22),
            metallic=s.get('metallic', 0.0),
            alpha=s.get('alpha', 1.0),
            spec=s.get('spec', None),
        )
    return out_mats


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

def _is_single_color(val) -> bool:
    if isinstance(val, str):
        return True
    if isinstance(val, np.ndarray):
        return val.ndim == 1 and val.size in (3, 4)
    if isinstance(val, (tuple, list)) and len(val) in (3, 4):
        return all(isinstance(v, (int, float, np.number)) for v in val)
    return False


def apply_floor_caustic_wash(frame_rgb, *, shift_px: float = 0.0, strength: float = 1.0,
                             tint=None, lobes=None, y_center: float = 0.78,
                             y_spread: float = 0.048, bright_thresh: float = 0.55,
                             max_opacity: float = 0.35, blend_mode: str = 'normal',
                             output: str = 'frame') -> np.ndarray:
    """Blend restrained multi-lobe floor caustic reflections onto bright studio pixels.

    Pass ``tint`` (a single ``#RRGGBB``/RGB color or sequence of colors) or custom ``lobes``
    ``[(cx, var, color, gain), ...]`` to replace the default 4-lobe rainbow palette (violet / amber / cyan / blue: choose
    colours that sit with the floor and the picture's main hue).  ``blend_mode`` (``BLEND_MODES``) blends the wash colour
    onto the picture instead of replacing it (``'multiply'`` tints, ``'screen'`` / ``'add'`` glow); the wash strength per
    pixel is still capped by ``max_opacity`` and the brightness mask.

    ``output='frame'`` (default) returns the washed frame; ``'layer'`` returns only the wash as straight-alpha RGBA (uint8
    for a uint8 input, else float32; alpha = wash strength, always normal blend) for ``core.image_layer(name, array=layer,
    blend=...)``; ``'mask'`` returns the wash strength as float32 HxW.
    """
    output = check_output(output)
    if blend_mode not in BLEND_MODES:
        raise ValueError(f'unknown blend_mode {blend_mode!r}; expected one of {BLEND_MODES}')
    arr = np.asarray(frame_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError('expected HxWx3 RGB array')
    f32 = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else np.clip(arr.astype(np.float32), 0.0, 1.0)
    H, W = f32.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx + float(shift_px)) / float(W)
    ny = yy / float(H)
    vy = np.exp(-((ny - float(y_center)) ** 2) / max(float(y_spread), 1e-6))

    if lobes is not None:
        active_lobes = [(float(cx), float(var), _parse_rgb(col), float(gain)) for cx, var, col, gain in lobes]
    elif tint is not None:
        if _is_single_color(tint):
            t_col = _parse_rgb(tint)
            active_lobes = [(cx, var, t_col, gain) for cx, var, _, gain in DEFAULT_CAUSTIC_LOBES]
        else:
            cols = [_parse_rgb(c) for c in tint]
            if not cols:
                raise ValueError('tint sequence must be nonempty')
            if len(cols) == len(DEFAULT_CAUSTIC_LOBES):
                active_lobes = [(cx, var, c, gain) for (cx, var, _, gain), c in zip(DEFAULT_CAUSTIC_LOBES, cols)]
            else:
                xs = np.linspace(0.22, 0.70, len(cols)) if len(cols) > 1 else [0.46]
                active_lobes = [(float(x), 0.020, c, 0.13) for x, c in zip(xs, cols)]
    else:
        active_lobes = DEFAULT_CAUSTIC_LOBES

    wash_rgb = np.zeros((H, W, 3), dtype=np.float32)
    wash_w = np.zeros((H, W, 1), dtype=np.float32)
    for cx, var, col, gain in active_lobes:
        w = (np.exp(-((nx - cx) ** 2) / max(float(var), 1e-6)) * vy * (gain * float(strength)))[..., None]
        wash_rgb += w * np.asarray(col, dtype=np.float32)
        wash_w += w

    bright_mask = np.clip((f32.min(axis=2) - float(bright_thresh)) / 0.35, 0.0, 1.0)[..., None]
    eff_w = np.clip(wash_w * bright_mask, 0.0, float(np.clip(max_opacity, 0.0, 1.0)))
    target = wash_rgb / np.maximum(wash_w, 1e-6)
    if output == 'mask':
        return eff_w[..., 0].astype(np.float32)
    if output == 'layer':
        rgba = np.concatenate([np.clip(target, 0.0, 1.0), eff_w], axis=2).astype(np.float32)
        return np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8) if arr.dtype == np.uint8 else rgba
    out = np.clip(f32 * (1.0 - eff_w) + blend_rgb(f32, target, blend_mode) * eff_w, 0.0, 1.0)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8) if arr.dtype == np.uint8 else out


PUNCT_REFERENCE_FRAME = (1920, 816)
# The geometry the punctuation was first drawn with: ABSOLUTE pixels on a 1920x816 reference frame.  Kept as an explicit
# example (`draw_precision_1px_punct(frame, **PUNCT_REFERENCE_LAYOUT)` reproduces the original on that frame size); on any
# other frame size it lands wherever those pixels happen to be, so do not use it as a default for your own frame.
PUNCT_REFERENCE_LAYOUT = {
    'crosshair_xy': (1585, 632), 'arm': 24,
    'tri_points': ((795, 385), (875, 398), (798, 412), (882, 468)),
    'arrow_xy': (1375, 626), 'arrow_len': 75,
    'white_bar_rect': (420, 675, 725, 686),
}
_AUTO = 'auto'   # "use the ratio default layout scaled to this frame"
_PX_ARM, _PX_ARROW = 24, 75


def _px_scale(scale, W: int, H: int) -> float:
    """``scale``: a positive number, or ``'auto'`` = ``max(W, H) / 1920`` (the reference width the sizes were tuned at)."""
    if isinstance(scale, str):
        if scale.strip().lower() != 'auto':
            raise ValueError(f"scale must be a positive number or 'auto' (got {scale!r})")
        return max(float(W), float(H), 1.0) / 1920.0
    val = float(scale)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"scale must be a positive number or 'auto' (got {scale!r})")
    return val


def draw_precision_1px_punct(frame_rgb, *, crosshair_xy=_AUTO, arm=None,
                             tri_points=_AUTO, arrow_xy=_AUTO, arrow_len=None,
                             white_bar_rect=_AUTO, units: str = 'px', scale=1.0,
                             color=None, alpha: float = 1.0,
                             tri_colors=None, crosshair_color=None,
                             arrow_color=None, bar_color=None,
                             output: str = 'frame') -> np.ndarray:
    """Draw minimal 1px studio crosshair, triangulation wire, arrow & frame bar.

    Geometry: leave ``crosshair_xy`` / ``tri_points`` / ``arrow_xy`` / ``white_bar_rect`` out to get a default layout that
    is stored as FRACTIONS of the frame (``PUNCT_REFERENCE_LAYOUT`` divided by the 1920x816 reference frame), so it lands
    in the same relative place on any frame size.  Pass your own points in pixels (default ``units='px'``) or as fractions
    (``units='ratio'``, 0..1 of width / height); pass ``None`` to skip an element.  ``arm`` / ``arrow_len`` default to
    24 / 75 px and ``scale`` multiplies every length and line width / dot size (``'auto'`` = ``max(W, H) / 1920``).
    The old absolute-pixel layout is ``PUNCT_REFERENCE_LAYOUT`` (valid only for a 1920x816 frame).

    Colours: ``color`` (one colour for everything) or per element ``tri_colors`` (3 colours), ``crosshair_color``,
    ``arrow_color``, ``bar_color``, each ``#RRGGBB`` or RGB 0..1 / 0..255; the defaults are a blue / green / red triangle,
    grey crosshair, near-black arrow and near-white bar, so pass colours that read on your picture.  ``alpha`` in [0, 1]
    blends the whole mark layer with the frame.

    ``output='frame'`` (default) returns the frame with the marks baked in (same dtype); ``'layer'`` returns just the marks
    as straight-alpha RGBA (uint8 for a uint8 input, else float32) for ``core.image_layer(name, array=layer, blend=...)``;
    ``'mask'`` returns the alpha as float32 HxW.  Only the size of ``frame_rgb`` is used then.
    """
    arr = np.asarray(frame_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError('expected HxWx3 RGB array')
    if units not in ('px', 'ratio'):
        raise ValueError("units must be 'px' or 'ratio'")
    output = check_output(output)
    is_u8 = arr.dtype == np.uint8
    canvas0 = arr.astype(np.float32) / 255.0 if is_u8 else arr.astype(np.float32).copy()
    H, W = canvas0.shape[:2]
    eff_alpha = float(np.clip(alpha, 0.0, 1.0))
    if eff_alpha <= 0.0 and output == 'frame':
        return np.clip(np.rint(canvas0 * 255.0), 0, 255).astype(np.uint8) if is_u8 else canvas0

    s = _px_scale(scale, W, H)
    rw, rh = PUNCT_REFERENCE_FRAME

    def _is_auto(v):
        return isinstance(v, str) and v.strip().lower() == _AUTO

    def _pt(p, default_px=None):
        if _is_auto(p):
            return (round(default_px[0] / rw * W), round(default_px[1] / rh * H))
        if units == 'ratio':
            return (round(float(p[0]) * W), round(float(p[1]) * H))
        return (p[0], p[1])

    def _len(v, default):
        return (float(default) if v is None else float(v)) * s

    d = PUNCT_REFERENCE_LAYOUT
    cross = None if crosshair_xy is None else _pt(crosshair_xy, d['crosshair_xy'])
    arrow = None if arrow_xy is None else _pt(arrow_xy, d['arrow_xy'])
    tris = None
    if tri_points is not None:
        tris = [_pt(_AUTO, p) for p in d['tri_points']] if _is_auto(tri_points) else [_pt(p) for p in tri_points]
    bar = None
    if white_bar_rect is not None:
        if _is_auto(white_bar_rect):
            x0, y0, x1, y1 = d['white_bar_rect']
            bar = (round(x0 / rw * W), round(y0 / rh * H), round(x1 / rw * W), round(y1 / rh * H))
        elif units == 'ratio':
            x0, y0, x1, y1 = white_bar_rect
            bar = (round(x0 * W), round(y0 * H), round(x1 * W), round(y1 * H))
        else:
            bar = tuple(white_bar_rect)
    arm_px = int(round(_len(arm, _PX_ARM)))
    alen_px = int(round(_len(arrow_len, _PX_ARROW)))
    w1 = max(1, int(round(1 * s)))
    w2 = max(1, int(round(2 * s)))
    head = max(1, int(round(8 * s)))
    head_h = max(1, int(round(4 * s)))
    head_t = max(1, int(round(2 * s)))
    dot_r = 3.5 * s
    base_col = _parse_rgb(color) if color is not None else None

    def _paint(canvas):
        target = canvas if eff_alpha >= 0.9999 else canvas.copy()
        if tris is not None and len(tris) == 4:
            p0, p1, p2, p3 = tris
            if tri_colors is not None:
                if len(tri_colors) != 3:
                    raise ValueError('tri_colors must contain 3 colors')
                tc0, tc1, tc2 = (_parse_rgb(c) for c in tri_colors)
                disc_mid = (tc0 + tc1) * 0.5
            elif base_col is not None:
                tc0 = tc1 = tc2 = disc_mid = base_col
            else:
                tc0 = (22, 130, 215)
                tc1 = (24, 175, 118)
                tc2 = (215, 38, 42)
                disc_mid = (24, 150, 200)
            draw_line_aa(target, p0, p1, tc0, width=w2)
            draw_line_aa(target, p2, p1, tc1, width=w2)
            draw_line_aa(target, p1, p3, tc2, width=w2)
            for pt, col in ((p0, tc0), (p1, disc_mid), (p2, tc1)):
                draw_filled_disc(target, pt[0], pt[1], dot_r, col)

        if cross is not None:
            cx, cy = cross
            ch_col = _parse_rgb(crosshair_color) if crosshair_color is not None else (base_col if base_col is not None else (65, 70, 78))
            draw_line_aa(target, (cx - arm_px, cy), (cx + arm_px, cy), ch_col, width=w1)
            draw_line_aa(target, (cx, cy - arm_px), (cx, cy + arm_px), ch_col, width=w1)

        if arrow is not None:
            ax, ay = arrow
            ar_col = _parse_rgb(arrow_color) if arrow_color is not None else (base_col if base_col is not None else (25, 28, 34))
            draw_line_aa(target, (ax, ay), (ax + alen_px, ay), ar_col, width=w2)
            draw_line_aa(target, (ax + alen_px - head, ay - head_h), (ax + alen_px + head_t, ay), ar_col, width=w2)
            draw_line_aa(target, (ax + alen_px - head, ay + head_h), (ax + alen_px + head_t, ay), ar_col, width=w2)

        if bar is not None:
            x0, y0, x1, y1 = bar
            br_col = _parse_rgb(bar_color) if bar_color is not None else (base_col if base_col is not None else (245, 247, 250))
            for a, b in (((x0, y0), (x1, y0)), ((x0, y1), (x1, y1)), ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))):
                draw_line_aa(target, a, b, br_col, width=w1)

        if eff_alpha < 0.9999:
            return np.clip(canvas * (1.0 - eff_alpha) + target * eff_alpha, 0.0, 1.0)
        return target

    if output != 'frame':
        return paint_to_layer(_paint, H, W, output, as_u8=is_u8)
    out = _paint(canvas0)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8) if is_u8 else out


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
