# SPDX-License-Identifier: GPL-3.0-or-later
"""blender2dkits.kits.reion - Internationalist × Acid Editorial motion kit.

Dual-mode (warm archive paper light mode, RGB-hollowed mosh impact mode, and lifted-charcoal
CRT dark mode) editorial layout + procedural astronomical plates + staggered motion choreography.

Built on ``blender2dkits.layout``, ``blender2dkits.shape``, ``blender2dkits.text``, ``blender2dkits.anim``,
``blender2dkits.comp``, and the ``plugins`` contract so saved scenes reload automatically.

The colours, paper plate, effect layers and wording below are the defaults of ONE source design (warm grey paper, slate
ink, cosmology labels). Every builder takes ``palette=`` (merged over ``REION_LIGHT``; ``derive_palette`` builds one from
a background and an ink colour) and the sequence can leave the paper out, switch each full-frame effect off or confine it
to chosen groups, so a different picture keeps its own colours. See ``docs/kits_reion.md``.
"""
from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path

import numpy as np

from .. import anim, comp, core, fx, layout, mask, plugins, shape, text

PLUGIN = {
    'id': 'reion',
    'version': '0.1.0',
    'min_toolkit': '0.1.0',
    'effects': [],
    'layers': [
        'acid_star_layer',
        'petal_cross_layer',
        'nebula_plate_layer',
        'editorial_chapter_card',
        'perspective_code_wall',
        'cv_callout_cluster',
        'telemetry_perimeter',
        'reion_motion_sequence',
    ],
    'doc': 'Internationalist modular grid and acid-editorial cosmology motion kit (light, mosh, and dark CRT modes).',
}

__all__ = [
    'PLUGIN',
    'DISSOLVE_FRAMES',
    'MATRIX_STEP_FRAMES',
    'HOLD_FRAMES',
    'REION_LIGHT',
    'REION_DARK',
    'REION_MOSH',
    'DEFAULT_CODE_LINES',
    'DEFAULT_CALLOUTS',
    'DEFAULT_TERMINAL_TEXT',
    'derive_palette',
    'default_star_specs',
    'default_petal_specs',
    'resolve_reion_fonts',
    'mosh_effects',
    'dark_effects',
    'acid_star_layer',
    'petal_cross_layer',
    'nebula_plate_layer',
    'editorial_chapter_card',
    'perspective_code_wall',
    'cv_callout_cluster',
    'telemetry_perimeter',
    'ionization_flash',
    'ionization_transition',
    'reion_motion_sequence',
]

# ---------------------------------------------------------------- tokens & timing constants

DISSOLVE_FRAMES = 13        # ~0.43s @ 30fps linear cross-dissolve / fade
MATRIX_STEP_FRAMES = 8      # stepped 3x3 matrix reveal interval
HOLD_FRAMES = 45            # 1.5s editorial beat hold

REION_LIGHT = {
    'paper': '#ECECE9',         # warm gallery paper base (RGB 236, 236, 233)
    'glow': '#F1F1F1',          # soft halo behind primary title
    'ink': '#1F242F',           # cool deep slate-ink (not dead #000000)
    'difference_ink': '#EFEFEC',
    'watermark': '#DDDDDD',     # low-contrast chapter watermark
    'grid': '#AEAEAB',          # hairline grid line (faded leftwards)
    'grid_muted': '#D5D5D3',
    'code_ink': '#20242F',
    'nebula_core': '#332F2F',
    'nebula_mid': '#959392',
    'petal_light': '#E0DEDC',
}

# 'scanline_period', 'scanline_depth' and 'grain_intensity' are the defaults of ``dark_effects``. 'paper', 'ink' and
# 'grid' are NOT read by any function: they only record what the source design looks like after ``dark_effects`` (use
# them when you build a dark shot by hand, e.g. the incoming shot of ``ionization_transition``).
REION_DARK = {
    'paper': '#2F2F2F',         # lifted charcoal film-plate base
    'ink': '#FFFFFF',           # crisp pure white HUD / display ink
    'grid': '#9A9EA4',
    'scanline_period': 6.0,     # 6 px vertical CRT scanline pitch
    'scanline_depth': 0.24,     # +-6 luma modulation
    'grain_intensity': 0.85,
}

# Defaults of ``mosh_effects`` / ``ionization_*``. The warm-amber (#DDA976 / #F97219) and cool-cyan (#77A0C6 / #056DEE)
# dispersion colours are fixed inside the ``photomosh`` node group and cannot be changed from here: ``chroma_shift``
# only sets how far apart they are (and ``intensity`` / ``mix`` how strong).
REION_MOSH = {
    'intensity': 1.0,
    'chroma_shift': 13.0,
    'glass_translucent': 0.72,
    'relief': 1.2,
    'wobble': 4.0,
    'scan_shear': 4.5,
    'smear': 0.60,
    'ghost_mix': 0.32,
}

DEFAULT_CODE_LINES = (
    'OMEGA_B = 0.048',
    'Y_P = 0.24',
    '',
    'def z_to_scale_factor(z):',
    '    return 1.0 / (1.0 + z)',
    '',
    'def hubble_parameter(z):',
    '    Omega_m = 0.3',
    '    Omega_L = 0.7',
    '    return H0 * sqrt(Omega_m * (1 + z)**3 + Omega_L)',
    '',
    'def clumping_factor(z):',
    '    C0 = 1.0',
    '    growth_scale = 0.3',
    '    return C0 + (1.0 - exp(-growth_scale * (10.0 - z)))',
    '',
    'def ionizing_emissivity(z, z_mid=8.0, width=1.8):',
    '    arg = (z - z_mid) / width',
    '    return peak_emissivity * exp(-0.5 * arg * arg)',
    '',
    'def dxdt(x, z):',
    '    Hz = hubble_parameter(z)',
    '    emissivity = ionizing_emissivity(z)',
    '    recomb_rate = alpha_B * clumping_factor(z)',
    '    return emissivity - recomb_rate * x',
    '',
    'def integrate_ionization(z_start=15.0, z_end=5.5):',
    '    z, x, history = z_start, 1e-4, []',
    '    while z > z_end:',
    '        k1 = dxdt(x, z)',
    '        x = max(0.0, min(1.0, x + dz * k1))',
    '        history.append((z, x))',
    '        z += dz',
    '    return history',
    '',
    'def sample_bubble_distribution(num_bubbles=200):',
    '    bubbles = []',
    '    for _ in range(num_bubbles):',
    '        R = 10.0 ** gauss(mu=0.0, sigma=0.6)',
    '        bubbles.append({"R": R, "x": random()})',
    '    return sorted(bubbles, key=lambda b: b["R"])',
)

DEFAULT_CALLOUTS = (
    {'rect': (0.696, 0.298, 0.055, 0.026), 'label': 'Active', 'corner': 'top-right'},
    {'rect': (0.648, 0.340, 0.026, 0.042), 'label': 'Ionized', 'corner': 'top-right'},
    {'rect': (0.768, 0.340, 0.058, 0.092), 'label': 'No Solid\nBoundary Found', 'corner': 'bottom-right'},
    {'rect': (0.520, 0.530, 0.022, 0.032), 'label': 'Unstable', 'corner': 'bottom-left'},
    {'rect': (0.578, 0.618, 0.058, 0.030), 'label': 'DATA Incomplete\nEstimation Applied', 'corner': 'bottom-left'},
    {'rect': (0.628, 0.662, 0.022, 0.032), 'label': 'Structure:\nDIFFUSE', 'corner': 'bottom-right'},
    {'rect': (0.774, 0.536, 0.048, 0.042), 'label': 'Transient*', 'corner': 'bottom-left'},
    {'rect': (0.728, 0.654, 0.068, 0.088), 'label': 'Feature\nConfidence: 0.87', 'corner': 'bottom-right'},
    {'rect': (0.646, 0.772, 0.018, 0.026), 'label': 'Signal-to-Noise:\nAcceptable', 'corner': 'bottom-left'},
)

DEFAULT_TERMINAL_TEXT = '> System initializing...OK\n> Awaiting input_'


def _hex_rgb(c):
    c = core.rgba(c)
    return [max(0.0, min(1.0, float(v))) for v in c[:3]]


def _hex_of(rgb):
    return '#' + ''.join(f'{int(round(max(0.0, min(1.0, v)) * 255.0)):02X}' for v in rgb)


def _mix_hex(a, b, t):
    """Colour ``t`` of the way from ``a`` to ``b`` in sRGB code values (what the source palette's tones were picked in)."""
    ra, rb = _hex_rgb(a), _hex_rgb(b)
    return _hex_of([x + (y - x) * t for x, y in zip(ra, rb)])


def derive_palette(paper, ink, *, overrides=None):
    """Build a ``palette=`` dict (every ``REION_LIGHT`` key) from a background colour and an ink colour.

    Tones sit at the same distances between ``paper`` and ``ink`` as in the source design (``derive_palette('#ECECE9',
    '#1F242F')`` is ``REION_LIGHT`` within a few code values): grid hairlines 30 % toward ink, watermark 7 %, nebula
    core near ink, nebula mid 47 %, glow / difference ink brighter than paper. ``overrides`` replaces single keys
    afterwards. Colours are anything ``core.rgba`` takes ('#RRGGBB', (r, g, b), ...).
    """
    p = {
        'paper': _hex_of(_hex_rgb(paper)),
        'ink': _hex_of(_hex_rgb(ink)),
        'code_ink': _hex_of(_hex_rgb(ink)),
        'grid': _mix_hex(paper, ink, 0.30),
        'grid_muted': _mix_hex(paper, ink, 0.11),
        'watermark': _mix_hex(paper, ink, 0.07),
        'petal_light': _mix_hex(paper, ink, 0.06),
        'nebula_core': _mix_hex(paper, ink, 0.93),
        'nebula_mid': _mix_hex(paper, ink, 0.47),
        'glow': _mix_hex(paper, '#FFFFFF', 0.30),
        'difference_ink': _mix_hex(paper, '#FFFFFF', 0.20),
    }
    p.update(overrides or {})
    return p


# ---------------------------------------------------------------- font probing (no bundled fonts)

# Display fonts the project does not use (Windows / macOS defaults and the whole Song / Kai / Fangsong families):
# a font whose file name contains one of these is never picked by ``resolve_reion_fonts``.
_LEGACY_DISPLAY_BLOCKS = (
    'msyh', 'yahei', 'msjh', 'simhei', 'deng', 'stsong', 'stzhongsong', 'stkaiti', 'stfangso',
    'stxinwei', 'stxingka', 'stxihei', 'sthupo', 'stliti', 'stcaiyun', 'stheit', 'stzhongs', 'huawen',
    'simsun', 'nsimsun', 'songti', 'simkai', 'kaiti', 'fangsong', 'simfang', 'mingliu',
    # decorative calligraphy faces: legible but never a display title (方正舒体 / 姚体, 隶书, 华文行楷 ...)
    'fzstk', 'fzshuti', 'fzytk', 'fzyaoti', 'simli', 'lisu', 'xingkai', 'xingshu', 'caiyun', 'hupo',
    'notoserifsc', 'notoserifcjk', 'notoserifhk', 'notoserifjp', 'notoserifkr', 'notoserifthai',
    'sourcehanserif', 'sourcehanserifsc', 'sourcehanserifcn',
)

# First usable file wins. 'editorial' sets the Chinese title, so it lists CJK-capable fonts first (no Song / Kai
# styles); Latin-only serifs follow for hosts without any, and Chinese text then needs ``cn_font=``.
_FONT_CANDIDATES = {
    'editorial': (
        'OPlusSans3-Bold.ttf', 'OPlusSans3-Medium.ttf', 'NotoSansSC-VF.ttf', 'NotoSansSC-Bold.otf',
        'PTSerif.ttc', 'Georgia Bold.ttf', 'Georgia.ttf',
        'Times New Roman Bold.ttf', 'timesbd.ttf', 'DejaVuSerif-Bold.ttf',
    ),
    'acid': (
        'Didot.ttc', 'Bodoni 72.ttc', 'Bodoni 72 Smallcaps Book.ttf',
        'PTSerif.ttc', 'Georgia.ttf', 'Times New Roman.ttf', 'times.ttf',
        'DejaVuSerif.ttf',
    ),
    'mono': (
        'IBMPlexMono-Regular.ttf', 'IBMPlexMono-SemiBold.ttf', 'IBM Plex Mono',
        'SFNSMono.ttf', 'Menlo.ttc', 'PTMono.ttc', 'CascadiaMono.ttf',
        'consola.ttf', 'Courier New.ttf', 'cour.ttf', 'DejaVuSansMono.ttf',
    ),
}


def _is_blocked_legacy_font(spec):
    low = Path(str(spec)).name.lower().replace(' ', '').replace('-', '').replace('_', '')
    return any(tok in low for tok in _LEGACY_DISPLAY_BLOCKS)


def _first_available_font(specs):
    for spec in specs:
        if not spec:
            continue
        try:
            info = text.resolve_font(spec)
        except FileNotFoundError:
            continue
        if not _is_blocked_legacy_font(info['path']):
            return spec
    return None


# Glyphs a role needs from a fallback font: the Chinese title role must show Chinese, the others Latin text and digits.
_ROLE_GLYPHS = {'editorial': '中文再', 'acid': 'Aa0', 'mono': 'Aa0'}
_FALLBACK_SKIP = ('italic', 'oblique', 'symbol', 'dingbat', 'emoji', 'wing', 'webding', 'marlett')


def _font_has_glyphs(path, chars):
    """True when the font file (first face of a .ttc) maps every character in ``chars`` to a glyph (cmap format 4 / 12)."""
    import struct
    try:
        with open(path, 'rb') as f:
            head = f.read(16)
            base = struct.unpack('>I', head[12:16])[0] if head[:4] == b'ttcf' else 0
            f.seek(base)
            d = f.read(12)
            n = struct.unpack('>H', d[4:6])[0]
            cmap_off = None
            for i in range(n):
                rec = f.read(16)
                if rec[:4] == b'cmap':
                    cmap_off = struct.unpack('>I', rec[8:12])[0]
                    break
            if cmap_off is None:
                return False
            f.seek(cmap_off)
            hdr = f.read(4)
            nsub = struct.unpack('>H', hdr[2:4])[0]
            subs = [struct.unpack('>HHI', f.read(8)) for _ in range(nsub)]

            def lookup(off, cp):
                f.seek(cmap_off + off)
                fmt = struct.unpack('>H', f.read(2))[0]
                if fmt == 4:
                    f.seek(cmap_off + off + 6)
                    segx2 = struct.unpack('>H', f.read(2))[0]
                    seg = segx2 // 2
                    f.seek(cmap_off + off + 14)
                    blob = f.read(segx2 * 4 + 2)
                    ends = struct.unpack('>%dH' % seg, blob[:segx2])
                    starts = struct.unpack('>%dH' % seg, blob[segx2 + 2:segx2 * 2 + 2])
                    deltas = struct.unpack('>%dH' % seg, blob[segx2 * 2 + 2:segx2 * 3 + 2])
                    ro_base = cmap_off + off + 14 + segx2 * 3 + 2
                    ros = struct.unpack('>%dH' % seg, blob[segx2 * 3 + 2:segx2 * 4 + 2])
                    for k in range(seg):
                        if cp <= ends[k]:
                            if cp < starts[k]:
                                return False
                            if ros[k] == 0:
                                return ((cp + deltas[k]) & 0xFFFF) != 0
                            f.seek(ro_base + 2 * k + ros[k] + 2 * (cp - starts[k]))
                            g = struct.unpack('>H', f.read(2))[0]
                            return g != 0 and ((g + deltas[k]) & 0xFFFF) != 0
                    return False
                if fmt == 12:
                    f.seek(cmap_off + off + 12)
                    ng = struct.unpack('>I', f.read(4))[0]
                    for _ in range(ng):
                        a, b, g = struct.unpack('>III', f.read(12))
                        if a <= cp <= b:
                            return True
                    return False
                return None

            usable = [off for pid, eid, off in subs if (pid, eid) in ((3, 1), (3, 10), (0, 3), (0, 4), (0, 0), (0, 1), (0, 2))]
            for ch in chars:
                ok = False
                for off in usable:
                    r = lookup(off, ord(ch))
                    if r:
                        ok = True
                        break
                if not ok:
                    return False
            return True
    except (OSError, struct.error):
        return False


# Tried before the alphabetical scan, in order: plain sans faces that read well as a title (file-name tokens).
_FALLBACK_PREFER = {
    'editorial': ('pingfang', 'notosanssc', 'notosanscjk', 'sourcehansans', 'harmonyos_sans_sc', 'harmonyossans',
                  'misans', 'opposans', 'oplussans', 'alibabapuhuiti', 'alimamafangyuanti'),
    'acid': (), 'mono': (),
}


def _fallback_font(role):
    """A font that is not blocked and has the role's glyphs: first a preferred sans (``_FALLBACK_PREFER``), then the
    first such file in the font folders in alphabetical order. None when there is none."""
    need = _ROLE_GLYPHS[role]
    files = []
    for d in text._font_dirs():
        try:
            files += [os.path.join(d, n) for n in sorted(os.listdir(d))]
        except OSError:
            continue
    norm = lambda p: os.path.basename(p).lower().replace(' ', '').replace('-', '').replace('_', '')
    for tok in _FALLBACK_PREFER.get(role, ()):
        t = tok.replace('_', '')
        for path in files:
            low = path.lower()
            if (t in norm(path) and low.endswith(('.ttf', '.otf', '.ttc')) and not _is_blocked_legacy_font(path)
                    and not any(b in low for b in _FALLBACK_SKIP) and _font_has_glyphs(path, need)):
                return path.replace('\\', '/')
    for d in text._font_dirs():
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for n in names:
            low = n.lower()
            if not low.endswith(('.ttf', '.otf', '.ttc')) or _is_blocked_legacy_font(n) or any(b in low for b in _FALLBACK_SKIP):
                continue
            path = os.path.join(d, n)
            if _font_has_glyphs(path, need):
                return path.replace('\\', '/')
    return None



def resolve_reion_fonts(editorial_font=None, acid_font=None, mono_font=None, *, strict_fonts=False):
    """Resolve non-bundled font specs for ``('editorial', 'acid', 'mono')`` roles.

    An explicit font (alias, file name or path) is used as given when it exists (a warning is issued when it is one of the
    blocked display fonts, ``_LEGACY_DISPLAY_BLOCKS``: YaHei, SimHei, DengXian, all Song / Kai / Fangsong and ST* families).
    Otherwise the first installed font of the role's candidate list that is not blocked is used. If no candidate is installed, the first
    font file in the font folders that is not blocked and has the role's glyphs (Chinese for ``editorial``, Latin and digits
    for the others) is used and a ``RuntimeWarning`` names it. Only when there is no such font either is the role ``None``
    (its text is left out, the code wall draws proxy bars) with a warning listing what was tried; with ``strict_fonts=True``
    nothing falls back and ``FileNotFoundError`` is raised instead. Set ``BLENDER2DKITS_FONT_DIRS`` or pass the font to fix it.
    """
    out = {}
    overrides = {'editorial': editorial_font, 'acid': acid_font, 'mono': mono_font}
    missing = []
    for role, cands in _FONT_CANDIDATES.items():
        ov = overrides[role]
        picked = None
        if ov:
            try:
                info = text.resolve_font(ov)
                picked = ov
                if _is_blocked_legacy_font(info['path']):
                    warnings.warn(f'reion: {role} font {ov!r} is a blocked display font (YaHei / SimHei / DengXian / '
                                  f'Song / Kai / Fangsong / ST*); choose another', RuntimeWarning, stacklevel=3)
            except FileNotFoundError:
                if strict_fonts:
                    raise
                warnings.warn(f'reion: {role} font {ov!r} was not found; trying the default candidates',
                              RuntimeWarning, stacklevel=3)
        if picked is None:
            picked = _first_available_font(cands)
        if picked is None and not strict_fonts:
            picked = _fallback_font(role)
            if picked is not None:
                warnings.warn(f'reion: none of the default {role} fonts is installed; using {picked!r} (first non-blocked font '
                              f'with the needed glyphs). Pass the font you want (editorial_font= / acid_font= / mono_font=, '
                              f'or cn_font= / en_font= / mono_font= on a layer) or set BLENDER2DKITS_FONT_DIRS.',
                              RuntimeWarning, stacklevel=3)
        if picked is None:
            missing.append(role)
        out[role] = picked
    if missing:
        msg = ('reion: no usable font for role(s) ' + ', '.join(missing) + ' (tried ' +
               '; '.join(f'{r}: ' + ', '.join(_FONT_CANDIDATES[r][:4]) + ', ...' for r in missing) +
               f'; searched {text._font_dirs()}). Text of these roles is left out. Pass the font (editorial_font= / acid_font= '
               '/ mono_font=, or cn_font= / en_font= / mono_font= on a layer) or set BLENDER2DKITS_FONT_DIRS.')
        if strict_fonts:
            raise FileNotFoundError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
    return out


def _pick_engine(engine='auto'):
    if engine in ('raster', 'native'):
        return engine
    if engine != 'auto':
        raise ValueError(f"engine must be 'auto', 'raster', or 'native' (got {engine!r})")
    return 'raster' if not text.missing_requirements(fonts=(), raster=True) else 'native'


def _text_block(name, content, font, size_px, x, y, color, z, engine, align='left',
                anchor='baseline-left', tracking=0.0, line_height=None, blend='normal',
                opacity=1.0, collection=None):
    return text.text_layer(
        name, content, font=font, size_px=size_px, x=x, y=y, color=color,
        tracking=tracking, line_height=line_height, align=align, engine=engine,
        z=z, opacity=opacity, blend=blend, anchor=anchor, collection=collection,
    )


def _record_source(obj, kind, params):
    payload = {'kit': 'reion', 'kind': kind, 'params': params}
    obj['k2d_source'] = json.dumps(payload, ensure_ascii=False)
    return obj


# ---------------------------------------------------------------- effect stacks

def mosh_effects(*, intensity=None, chroma_shift=None, glass_translucent=None,
                 relief=None, wobble=None, scan_shear=None, smear=None,
                 ghost_mix=None, seed=1, evolution=0.0, mix=1.0):
    """Build the optical-glass refraction + wide prism + smear stack using ``fx.photomosh``."""
    m = REION_MOSH
    return [
        fx.photomosh(
            intensity=m['intensity'] if intensity is None else float(intensity),
            chroma_shift=m['chroma_shift'] if chroma_shift is None else float(chroma_shift),
            glass_translucent=m['glass_translucent'] if glass_translucent is None else float(glass_translucent),
            relief=m['relief'] if relief is None else float(relief),
            wobble=m['wobble'] if wobble is None else float(wobble),
            scan_shear=m['scan_shear'] if scan_shear is None else float(scan_shear),
            smear=m['smear'] if smear is None else float(smear),
            ghost_mix=m['ghost_mix'] if ghost_mix is None else float(ghost_mix),
            seed=float(seed),
            evolution=float(evolution),
            mix=float(mix),
        ),
    ]


_DARK_LEVELS = dict(in_black=0.0, in_white=0.92, gamma=1.06, out_black=0.11, out_white=1.0)
_DARK_GRAIN = dict(size=1.0, softness=0.0, saturation=0.0, shadows=1.0, midtones=0.9, highlights=0.4, animated=1)


def dark_effects(*, period_px=None, depth=None, grain_intensity=None, seed=7, invert='rgb',
                 levels=None, grain=None, scanlines=None):
    """Build the dark-mode CRT stack: invert -> levels (lifted blacks) -> 6 px scanlines -> grain.

    As an adjustment layer or a group effect it changes EVERY pixel under it, not only the paper.
    ``invert``: ``'rgb'`` (default) inverts each channel, so a coloured picture turns into its complement colours (blue
    sky becomes orange); ``'luma'`` inverts brightness but keeps hue (``invert`` + a 180 degree ``hue_rotate``), so
    colours stay recognisable; ``None`` skips the inversion (the rest still darkens: pass ``levels`` to taste).
    ``levels`` / ``grain`` / ``scanlines``: dicts merged over the defaults (``in_black=0, in_white=0.92, gamma=1.06,
    out_black=0.11, out_white=1`` for ``fx.levels``; ``size, softness, saturation, shadows, midtones, highlights, animated``
    for ``fx.film_grain``; ``angle, phase, waveform, mix`` for ``fx.scanlines``). ``grain_intensity=0`` or
    ``depth=0`` turns grain / scanlines into no-ops.
    """
    d = REION_DARK
    if invert not in ('rgb', 'luma', None):
        raise ValueError(f"invert must be 'rgb', 'luma' or None (got {invert!r})")
    out = []
    if invert in ('rgb', 'luma'):
        out.append(fx.invert(amount=1.0))
    if invert == 'luma':
        out.append(fx.hue_rotate(angle=180.0))
    lv = dict(_DARK_LEVELS)
    lv.update(levels or {})
    out.append(fx.levels(**lv))
    scan = dict(
        period_px=d['scanline_period'] if period_px is None else float(period_px),
        depth=d['scanline_depth'] if depth is None else float(depth),
        angle=0.0, phase=0.0, waveform='sine', mix=1.0,
    )
    scan.update(scanlines or {})
    out.append(fx.scanlines(**scan))
    gr = dict(_DARK_GRAIN, seed=int(seed),
              intensity=d['grain_intensity'] if grain_intensity is None else float(grain_intensity))
    gr.update(grain or {})
    out.append(fx.film_grain(**gr))
    return out


# ---------------------------------------------------------------- ionization flash & transition choreography

def _resolve_flash_handles(target, effects, *, z=None, parent=None, name=None, show_range=None):
    """Attach ``effects`` to ``target`` or create a scoped adjustment layer and return new handles."""
    if target is None:
        import bpy
        sc = bpy.context.scene
        if z is None:
            objs = [o for o in sc.objects if 'k2d_z' in o]
            z = max((float(o['k2d_z']) for o in objs), default=0.0) + 10.0
        adj = comp.adjustment_layer(
            name or 'ionization_flash_adj', z=float(z), opacity=1.0,
            effects=effects, parent=parent,
        )
        if show_range is not None:
            core.show(adj, [show_range])
        return fx.of(adj)[-len(effects):]
    fx.add(target, effects)
    return fx.of(target)[-len(effects):]


def ionization_flash(target, frame, *, duration=9, peak_intensity=1.35,
                     chroma_shift=13.0, glass_translucent=0.78, relief=1.2,
                     wobble=4.2, scan_shear=5.0, smear=0.60, ghost_mix=0.32,
                     invert_peak=False, seed=3, evolution_step=150.0,
                     z=None, parent=None, name=None, curve_in='ease-in-out', curve_out='ease-out'):
    """Trigger a translucent-glass flash burst on any layer, group, or full scene.

    Uses ``fx.photomosh`` as the primary +50% extended translucent refraction & wide-prism dwell
    across ``[frame, frame + duration)``. When ``invert_peak`` is set, layers a tight 1-2 frame
    ``fx.ionization`` strobe spike at peak while the remaining frames showcase translucent glass
    dispersion. Outside the burst, ``mix`` hard-cuts to ``0.0`` (pixel-identical to source).
    ``curve_in`` eases the attack keys, ``curve_out`` the decay toward the sustain (any curve name ``h.key`` takes,
    e.g. ``'ease-out-expo'``); the frame positions are ``frame`` and ``duration``.
    """
    f0 = int(frame)
    dur = max(3, int(duration))
    f_end = f0 + dur
    peak = max(0.0, min(4.0, float(peak_intensity)))
    inv_val = 1.0 if invert_peak is True else (0.0 if not invert_peak else max(0.0, min(1.0, float(invert_peak))))

    pm_eff = fx.photomosh(
        intensity=0.0,
        chroma_shift=float(chroma_shift),
        glass_translucent=float(glass_translucent),
        relief=float(relief),
        wobble=float(wobble),
        scan_shear=float(scan_shear),
        smear=float(smear),
        ghost_mix=float(ghost_mix),
        seed=float(seed),
        evolution=0.0,
        mix=0.0,
    )
    effs = [pm_eff]
    if inv_val > 0.0:
        effs.append(fx.ionization(
            intensity=0.0,
            chroma_shift=float(chroma_shift) * 0.85,
            hollow=0.0,
            relief=float(relief),
            wobble=float(wobble) * 1.15,
            scan_shear=float(scan_shear) * 1.2,
            smear=float(smear),
            flash_invert=0.0,
            seed=float(seed) + 0.71,
            evolution=0.0,
            mix=0.0,
        ))
    handles = _resolve_flash_handles(
        target, effs, z=z, parent=parent,
        name=name or f'ionization_flash_{f0}',
        show_range=(f0, f_end - 1) if target is None else None,
    )
    h_pm = handles[0]
    f_peak = f0 + 1 if dur >= 4 else f0
    f_sustain = min(f_end - 1, f0 + max(2, int(round(dur * 0.6))))

    if f0 > 1:
        h_pm.key('mix', 0.0, f0 - 1)
        h_pm.key('intensity', 0.0, f0 - 1)
        h_pm.key('glass_translucent', float(glass_translucent), f0 - 1)
        h_pm.key('evolution', 0.0, f0 - 1)

    h_pm.key('mix', 1.0, f0)
    h_pm.key('intensity', round(peak * 0.92, 4), f0, curve=curve_in)
    h_pm.key('glass_translucent', float(glass_translucent), f0, curve=curve_in)
    h_pm.key('evolution', 0.0, f0, curve='linear')
    if f_sustain > f0:
        h_pm.key('intensity', round(peak * 0.72, 4), f_sustain, curve=curve_out)
        h_pm.key('glass_translucent', min(1.0, float(glass_translucent) * 1.08), f_sustain, curve=curve_out)
        h_pm.key('evolution', float(evolution_step) * 0.65, f_sustain, curve='linear')
    h_pm.key('mix', 0.0, f_end)
    h_pm.key('intensity', 0.0, f_end)
    h_pm.key('evolution', float(evolution_step), f_end)

    if inv_val > 0.0:
        h_ion = handles[1]
        inv_off = min(f_peak + (2 if dur >= 10 else 1), f_end)
        if f0 > 1:
            h_ion.key('mix', 0.0, f0 - 1)
            h_ion.key('intensity', 0.0, f0 - 1)
            h_ion.key('flash_invert', 0.0, f0 - 1)
        h_ion.key('mix', 0.0, f0)
        h_ion.key('mix', 1.0, f_peak)
        h_ion.key('intensity', peak, f_peak)
        h_ion.key('flash_invert', inv_val, f_peak)
        h_ion.key('evolution', float(evolution_step) * 0.35, f_peak)
        h_ion.key('mix', 0.0, inv_off)
        h_ion.key('intensity', 0.0, inv_off)
        h_ion.key('flash_invert', 0.0, inv_off)

    return h_pm


def ionization_transition(scene_a, scene_b, frame, *, duration=15, cut_at=0.45,
                          peak_intensity=1.40, chroma_shift=13.5, glass_translucent=0.78,
                          incoming_glass=None, relief=1.25, wobble=4.5, scan_shear=5.5,
                          smear=0.62, ghost_mix=0.35, invert_peak=True, seed=7,
                          evolution_step=180.0, clip_visibility=True, curve_in='ease-in', curve_out='ease-out'):
    """Translucent-glass + flash-cut transition between ``scene_a`` and ``scene_b``.

    Spends the majority of ``duration`` (default 15 frames, +50% over 10) in smooth translucent
    ``fx.photomosh`` refraction & wide rainbow dispersion across outgoing and incoming shots, while
    constraining the ``fx.ionization`` ``flash_invert`` peak strictly to 1-2 cut-boundary frames.
    ``curve_in`` eases the outgoing shot's build-up, ``curve_out`` the incoming shot's decay.
    """
    import bpy
    sc = bpy.context.scene
    f0 = int(frame)
    dur = max(6, int(duration))
    f_end = f0 + dur
    f_cut = f0 + max(2, min(dur - 2, int(round(dur * float(cut_at)))))
    peak = max(0.0, min(4.0, float(peak_intensity)))
    inv_val = 1.0 if invert_peak is True else (0.0 if not invert_peak else max(0.0, min(1.0, float(invert_peak))))
    glass_a = float(glass_translucent)
    glass_b = glass_a if incoming_glass is None else float(incoming_glass)

    if clip_visibility:
        if f_cut - 1 >= sc.frame_start:
            core.visible(scene_a, sc.frame_start, f_cut - 1, scene=sc, children='intersect')
        core.visible(scene_b, f_cut, max(sc.frame_end, f_end), scene=sc, children='intersect')

    def _pm(s_off, gl_val):
        return fx.photomosh(
            intensity=0.0, chroma_shift=float(chroma_shift), glass_translucent=float(gl_val),
            relief=float(relief), wobble=float(wobble), scan_shear=float(scan_shear),
            smear=float(smear), ghost_mix=float(ghost_mix),
            seed=float(seed) + s_off, evolution=0.0, mix=0.0,
        )

    def _ion(s_off):
        return fx.ionization(
            intensity=0.0, chroma_shift=float(chroma_shift) * 0.85, hollow=0.0,
            relief=float(relief), wobble=float(wobble) * 1.15, scan_shear=float(scan_shear) * 1.2,
            smear=float(smear), flash_invert=0.0, seed=float(seed) + s_off,
            evolution=0.0, mix=0.0,
        )

    eff_a = [_pm(0.0, glass_a)] + ([_ion(0.41)] if inv_val > 0.0 else [])
    fx.add(scene_a, eff_a)
    h_a = fx.of(scene_a)[-len(eff_a)]
    if f0 > 1:
        h_a.key('mix', 0.0, f0 - 1)
        h_a.key('intensity', 0.0, f0 - 1)
        h_a.key('evolution', 0.0, f0 - 1)
    h_a.key('mix', 1.0, f0)
    h_a.key('intensity', round(peak * 0.65, 4), f0, curve=curve_in)
    h_a.key('evolution', 0.0, f0, curve='linear')
    if f_cut - 1 > f0:
        h_a.key('intensity', round(peak * 0.95, 4), f_cut - 1)
        h_a.key('evolution', float(evolution_step) * 0.42, f_cut - 1)
    h_a.key('mix', 0.0, f_cut)
    h_a.key('intensity', 0.0, f_cut)

    if inv_val > 0.0:
        h_a_ion = fx.of(scene_a)[-1]
        if f0 > 1:
            h_a_ion.key('mix', 0.0, f0 - 1)
        h_a_ion.key('mix', 0.0, f0)
        h_a_ion.key('mix', 1.0, f_cut - 1)
        h_a_ion.key('intensity', peak, f_cut - 1)
        h_a_ion.key('flash_invert', inv_val, f_cut - 1)
        h_a_ion.key('evolution', float(evolution_step) * 0.45, f_cut - 1)
        h_a_ion.key('mix', 0.0, f_cut)
        h_a_ion.key('flash_invert', 0.0, f_cut)

    eff_b = [_pm(1.37, glass_b)] + ([_ion(1.89)] if inv_val > 0.0 else [])
    fx.add(scene_b, eff_b)
    h_b = fx.of(scene_b)[-len(eff_b)]
    f_b_pm = f_cut + 1 if (inv_val > 0.0 and (f_end - f_cut) >= 3) else f_cut
    if inv_val > 0.0 and f_b_pm > f_cut:
        h_b.key('mix', 0.0, f_cut)
        h_b.key('intensity', 0.0, f_cut)
        h_b_ion = fx.of(scene_b)[-1]
        h_b_ion.key('mix', 1.0, f_cut)
        h_b_ion.key('intensity', peak, f_cut)
        h_b_ion.key('flash_invert', inv_val, f_cut)
        h_b_ion.key('evolution', float(evolution_step) * 0.55, f_cut)
        h_b_ion.key('mix', 0.0, f_cut + 1)
        h_b_ion.key('flash_invert', 0.0, f_cut + 1)
    h_b.key('mix', 1.0, f_b_pm)
    h_b.key('intensity', round(peak * 0.85, 4), f_b_pm, curve=curve_out)
    h_b.key('evolution', float(evolution_step) * 0.58, f_b_pm, curve='linear')
    f_b_mid = f_b_pm + max(1, (f_end - f_b_pm) // 2)
    if f_b_mid > f_b_pm and f_b_mid < f_end:
        h_b.key('intensity', round(peak * 0.55, 4), f_b_mid, curve=curve_out)
        h_b.key('evolution', float(evolution_step) * 0.82, f_b_mid, curve='linear')
    h_b.key('mix', 0.0, f_end)
    h_b.key('intensity', 0.0, f_end)
    h_b.key('evolution', float(evolution_step), f_end)

    return {'cut_frame': f_cut, 'end_frame': f_end, 'outgoing': h_a, 'incoming': h_b}


# ---------------------------------------------------------------- SVG path builders

def _rot_pt(px, py, cx, cy, rad):
    dx, dy = px - cx, py - cy
    c, s = math.cos(rad), math.sin(rad)
    return cx + dx * c - dy * s, cy + dx * s + dy * c


def _fmt(v):
    return f'{v:.3f}'


def _acid_star_d(cx, cy, size, concavity, rot_deg):
    r = float(size) * 0.5
    k = max(0.0, min(0.75, float(concavity)))
    rad = math.radians(rot_deg)
    tips = [(0.0, -r), (r, 0.0), (0.0, r), (-r, 0.0)]
    c_in = [
        ((0.0, -r * k), (r * k, 0.0)),
        ((r * k, 0.0), (0.0, r * k)),
        ((0.0, r * k), (-r * k, 0.0)),
        ((-r * k, 0.0), (0.0, -r * k)),
    ]
    pts = [_rot_pt(cx + x, cy + y, cx, cy, rad) for x, y in tips]
    parts = [f'M {_fmt(pts[0][0])} {_fmt(pts[0][1])}']
    for i in range(4):
        p_next = pts[(i + 1) % 4]
        c1 = _rot_pt(cx + c_in[i][0][0], cy + c_in[i][0][1], cx, cy, rad)
        c2 = _rot_pt(cx + c_in[i][1][0], cy + c_in[i][1][1], cx, cy, rad)
        parts.append(f'C {_fmt(c1[0])} {_fmt(c1[1])}, {_fmt(c2[0])} {_fmt(c2[1])}, {_fmt(p_next[0])} {_fmt(p_next[1])}')
    parts.append('Z')
    return ' '.join(parts)


def _petal_cross_d(cx, cy, size, petal_aspect, gap_ratio, core_spikes, core_ratio, rot_deg):
    r = float(size) * 0.5
    r0 = r * max(0.05, min(0.45, float(gap_ratio)))
    hw = r * max(0.06, min(0.45, float(petal_aspect)))
    rad = math.radians(rot_deg)
    segs = []
    for k in range(4):
        ang = rad + k * (math.pi * 0.5)
        ca, sa = math.cos(ang), math.sin(ang)

        def to_world(u, v):
            return cx + u * ca - v * sa, cy + u * sa + v * ca

        p_root = to_world(r0, 0.0)
        c1a = to_world(r0 + (r - r0) * 0.42, -hw * 0.95)
        c1b = to_world(r * 0.96, -hw * 0.72)
        p_tip = to_world(r, 0.0)
        c2a = to_world(r * 0.96, hw * 0.72)
        c2b = to_world(r0 + (r - r0) * 0.42, hw * 0.95)
        segs.append(
            f'M {_fmt(p_root[0])} {_fmt(p_root[1])} '
            f'C {_fmt(c1a[0])} {_fmt(c1a[1])}, {_fmt(c1b[0])} {_fmt(c1b[1])}, {_fmt(p_tip[0])} {_fmt(p_tip[1])} '
            f'C {_fmt(c2a[0])} {_fmt(c2a[1])}, {_fmt(c2b[0])} {_fmt(c2b[1])}, {_fmt(p_root[0])} {_fmt(p_root[1])} Z'
        )
    if core_spikes and core_spikes >= 3:
        r_outer = r * max(0.06, float(core_ratio))
        r_inner = r_outer * 0.34
        n2 = int(core_spikes) * 2
        c_pts = []
        for i in range(n2):
            rr = r_outer if i % 2 == 0 else r_inner
            th = rad + i * (math.pi / core_spikes)
            c_pts.append((cx + rr * math.cos(th), cy + rr * math.sin(th)))
        segs.append(
            'M ' + ' L '.join(f'{_fmt(x)} {_fmt(y)}' for x, y in c_pts) + ' Z'
        )
    return ' '.join(segs)


# ---------------------------------------------------------------- procedural astronomy plate

def _bilinear_up(arr, h, w):
    gh, gw = arr.shape
    ys = np.linspace(0.0, gh - 1.0, h, dtype=np.float32)
    xs = np.linspace(0.0, gw - 1.0, w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, gh - 1)
    x1 = np.minimum(x0 + 1, gw - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = arr[y0[:, None], x0[None, :]] * (1.0 - wx) + arr[y0[:, None], x1[None, :]] * wx
    bot = arr[y1[:, None], x0[None, :]] * (1.0 - wx) + arr[y1[:, None], x1[None, :]] * wx
    return top * (1.0 - wy) + bot * wy


def _fbm_2d(rng, h, w, octaves=(8, 16, 32, 64, 128)):
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    for grid in octaves:
        base = rng.random((grid, grid), dtype=np.float32)
        up = _bilinear_up(base, h, w)
        acc += up * amp
        norm += amp
        amp *= 0.55
    acc /= max(norm, 1e-6)
    return np.clip(acc, 0.0, 1.0)


def _synth_nebula_rgba(w, h, *, seed=42, mode='negative', contrast=1.35, particle_density=1.0,
                       paper_color='#ECECE9', ink_color='#332F2F', core_tint='#585453', falloff=1.3,
                       opaque=False):
    rng = np.random.default_rng(int(seed))
    f1 = _fbm_2d(rng, h, w, (6, 12, 24, 48, 96, 180, 320))
    f2 = _fbm_2d(rng, h, w, (8, 18, 36, 72, 144, 260))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(w - 1, 1) - 0.52) * 2.0
    ny = (yy / max(h - 1, 1) - 0.50) * 2.0

    # Domain warp via gradient noise fields for swirling ionized filaments
    wx = nx + 0.38 * (f1 - 0.5)
    wy = ny + 0.38 * (f2 - 0.5)
    rad = np.sqrt((wx * 1.06) ** 2 + (wy * 1.12) ** 2)

    envelope = np.exp(-((rad * float(falloff)) ** 1.75))
    cavity = 1.0 - 0.42 * np.exp(-((rad / 0.22) ** 2))
    ridged = (1.0 - np.abs(2.0 * f2 - 1.0)) ** 2.4
    density = envelope * cavity * (0.50 * f1 + 0.72 * ridged)
    density = np.clip((density - 0.05) * float(contrast) * 1.15, 0.0, 1.0)

    # Multi-scale starfield & dust particles with smooth radial Gaussian profiles
    n_dust = int(2800 * float(particle_density))
    n_bright = int(85 * float(particle_density))
    stars = np.zeros((h, w), dtype=np.float32)
    if n_dust > 0:
        sx = rng.integers(0, w, size=n_dust)
        sy = rng.integers(0, h, size=n_dust)
        keep = rng.random(n_dust) < (0.24 + 0.76 * envelope[sy, sx])
        sv = (rng.random(int(keep.sum())) ** 1.6 * 0.75 + 0.15).astype(np.float32)
        stars[sy[keep], sx[keep]] = np.maximum(stars[sy[keep], sx[keep]], sv)
    if n_bright > 0:
        bx = rng.integers(3, max(4, w - 3), size=n_bright)
        by = rng.integers(3, max(4, h - 3), size=n_bright)
        ky, kx = np.mgrid[-2:3, -2:3].astype(np.float32)
        kr2 = kx * kx + ky * ky
        for x0, y0 in zip(bx, by):
            amp = float(rng.uniform(0.55, 1.0))
            sigma = float(rng.uniform(0.65, 1.15))
            disc = amp * np.exp(-kr2 / (2.0 * sigma * sigma))
            stars[y0 - 2:y0 + 3, x0 - 2:x0 + 3] = np.maximum(
                stars[y0 - 2:y0 + 3, x0 - 2:x0 + 3], disc
            )

    total = np.clip(density + stars * 0.88, 0.0, 1.0)
    # Soft edge feathering so the rectangular plate never leaves hard rectangular seams
    edge_x = np.maximum(0.0, np.sin(np.pi * np.clip(xx / max(w - 1, 1), 0.0, 1.0))) ** 0.35
    edge_y = np.maximum(0.0, np.sin(np.pi * np.clip(yy / max(h - 1, 1), 0.0, 1.0))) ** 0.35
    total = np.nan_to_num(total * edge_x * edge_y, nan=0.0)

    if mode == 'negative':
        c_mid = np.asarray(core.rgba(core_tint)[:3], dtype=np.float32)
        c_ink = np.asarray(core.rgba(ink_color)[:3], dtype=np.float32)
        t_deep = np.clip((total - 0.35) / 0.65, 0.0, 1.0)[..., None]
        rgb = c_mid[None, None, :] * (1.0 - t_deep) + c_ink[None, None, :] * t_deep
    elif mode == 'positive':
        c_low = np.asarray((0.35, 0.48, 0.58), dtype=np.float32)
        c_hi = np.asarray((1.0, 1.0, 1.0), dtype=np.float32)
        t_hi = np.clip(total ** 0.85, 0.0, 1.0)[..., None]
        rgb = c_low[None, None, :] * (1.0 - t_hi) + c_hi[None, None, :] * t_hi
    else:
        raise ValueError(f"mode must be 'negative' or 'positive' (got {mode!r})")

    rgba = np.zeros((h, w, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(rgb, 0.0, 1.0)
    rgba[..., 3] = np.clip(total, 0.0, 1.0)
    if opaque:
        # Bake the plate onto its own paper: straight-alpha 'over' on paper_color, alpha 1 everywhere.
        paper = np.asarray(core.rgba(paper_color)[:3], dtype=np.float32)
        a = rgba[..., 3:4]
        rgba[..., :3] = rgba[..., :3] * a + paper[None, None, :] * (1.0 - a)
        rgba[..., 3] = 1.0
    return (rgba * 255.0).round().astype(np.uint8)


# ---------------------------------------------------------------- @plugins.layer builders

@plugins.layer(kind='acid_star')
def acid_star_layer(name, center, size=90.0, *, concavity=0.22, rotation=0.0, color='#1F242F',
                    tangent_crosshair=True, crosshair_scale=1.65, crosshair_width=1.2,
                    crosshair_color=None, reveal=1.0, z=10, opacity=1.0, blend='normal',
                    collection=None, effects=None, crosshair_opacity=0.45):
    """Build a concave 4-point acid star with optional 45-degree construction tangent crosshairs.

    ``color`` fills the star, ``crosshair_color`` (default ``color``) strokes the two tangent lines at
    ``crosshair_opacity``; ``reveal`` (0..1) is how much of the crosshair is drawn (animate it with ``shape.key_trim``
    on the ``*_tan0`` / ``*_tan1`` children, or in a sequence pass the value through a curve first).
    """
    cx, cy = float(center[0]), float(center[1])
    d_star = _acid_star_d(cx, cy, size, concavity, rotation)
    star = shape.path_layer(
        f'{name}_star', d_star, fill=color, z=z, opacity=1.0 if tangent_crosshair else opacity,
        blend='normal' if tangent_crosshair else blend, collection=collection,
        effects=None if tangent_crosshair else effects,
    )
    anim.rig(star, anchor=(cx, cy))
    params = {
        'center': [cx, cy], 'size': float(size), 'concavity': float(concavity),
        'rotation': float(rotation), 'color': color, 'tangent_crosshair': bool(tangent_crosshair),
    }
    if not tangent_crosshair:
        _record_source(star.obj, 'acid_star', params)
        return star

    arm = float(size) * 0.5 * float(crosshair_scale)
    r1 = math.radians(45.0 + float(rotation))
    r2 = math.radians(-45.0 + float(rotation))
    c_col = crosshair_color or color
    lines = []
    for idx, ang in enumerate((r1, r2)):
        dx, dy = arm * math.cos(ang), arm * math.sin(ang)
        d_ln = f'M {_fmt(cx - dx)} {_fmt(cy - dy)} L {_fmt(cx + dx)} {_fmt(cy + dy)}'
        ln = shape.path_layer(
            f'{name}_tan{idx}', d_ln, stroke=c_col, stroke_width=float(crosshair_width),
            linecap='butt', trim=(0.0, float(reveal)), z=z - 0.1, opacity=float(crosshair_opacity),
            collection=collection,
        )
        lines.append(ln)
    g = core.group(name, [lines[0], lines[1], star], z=z, opacity=opacity, blend=blend,
                   collection=collection, effects=effects)
    anim.rig(g, anchor=(cx, cy))
    _record_source(g.obj, 'acid_star', params)
    return g


@plugins.layer(kind='petal_cross')
def petal_cross_layer(name, center, size=100.0, *, petal_aspect=0.18, gap_ratio=0.14,
                      core_spikes=8, core_ratio=0.22, rotation=45.0, color='#1F242F',
                      z=10, opacity=1.0, blend='normal', collection=None, effects=None):
    """Build a 4-petal spindle cross with a spiky central starburst core."""
    cx, cy = float(center[0]), float(center[1])
    d = _petal_cross_d(cx, cy, size, petal_aspect, gap_ratio, core_spikes, core_ratio, rotation)
    layer = shape.path_layer(
        name, d, fill=color, z=z, opacity=opacity, blend=blend,
        collection=collection, effects=effects,
    )
    anim.rig(layer, anchor=(cx, cy))
    _record_source(layer.obj, 'petal_cross', {
        'center': [cx, cy], 'size': float(size), 'petal_aspect': float(petal_aspect),
        'gap_ratio': float(gap_ratio), 'core_spikes': int(core_spikes),
        'core_ratio': float(core_ratio), 'rotation': float(rotation), 'color': color,
    })
    return layer


@plugins.layer(kind='nebula_plate')
def nebula_plate_layer(name, rect, *, seed=42, mode='negative', contrast=1.35, particle_density=1.0,
                       paper_color='#ECECE9', ink_color='#332F2F', core_tint='#585453', falloff=1.3,
                       resolution=(720, 720), z=2, opacity=1.0, blend='normal',
                       collection=None, effects=None, opaque=False):
    """Generate a procedural multi-scale fBM astronomical nebula plate with starfield dust.

    The plate is ``ink_color`` -> ``core_tint`` smoke and stars with a feathered ALPHA (``mode='negative'``), so it takes
    the colour of whatever is behind it; ``mode='positive'`` is a cool-cyan to white plasma. ``seed`` picks the cloud
    and star layout (any int). ``paper_color`` is only used with ``opaque=True``: the plate is then baked onto that
    colour (alpha 1 everywhere), for use with ``blend='multiply'`` / ``'screen'`` or on a backdrop-less layer; with the
    default ``opaque=False`` it is ignored. Match ``ink_color`` / ``core_tint`` to your palette (``derive_palette`` gives
    ``nebula_core`` / ``nebula_mid``).
    """
    pw, ph = int(resolution[0]), int(resolution[1])
    rgba = _synth_nebula_rgba(
        pw, ph, seed=seed, mode=mode, contrast=contrast, particle_density=particle_density,
        paper_color=paper_color, ink_color=ink_color, core_tint=core_tint, falloff=falloff, opaque=opaque,
    )
    layer = core.image_layer(
        name, array=rgba, rect=rect, z=z, opacity=opacity, blend=blend,
        collection=collection, effects=effects,
    )
    _record_source(layer.obj, 'nebula_plate', {
        'rect': list(rect), 'seed': int(seed), 'mode': mode,
        'contrast': float(contrast), 'particle_density': float(particle_density),
        'opaque': bool(opaque),
    })
    return layer


@plugins.layer(kind='editorial_chapter_card')
def editorial_chapter_card(name, cn_title, en_title, *, watermark='EPOCH // 01',
                           rect=(0, 0, 1920, 1080), palette=None, cn_font=None, en_font=None,
                           mono_font=None, engine='auto', enter_frame=1, hold_frames=HOLD_FRAMES,
                           dissolve_frames=DISSOLVE_FRAMES, z=10, include_bg=True,
                           collection=None, en_blend='difference', watermark_scale=0.21,
                           barcode_seeds=(11, 19), curve_in='ease-out', curve_fade='linear',
                           strict_fonts=False):
    """Chapter card with low-contrast watermark, barcodes, and a bilingual title.

    ``include_bg=True`` (default) puts an OPAQUE ``palette['paper']`` plate over ``rect``: set it False to lay the card
    over your own picture. The English line is blended with ``en_blend`` (default ``'difference'`` against the Chinese
    ink: its colour is the difference of ``palette['difference_ink']`` and whatever is under it, so on a coloured picture
    use ``'normal'`` or ``'screen'`` with a ``difference_ink`` that reads on it). ``watermark_scale`` = watermark size as
    a fraction of ``rect`` height (0.21), ``barcode_seeds`` = (left strip seed, bottom strip seed). ``curve_in`` eases the
    barcode wipes, ``curve_fade`` the group fade-in / out (default linear, so the paper dissolves evenly).
    """
    pal = dict(REION_LIGHT, **(palette or {}))
    fonts = resolve_reion_fonts(editorial_font=cn_font, acid_font=en_font, mono_font=mono_font,
                                strict_fonts=strict_fonts)
    eng = _pick_engine(engine)
    x, y, w, h = [float(v) for v in rect]
    members = []

    if include_bg:
        members.append(core.color_layer(f'{name}_bg', (x, y, w, h), pal['paper'], z=z, collection=collection))

    # Right-side stacked ultra-subtle watermark
    wm_lines = str(watermark).split('\n')
    wm_font = fonts['mono'] or fonts['editorial']
    if wm_font:
        wm_size = max(48.0, h * float(watermark_scale))
        for idx, line in enumerate(wm_lines):
            wm = _text_block(
                f'{name}_wm{idx}', line, wm_font, wm_size,
                x + w * 0.96, y + h * (0.20 + idx * 0.27), pal['watermark'],
                z=z + 0.1, engine=eng, align='right', anchor='baseline-left',
                tracking=w * 0.006, collection=collection,
            )
            members.append(wm)

    # Left vertical & bottom-right horizontal barcode strips
    bc_v = layout.barcode_layer(
        f'{name}_bc_left', (x + w * 0.025, y + h * 0.56, max(8.0, w * 0.0055), h * 0.40),
        orientation='vertical', count=36, seed=int(barcode_seeds[0]), color=pal['ink'],
        duty=0.52, gap=0.35, reveal=0.0, z=z + 0.2,
    )
    bc_h = layout.barcode_layer(
        f'{name}_bc_bot', (x + w * 0.53, y + h * 0.915, w * 0.44, max(16.0, h * 0.036)),
        orientation='horizontal', count=28, seed=int(barcode_seeds[1]), color=pal['watermark'],
        duty=0.58, gap=0.38, reveal=0.0, z=z + 0.2,
    )
    members.extend([bc_v, bc_h])

    # Bilingual overlapping title: EN uses difference blend against the paper + CN ink backdrop
    cn_size = max(32.0, h * 0.145)
    en_size = max(24.0, h * 0.105)
    if fonts['editorial']:
        cn_obj = _text_block(
            f'{name}_cn', cn_title, fonts['editorial'], cn_size,
            x + w * 0.062, y + h * 0.77, pal['ink'], z=z + 0.4, engine=eng,
            align='left', anchor='baseline-left', collection=collection,
        )
        members.append(cn_obj)
    if fonts['acid']:
        en_obj = _text_block(
            f'{name}_en', en_title, fonts['acid'], en_size,
            x + w * 0.165, y + h * 0.805, pal['difference_ink'], z=z + 0.5, engine=eng,
            align='left', anchor='baseline-left', tracking=1.0,
            blend=en_blend, collection=collection,
        )
        members.append(en_obj)

    g = core.group(name, members, z=z, opacity=0.0, collection=collection)

    f0 = int(enter_frame)
    f_in = f0 + int(dissolve_frames)
    f_out0 = f_in + int(hold_frames)
    f_out1 = f_out0 + int(dissolve_frames)

    core.key_opacity(g, 0.0, f0, curve=curve_fade)
    core.key_opacity(g, 1.0, f_in)
    core.key_opacity(g, 1.0, f_out0, curve=curve_fade)
    core.key_opacity(g, 0.0, f_out1)

    layout.key_reveal(bc_v, 0.0, f0, curve=curve_in)
    layout.key_reveal(bc_v, 1.0, f0 + max(6, dissolve_frames))
    layout.key_reveal(bc_h, 0.0, f0 + 2, curve=curve_in)
    layout.key_reveal(bc_h, 1.0, f0 + max(8, dissolve_frames + 2))

    core.visible(g, f0, f_out1, children='intersect')
    _record_source(g.obj, 'editorial_chapter_card', {
        'cn_title': cn_title, 'en_title': en_title, 'watermark': watermark,
        'enter_frame': f0, 'hold_frames': int(hold_frames), 'dissolve_frames': int(dissolve_frames),
        'en_blend': en_blend, 'watermark_scale': float(watermark_scale),
        'barcode_seeds': [int(barcode_seeds[0]), int(barcode_seeds[1])], 'include_bg': bool(include_bg),
    })
    return g


@plugins.layer(kind='perspective_code_wall')
def perspective_code_wall(name, rect, *, code_lines=None, palette=None, mono_font=None,
                          engine='auto', size_px=None, tilt_x=0.14, tilt_y=0.07,
                          fade_right=0.92, enter_frame=1, reveal_frames=16, z=3,
                          opacity=0.82, collection=None, curve_in='ease-out', strict_fonts=False):
    """3D Y-axis tilted perspective code block with horizontal fade mask and reveal motion.

    ``code_lines`` replaces the default cosmology snippet (any lines of text), ``palette['code_ink']`` colours it,
    ``opacity`` is its final opacity and ``curve_in`` eases the fade-in. It adds no background plate.
    """
    pal = dict(REION_LIGHT, **(palette or {}))
    fonts = resolve_reion_fonts(mono_font=mono_font, strict_fonts=strict_fonts)
    eng = _pick_engine(engine)
    x, y, w, h = [float(v) for v in rect]
    lines = tuple(code_lines) if code_lines is not None else DEFAULT_CODE_LINES
    txt_str = '\n'.join(lines)
    sz = float(size_px) if size_px is not None else max(11.0, h * 0.017)

    members = []
    txt_obj = None
    if fonts['mono']:
        txt_obj = _text_block(
            f'{name}_code', txt_str, fonts['mono'], sz,
            x + 6.0, y + sz * 1.1, pal['code_ink'], z=z, engine=eng,
            align='left', anchor='baseline-left', line_height=sz * 1.32,
            collection=collection,
        )
        if eng == 'raster' and reveal_frames > 0:
            chars_per_frame = max(1.0, len(txt_str) / float(reveal_frames))
            text.type_on(txt_obj, start=int(enter_frame), chars_per_frame=chars_per_frame)
        # Attach horizontal fade mask AFTER type_on so Opacity wiring stays intact
        mask.add_mask(
            txt_obj, 'gradient',
            p1=(x + w * 0.08, y + h * 0.5),
            p2=(x + w * float(fade_right), y + h * 0.5),
        )
        members.append(txt_obj)
    else:
        # Procedural geometric fallback lines if no font file exists on host
        for i in range(min(24, len(lines))):
            ly = y + 18.0 + i * (h / 26.0)
            lw = w * (0.35 + 0.50 * ((i * 7) % 11) / 10.0)
            ln = core.line_layer(f'{name}_fb{i}', (x + 6.0, ly), (x + 6.0 + lw, ly),
                                 max(1.5, sz * 0.25), pal['code_ink'], z=z, opacity=0.45,
                                 collection=collection)
            members.append(ln)

    dx = w * float(tilt_x)
    dy = h * float(tilt_y)
    pin = fx.corner_pin(
        upper_left=(x, y - dy * 0.5),
        upper_right=(x + w - dx, y + dy * 1.15),
        lower_left=(x, y + h + dy * 0.5),
        lower_right=(x + w - dx, y + h - dy * 1.15),
        source=(x, y, w, h),
    )
    g = core.group(name, members, z=z, opacity=0.0, effects=[pin], collection=collection)
    f0 = int(enter_frame)
    f1 = f0 + max(1, int(reveal_frames // 2))
    core.key_opacity(g, 0.0, f0, curve=curve_in)
    core.key_opacity(g, float(opacity), f1)
    core.visible(g, f0, None, children='intersect')
    _record_source(g.obj, 'perspective_code_wall', {
        'rect': [x, y, w, h], 'tilt_x': float(tilt_x), 'tilt_y': float(tilt_y),
        'fade_right': float(fade_right), 'enter_frame': f0, 'reveal_frames': int(reveal_frames),
    })
    return g


@plugins.layer(kind='cv_callout_cluster')
def cv_callout_cluster(name, specs, *, frame_size=(1920, 1080), palette=None, mono_font=None,
                       engine='auto', start_frame=1, stagger_every=3, trim_frames=8,
                       line_width=1.25, z=15, collection=None, box_opacity=0.85, label_opacity=0.88,
                       curve_in='ease-out', curve_fade='linear', strict_fonts=False):
    """Build staggered bounding-box detection frames paired with corner monospace telemetry labels.

    ``specs`` = [{'rect': (x, y, w, h), 'label': str, 'corner': 'top-left'|'top-right'|'bottom-left'|'bottom-right'}];
    rect values <= 1.05 are fractions of ``frame_size``. Boxes and labels use ``palette['ink']`` at ``box_opacity`` /
    ``label_opacity``; ``curve_in`` eases the box draw-on, ``curve_fade`` the label fade.
    """
    pal = dict(REION_LIGHT, **(palette or {}))
    fonts = resolve_reion_fonts(mono_font=mono_font, strict_fonts=strict_fonts)
    eng = _pick_engine(engine)
    fw, fh = float(frame_size[0]), float(frame_size[1])
    members = []
    frames_list = []

    for idx, spec in enumerate(specs):
        rx, ry, rw, rh = spec['rect']
        # Normalized 0..1 coordinates automatically scale to frame_size
        if max(rx, ry, rw, rh) <= 1.05:
            rx, ry, rw, rh = rx * fw, ry * fh, rw * fw, rh * fh
        f_layer = layout.frame_layer(
            f'{name}_box{idx}', (rx, ry, rw, rh), stroke=pal['ink'],
            line_width=float(line_width), trim=0.0, z=z, opacity=float(box_opacity),
        )
        members.append(f_layer)
        frames_list.append((f_layer, spec, (rx, ry, rw, rh)))

        label = spec.get('label', '')
        if label and fonts['mono']:
            corner = spec.get('corner', 'bottom-left')
            sz = max(9.0, fh * 0.0115)
            pad = 4.0
            if corner == 'top-right':
                lx, ly, align, anchor = rx + rw + pad, ry, 'left', 'ink-bottom-left'
            elif corner == 'bottom-right':
                lx, ly, align, anchor = rx + rw + pad, ry + rh, 'left', 'ink-top-left'
            elif corner == 'top-left':
                lx, ly, align, anchor = rx, ry - pad, 'left', 'ink-bottom-left'
            else:
                lx, ly, align, anchor = rx, ry + rh + pad, 'left', 'ink-top-left'
            lbl = _text_block(
                f'{name}_lbl{idx}', label, fonts['mono'], sz, lx, ly, pal['ink'],
                z=z + 0.1, engine=eng, align=align, anchor=anchor, line_height=sz * 1.15,
                opacity=0.0, collection=collection,
            )
            members.append(lbl)
            frames_list[-1] = (f_layer, lbl, (rx, ry, rw, rh))

    f0 = int(start_frame)
    for idx, item in enumerate(frames_list):
        t0 = f0 + idx * int(stagger_every)
        t1 = t0 + max(1, int(trim_frames))
        if len(item) == 3 and not isinstance(item[1], dict):
            box_l, lbl_o, _ = item
            layout.key_reveal(box_l, 0.0, t0, curve=curve_in)
            layout.key_reveal(box_l, 1.0, t1)
            core.key_opacity(lbl_o, 0.0, t0 + 1, curve=curve_fade)
            core.key_opacity(lbl_o, float(label_opacity), t0 + max(3, int(trim_frames // 2)))
        else:
            box_l = item[0]
            layout.key_reveal(box_l, 0.0, t0, curve=curve_in)
            layout.key_reveal(box_l, 1.0, t1)

    g = core.group(name, members, z=z, collection=collection)
    _record_source(g.obj, 'cv_callout_cluster', {
        'count': len(specs), 'start_frame': f0, 'stagger_every': int(stagger_every),
    })
    return g


@plugins.layer(kind='telemetry_perimeter')
def telemetry_perimeter(name, *, frame_size=(1920, 1080), palette=None, mono_font=None,
                        engine='auto', start_frame=1, reveal_frames=12,
                        top_status='03:36:14  TERMINAL CONNECTED  MEM: 64TB / LOAD: 12%',
                        right_status='ASTROPHYSICAL ANALYSIS MODE TARGET LOCKED',
                        bottom_status='ARCHIVE REFERENCE OBS-REION-7F3A  COSMIC TIME INDEX 5.6 x 10^8 yr CHECKSUM: OK',
                        z=20, collection=None, text_opacity=0.92, barcode_seeds=(21, 37), right_rotation=90.0,
                        curve_in='ease-out', curve_fade='linear', strict_fonts=False):
    """Build top/right/bottom perimeter UI telemetry texts and dual-axis barcode strips.

    The three status strings are cosmology placeholders: replace them. ``text_opacity`` is their final opacity,
    ``barcode_seeds`` = (top strip seed, right strip seed), ``right_rotation`` the rotation of the right-hand line in
    degrees (90 = reads downward), ``curve_in`` / ``curve_fade`` ease the barcode wipes / the text fade. Everything is
    drawn in ``palette['ink']``.
    """
    pal = dict(REION_LIGHT, **(palette or {}))
    fonts = resolve_reion_fonts(mono_font=mono_font, strict_fonts=strict_fonts)
    eng = _pick_engine(engine)
    fw, fh = float(frame_size[0]), float(frame_size[1])
    sz = max(10.0, fh * 0.0135)
    members = []
    f0 = int(start_frame)
    f1 = f0 + max(1, int(reveal_frames))

    # Top horizontal barcode + status
    bc_top = layout.barcode_layer(
        f'{name}_bc_top', (fw * 0.785, fh * 0.036, fw * 0.185, max(8.0, fh * 0.014)),
        orientation='horizontal', count=48, seed=int(barcode_seeds[0]), color=pal['ink'],
        duty=0.52, gap=0.32, reveal=0.0, z=z,
    )
    layout.key_reveal(bc_top, 0.0, f0, curve=curve_in)
    layout.key_reveal(bc_top, 1.0, f1)
    members.append(bc_top)

    # Right lower vertical barcode
    bc_right = layout.barcode_layer(
        f'{name}_bc_right', (fw * 0.968, fh * 0.54, max(8.0, fw * 0.008), fh * 0.39),
        orientation='vertical', count=52, seed=int(barcode_seeds[1]), color=pal['ink'],
        duty=0.55, gap=0.30, reveal=0.0, z=z,
    )
    layout.key_reveal(bc_right, 0.0, f0 + 3, curve=curve_in)
    layout.key_reveal(bc_right, 1.0, f1 + 3)
    members.append(bc_right)

    if fonts['mono']:
        top_t = _text_block(
            f'{name}_top', top_status, fonts['mono'], sz,
            fw * 0.775, fh * 0.048, pal['ink'], z=z, engine=eng,
            align='right', anchor='baseline-left', collection=collection,
        )
        bot_t = _text_block(
            f'{name}_bot', bottom_status, fonts['mono'], sz * 0.95,
            fw * 0.50, fh * 0.962, pal['ink'], z=z, engine=eng,
            align='center', anchor='baseline-left', collection=collection,
        )
        rx, ry = fw * 0.976, fh * 0.13
        right_t = _text_block(
            f'{name}_right', right_status, fonts['mono'], sz * 0.92,
            rx, ry, pal['ink'], z=z, engine=eng,
            align='left', anchor='baseline-left', collection=collection,
        )
        anim.key_rotation(right_t, float(right_rotation), f0, anchor=(rx, ry))
        for t_obj, delay in ((top_t, 0), (right_t, 2), (bot_t, 4)):
            core.key_opacity(t_obj, 0.0, f0 + delay, curve=curve_fade)
            core.key_opacity(t_obj, float(text_opacity), f0 + delay + max(4, reveal_frames // 2))
        members.extend([top_t, right_t, bot_t])

    g = core.group(name, members, z=z, collection=collection)
    _record_source(g.obj, 'telemetry_perimeter', {
        'frame_size': [fw, fh], 'start_frame': f0, 'reveal_frames': int(reveal_frames),
    })
    return g


# ---------------------------------------------------------------- full orchestrated motion sequence

_FX_SCOPE_TAGS = ('grid', 'code', 'nebula', 'plus', 'hero', 'callouts', 'stars', 'petals', 'peri')


def default_star_specs(frame_size=(1920, 1080)):
    """The seven acid stars of the source layout as ``[((cx, cy), size, rotation_deg), ...]`` in pixels of ``frame_size``."""
    fw, fh = float(frame_size[0]), float(frame_size[1])
    return [
        ((fw * 0.464, fh * 0.240), fh * 0.090, 0.0),
        ((fw * 0.494, fh * 0.343), fh * 0.039, 0.0),
        ((fw * 0.541, fh * 0.291), fh * 0.027, 0.0),
        ((fw * 0.430, fh * 0.548), fh * 0.088, 0.0),
        ((fw * 0.833, fh * 0.344), fh * 0.033, 0.0),
        ((fw * 0.875, fh * 0.175), fh * 0.086, 0.0),
        ((fw * 0.887, fh * 0.292), fh * 0.046, 0.0),
    ]


def default_petal_specs(frame_size=(1920, 1080), palette=None):
    """The four petal crosses of the source layout as ``[(tag, (cx, cy), size, color, rotation_deg, opacity, blend), ...]``.

    Two are solid ink, two are ``palette['petal_light']`` over the nebula (``palette`` merged over ``REION_LIGHT``).
    """
    fw, fh = float(frame_size[0]), float(frame_size[1])
    pal = dict(REION_LIGHT, **(palette or {}))
    return [
        ('tl', (fw * 0.259, fh * 0.135), fh * 0.100, pal['ink'], 45.0, 1.0, 'normal'),
        ('bot', (fw * 0.563, fh * 0.840), fh * 0.100, pal['ink'], 45.0, 1.0, 'normal'),
        ('neb1', (fw * 0.720, fh * 0.455), fh * 0.105, pal['petal_light'], 18.0, 0.86, 'normal'),
        ('neb2', (fw * 0.818, fh * 0.585), fh * 0.112, pal['petal_light'], 0.0, 0.88, 'normal'),
    ]


@plugins.layer(kind='reion_motion_sequence')
def reion_motion_sequence(name='reion_seq', *, frame_size=(1920, 1080), start_frame=1,
                          duration_scale=1.0, cn_title='再电离', en_title='REIONIZATION',
                          sub_title='NGC 604', chapter_cn='制作流程', chapter_en='Design Process',
                          watermark='EPOCH\n01', editorial_font=None, acid_font=None,
                          mono_font=None, engine='auto', collection=None,
                          palette=None, include_paper=True, chapter_bg=None,
                          star_specs=None, star_concavity=0.22, star_color=None, petal_specs=None,
                          callouts=None, code_lines=None, terminal_text=None,
                          grid_cols=7, grid_rows=4, nebula_seed=42, nebula_mode='negative',
                          enable_mosh=True, enable_spike=True, enable_dark=True, fx_scope=None,
                          dark_options=None, curve_in='ease-out', curve_fade='linear',
                          curve_mosh='ease-in-out', curve_spin='linear', strict_fonts=False):
    """Orchestrate the full multi-phase Reion editorial motion sequence.

    Phases (scaled by ``duration_scale``):
      1. Editorial chapter card with difference-blended typography & barcodes.
      2. Modular grid (``grid_cols`` x ``grid_rows``, default 7 x 4) & telemetry build-up (8f dot matrices, trimmed grid
         lines, perspective code wall, typed hero & terminal prompts, procedural negative nebula, staggered CV
         callout boxes, rotating petal crosses, and tangent-grown acid stars).
      3. Stylized RGB-hollow + chromatic-split + scan-jitter mosh impact burst.
      4. A 2-frame ``fx.ionization`` flash-invert hard cut into the dark-mode 6 px CRT scanline observation.

    What it covers the frame with (the defaults reproduce the source design exactly; every switch below is optional):
      * an OPAQUE ``palette['paper']`` plate under everything for the whole length and an opaque paper plate behind the
        chapter card: ``include_paper=False`` drops the plate (the chapter card follows unless ``chapter_bg`` says
        otherwise), so the sequence can sit on a picture of your own;
      * three full-frame adjustment layers: ``mosh`` (``fx.photomosh`` glass / prism, ``enable_mosh``), ``spike`` (two
        ``fx.ionization`` flashes, ``enable_spike``) and ``dark`` (``dark_effects``: inverts the colours of EVERYTHING
        underneath, ``enable_dark``). They change every pixel below them, your background included. ``fx_scope`` (None =
        the whole frame, as before) restricts them to the named groups of the poster, any of ``'grid', 'code',
        'nebula', 'plus', 'hero', 'callouts', 'stars', 'petals', 'peri'``: those groups are collected into one group that
        carries the effects and stacks above the other poster groups (the paper, the chapter card and the other poster
        groups stay untouched). ``dark_options`` = kwargs of ``dark_effects`` (e.g. ``{'invert': 'luma'}``).

    Content and colours: ``palette`` is merged over ``REION_LIGHT`` (see ``derive_palette``); ``star_specs`` /
    ``petal_specs`` replace the layout of the stars and petal crosses (see ``default_star_specs`` /
    ``default_petal_specs``; ``[]`` = none), ``star_color`` (default ``palette['ink']``), ``star_concavity``;
    ``callouts`` = ``DEFAULT_CALLOUTS``-style list (``[]`` = none); ``code_lines`` the code wall text; ``terminal_text``
    (``''`` = no terminal line); ``nebula_seed`` / ``nebula_mode`` the nebula. Timing curves: ``curve_in`` (draw-ons,
    scale-ins), ``curve_fade`` (opacity fades), ``curve_mosh`` (mosh strength / chroma / smear progression),
    ``curve_spin`` (petal rotation) take any curve name the keys take. ``strict_fonts=True`` raises when a font role
    cannot be resolved instead of warning and dropping that text.
    """
    fw, fh = float(frame_size[0]), float(frame_size[1])
    sc_t = max(0.2, float(duration_scale))

    def span(f):
        return max(2, int(round(f * sc_t)))

    fonts = resolve_reion_fonts(editorial_font=editorial_font, acid_font=acid_font, mono_font=mono_font,
                                strict_fonts=strict_fonts)
    eng = _pick_engine(engine)
    pal = dict(REION_LIGHT, **(palette or {}))
    scope = None
    if fx_scope is not None:
        scope = {fx_scope} if isinstance(fx_scope, str) else set(fx_scope)
        bad = sorted(scope - set(_FX_SCOPE_TAGS))
        if bad:
            raise ValueError(f'fx_scope has unknown group(s) {bad}; choose from {list(_FX_SCOPE_TAGS)}')

    f0 = int(start_frame)
    d_diss = max(2, span(5))
    d_step = max(2, int(round(MATRIX_STEP_FRAMES * sc_t)))
    px_scale = max(0.82, fw / 1650.0)

    # Timeline anchors: compact warm-paper intro -> extended translucent glass & fx.photomosh centerpiece -> tight 4f ionization spikes -> dark CRT
    f_chap_in = f0 + d_diss
    f_chap_hold = span(12)
    f_chap_out0 = f_chap_in + f_chap_hold
    f_chap_end = f_chap_out0 + d_diss
    f_board = f_chap_out0 - 2
    f_grid = f_board + 2
    f_code = f_grid + span(4)
    f_hero = f_code + span(4)
    f_nebula = f_hero + span(7)
    f_cv = f_nebula + span(5)
    f_stars = f_cv + span(8)
    f_peri = f_stars + span(5)
    f_flash_in = f_peri + span(14)           # 2-frame fx.ionization cut-in spike
    f_mosh = f_flash_in + 2                  # fx.photomosh translucent glass & rainbow prism centerpiece
    f_mosh_mid = f_mosh + max(2, span(15))
    f_mosh_hold = f_mosh + max(4, span(30))  # +50% extended translucent refraction progression
    f_flash_cut = f_mosh_hold + max(3, span(20))  # 2-frame fx.ionization flash-invert cut
    f_dark = f_flash_cut + 2
    f_dark_settled = f_dark + 1
    f_end = f_dark + span(22)

    # 1. Continuous paper backdrop from f0 (prevents pure-black opening frames); include_paper=False leaves it out
    paper = None
    if include_paper:
        paper = core.color_layer(f'{name}_paper', (0, 0, fw, fh), pal['paper'], z=0, collection=collection)
        core.visible(paper, f0, f_end)

    # 2. Modular grid (right-heavy fade)
    grid_main = layout.grid_layer(
        f'{name}_grid', (0, 0, fw, fh), cols=int(grid_cols), rows=int(grid_rows), style='lines',
        color=pal['grid'], line_width=1.4, fade_x=(0.15, 1.0), reveal=0.0, z=2,
    )
    layout.key_reveal(grid_main, 0.0, f_grid, curve=curve_in)
    layout.key_reveal(grid_main, 1.0, f_grid + span(14))

    # 3. Perspective code wall on the left
    code_w = perspective_code_wall(
        f'{name}_code_wall', (0.0, 0.0, fw * 0.44, fh),
        code_lines=code_lines, palette=pal, mono_font=fonts['mono'], engine=eng,
        enter_frame=f_code, reveal_frames=span(18), z=3, collection=collection, curve_in=curve_in,
        strict_fonts=strict_fonts,
    )

    # 4. Procedural astronomical nebula on the right + NGC 604 title
    neb = nebula_plate_layer(
        f'{name}_nebula', (fw * 0.44, fh * 0.04, fw * 0.56, fh * 0.94),
        seed=nebula_seed, mode=nebula_mode, contrast=1.35, paper_color=pal['paper'],
        ink_color=pal['nebula_core'], core_tint=pal['nebula_mid'], z=4, opacity=0.0,
        collection=collection,
    )
    core.key_opacity(neb, 0.0, f_nebula, curve=curve_fade)
    core.key_opacity(neb, 0.96, f_nebula + d_diss)

    # 5. Stepped 8-frame '+' dot matrices (top-left of nebula & bottom-right)
    plus_tl = layout.grid_layer(
        f'{name}_plus_tl', (fw * 0.58, fh * 0.27, fw * 0.11, fh * 0.21),
        cols=6, rows=7, style='crosshairs', color=pal['ink'], line_width=1.4,
        cross_size=7.0, reveal=0.0, z=6, opacity=0.75,
    )
    plus_br = layout.grid_layer(
        f'{name}_plus_br', (fw * 0.825, fh * 0.82, fw * 0.125, fh * 0.16),
        cols=6, rows=6, style='crosshairs', color=pal['ink'], line_width=1.4,
        cross_size=7.0, reveal=0.0, z=6, opacity=0.75,
    )
    layout.key_reveal(plus_tl, 0.0, f_board, curve='step')
    layout.key_reveal(plus_tl, 1.0, f_board + d_step)
    layout.key_reveal(plus_br, 0.0, f_board + d_step, curve='step')
    layout.key_reveal(plus_br, 1.0, f_board + d_step * 2)

    # 6. Hero typography & terminal prompt (with subtle paper halo behind main title)
    hero_members = []
    title_halo = shape.radial_gradient_layer(
        f'{name}_title_halo',
        (fw * 0.04, fh * 0.22, fw * 0.44, fh * 0.36),
        [(0.0, pal['glow'], 0.78), (0.65, pal['glow'], 0.35), (1.0, pal['glow'], 0.0)],
        shape='ellipse', size='closest-side', z=8,
    )
    core.key_opacity(title_halo, 0.0, f_hero, curve=curve_fade)
    core.key_opacity(title_halo, 1.0, f_hero + span(10))
    hero_members.append(title_halo)
    if fonts['editorial']:
        cn_hero = _text_block(
            f'{name}_hero_cn', cn_title, fonts['editorial'], max(40.0, fh * 0.16),
            fw * 0.095, fh * 0.42, pal['ink'], z=10, engine=eng,
            align='left', anchor='baseline-left', collection=collection,
        )
        core.key_opacity(cn_hero, 0.0, f_hero, curve=curve_fade)
        core.key_opacity(cn_hero, 1.0, f_hero + span(10))
        hero_members.append(cn_hero)
    if fonts['acid']:
        en_hero = _text_block(
            f'{name}_hero_en', en_title, fonts['acid'], max(26.0, fh * 0.072),
            fw * 0.10, fh * 0.535, pal['ink'], z=10, engine=eng,
            align='left', anchor='baseline-left', tracking=1.5, collection=collection,
        )
        sub_hero = _text_block(
            f'{name}_sub_hdr', sub_title, fonts['acid'], max(28.0, fh * 0.115),
            fw * 0.53, fh * 0.275, pal['ink'], z=10, engine=eng,
            align='left', anchor='baseline-left', tracking=2.0, collection=collection,
        )
        core.key_opacity(en_hero, 0.0, f_hero + 2, curve=curve_fade)
        core.key_opacity(en_hero, 1.0, f_hero + span(12))
        core.key_opacity(sub_hero, 0.0, f_nebula + 4, curve=curve_fade)
        core.key_opacity(sub_hero, 1.0, f_nebula + span(12))
        hero_members.extend([en_hero, sub_hero])
    term_str = DEFAULT_TERMINAL_TEXT if terminal_text is None else str(terminal_text)
    if fonts['mono'] and term_str:
        term = _text_block(
            f'{name}_terminal', term_str, fonts['mono'], max(12.0, fh * 0.020),
            fw * 0.224, fh * 0.74, pal['ink'], z=10, engine=eng,
            align='left', anchor='baseline-left', line_height=fh * 0.032,
            collection=collection,
        )
        if eng == 'raster':
            text.type_on(term, start=f_hero + span(6), chars_per_frame=max(1.2, len(term_str) / float(span(14))))
        else:
            core.key_opacity(term, 0.0, f_hero + span(6), curve=curve_fade)
            core.key_opacity(term, 1.0, f_hero + span(14))
        hero_members.append(term)

    # 7. CV callout cluster
    cv_specs = DEFAULT_CALLOUTS if callouts is None else tuple(callouts)
    cv_grp = None
    if cv_specs:
        cv_grp = cv_callout_cluster(
            f'{name}_cv', cv_specs, frame_size=frame_size, palette=pal,
            mono_font=fonts['mono'], engine=eng, start_frame=f_cv,
            stagger_every=max(1, int(round(2 * sc_t))), trim_frames=span(8),
            z=12, collection=collection, curve_in=curve_in, curve_fade=curve_fade,
            strict_fonts=strict_fonts,
        )

    # 8. Acid stars & petal crosses (solid ink outside, translucent light over nebula core)
    stars_src = default_star_specs(frame_size) if star_specs is None else list(star_specs)
    star_col = pal['ink'] if star_color is None else star_color
    star_layers = []
    for idx, (ctr, sz, rot) in enumerate(stars_src):
        st = acid_star_layer(
            f'{name}_star{idx}', ctr, size=sz, concavity=star_concavity, rotation=rot,
            color=star_col, tangent_crosshair=True, reveal=0.0, z=14,
            opacity=0.0, collection=collection,
        )
        t_in = f_stars + idx * max(1, int(round(2 * sc_t)))
        core.key_opacity(st, 0.0, t_in, curve=curve_in)
        core.key_opacity(st, 1.0, t_in + span(6))
        anim.key_scale(st, 0.35, 0.35, t_in, curve=curve_in)
        anim.key_scale(st, 1.0, 1.0, t_in + span(8))
        # Grow tangent crosshairs via shape.key_trim on child lines
        for ch in st.members:
            if '_tan' in ch.name:
                shape.key_trim(ch, 0, 0.0, t_in, curve=curve_in)
                shape.key_trim(ch, 0, 1.0, t_in + span(10))
        star_layers.append(st)

    petals_src = default_petal_specs(frame_size, pal) if petal_specs is None else list(petal_specs)
    petal_layers = []
    for tag, ctr, sz, col, rot0, opa, bl in petals_src:
        pc = petal_cross_layer(
            f'{name}_petal_{tag}', ctr, size=sz, rotation=rot0, color=pal['ink'] if col is None else col,
            z=15, opacity=0.0, blend=bl, collection=collection,
        )
        core.key_opacity(pc, 0.0, f_stars + span(4), curve=curve_in)
        core.key_opacity(pc, opa, f_stars + span(12))
        anim.key_rotation(pc, rot0, f_stars + span(4), curve=curve_spin)
        anim.key_rotation(pc, rot0 + 18.0, f_end)
        petal_layers.append(pc)

    # 9. Perimeter UI & barcodes
    peri = telemetry_perimeter(
        f'{name}_peri', frame_size=frame_size, palette=pal, mono_font=fonts['mono'],
        engine=eng, start_frame=f_peri, reveal_frames=span(12), z=20, collection=collection,
        curve_in=curve_in, curve_fade=curve_fade, strict_fonts=strict_fonts,
    )

    # Group poster overlays so they stay cleanly underneath adjustment layers
    tagged = [
        ('grid', [grid_main]), ('code', [code_w]), ('nebula', [neb]), ('plus', [plus_tl, plus_br]),
        ('hero', hero_members), ('callouts', [cv_grp] if cv_grp is not None else []),
        ('stars', star_layers), ('petals', petal_layers), ('peri', [peri]),
    ]
    poster_members = [m for tag, ms in tagged if scope is None or tag not in scope for m in ms]
    scoped_members = [m for tag, ms in tagged if scope is not None and tag in scope for m in ms]
    poster_grp = None
    if poster_members:
        poster_grp = core.group(f'{name}_poster', poster_members, z=1, collection=collection)
        core.visible(poster_grp, f_board, f_end, children='intersect')
    scope_grp = None
    if scoped_members:
        scope_grp = core.group(f'{name}_fx_scope', scoped_members, z=1.5, collection=collection)
        core.visible(scope_grp, f_board, f_end, children='intersect')
    adj_parent = scope_grp if scope is not None else None
    use_fx = (scope is None) or (scope_grp is not None)
    adj_top = None

    # 10. Extended Optical-Glass fx.photomosh Centerpiece (translucent dwell + wide prism hold)
    if enable_mosh and use_fx:
        m_cs = REION_MOSH['chroma_shift'] * px_scale
        m_wob = REION_MOSH['wobble'] * px_scale
        m_sh = REION_MOSH['scan_shear'] * px_scale
        mosh_adj = comp.adjustment_layer(
            f'{name}_mosh_adj', z=50, opacity=1.0, parent=adj_parent,
            effects=mosh_effects(
                intensity=REION_MOSH['intensity'],
                chroma_shift=m_cs,
                glass_translucent=REION_MOSH['glass_translucent'],
                relief=REION_MOSH['relief'],
                wobble=m_wob,
                scan_shear=m_sh,
                smear=REION_MOSH['smear'],
                ghost_mix=REION_MOSH['ghost_mix'],
                seed=5,
                evolution=0.0,
                mix=1.0,
            ),
        )
        core.show(mosh_adj, [(f_mosh, f_flash_cut - 1)])
        h_pm = fx.of(mosh_adj)[0]
        # Extended +50% translucent glass refraction evolution (f_mosh -> f_mosh_hold), then wide-prism hold
        h_pm.key('intensity', 0.88, f_mosh, curve=curve_mosh)
        h_pm.key('intensity', 1.08, f_mosh_mid, curve=curve_mosh)
        h_pm.key('intensity', REION_MOSH['intensity'], f_mosh_hold)

        h_pm.key('glass_translucent', 0.58, f_mosh, curve=curve_mosh)
        h_pm.key('glass_translucent', 0.86, f_mosh_mid, curve=curve_mosh)
        h_pm.key('glass_translucent', REION_MOSH['glass_translucent'], f_mosh_hold)

        h_pm.key('chroma_shift', round(10.5 * px_scale, 3), f_mosh, curve=curve_mosh)
        h_pm.key('chroma_shift', round(14.2 * px_scale, 3), f_mosh_mid, curve=curve_mosh)
        h_pm.key('chroma_shift', round(m_cs, 3), f_mosh_hold)

        h_pm.key('wobble', round(3.2 * px_scale, 3), f_mosh, curve=curve_mosh)
        h_pm.key('wobble', round(4.6 * px_scale, 3), f_mosh_mid, curve=curve_mosh)
        h_pm.key('wobble', round(m_wob, 3), f_mosh_hold)

        h_pm.key('scan_shear', round(3.6 * px_scale, 3), f_mosh, curve=curve_mosh)
        h_pm.key('scan_shear', round(5.0 * px_scale, 3), f_mosh_mid, curve=curve_mosh)
        h_pm.key('scan_shear', round(m_sh, 3), f_mosh_hold)

        h_pm.key('smear', 0.52, f_mosh, curve=curve_mosh)
        h_pm.key('smear', 0.66, f_mosh_mid, curve=curve_mosh)
        h_pm.key('smear', REION_MOSH['smear'], f_mosh_hold)

        h_pm.key('ghost_mix', 0.28, f_mosh, curve=curve_mosh)
        h_pm.key('ghost_mix', 0.36, f_mosh_mid, curve=curve_mosh)
        h_pm.key('ghost_mix', REION_MOSH['ghost_mix'], f_mosh_hold)

        h_pm.key('evolution', 0.0, f_mosh, curve='linear')
        h_pm.key('evolution', 70.0, f_mosh_mid, curve='linear')
        h_pm.key('evolution', 135.0, f_mosh_hold, curve='linear')
        h_pm.key('evolution', 180.0, f_flash_cut - 1)
        adj_top = mosh_adj

    # 10b. Tight fx.ionization flash spikes ONLY on cut-in (2f) & invert cut-out (2f)
    if enable_spike and use_fx:
        spike_adj = comp.adjustment_layer(
            f'{name}_spike_adj', z=55, opacity=1.0, parent=adj_parent,
            effects=[fx.ionization(
                intensity=1.40, chroma_shift=round(10.0 * px_scale, 3), hollow=0.90,
                relief=1.2, wobble=round(4.8 * px_scale, 3), scan_shear=round(6.5 * px_scale, 3),
                smear=0.55, flash_invert=0.0, seed=11, evolution=0.0, mix=1.0,
            )],
        )
        core.show(spike_adj, [(f_flash_in, f_mosh - 1), (f_flash_cut, f_dark - 1)])
        h_sp = fx.of(spike_adj)[0]
        h_sp.key('intensity', 1.40, f_flash_in)
        h_sp.key('hollow', 0.90, f_flash_in)
        h_sp.key('flash_invert', 0.0, f_flash_in)
        h_sp.key('evolution', 0.0, f_flash_in, curve='linear')
        h_sp.key('evolution', 65.0, f_mosh - 1)
        h_sp.key('intensity', 1.45, f_flash_cut)
        h_sp.key('hollow', 0.0, f_flash_cut)
        h_sp.key('flash_invert', 1.0, f_flash_cut)
        h_sp.key('evolution', 160.0, f_flash_cut, curve='linear')
        h_sp.key('evolution', 220.0, f_dark - 1)
        adj_top = spike_adj

    # 11. Sharp Flash-Cut into Dark-Mode 6 px CRT Scanline Observation (Phase 4)
    if enable_dark and use_fx:
        dk = {'seed': 9}
        dk.update(dark_options or {})
        dark_adj = comp.adjustment_layer(
            f'{name}_dark_adj', z=60, opacity=1.0, parent=adj_parent,
            effects=dark_effects(**dk),
        )
        core.show(dark_adj, [(f_dark, f_end)])
        adj_top = dark_adj

    # 12. Opening Chapter Card on top (Phase 1 -> dissolves cleanly into Phase 2)
    chap = editorial_chapter_card(
        f'{name}_chapter', chapter_cn, chapter_en, watermark=watermark,
        rect=(0, 0, fw, fh), palette=pal, cn_font=fonts['editorial'],
        en_font=fonts['acid'], mono_font=fonts['mono'], engine=eng,
        enter_frame=f0, hold_frames=f_chap_hold, dissolve_frames=d_diss,
        z=80, include_bg=include_paper if chapter_bg is None else bool(chapter_bg), collection=collection,
        curve_in=curve_in, curve_fade=curve_fade, strict_fonts=strict_fonts,
    )

    # Without a scope the topmost adjustment layer has collected the paper and the poster; with one, or with no
    # adjustment at all, the groups that are not inside an adjustment are attached to the root themselves.
    if scope is None and adj_top is not None:
        root_members = [adj_top, chap]
    else:
        root_members = [m for m in (paper, poster_grp, scope_grp) if m is not None] + [chap]
    root = core.group(name, root_members, z=1, collection=collection)
    _record_source(root.obj, 'reion_motion_sequence', {
        'frame_size': [fw, fh],
        'start_frame': f0,
        'duration_scale': sc_t,
        'include_paper': bool(include_paper),
        'enable': {'mosh': bool(enable_mosh), 'spike': bool(enable_spike), 'dark': bool(enable_dark)},
        'fx_scope': None if scope is None else sorted(scope),
        'nebula_seed': int(nebula_seed),
        'beats': {
            'chapter_start': f0,
            'chapter_end': f_chap_end,
            'board_start': f_board,
            'grid': f_grid,
            'code': f_code,
            'hero': f_hero,
            'nebula': f_nebula,
            'callouts': f_cv,
            'stars': f_stars,
            'perimeter': f_peri,
            'flash_in': f_flash_in,
            'mosh_start': f_mosh,
            'mosh_mid': f_mosh_mid,
            'mosh_hold': f_mosh_hold,
            'flash_cut': f_flash_cut,
            'dark_start': f_dark,
            'dark_settled': f_dark_settled,
            'end': f_end,
        },
    })
    return root
