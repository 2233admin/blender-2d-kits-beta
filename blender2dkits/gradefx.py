# SPDX-License-Identifier: GPL-3.0-or-later
"""blender2dkits.gradefx - ready-made colour-grading effects of After Effects / Fusion / DaVinci Resolve on native Blender nodes.

    from blender2dkits import core, fx, gradefx
    L = core.image_layer("hero", path, rect, effects=[
        fx.lumetri(exposure=0.3, contrast=20, temperature=15, saturation=110, vibrance=20),
        fx.color_balance(shadow_blue=20, highlight_red=10, preserve_luminosity=1),
        fx.hue_curves(saturation=[(0.0, 0.5), (0.33, 0.2), (0.66, 0.5)]),
        fx.unsharp_mask(80, 1.5), fx.halation(0.75, 18, 0.6)])
    fx.of(L)[0].key("exposure", 0.0, 1, curve="ease-out"); fx.of(L)[0].key("exposure", 1.0, 20)

Comp-stage effects registered here (``fx.<id>(...)``; every numeric parameter keyable with ``fx.of(L)[i].key``):

``color_balance``    AE Color Balance: shadow / midtone / highlight R, G, B balance -100..100 + Preserve Luminosity. The GIMP
                     model of Photoshop's Color Balance (masks over HSL lightness), on Separate / Combine Color (HSL) + Math.
``lumetri``          AE Lumetri Color, Basic + part of Creative: exposure, temperature, tint (Exposure + Color Balance 'White
                     Point' nodes in linear light), contrast (Color Correction node), highlights / shadows / whites / blacks
                     (tone polynomials), saturation, vibrance, faded film, sharpen.
``color_corrector``  Fusion Color Corrector: master + shadows / midtones / highlights gain, lift, gamma, contrast, saturation,
                     brightness, ranges, hue, blend: ONE CompositorNodeColorCorrection node (+ HSL hue rotation).
``hue_curves``       Fusion Hue Curves / Resolve Hue vs Hue, Hue vs Sat, Hue vs Lum: CompositorNodeHueCorrect with your points.
``unsharp_mask``     AE Unsharp Mask / Resolve Sharpen: out = c + amount (c - gaussian(c, radius)) where |c - blur| > threshold.
``halation``         Resolve Halation: highlights (luma threshold) -> big Gaussian -> red-orange tint -> screen / add onto the picture.

Importing this module registers the effects. A reopened .blend that uses them imports it by itself once the ids are in
`fx.BUILTIN_PROVIDERS`. See docs/gradefx.md.
"""
from __future__ import annotations

import math

from . import blur, core, fx
from .fx import Param, _choice, _is_num, _luma, _premul, _straight

__all__ = ['IDS', 'UNSHARP_SIGMA_PER_RADIUS', 'BALANCE_MASK', 'LUMETRI_CONTRAST_K', 'LUMETRI_TONE_K', 'LUMETRI_ENDS_K',
           'LUMETRI_MIRED_PER_UNIT', 'LUMETRI_TINT_PER_UNIT', 'LUMETRI_FADE_K', 'LUMETRI_SHARPEN_SIGMA', 'HALATION_COLOR']

IDS = ('color_balance', 'lumetri', 'color_corrector', 'hue_curves', 'unsharp_mask', 'halation')

UNSHARP_SIGMA_PER_RADIUS = 1.0
"""Gaussian sigma (px) per px of AE / Photoshop Unsharp Mask Radius. Photoshop's Radius is usually described as the sigma
of the blur; AE does not publish it. A GUESS until someone measures AE (blur a step with amount 100 %, fit the overshoot)."""

BALANCE_MASK = (0.25, 0.333, 0.7)
"""(a, b, scale) of the Color Balance range masks (GIMP's published model of Photoshop Color Balance): shadows fall from 1 to
0 over a ramp of width 2a centred at L = b, highlights rise likewise at L = 1 - b, midtones are the rest; each x scale."""

LUMETRI_CONTRAST_K = 0.6
"""Lumetri Contrast c -> linear contrast factor 1 + c / 100 * K about 0.5 (Color Correction node). A look guess."""
LUMETRI_TONE_K = 0.25
"""Lumetri Highlights / Shadows +-100 -> the peak lift / cut of their tone bumps (code values). A look guess."""
LUMETRI_ENDS_K = 0.2
"""Lumetri Whites / Blacks +-100 -> how far the white / black end moves (code values). A look guess."""
LUMETRI_MIRED_PER_UNIT = 1.0
"""Lumetri Temperature 1 unit = this many mired. Input white point of the White Point node: K = 1e6 / (1e6 / 6500 - T * 1.0)
(+100 -> 18580 K seen as white -> the picture warms; -100 -> 3940 K). A look guess."""
LUMETRI_TINT_PER_UNIT = 1.5
"""Lumetri Tint 1 unit = this many units of the White Point node's Tint (input tint = 10 + Tint * 1.5: a greener input white
adapted to D65 turns the picture magenta). A look guess."""
LUMETRI_FADE_K = 0.2
"""Lumetri Faded Film 100 -> black lifted by this much (c += K f (1 - c)^2). A look guess."""
LUMETRI_SHARPEN_SIGMA = 1.0
"""Lumetri Sharpen: unsharp mask of sigma 1 px, amount = Sharpen / 100. A look guess."""
HALATION_COLOR = (1.0, 0.25, 0.06, 1.0)
"""Default halation tint (red-orange, film halation look)."""

_EPS = 1e-6


def _zero(v, z=0.0):
    """True when `v` is a plain number equal to `z` (a keyed parameter is a socket and never 'zero')."""
    return _is_num(v) and v == z


def _sock(node, identifier):
    """The input socket with this identifier (several sockets of these nodes share a display name)."""
    for s in node.inputs:
        if s.identifier == identifier:
            return s
    raise KeyError(f'{node.bl_idname} has no input {identifier!r}')


def _hsl_join(g, h, s, l, a):
    n = fx._hsl(g, None, separate=False)
    for i, v in enumerate((h, s, l, a)):
        core.put(g.tree, n.inputs[i], v)
    return n.outputs[0]


def _hue_rotate_hsl(g, img, deg):
    """Straight image -> HSL hue + deg / 360 (exact hue rotation, saturation and lightness kept)."""
    m = fx._M(g)
    h, s, l, a = fx._hsl(g, img)
    return _hsl_join(g, g.op('FRACT', g.op('ADD', h, m('MULTIPLY', deg, 1 / 360))), s, l, a)


# =================================================================================================== color_balance

_RANGES = ('shadow', 'midtone', 'highlight')
_CHANNELS = ('red', 'green', 'blue')


def _balance_masks(g, L):
    """(shadows, midtones, highlights) mask sockets over the HSL lightness L, each already x scale (BALANCE_MASK)."""
    a, b, sc = BALANCE_MASK
    m = fx._M(g)
    up_lo = m('MULTIPLY_ADD', L, 1 / a, 0.5 - b / a, clamp=True)          # clamp((L - b) / a + 0.5)
    up_hi = m('MULTIPLY_ADD', L, 1 / a, 0.5 - (1 - b) / a, clamp=True)    # clamp((L + b - 1) / a + 0.5)
    sh = m('MULTIPLY', g.op('SUBTRACT', 1.0, up_lo), sc)
    mid = m('MULTIPLY', m('MULTIPLY', up_lo, g.op('SUBTRACT', 1.0, up_hi)), sc)
    hi = m('MULTIPLY', up_hi, sc)
    return sh, mid, hi


@fx.register('color_balance', 'comp',
             [Param(f'{r}_{c}', 0.0, '', (-100.0, 100.0), f'{r.capitalize()} {c.capitalize()} Balance, -100..100')
              for r in _RANGES for c in _CHANNELS]
             + [Param('preserve_luminosity', 0, '', (0, 1), '1 = Preserve Luminosity: the HSL lightness of every pixel is kept',
                      keyable=False, type='int')],
             'After Effects Color Balance (the Photoshop tool). GIMP\'s published model of it, on the straight colour: L = HSL '
             'lightness (max + min) / 2; masks w_s = 0.7 (1 - u1), w_m = 0.7 u1 (1 - u2), w_h = 0.7 u2 with u1 = clamp((L - 0.333) / '
             '0.25 + 0.5), u2 = clamp((L - 0.667) / 0.25 + 0.5); channel c += (shadow_c w_s + midtone_c w_m + highlight_c w_h) / 100, '
             'clamped. preserve_luminosity 1: the result\'s HSL lightness is replaced by the original L. Alpha unchanged.')
def _color_balance_fx(g, img, p, ctx):
    m = fx._M(g)
    if all(_zero(p[f'{r}_{c}']) for r in _RANGES for c in _CHANNELS):
        return img
    st = _straight(g, img)
    h0, s0, L, a = fx._hsl(g, st)
    masks = _balance_masks(g, L)
    rgb = g.split_color(st)[:3]
    out = []
    for c, ch in zip(_CHANNELS, rgb):
        terms = [(p[f'{r}_{c}'], w) for r, w in zip(_RANGES, masks) if not _zero(p[f'{r}_{c}'])]
        if not terms:
            out.append(ch)
            continue
        d = ch
        for v, w in terms:
            d = m('MULTIPLY_ADD', m('MULTIPLY', v, 0.01), w, d)
        out.append(g.clamp01(d))
    res = g.join_color(*out, a)
    if p['preserve_luminosity']:
        h, s, _l, _a = fx._hsl(g, res)
        res = _hsl_join(g, h, s, L, a)
    return _premul(g, res)


# =================================================================================================== unsharp mask (shared)

def _unsharp(g, img, amount, sigma, threshold):
    """Premultiplied `img` -> sharpened: c + amount (c - gaussian(c, sigma)) on R, G, B where |c - blur| > threshold
    (0..1 code values), clamped to 0..alpha; alpha unchanged. amount, sigma, threshold: numbers or sockets."""
    m = fx._M(g)
    if _zero(amount) or _zero(sigma):
        return img
    bl = blur.gaussian(g.tree, img, sigma) if _is_num(sigma) else blur.gaussian_calibrated(g.tree, img, sigma)
    r, gg, b, a = g.split_color(img)
    br, bg, bb, _ = g.split_color(bl)
    out = []
    for c, bc in zip((r, gg, b), (br, bg, bb)):
        d = g.op('SUBTRACT', c, bc)
        if not _zero(threshold):
            gate = g.op('GREATER_THAN', g.op('ABSOLUTE', d), threshold)
            d = g.op('MULTIPLY', d, gate)
        v = m('MULTIPLY_ADD', d, amount, c)
        out.append(g.op('MINIMUM', g.op('MAXIMUM', v, 0.0), a))
    return g.join_color(*out, a)


@fx.register('unsharp_mask', 'comp',
             [Param('amount', 50.0, '%', (0.0, 1000.0), 'Amount, percent (AE default 50)'),
              Param('radius', 1.0, 'px', (0.0, None), 'Radius; Gaussian sigma = radius * UNSHARP_SIGMA_PER_RADIUS (1.0, a guess)'),
              Param('threshold', 0.0, '', (0.0, 255.0), 'Threshold in 8-bit levels: only where |c - blur| > threshold / 255')],
             'After Effects Unsharp Mask (also Resolve Sharpen, Fusion Sharpen used as an unsharp mask). On premultiplied R, G, B: '
             'd = c - gaussian(c, sigma = radius * 1.0); out = clamp(c + amount / 100 * d, 0, alpha) where |d| > threshold / 255 '
             '(per channel, hard gate), else c. Alpha unchanged.')
def _unsharp_fx(g, img, p, ctx):
    m = fx._M(g)
    return _unsharp(g, img, m('MULTIPLY', p['amount'], 0.01), m('MULTIPLY', p['radius'], UNSHARP_SIGMA_PER_RADIUS),
                    m('MULTIPLY', p['threshold'], 1 / 255))


# =================================================================================================== lumetri

def _cubicish(m, x, ksh, khi, kwh, kbl):
    """x + ksh x (1-x)^2 + khi x^2 (1-x) + kwh x^2 + kbl (1-x)^2 (zero coefficients skipped), clamped."""
    ix = m('SUBTRACT', 1.0, x)
    d = 0.0
    if not _zero(ksh):
        d = m('ADD', d, m('MULTIPLY', m('MULTIPLY', m('MULTIPLY', x, ix), ix), ksh))
    if not _zero(khi):
        d = m('ADD', d, m('MULTIPLY', m('MULTIPLY', m('MULTIPLY', x, x), ix), khi))
    if not _zero(kwh):
        d = m('ADD', d, m('MULTIPLY', m('MULTIPLY', x, x), kwh))
    if not _zero(kbl):
        d = m('ADD', d, m('MULTIPLY', m('MULTIPLY', ix, ix), kbl))
    return m('ADD', x, d, clamp=True)


@fx.register('lumetri', 'comp',
             [Param('exposure', 0.0, 'stops', (-5.0, 5.0), 'Exposure, stops: linear light x 2^exposure (Exposure node)'),
              Param('contrast', 0.0, '', (-100.0, 100.0), 'Contrast -100..100: factor 1 + contrast / 100 * 0.6 about 0.5'),
              Param('highlights', 0.0, '', (-100.0, 100.0), 'Highlights -100..100: bump 6.75 x^2 (1 - x), peak at 2/3, +-0.25'),
              Param('shadows', 0.0, '', (-100.0, 100.0), 'Shadows -100..100: bump 6.75 x (1 - x)^2, peak at 1/3, +-0.25'),
              Param('whites', 0.0, '', (-100.0, 100.0), 'Whites -100..100: x^2 * 0.2 (moves the white end)'),
              Param('blacks', 0.0, '', (-100.0, 100.0), 'Blacks -100..100: (1 - x)^2 * 0.2 (moves the black end)'),
              Param('temperature', 0.0, '', (-100.0, 100.0), 'Temperature -100..100 (+ = warmer): White Point node, '
                    'input white K = 1e6 / (153.85 - temperature * 1.0)'),
              Param('tint', 0.0, '', (-100.0, 100.0), 'Tint -100..100 (+ = magenta): White Point node input tint = 10 + tint * 1.5'),
              Param('saturation', 100.0, '', (0.0, 200.0), 'Saturation 0..200 (100 = unchanged): luma mix factor saturation / 100'),
              Param('vibrance', 0.0, '', (-100.0, 100.0), 'Vibrance -100..100: extra factor 1 + vibrance / 100 * (1 - (max - min))'),
              Param('faded_film', 0.0, '', (0.0, 100.0), 'Creative Faded Film 0..100: c += faded_film / 100 * 0.2 * (1 - c)^2'),
              Param('sharpen', 0.0, '', (0.0, 100.0), 'Creative Sharpen 0..100: unsharp mask sigma 1 px, amount sharpen / 100')],
             'After Effects Lumetri Color, Basic Correction + Creative (faded film, sharpen, vibrance, saturation). Straight colour; '
             '1) exposure / temperature / tint in linear light: Convert Colorspace sRGB -> Linear Rec.709, Exposure node (x 2^exposure), '
             "Color Balance node 'White Point' (input temperature 1e6 / (1e6 / 6500 - T) K, input tint 10 + 1.5 tint, output "
             'D65), back to sRGB; 2) contrast: Color Correction node, master contrast 1 + 0.6 C / 100 (about 0.5); 3) per channel '
             'x -> clamp(x + 6.75 * 0.25 (sh x (1-x)^2 + hi x^2 (1-x)) + 0.2 (wh x^2 + bl (1-x)^2)), sliders / 100; 4) c = luma + '
             '(c - luma) * max(0, sat / 100 * (1 + vib / 100 (1 - (max - min)))); 5) faded film c += 0.2 f / 100 (1 - c)^2; '
             '6) sharpen = unsharp_mask(sharpen %, sigma 1). Every factor is a look guess (Adobe does not publish the curves).')
def _lumetri_fx(g, img, p, ctx):
    m = fx._M(g)
    keys = ('exposure', 'contrast', 'highlights', 'shadows', 'whites', 'blacks', 'temperature', 'tint', 'vibrance',
            'faded_film', 'sharpen')
    if all(_zero(p[k]) for k in keys) and _zero(p['saturation'], 100.0):
        return img
    cur = _straight(g, img)
    ex, te, ti = p['exposure'], p['temperature'], p['tint']
    if not (_zero(ex) and _zero(te) and _zero(ti)):
        cv = g.node('CompositorNodeConvertColorSpace', 'sRGB to linear')
        cv.from_color_space, cv.to_color_space = 'sRGB', 'Linear Rec.709'
        core.put(g.tree, cv.inputs[0], cur)
        cur = cv.outputs[0]
        if not _zero(ex):
            n = g.node('CompositorNodeExposure', 'Exposure')
            core.put(g.tree, n.inputs['Image'], cur)
            core.put(g.tree, n.inputs['Exposure'], ex)
            cur = n.outputs[0]
        if not (_zero(te) and _zero(ti)):
            n = g.node('CompositorNodeColorBalance', 'White balance (temperature / tint)')
            n.inputs['Type'].default_value = 'White Point'
            core.put(g.tree, n.inputs['Image'], cur)
            mired = m('SUBTRACT', 1e6 / 6500.0, m('MULTIPLY', te, LUMETRI_MIRED_PER_UNIT))
            core.put(g.tree, _sock(n, 'Input Temperature'), m('DIVIDE', 1e6, mired))
            core.put(g.tree, _sock(n, 'Input Tint'), m('ADD', 10.0, m('MULTIPLY', ti, LUMETRI_TINT_PER_UNIT)))
            _sock(n, 'Output Temperature').default_value = 6500.0
            _sock(n, 'Output Tint').default_value = 10.0
            cur = n.outputs[0]
        cv = g.node('CompositorNodeConvertColorSpace', 'linear to sRGB')
        cv.from_color_space, cv.to_color_space = 'Linear Rec.709', 'sRGB'
        core.put(g.tree, cv.inputs[0], cur)
        cur = cv.outputs[0]
    if not _zero(p['contrast']):
        n = g.node('CompositorNodeColorCorrection', 'Contrast')
        core.put(g.tree, n.inputs['Image'], cur)
        core.put(g.tree, _sock(n, 'Master Contrast'), m('ADD', 1.0, m('MULTIPLY', p['contrast'], LUMETRI_CONTRAST_K / 100)))
        cur = n.outputs[0]
    r, gg, b, a = g.split_color(cur)
    rgb = [g.clamp01(c) for c in (r, gg, b)]
    tk = 6.75 * LUMETRI_TONE_K / 100
    ksh, khi = m('MULTIPLY', p['shadows'], tk), m('MULTIPLY', p['highlights'], tk)
    kwh, kbl = m('MULTIPLY', p['whites'], LUMETRI_ENDS_K / 100), m('MULTIPLY', p['blacks'], LUMETRI_ENDS_K / 100)
    if not all(_zero(k) for k in (ksh, khi, kwh, kbl)):
        rgb = [_cubicish(m, c, ksh, khi, kwh, kbl) for c in rgb]
    sat, vib = p['saturation'], p['vibrance']
    if not (_zero(sat, 100.0) and _zero(vib)):
        f = m('MULTIPLY', sat, 0.01)
        if not _zero(vib):
            spread = m('SUBTRACT', m('MAXIMUM', m('MAXIMUM', rgb[0], rgb[1]), rgb[2]),
                       m('MINIMUM', m('MINIMUM', rgb[0], rgb[1]), rgb[2]))
            f = m('MULTIPLY', f, m('ADD', 1.0, m('MULTIPLY', m('MULTIPLY', vib, 0.01), m('SUBTRACT', 1.0, spread))))
            f = m('MAXIMUM', f, 0.0)
        lum = _luma(m, *rgb)
        rgb = [m('MULTIPLY_ADD', m('SUBTRACT', c, lum), f, lum, clamp=True) for c in rgb]
    fade = p['faded_film']
    if not _zero(fade):
        kf = m('MULTIPLY', fade, LUMETRI_FADE_K / 100)
        rgb = [m('MULTIPLY_ADD', m('MULTIPLY', m('SUBTRACT', 1.0, c), m('SUBTRACT', 1.0, c)), kf, c, clamp=True) for c in rgb]
    out = _premul(g, g.join_color(*rgb, a))
    sh = p['sharpen']
    if not _zero(sh):
        out = _unsharp(g, out, m('MULTIPLY', sh, 0.01), LUMETRI_SHARPEN_SIGMA, 0.0)
    return out


# =================================================================================================== color_corrector

_CC_RANGES = ('master', 'shadows', 'midtones', 'highlights')
_CC_SOCKET = {'master': 'Master', 'shadows': 'Shadows', 'midtones': 'Midtones', 'highlights': 'Highlights'}
_CC_PARAMS = (('gain', 1.0, (0.0, None), 'Gain: multiply'),
              ('lift', 0.0, (-1.0, 1.0), 'Lift: c (1 - lift) + lift (raises the blacks, white stays)'),
              ('gamma', 1.0, (0.01, None), 'Gamma: c^(1 / gamma), > 1 brightens'),
              ('contrast', 1.0, (0.0, None), 'Contrast: 0.5 + (c - 0.5) * contrast'),
              ('saturation', 1.0, (0.0, None), 'Saturation: luma + (c - luma) * saturation'),
              ('brightness', 0.0, (-1.0, 1.0), 'Brightness: added (code values)'))


@fx.register('color_corrector', 'comp',
             [Param(f'{r}_{k}', dv, '', rng, f'{r.capitalize()} {doc}') for r in _CC_RANGES for k, dv, rng, doc in _CC_PARAMS]
             + [Param('shadows_end', 0.2, '', (0.0, 1.0), 'Ranges: where shadows hand over to midtones (node Midtones Start)'),
                Param('highlights_start', 0.7, '', (0.0, 1.0), 'Ranges: where midtones hand over to highlights (node Midtones End)'),
                Param('hue', 0.0, 'deg', (None, None), 'Master Hue, degrees (Fusion Hue in turns x 360): HSL hue rotation'),
                Param('blend', 1.0, '', (0.0, 1.0), 'Blend: share of the corrected colour (node Mask)')],
             'Fusion Color Corrector (Correction tab: Master / Shadows / Midtones / Highlights; Ranges; Blend) on ONE '
             'CompositorNodeColorCorrection node, straight colour. Per range r: node Gain_r = gain_r (1 - lift_r), Offset_r = lift_r + '
             'brightness_r, Gamma_r, Contrast_r, Saturation_r as given. Blender: level = (R + G + B) / 3 picks shadows / midtones / '
             'highlights weights (linear ramps 0.2 wide around Midtones Start / End); each control = weighted range value, then '
             'x master (+ master for Offset); c = luma + sat (c - luma); c = 0.5 + (c - 0.5) contrast; c = (c gain + offset)^(1 / gamma); '
             'out = lerp(in, c, blend). Then hue: HSL hue + hue / 360. Clamped 0..1.')
def _color_corrector_fx(g, img, p, ctx):
    m = fx._M(g)
    neutral = all(_zero(p[f'{r}_{k}'], dv) for r in _CC_RANGES for k, dv, _, _ in _CC_PARAMS)
    if (neutral and _zero(p['hue'])) or _zero(p['blend']):
        return img
    st = cur = _straight(g, img)
    hue, blend = p['hue'], p['blend']
    node_blend = _zero(hue)                       # no hue rotation: the node's own Mask does the blend
    if not neutral:
        n = g.node('CompositorNodeColorCorrection', 'Color Corrector')
        core.put(g.tree, n.inputs['Image'], cur)
        core.put(g.tree, _sock(n, 'Mask'), blend if node_blend else 1.0)
        for r in _CC_RANGES:
            s = _CC_SOCKET[r]
            lift = p[f'{r}_lift']
            core.put(g.tree, _sock(n, f'{s} Gain'), m('MULTIPLY', p[f'{r}_gain'], m('SUBTRACT', 1.0, lift)))
            core.put(g.tree, _sock(n, f'{s} Offset'), m('ADD', lift, p[f'{r}_brightness']))
            for k in ('gamma', 'contrast', 'saturation'):
                core.put(g.tree, _sock(n, f'{s} {k.capitalize()}'), p[f'{r}_{k}'])
        core.put(g.tree, _sock(n, 'Midtones Start'), p['shadows_end'])
        core.put(g.tree, _sock(n, 'Midtones End'), p['highlights_start'])
        cur = n.outputs[0]
    if not node_blend:
        cur = _hue_rotate_hsl(g, cur, hue)
        if not _zero(blend, 1.0):                  # blend the whole correction (node + hue) with the original
            o4, c4 = g.split_color(st), g.split_color(cur)
            cur = g.join_color(*(m('MULTIPLY_ADD', m('SUBTRACT', c, o), blend, o) for o, c in zip(o4[:3], c4[:3])), o4[3])
    r_, g_, b_, a = g.split_color(cur)
    return _premul(g, g.join_color(g.clamp01(r_), g.clamp01(g_), g.clamp01(b_), a))


# =================================================================================================== hue_curves

_FLAT = ((0.0, 0.5), (1.0, 0.5))
_CURVE_INTERP = {'smooth': 'AUTO', 'linear': 'VECTOR'}


def _norm_hue_points(v):
    """[(hue 0..1, y 0..1), ...] -> sorted tuple with points at hue 0 and 1 (the curve wraps: missing ends get the value
    on the straight line from the last point to the first point + 1)."""
    if v is None:
        return _FLAT
    if not isinstance(v, (list, tuple)) or not v:
        raise ValueError('a hue curve is a list of (hue, y) points, 0..1')
    pts = fx._curve_points(v, 'hue curve', 'hue', 'hue in turns: degrees / 360; y 0.5 = unchanged')
    (xf, yf), (xl, yl) = pts[0], pts[-1]
    span = xf + 1.0 - xl
    yw = yl if span < 1e-9 else yl + (yf - yl) * (1.0 - xl) / span
    if xf > 1e-9:
        pts.insert(0, (0.0, yw))
    if xl < 1 - 1e-9:
        pts.append((1.0, yw))
    if len(pts) == 1:
        pts = [(0.0, pts[0][1]), (1.0, pts[0][1])]
    return tuple(pts)


def _norm_hue_curves(v):
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise ValueError('hue curves data is (hue, saturation, luminance), each a list of (hue, y) points')
    return tuple(_norm_hue_points(c) for c in v)


def _hue_curves_factory(hue=None, saturation=None, luminance=None, mix=1.0, interpolation='smooth', **kw):
    if kw:
        raise ValueError(f'fx.hue_curves has no parameter(s) {sorted(kw)} (hue, saturation, luminance, mix, interpolation)')
    return {'points': (hue, saturation, luminance), 'mix': mix, 'interpolation': interpolation}


@fx.register('hue_curves', 'comp',
             [Param('points', (_FLAT,) * 3, '', (None, None), 'control points (hue, saturation, luminance): each [(hue, y), ...] '
                    'in 0..1, y 0.5 = unchanged (fx.hue_curves(hue=, saturation=, luminance=); a missing curve is flat)',
                    keyable=False, type='data', normalize=_norm_hue_curves),
              Param('mix', 1.0, '', (0.0, 1.0), 'share of the corrected colour (Hue Correct node Factor); key this, not the points'),
              Param('interpolation', 'smooth', '', (None, None), "'smooth' (Auto handles) or 'linear' (straight segments)",
                    keyable=False, type='data', normalize=_choice('interpolation', tuple(_CURVE_INTERP)))],
             'Fusion Hue Curves / Resolve Hue vs Hue, Hue vs Sat, Hue vs Lum on CompositorNodeHueCorrect (HSV, straight colour). '
             'x = the pixel\'s HSV hue 0..1 (0 red, 1/3 green, 2/3 blue); hue curve: H += y - 0.5 (turns: y = 0.5 + degrees / 360); '
             'saturation curve: S *= 2 y; luminance curve: V *= 2 y (HSV value). Points at hue 0 and 1 are added so the curve wraps.',
             factory=_hue_curves_factory)
def _hue_curves_fx(g, img, p, ctx):
    pts, mix = p['points'], p['mix']
    if all(c == _FLAT for c in pts) or _zero(mix):
        return img
    n = g.node('CompositorNodeHueCorrect', 'Hue Curves')
    mp = n.mapping
    mp.extend = 'HORIZONTAL'
    ht = _CURVE_INTERP[p['interpolation']]
    for cv, cpts in zip(mp.curves, pts):              # curves 0 = hue, 1 = saturation, 2 = value
        fx._set_curve_points(cv, cpts, ht)
    mp.update()
    core.put(g.tree, n.inputs['Factor'], mix)
    core.put(g.tree, n.inputs['Image'], _straight(g, img))
    return _premul(g, n.outputs[0])


# =================================================================================================== halation

_HAL_MODES = ('screen', 'add')
_HAL_OUTPUTS = ('composite', 'halation_only')


@fx.register('halation', 'comp',
             [Param('threshold', 0.7, '', (0.0, 1.0), 'luma (straight colour) above which a pixel scatters'),
              Param('spread', 20.0, 'px', (0.0, None), 'Gaussian sigma of the scatter, px'),
              Param('strength', 0.6, '', (0.0, None), 'gain on the blurred highlights'),
              Param('softness', 0.1, '', (0.0, 1.0), 'width of the threshold ramp above the threshold (0 = hard)'),
              Param('color', HALATION_COLOR, '', (None, None), 'halation tint, straight sRGB (red-orange by default)',
                    keyable=False, type='color'),
              Param('mode', 'screen', '', (None, None), "'screen' (o + g - o g) or 'add' (clamp(o + g))", keyable=False,
                    type='data', normalize=_choice('mode', _HAL_MODES)),
              Param('output', 'composite', '', (None, None), "'composite' (default: the glow on the picture) or 'halation_only' "
                    "(the glow alone, premultiplied, on transparent: grade it, mask it, or put it on another layer yourself)",
                    keyable=False, type='data', normalize=_choice('output', _HAL_OUTPUTS))],
             'Resolve Halation (film: light scattered back through the red layer glows red-orange around highlights, most '
             'visible on the dark side of an edge). m = clamp((L - threshold) / softness) on the straight luma; h = gaussian(m * '
             'alpha, spread) (premultiplied mask); gA = clamp(h * strength * color.a), glow = (gA * color.rgb, gA); '
             "out = screen(original, glow) on premultiplied RGBA ('add': clamp(o + g)); output 'halation_only' returns the glow alone.")
def _halation_fx(g, img, p, ctx):
    m = fx._M(g)
    k = p['strength']
    if _zero(k) or _zero(p['spread']):
        return img
    r, gg, b, a = g.split_color(img)
    lum = m('DIVIDE', _luma(m, r, gg, b), m('MAXIMUM', a, _EPS))
    t, soft = p['threshold'], p['softness']
    mask = m('DIVIDE', m('SUBTRACT', lum, t), m('MAXIMUM', soft, _EPS), clamp=True)
    src = g.op('MULTIPLY', mask, a)
    sig = p['spread']
    one = g.join_color(src, src, src, 1.0)
    bl = blur.gaussian(g.tree, one, sig) if _is_num(sig) else blur.gaussian_calibrated(g.tree, one, sig)
    h = g.split_color(bl)[0]
    col = p['color']
    gA = m('MULTIPLY', h, m('MULTIPLY', k, col[3]), clamp=True)
    glow = [m('MULTIPLY', gA, col[i]) for i in range(3)] + [gA]
    if p['output'] == 'halation_only':
        return g.join_color(*glow)
    o = (r, gg, b, a)
    if p['mode'] == 'add':
        out = [m('ADD', oc, gc, clamp=True) for oc, gc in zip(o, glow)]
    else:
        out = [m('SUBTRACT', m('ADD', oc, gc), m('MULTIPLY', oc, gc)) for oc, gc in zip(o, glow)]
    return g.join_color(*out)
