"""Editable motion presets, After Effects temporal handles, and curve previews."""
import math
import re
from pathlib import Path

from .easing import Easing as _Easing, _bisect_bezier, _circle_in, _sine_in

__all__ = ['PRESETS', 'ae_ease', 'describe', 'speed_profile', 'preview_png']

# easings.net CSS control points, in / out / in-out order.
_FAMILIES = {
    'sine': ((.12, 0, .39, 0), (.61, 1, .88, 1), (.37, 0, .63, 1)),
    'quad': ((.11, 0, .5, 0), (.5, 1, .89, 1), (.45, 0, .55, 1)),
    'cubic': ((.32, 0, .67, 0), (.33, 1, .68, 1), (.65, 0, .35, 1)),
    'quart': ((.5, 0, .75, 0), (.25, 1, .5, 1), (.76, 0, .24, 1)),
    'quint': ((.64, 0, .78, 0), (.22, 1, .36, 1), (.83, 0, .17, 1)),
    'expo': ((.7, 0, .84, 0), (.16, 1, .3, 1), (.87, 0, .13, 1)),
    'circ': ((.55, 0, 1, .45), (0, .55, .45, 1), (.85, 0, .15, 1)),
    'back': ((.36, 0, .66, -.56), (.34, 1.56, .64, 1), (.68, -.6, .32, 1.6)),
}
PRESETS = {f'ease-{direction}-{family}': points for family, variants in _FAMILIES.items()
           for direction, points in zip(('in', 'out', 'in-out'), variants)}
_ALIASES = {name.replace('-', ''): name for name in PRESETS}
PRESETS.update({
    'pop': (.2, 1.48, .38, 1), 'settle': (.22, 1.16, .45, 1),
    'snappy': (.16, .88, .25, 1), 'gentle': (.32, .12, .62, 1),
    'anticipate': (.48, -.36, .78, .5), 'whip': (.78, 0, .94, .35),
    'drift': (.38, .28, .62, .72), 'glide': (.18, .54, .42, 1),
    'lift': (.28, .04, .32, 1), 'brake': (.1, .8, .18, 1),
    'easy-ease': (.3333, 0, .6667, 1), 'easy-ease-in': (0, 0, .6667, 1),
    'easy-ease-out': (.3333, 0, 1, 1),
})

_NATIVE = {f'{family}-{direction}': (family.upper(), 'EASE_' + direction.upper().replace('-', '_'))
           for family in (*_FAMILIES, 'elastic', 'bounce') for direction in ('in', 'out', 'in-out')}
_DEFAULTS = {'BACK': {'back': 1.70158}, 'ELASTIC': {'amplitude': .8, 'period': 4.1}}


def _native_spec(curve):
    """Canonical store form is a name or (name, options), both JSON-safe."""
    if isinstance(curve, dict):
        name = curve.get('name')
        options = {k: v for k, v in curve.items() if k != 'name'}
    elif isinstance(curve, (list, tuple)) and len(curve) == 2 and isinstance(curve[1], dict):
        name, options = curve
    elif isinstance(curve, str) and curve in _NATIVE:
        return curve
    else:
        return None
    if not isinstance(name, str) or name not in _NATIVE:
        raise ValueError(f'unknown native easing {name!r}')
    mode = _NATIVE[name][0]
    if mode == 'BACK' and 'amplitude' in options:
        options = dict(options)
        if 'back' in options:
            raise ValueError('supply back or amplitude, not both')
        options['back'] = options.pop('amplitude')
    allowed = _DEFAULTS.get(mode, {})
    if options.keys() - allowed.keys():
        raise ValueError(f'{name} accepts {list(allowed)}')
    options = {k: float(v) for k, v in options.items()}
    if any(not math.isfinite(v) for v in options.values()):
        raise ValueError('native easing parameters must be finite')
    return (name, options) if options else name


_CSS_PRESETS = {
    'linear': 'linear',
    'ease': (0.25, 0.1, 0.25, 1.0),
    'ease-in': (0.42, 0.0, 1.0, 1.0),
    'ease-out': (0.0, 0.0, 0.58, 1.0),
    'ease-in-out': (0.42, 0.0, 0.58, 1.0),
    'step': 'step',
}


def _parse_curve(curve):
    """Resolve a curve to a mode, Bezier controls, or a native easing specification."""
    if isinstance(curve, str):
        c = curve.strip().lower()
        c = _ALIASES.get(c, c)
        if c in _NATIVE:
            return c
        if c in _CSS_PRESETS:
            return _CSS_PRESETS[c]
        if c in PRESETS:
            return PRESETS[c]
        m = re.fullmatch(r'cubic-bezier\(([^)]*)\)', c)
        if m:
            curve = [float(v) for v in m.group(1).split(',')]
        else:
            raise ValueError(f'unknown curve {curve!r}; use {sorted(_CSS_PRESETS.keys() | PRESETS.keys() | _NATIVE.keys())}, (x1,y1,x2,y2) or cubic-bezier(...)')
    native = _native_spec(curve)
    if native is not None:
        return native
    c = tuple(float(v) for v in curve)
    if len(c) != 4:
        raise ValueError('a cubic-bezier curve needs 4 numbers')
    if not (0.0 <= c[0] <= 1.0 and 0.0 <= c[2] <= 1.0):
        raise ValueError('cubic-bezier x1 and x2 must be within 0..1')
    return 'linear' if c == (0.0, 0.0, 1.0, 1.0) else c


def _bezier_value(c, t):
    """CSS timing function value at progress t (0..1): solves x(s) = t by bisection, returns y(s). 'step' returns 0
    until t reaches 1 (step-end)."""
    if c == 'linear':
        return t
    if c == 'step':
        return 1.0 if t >= 1.0 else 0.0
    if _native_spec(c) is not None:
        raise ValueError('use curves.speed_profile or preview_png for native easing')
    x1, y1, x2, y2 = c
    if t <= 0:
        return 0.0
    if t >= 1:
        return 1.0

    def b(s, a, d):
        return 3 * (1 - s) ** 2 * s * a + 3 * (1 - s) * s * s * d + s ** 3
    return b(_bisect_bezier(t, lambda s: b(s, x1, x2), 0., 1., 80), y1, y2)


def _apply_native(key, spec):
    name, options = (spec, {}) if isinstance(spec, str) else spec
    mode, direction = _NATIVE[name]
    key.interpolation = mode
    key.easing = direction
    for prop, value in (_DEFAULTS.get(mode, {}) | options).items():
        setattr(key, prop, value)


def _read_native(key):
    name = key.interpolation.lower() + '-' + key.easing.removeprefix('EASE_').lower().replace('_', '-')
    if name not in _NATIVE:
        return None
    options = {prop: getattr(key, prop) for prop, default in _DEFAULTS.get(key.interpolation, {}).items()
               if not math.isclose(getattr(key, prop), default, abs_tol=1e-6)}
    return {'name': name, **options} if options else name


def ae_ease(out_influence=33.33, in_influence=33.33, out_speed=0.0, in_speed=0.0,
            value_delta=None, duration_frames=None, fps=None):
    """AE temporal influence (%) and signed speed (value units/sec) for a scalar segment."""
    a, b = out_influence / 100, in_influence / 100
    if not (0 <= a <= 1 and 0 <= b <= 1):
        raise ValueError('influence must be within 0..100 percent')
    if not (math.isfinite(out_speed) and math.isfinite(in_speed)):
        raise ValueError('speeds must be finite')
    scale = 0
    if out_speed or in_speed:
        if not value_delta or not duration_frames or duration_frames <= 0 or not fps or fps <= 0:
            raise ValueError('nonzero speeds need a nonzero value_delta and positive duration_frames and fps')
        if not all(math.isfinite(v) for v in (duration_frames, fps, value_delta)):
            raise ValueError('duration_frames, fps and value_delta must be finite')
        scale = duration_frames / fps / value_delta
    return a, a * out_speed * scale, round(1 - b, 15), 1 - b * in_speed * scale


def _elastic_in(t, amplitude, period):
    """Normalized rise over the preview's unit change and 30-frame duration."""
    import numpy as np
    frames_from_peak = (t - 1) * 30
    amplitude = max(0., amplitude)  # Keyframe.amplitude RNA lower bound
    if amplitude < 1:
        phase = period / 4
        # Blender blends back to full strength over the quarter-wave nearest the peak.
        distance = np.minimum(1., np.abs(frames_from_peak / phase))
        strength = 1 + (amplitude - 1) * distance
    else:
        phase = period * math.asin(1 / amplitude) / math.tau
        strength = amplitude
    angle = (frames_from_peak - phase) * (math.tau / period)
    return -strength * np.exp2(10 * (t - 1)) * np.sin(angle)


def _native_in(mode, t, options, in_out):
    """Rising half used by Blender's BLI easing equations (blenlib/intern/easing.cc)."""
    import numpy as np
    if mode == 'QUAD':
        return _Easing.quad(t)
    powers = {'CUBIC': 3, 'QUART': 4, 'QUINT': 5}
    if mode in powers:
        return t ** powers[mode]
    if mode == 'SINE':
        return _sine_in(t, np.cos)
    if mode == 'CIRC':
        return _circle_in(t, np.sqrt)
    if mode == 'EXPO':
        return np.expm1(t * (10 * math.log(2))) / 1023
    if mode == 'BACK':
        back = options['back'] * (1.525 if in_out else 1)
        return _Easing.back(back)(t)
    if mode == 'BOUNCE':
        # Reflect the four parabolic arcs of ease-out about the midpoint.
        u = (1 - t) * 2.75
        bounce = np.select([u < 1, u < 2, u < 2.5],
                           [u*u, (u - 1.5)**2 + .75, (u - 2.25)**2 + .9375],
                           default=(u - 2.625)**2 + .984375)
        return 1 - bounce
    if mode == 'ELASTIC':
        period = options['period'] or 30 * (.45 if in_out else .3)
        return _elastic_in(t, options['amplitude'], period)
    raise ValueError(f'unknown native mode {mode!r}')


def _native_samples(spec, times):
    import numpy as np
    name, options = (spec, {}) if isinstance(spec, str) else spec
    mode, direction = _NATIVE[name]
    options = _DEFAULTS.get(mode, {}) | options
    if direction == 'EASE_IN_OUT':
        if mode == 'SINE':
            return (1 - np.cos(math.pi * times)) / 2
        folded = 2 * np.minimum(times, 1 - times)
        half = .5 * _native_in(mode, folded, options, True)
        values = np.where(times < .5, half, 1 - half)
    elif direction == 'EASE_OUT':
        values = 1 - _native_in(mode, 1 - times, options, False)
    else:
        values = _native_in(mode, times, options, False)
    # Elastic has exact keyed endpoints even when its damped sine has a residual.
    values[0], values[-1] = 0., 1.
    return values


def _samples(curve, n):
    """Sample a unit change over 30 frames, including both endpoints."""
    import numpy as np
    if n < 2:
        raise ValueError('at least two samples required')
    c = _parse_curve(curve)
    times = np.linspace(0, 1, n)
    native = _native_spec(c)
    if native is not None:
        return _native_samples(native, times)
    return np.array([_bezier_value(c, t) for t in times])


def speed_profile(curve, n=101):
    """Return n signed slopes at evenly spaced times, estimated by finite differences."""
    import numpy as np
    return (np.gradient(_samples(curve, n)) * (n - 1)).tolist()


def describe(curve):
    """Describe the direction of travel, approximate peak speed and AE handle equivalents."""
    import numpy as np
    c = _parse_curve(curve)
    values = _samples(c, 201)
    slopes = np.gradient(values) * 200
    peak = int(np.argmax(np.abs(slopes)))
    timing = ('Constant speed.' if np.ptp(slopes) < 1e-7 else
              f'Peak speed is about {abs(slopes[peak]):.2f}x average at {peak / 2:g}% of the segment.')
    if c == 'step':
        return 'Holds until the final key, then jumps. AE equivalent: Hold.'
    if min(values) < -1e-5:
        timing += ' Pulls back before advancing.'
    if max(values) > 1.00001:
        timing += ' Crosses the target and returns.'
    if _native_spec(c) is not None:
        return timing + ' Native easing has no single pair of AE temporal handles.'
    x1, y1, x2, y2 = (1/3, 1/3, 2/3, 2/3) if c == 'linear' else c
    def slope(x, y, next_x, next_y):
        if x:
            return y / x
        if y:
            return math.copysign(math.inf, y)
        if next_x:
            return next_y / next_x
        return math.copysign(math.inf, next_y) if next_y else 1
    start = slope(x1, y1, x2, y2)
    end = slope(1-x2, 1-y2, 1-x1, 1-y1)
    return (f'{timing} AE outgoing/incoming influence {100*x1:g}% / {100*(1-x2):g}%, '
            f'signed speed {start:.3g}x / {end:.3g}x the mean velocity.')


def preview_png(curves_list, path):
    """Draw labelled value and signed speed plots for a unit change over 30 frames."""
    import numpy as np
    from . import check
    curves = list(curves_list)
    if not curves:
        raise ValueError('supply at least one curve')
    values = np.array([_samples(c, 241) for c in curves])
    speeds = np.gradient(values, axis=1) * 240
    colors = [(29, 97, 166), (188, 63, 44), (20, 127, 92), (127, 73, 165), (154, 103, 10)]
    canvas = np.full((220 + 14 * len(curves), 640, 3), 250, np.uint8)
    ink = (40, 47, 55)
    for left, title, data in ((48, 'Value', values), (366, 'Speed (x mean)', speeds)):
        check._draw_text(canvas, left, 8, title, ink)
        low, high = min(0., data.min()), max(1., data.max())
        def row(v):
            return np.rint(178 - 140 * (v-low)/(high-low)).astype(int)
        for level in sorted({low, 0., high}):
            y = row(level)
            canvas[y, left:left+241] = (182, 188, 194)
            check._draw_text(canvas, left-44, y-3, f'{level:.2g}', ink, 1)
        for i, series in enumerate(data):
            ys = row(series)
            for x, (a, b) in enumerate(zip(ys, ys[1:])):
                canvas[min(a,b):max(a,b)+1, left+x] = colors[i % len(colors)]
        check._draw_text(canvas, left, 187, '0%          segment time           100%', ink, 1)
    for i, curve in enumerate(curves):
        color = colors[i % len(colors)]
        check._draw_text(canvas, 48, 213+14*i, str(curve), color, 1)
    return Path(check.write_png(path, canvas))
