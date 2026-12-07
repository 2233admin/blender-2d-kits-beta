"""Custom bake effects used by tests/bake (a module that registers them, imported again in the fresh Blender of the reopen test).

CALLS counts builder invocations per effect, so the tests can tell a cache hit (builder skipped) from a rebuild."""
import time

import numpy as np
from blender2dkits import bake, fx

CALLS = {}
LOG = []              # (effect, frame, params) per builder call
SLEEP = 0.12          # seconds a "heavy" builder takes per frame


def _count(name):
    CALLS[name] = CALLS.get(name, 0) + 1


def box_h_np(frame, gain, radius):
    """Mean of the colour over the 2r+1 pixels to the left and right (edges repeated), times gain; alpha untouched."""
    rgb = frame[..., :3].astype(np.float32)
    pad = np.pad(rgb, ((0, 0), (radius, radius), (0, 0)), mode='edge')
    acc = sum(pad[:, i:i + rgb.shape[1]] for i in range(2 * radius + 1)) / (2 * radius + 1)
    out = frame.copy()
    out[..., :3] = np.clip(acc * gain, 0.0, 1.0)
    return out


@fx.register('box_h', 'bake', [fx.Param('gain', 1.0, '', (0.0, None), 'gain on the colour'),
                               fx.Param('radius', 2, 'px', (1, 20), 'half width of the box', keyable=False, type='int')],
             'Horizontal box blur of the colour (a spatial test effect), times gain.')
def _box_h(frame, p, ctx):
    _count('box_h')
    LOG.append(('box_h', ctx.frame, dict(p), float(frame[..., :3].mean())))
    return box_h_np(frame, p['gain'], p['radius'])


@fx.register('slow_mul', 'bake', [fx.Param('factor', 1.0, '', (0.0, None), 'multiplier')], 'Multiply the colour (sleeps SLEEP s).')
def _slow_mul(frame, p, ctx):
    _count('slow_mul')
    time.sleep(SLEEP)
    out = frame.copy()
    out[..., :3] = np.clip(out[..., :3] * p['factor'], 0, 1)
    return out


@fx.register('frame_tint', 'bake', [fx.Param('k', 0.1, '', (0.0, None), 'darkening per frame')],
             'Darken by k per frame number (depends on ctx.frame).')
def _frame_tint(frame, p, ctx):
    _count('frame_tint')
    out = frame.copy()
    out[..., :3] = np.clip(out[..., :3] * (1.0 - p['k'] * ctx.frame), 0, 1)
    return out


@fx.register('static_mul', 'bake', [fx.Param('factor', 0.5, '', (0.0, None), 'multiplier')], 'Multiply; the result never depends on the frame.',
             frame_dependent=False)
def _static_mul(frame, p, ctx):
    _count('static_mul')
    out = frame.copy()
    out[..., :3] = np.clip(out[..., :3] * p['factor'], 0, 1)
    return out


@fx.register('bad_shape', 'bake', [], 'Returns an array of the wrong size.')
def _bad_shape(frame, p, ctx):
    return frame[:-1]


@fx.register('bad_nan', 'bake', [], 'Returns NaN.')
def _bad_nan(frame, p, ctx):
    out = frame.copy()
    out[0, 0, 0] = np.nan
    return out


def stripes(frame_rgba, p, ctx):
    """Procedural (no input): moving diagonal stripes, alpha = p['alpha']; (h, w, 4) float straight."""
    assert frame_rgba is None
    yy, xx = np.mgrid[0:ctx.height, 0:ctx.width]
    ph = ((xx + yy + p['speed'] * ctx.frame) % p['period']) / p['period']
    out = np.zeros((ctx.height, ctx.width, 4), np.float32)
    out[..., 0] = ph
    out[..., 1] = 1.0 - ph
    out[..., 2] = 0.25 + 0.5 * (ph > 0.5)
    out[..., 3] = p['alpha']
    return out
