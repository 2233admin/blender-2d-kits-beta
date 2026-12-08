# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared helpers for the NumPy kits: blend modes and "paint onto a transparent layer" output.

Several kits draw straight onto an RGB frame (``compose_inspection_boxes``, ``compose_data_slices``,
``draw_code_marquee_bars``, ``draw_precision_1px_punct``).  ``output='layer'`` / ``output='mask'`` lets the caller get the
painted elements as their own RGBA layer (or just the alpha) instead of baked into a frame, so a later step can give the
elements a blend mode, an opacity, a curve, or more effects (``core.image_layer(name, array=rgba, ...)``).

The layer is recovered without touching any drawing code: the same paint function runs once on an all-black and once on an
all-white canvas.  For source-over drawing, ``black = colour * alpha`` and ``white = colour * alpha + (1 - alpha)``, so
``alpha = 1 - mean(white - black)`` and ``colour = black / alpha``.  Because that only holds for plain source-over,
layer output always paints with the ``normal`` blend mode (blend the finished layer with ``core.image_layer(blend=...)``).
"""
import numpy as np

__all__ = ['OUTPUTS', 'BLEND_MODES', 'check_output', 'blend_rgb', 'paint_to_layer']

OUTPUTS = ('frame', 'layer', 'mask')
BLEND_MODES = ('normal', 'screen', 'multiply', 'overlay', 'add', 'soft_light')


def check_output(output) -> str:
    out = str(output).strip().lower()
    if out not in OUTPUTS:
        raise ValueError(f'unknown output {output!r}; expected one of {OUTPUTS}')
    return out


def blend_rgb(base: np.ndarray, src: np.ndarray, mode: str) -> np.ndarray:
    """Blend float32 [0, 1] RGB ``src`` over ``base`` with a named blend mode (``BLEND_MODES``)."""
    m = str(mode).strip().lower()
    if m == 'normal':
        return src
    if m == 'screen':
        return 1.0 - (1.0 - base) * (1.0 - src)
    if m == 'multiply':
        return base * src
    if m == 'overlay':
        return np.where(base < 0.5, 2.0 * base * src, 1.0 - 2.0 * (1.0 - base) * (1.0 - src))
    if m == 'add':
        return np.clip(base + src, 0.0, 1.0)
    if m == 'soft_light':
        d = np.where(base <= 0.25, ((16.0 * base - 12.0) * base + 4.0) * base, np.sqrt(np.maximum(base, 0.0)))
        return np.clip(np.where(src <= 0.5, base - (1.0 - 2.0 * src) * base * (1.0 - base),
                                base + (2.0 * src - 1.0) * (d - base)), 0.0, 1.0)
    raise ValueError(f'unknown blend_mode {mode!r}; expected one of {BLEND_MODES}')


def paint_to_layer(paint, height: int, width: int, output: str, *, as_u8: bool = True):
    """Run ``paint(canvas) -> canvas`` (float32 HxWx3 in [0, 1], source-over drawing only) on black and on white and return
    the painted elements alone: ``output='layer'`` -> straight-alpha RGBA (uint8, or float32 in [0, 1] when ``as_u8`` is
    False), ``output='mask'`` -> float32 HxW alpha."""
    blk = np.asarray(paint(np.zeros((height, width, 3), dtype=np.float32)), dtype=np.float32)
    wht = np.asarray(paint(np.ones((height, width, 3), dtype=np.float32)), dtype=np.float32)
    alpha = np.clip(1.0 - (wht - blk).mean(axis=2), 0.0, 1.0)
    # Rounding noise: treat a vanishing alpha as exactly transparent so empty areas stay clean.
    alpha = np.where(alpha < 1e-4, 0.0, alpha).astype(np.float32)
    if output == 'mask':
        return alpha
    rgb = np.where(alpha[..., None] > 0.0, blk / np.maximum(alpha[..., None], 1e-4), 0.0)
    rgba = np.concatenate([np.clip(rgb, 0.0, 1.0), alpha[..., None]], axis=2).astype(np.float32)
    if as_u8:
        return np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8)
    return rgba
