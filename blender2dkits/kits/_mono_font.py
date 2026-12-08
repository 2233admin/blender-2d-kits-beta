# SPDX-License-Identifier: GPL-3.0-or-later
"""Built-in 5x7 crisp monospace bitmap font and 16-level ASCII density atlas.

NumPy is the ONLY dependency so every technique module runs identically in
plain Python and Blender background Python (without Pillow or OS font files).

Supported characters (``SUPPORTED_CHARS``): space ``. , : - _ + = * / # % @ " ( ) > <``, digits ``0-9`` and
letters ``A-Z``. Lower-case letters are drawn as upper case (``upper=True``). Everything else (``! ? [ ] | ; ' &``,
accents, CJK, emoji) has no glyph: ``draw_text_mono(..., on_missing='skip')`` (the default) leaves it out silently and
keeps the pen advance, ``'warn'`` also warns, ``'raise'`` raises ``ValueError``. Use ``unsupported_chars(text)`` to check
a string first, or ``blender2dkits.text`` for real fonts.
"""
import numpy as np

__all__ = ['FONT_5X7', 'SUPPORTED_CHARS', 'unsupported_chars', 'draw_text_mono', 'build_ascii_atlas']

# Compact 5x7 uppercase + digits + common technical punctuation bitmaps
_RAW_GLYPHS = {
    ' ': ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    '.': ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ',': ["00000", "00000", "00000", "00000", "00110", "00100", "01000"],
    ':': ["00000", "00100", "00100", "00000", "00100", "00100", "00000"],
    '-': ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    '_': ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    '+': ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    '=': ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    '*': ["00000", "10101", "01110", "11111", "01110", "10101", "00000"],
    '/': ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    '#': ["01010", "01010", "11111", "01010", "11111", "01010", "01010"],
    '%': ["11001", "11010", "00010", "00100", "01000", "01011", "10011"],
    '@': ["01110", "10001", "10111", "10101", "10111", "10000", "01110"],
    '"': ["01010", "01010", "00000", "00000", "00000", "00000", "00000"],
    '(': ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ')': ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    '>': ["10000", "01000", "00100", "00010", "00100", "01000", "10000"],
    '<': ["00001", "00010", "00100", "01000", "00100", "00010", "00001"],
    '0': ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    '1': ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    '2': ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    '3': ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    '4': ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    '5': ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    '6': ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    '7': ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    '8': ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    '9': ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    'A': ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    'B': ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    'C': ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    'D': ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    'E': ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    'F': ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    'G': ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    'H': ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    'I': ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    'J': ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    'K': ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    'L': ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    'M': ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    'N': ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    'O': ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    'P': ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    'Q': ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    'R': ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    'S': ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    'T': ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    'U': ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    'V': ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    'W': ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    'X': ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    'Y': ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    'Z': ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
}

FONT_5X7 = {
    ch: np.array([[1.0 if bit == '1' else 0.0 for bit in row] for row in rows], dtype=np.float32)
    for ch, rows in _RAW_GLYPHS.items()
}


def build_ascii_atlas(chars=" .:-=+*#%@MWB08@"):
    """Return float32 (N, 9, 6) padded glyph atlas built solely with NumPy."""
    out = np.zeros((len(chars), 9, 6), dtype=np.float32)
    for i, ch in enumerate(chars):
        bmp = FONT_5X7.get(ch.upper(), FONT_5X7[' '])
        out[i, 1:8, 0:5] = bmp
    return out


SUPPORTED_CHARS = ''.join(sorted(FONT_5X7))


def unsupported_chars(text, *, upper=True):
    """Sorted string of the characters in ``text`` that ``draw_text_mono`` has no glyph for (newlines are ignored)."""
    seen = set()
    for ch in str(text):
        if ch in '\r\n':
            continue
        if FONT_5X7.get(ch.upper() if upper else ch) is None:
            seen.add(ch)
    return ''.join(sorted(seen))


def draw_text_mono(canvas, x, y, text, color, *, scale=1, line_gap=2, alpha=1.0, on_missing='skip', upper=True):
    """Draw multi-line monospace bitmap text directly onto float32 [0,1] or uint8 HxWx3 canvas.

    The glyphs overwrite the canvas pixels (``alpha=1``, the default) or blend with it: ``alpha`` 0..1 mixes ``color``
    over what is there (0.4 = a 40 % tint). The cell is ``6*scale`` px wide and ``(7+line_gap)*scale`` px tall per line.
    ``on_missing``: ``'skip'`` (default; characters without a glyph are left out, see ``SUPPORTED_CHARS``), ``'warn'`` or
    ``'raise'``. ``upper``: draw lower case as upper case (the font has only capitals).
    """
    if on_missing not in ('skip', 'warn', 'raise'):
        raise ValueError(f"on_missing must be 'skip', 'warn' or 'raise' (got {on_missing!r})")
    bad = unsupported_chars(text, upper=upper) if on_missing != 'skip' else ''
    if bad:
        msg = (f'draw_text_mono: no glyph for {bad!r}; supported characters are {SUPPORTED_CHARS!r} '
               f'(lower case is drawn as upper case)')
        if on_missing == 'raise':
            raise ValueError(msg)
        import warnings
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    a = max(0.0, min(1.0, float(alpha)))
    h, w = canvas.shape[:2]
    is_u8 = canvas.dtype == np.uint8
    col = np.asarray(color, dtype=np.float32)
    if is_u8 and col.max() <= 1.0:
        col = col * 255.0
    elif not is_u8 and col.max() > 1.0:
        col = col / 255.0

    step_x = 6 * scale
    step_y = (7 + line_gap) * scale
    for line_idx, line in enumerate(str(text).splitlines()):
        cy = int(y) + line_idx * step_y
        for ch_idx, ch in enumerate(line):
            cx = int(x) + ch_idx * step_x
            bmp = FONT_5X7.get(ch.upper() if upper else ch)
            if bmp is None or not bmp.any():
                continue
            if scale > 1:
                glyph = np.repeat(np.repeat(bmp, scale, axis=0), scale, axis=1)
            else:
                glyph = bmp
            gh, gw = glyph.shape
            x0, y0 = max(0, cx), max(0, cy)
            x1, y1 = min(w, cx + gw), min(h, cy + gh)
            if x0 >= x1 or y0 >= y1:
                continue
            mask = glyph[y0 - cy:y1 - cy, x0 - cx:x1 - cx] > 0.5
            patch = canvas[y0:y1, x0:x1]
            if a >= 0.999:
                patch[mask] = col.astype(canvas.dtype) if is_u8 else col
            else:
                mixed = patch[mask].astype(np.float32) * (1.0 - a) + col * a
                patch[mask] = np.rint(mixed).astype(np.uint8) if is_u8 else mixed
