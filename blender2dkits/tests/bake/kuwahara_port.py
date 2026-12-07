# --- begin port ---
"""Kuwahara painting filter as a blender2dkits bake effect: the worked example of docs/porting.md.

Origin: the idea is from the 1976 paper by Kuwahara et al. (smooth flat areas, keep edges, by letting every pixel take the
mean of the neighbouring quadrant that is most uniform); this code is written from that description, not from any
other implementation. Licence: GPL-3.0-or-later, like the package. What it does: for every pixel, look at the four
(radius + 1) x (radius + 1) windows that have the pixel in one corner, pick the one whose luma variance is smallest
(the first of NW, NE, SW, SE on a tie) and output that window's mean colour. Rows are padded by repeating the edge row.
Alpha is passed through. Colour is filtered on the STRAIGHT colour, so it bleeds a little where alpha is 0 (a limit of
this small example, not of the interface).
"""
import numpy as np
from blender2dkits import fx

LUMA = np.array([0.2126, 0.7152, 0.0722])


def kuwahara(rgb, r):
    """rgb: (H, W, 3) floats; r >= 1 whole. Returns (H, W, 3) float64. Whole-frame version (summed-area tables)."""
    rgb = np.asarray(rgb, np.float64)
    H, W, _ = rgb.shape
    luma = rgb @ LUMA

    def sat(a):                           # summed-area table of the edge-padded array, with a zero first row / column
        a = np.pad(a, ((r, r), (r, r)) + ((0, 0),) * (a.ndim - 2), mode='edge')
        s = np.zeros((a.shape[0] + 1, a.shape[1] + 1) + a.shape[2:])
        s[1:, 1:] = a.cumsum(0).cumsum(1)
        return s
    S_rgb, S_l, S_l2 = sat(rgb), sat(luma), sat(luma * luma)
    n = (r + 1) ** 2
    ys = np.arange(H)[:, None] + r        # padded coordinates of every pixel
    xs = np.arange(W)[None, :] + r

    def window(S, dy, dx):                # sum over rows y+dy .. y+dy+r and columns x+dx .. x+dx+r, for every pixel
        y0, x0 = ys + dy, xs + dx
        return S[y0 + r + 1, x0 + r + 1] - S[y0, x0 + r + 1] - S[y0 + r + 1, x0] + S[y0, x0]

    means, variances = [], []
    for dy, dx in ((-r, -r), (-r, 0), (0, -r), (0, 0)):         # NW, NE, SW, SE
        means.append(window(S_rgb, dy, dx) / n)
        m = window(S_l, dy, dx) / n
        variances.append(window(S_l2, dy, dx) / n - m * m)
    best = np.argmin(np.stack(variances), axis=0)                 # first minimum wins
    return np.take_along_axis(np.stack(means), best[None, ..., None], axis=0)[0]


def kuwahara_scalar(rgb, r):
    """The same thing one pixel at a time, written independently (direct sums, no tables). Slow; for checking."""
    H, W, _ = rgb.shape
    out = np.zeros((H, W, 3))
    for y in range(H):
        for x in range(W):
            best = None
            for dy, dx in ((-r, -r), (-r, 0), (0, -r), (0, 0)):
                vals = []
                for j in range(r + 1):
                    for i in range(r + 1):
                        yy = min(max(y + dy + j, 0), H - 1)
                        xx = min(max(x + dx + i, 0), W - 1)
                        vals.append(rgb[yy, xx])
                vals = np.array(vals, np.float64)
                luma = vals @ LUMA
                var = ((luma - luma.mean()) ** 2).mean()
                if best is None or var < best[0]:
                    best = (var, vals.mean(axis=0))
            out[y, x] = best[1]
    return out


@fx.register('kuwahara', 'bake',
             [fx.Param('radius', 3, 'px', (1, 16), 'each window is radius + 1 pixels wide', keyable=False, type='int'),
              fx.Param('amount', 1.0, '', (0.0, 1.0), '0 = the original picture, 1 = fully filtered')],
             'Kuwahara painting filter: every pixel takes the mean of its most uniform neighbouring quadrant.')
def _kuwahara(frame, p, ctx):
    rgb = frame[..., :3].astype(np.float64)
    out = frame.copy()
    out[..., :3] = rgb + (kuwahara(rgb, p['radius']) - rgb) * p['amount']
    return out
# --- end port ---
