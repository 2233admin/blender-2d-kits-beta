# SPDX-License-Identifier: GPL-3.0-or-later
"""blender2dkits.pathops - After Effects shape-layer path operators on SVG path data.

    from blender2dkits import pathops, shape
    d = 'M100 100 H300 V200 H100 Z'
    shape.path_layer('grown', pathops.offset_path(d, 12, join='round'), fill='#fc0', z=2)        # Offset Paths
    shape.path_layer('soft', pathops.round_corners(d, 30), fill='#0cf', z=3)                      # Round Corners
    shape.path_layer('zz', pathops.zig_zag('M100 300 H500', 8, 10), stroke='#fff', z=4)          # Zig Zag
    pathops.wiggle_path_frames('wig', d, (1, 60), size=6, detail=4, wiggles_per_second=2,       # Wiggle Paths, animated
                               fill='#f0c', z=5)

Each operator is a plain function: SVG path data (or `shape.parse_path` segments) in, new SVG path data out (a string you
give to `shape.path_layer`). The geometry is computed in Python BEFORE the bake: `shape.path_layer` turns path data into
baked distance-field images once, so a path operator cannot be a live modifier on that layer. Animated operators (Wiggle
Paths, or any operator whose parameter changes over time) are shown as one baked path layer per frame with `core.show`
(`path_frames` / `wiggle_path_frames`). Paths are flattened with `shape`'s own parser and flattener; results are polylines
(``L``) except where the operator keeps or makes curves (Round Corners keeps curves and adds arcs, smooth Zig Zag / Wiggle
make cubics). Details and parameter mapping: ``docs/pathops.md``.

| function | After Effects operator |
|---|---|
| `offset_path(d, amount, join, miter_limit)` | Offset Paths (Amount, Line Join, Miter Limit) |
| `round_corners(d, radius)` | Round Corners (Radius) |
| `zig_zag(d, size, ridges, smooth)` | Zig Zag (Size, Ridges per segment, Points) |
| `wiggle_path(d, size, detail, frame, fps, wiggles_per_second, seed, ...)` | Wiggle Paths (one frame) |
| `wiggle_path_frames(name, d, frames, ...)` / `path_frames(name, d_fn, frames)` | animated: one baked layer per frame |
"""
from __future__ import annotations

import json
import math
import random

from . import shape

__all__ = ['offset_path', 'round_corners', 'zig_zag', 'wiggle_path', 'wiggle_path_frames', 'path_frames', 'polygons',
           'polygon_area']

JOINS = ('miter', 'round', 'bevel')
TOL = 0.05          # px, flattening tolerance of curves before an operator works on them


# ================================================================== small helpers

def _segs(d):
    return shape.parse_path(d) if isinstance(d, str) else [tuple(s) for s in d]


def _end(sg):
    return (sg[6], sg[7]) if sg[0] == 'A' else (sg[-2], sg[-1])


def _fmt(v):
    s = f'{v:.3f}'.rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s


def _pt(p):
    return f'{_fmt(p[0])} {_fmt(p[1])}'


def _seg_str(sg):
    k = sg[0]
    if k == 'L':
        return 'L' + _pt(sg[1:3])
    if k == 'C':
        return 'C' + ' '.join(_pt(sg[i:i + 2]) for i in (1, 3, 5))
    if k == 'Q':
        return 'Q' + ' '.join(_pt(sg[i:i + 2]) for i in (1, 3))
    if k == 'A':
        return f'A{_fmt(sg[1])} {_fmt(sg[2])} {_fmt(sg[3])} {int(sg[4])} {int(sg[5])} {_pt(sg[6:8])}'
    raise ValueError(f'segment {k!r}')


def _subpaths(segs):
    """Absolute segments -> [{'start': (x, y), 'segs': [...], 'closed': bool}]. A closed subpath whose last point is not its
    start gets the closing line as an explicit ('L', start)."""
    subs, cur, start = [], None, (0.0, 0.0)
    for sg in segs:
        k = sg[0]
        if k == 'M':
            start, cur = (sg[1], sg[2]), None
            continue
        if k == 'Z':
            if cur is not None:
                e = _end(cur['segs'][-1])
                if math.hypot(e[0] - start[0], e[1] - start[1]) > 1e-9:
                    cur['segs'].append(('L', start[0], start[1]))
                cur['closed'] = True
            cur = None
            continue
        if cur is None:
            cur = {'start': start, 'segs': [], 'closed': False}
            subs.append(cur)
        cur['segs'].append(tuple(sg))
    return subs


def _flat_seg(p, sg, tol=TOL):
    """Points of one segment flattened from start point p (first point = p)."""
    if sg[0] == 'L':
        return [p, (sg[1], sg[2])]
    if sg[0] == 'A':
        sg = sg[:8] + (p[0], p[1])
    fl = shape._flatten([('M', p[0], p[1]), sg], tol)
    return fl[0]['P'] if fl else [p, _end(sg)]


def _polys_d(polys):
    out = []
    for pts, closed in polys:
        if len(pts) < 2:
            continue
        out.append('M' + _pt(pts[0]) + ''.join(' L' + _pt(q) for q in pts[1:]) + (' Z' if closed else ''))
    return ' '.join(out)


def polygons(d, tol=TOL):
    """SVG path data -> [(points, closed)]: every subpath flattened (curves within `tol` px), repeated points dropped."""
    out = []
    for sp in shape._flatten(_segs(d), tol):
        P = []
        for q in sp['P']:
            if not P or abs(q[0] - P[-1][0]) > 1e-9 or abs(q[1] - P[-1][1]) > 1e-9:
                P.append((float(q[0]), float(q[1])))
        if sp['closed'] and len(P) > 1 and math.hypot(P[0][0] - P[-1][0], P[0][1] - P[-1][1]) < 1e-9:
            P.pop()
        if len(P) >= 2:
            out.append((P, bool(sp['closed'])))
    return out


def polygon_area(d, fill_rule='nonzero', tol=TOL):
    """Filled area (px^2) of SVG path data under `fill_rule`, from the signed areas of the flattened subpaths. Exact for
    non-overlapping subpaths (and nested holes with opposite orientation under 'nonzero' or any orientation under 'evenodd');
    it is a test helper, not a general polygon clipper."""
    areas = []
    for P, _closed in polygons(d, tol):
        a = 0.0
        for i in range(len(P)):
            x0, y0 = P[i]
            x1, y1 = P[(i + 1) % len(P)]
            a += x0 * y1 - x1 * y0
        areas.append(a / 2.0)
    if fill_rule == 'evenodd':
        return abs(sum(abs(a) * (1 if i == 0 else -1) for i, a in enumerate(sorted(areas, key=abs, reverse=True))))
    return abs(sum(areas))


def _winding(pt, polys):
    x, y = pt
    w = 0
    for P in polys:
        n = len(P)
        for i in range(n):
            x0, y0 = P[i]
            x1, y1 = P[(i + 1) % n]
            if y0 <= y < y1:
                if (x1 - x0) * (y - y0) - (x - x0) * (y1 - y0) > 0:
                    w += 1
            elif y1 <= y < y0:
                if (x1 - x0) * (y - y0) - (x - x0) * (y1 - y0) < 0:
                    w -= 1
    return w


# ================================================================== Offset Paths

def _offset_raw(P, closed, r, join, miter_limit, arc_tol):
    """The raw offset polygon (closed) of polyline P at signed distance r (r > 0 = +n side, n = (-dy, dx), screen right in
    y-down px). Open polylines are walked forward and back (both sides, the ends get the join as a cap). Inner corners go
    through the original vertex (A, V, B), so every overlap shows up as a self-intersection that the cleanup removes."""
    if not closed:
        P = list(P) + list(P[-2:0:-1])
    n = len(P)
    D = []
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        D.append((dx / L, dy / L))
    out = []
    ar = abs(r)
    for i in range(n):
        d0, d1 = D[i - 1], D[i]
        V = P[i]
        n0, n1 = (-d0[1], d0[0]), (-d1[1], d1[0])
        A = (V[0] + r * n0[0], V[1] + r * n0[1])
        B = (V[0] + r * n1[0], V[1] + r * n1[1])
        cr = d0[0] * d1[1] - d0[1] * d1[0]
        dot = d0[0] * d1[0] + d0[1] * d1[1]
        if abs(cr) < 1e-12 and dot > 0:
            out.append(A)
            continue
        if cr * r > 0:                                  # inner corner
            out += [A, V, B]
            continue
        jn = join
        if jn == 'miter':
            if dot <= -1 + 1e-12 or math.sqrt(2.0 / (1.0 + dot)) > miter_limit:
                jn = 'bevel'
            else:
                k = r / (1.0 + dot)
                out.append((V[0] + k * (n0[0] + n1[0]), V[1] + k * (n0[1] + n1[1])))
                continue
        if jn == 'bevel':
            out += [A, B]
            continue
        a0 = math.atan2(A[1] - V[1], A[0] - V[0])
        a1 = math.atan2(B[1] - V[1], B[0] - V[0])
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        if abs(abs(da) - math.pi) < 1e-6:               # a 180 degree cap: go round the end (along d0)
            da = math.pi if math.cos(a0 + math.pi / 2) * d0[0] + math.sin(a0 + math.pi / 2) * d0[1] > 0 else -math.pi
        step = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - arc_tol / max(ar, arc_tol))))
        m = max(1, int(math.ceil(abs(da) / max(step, 1e-3))))
        out += [(V[0] + ar * math.cos(a0 + da * k / m), V[1] + ar * math.sin(a0 + da * k / m)) for k in range(m + 1)]
    Q = []
    for q in out:
        if not Q or abs(q[0] - Q[-1][0]) > 1e-9 or abs(q[1] - Q[-1][1]) > 1e-9:
            Q.append(q)
    if len(Q) > 1 and abs(Q[0][0] - Q[-1][0]) < 1e-9 and abs(Q[0][1] - Q[-1][1]) < 1e-9:
        Q.pop()
    return Q


def _winding_np(pt, A, B):
    """Winding number of point pt about the closed polygon with edges A -> B (numpy arrays (N, 2))."""
    import numpy as np
    x, y = pt
    cr = (B[:, 0] - A[:, 0]) * (y - A[:, 1]) - (x - A[:, 0]) * (B[:, 1] - A[:, 1])
    up = (A[:, 1] <= y) & (B[:, 1] > y) & (cr > 0)
    dn = (B[:, 1] <= y) & (A[:, 1] > y) & (cr < 0)
    return int(up.sum()) - int(dn.sum())


def _self_intersections(Q):
    """[(i, t, j, u)]: segment i of closed polygon Q at parameter t meets segment j at u (i < j, both strictly inside)."""
    import numpy as np
    A = np.asarray(Q, float)
    B = np.roll(A, -1, axis=0)
    R = B - A
    n = len(A)
    lo, hi = np.minimum(A, B), np.maximum(A, B)
    hits = []
    for s in range(0, n, 256):
        i = np.arange(s, min(n, s + 256))[:, None]
        j = np.arange(n)[None, :]
        ok = (j > i) & (lo[None, :, 0] <= hi[i, 0]) & (hi[None, :, 0] >= lo[i, 0]) & \
             (lo[None, :, 1] <= hi[i, 1]) & (hi[None, :, 1] >= lo[i, 1])
        ii, jj = np.nonzero(ok)
        if not len(ii):
            continue
        ii = ii + s
        r, q = R[ii], R[jj]
        den = r[:, 0] * q[:, 1] - r[:, 1] * q[:, 0]
        w = A[jj] - A[ii]
        good = np.abs(den) > 1e-12
        den = np.where(good, den, 1.0)
        t = (w[:, 0] * q[:, 1] - w[:, 1] * q[:, 0]) / den
        u = (w[:, 0] * r[:, 1] - w[:, 1] * r[:, 0]) / den
        e = 1e-10
        m = good & (t > e) & (t < 1 - e) & (u > e) & (u < 1 - e)
        hits += list(zip(ii[m].tolist(), t[m].tolist(), jj[m].tolist(), u[m].tolist()))
    return hits


def _clean_offset(Q, sgn):
    """Split the raw offset polygon Q at its self-intersections and keep the pieces that separate winding sgn * w > 0 from
    sgn * w <= 0 (the union with a positive fill rule, as Clipper does); chain the kept pieces back into closed loops."""
    import numpy as np
    n = len(Q)
    QA = np.asarray(Q, float)
    QB = np.roll(QA, -1, axis=0)
    cuts = {}                                       # segment -> [(t, node)]
    nodes = []
    for (i, t, j, u) in _self_intersections(Q):
        a, b = Q[i], Q[(i + 1) % n]
        nid = len(nodes)
        nodes.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        cuts.setdefault(i, []).append((t, nid))
        cuts.setdefault(j, []).append((u, nid))

    def boundary(pts):
        k = max(range(len(pts) - 1), key=lambda i: math.dist(pts[i], pts[i + 1]))
        (x0, y0), (x1, y1) = pts[k], pts[k + 1]
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-12:
            return False
        h = min(1e-3, 1e-3 * L)
        mx, my, nx, ny = (x0 + x1) / 2, (y0 + y1) / 2, -(y1 - y0) / L, (x1 - x0) / L
        a = sgn * _winding_np((mx + h * nx, my + h * ny), QA, QB) > 0
        b = sgn * _winding_np((mx - h * nx, my - h * ny), QA, QB) > 0
        return a != b

    if not cuts:
        return [list(Q)] if boundary(list(Q) + [Q[0]]) else []
    seq = []                                        # ('p', point) | ('n', node id)
    for k in range(n):
        seq.append(('p', Q[k]))
        for t, nid in sorted(cuts.get(k, ())):
            seq.append(('n', nid))
    first = next(i for i, s in enumerate(seq) if s[0] == 'n')
    seq = seq[first:] + seq[:first]
    pieces = []                                     # (start node, end node, points incl. both node points)
    cur_node, pts = seq[0][1], [nodes[seq[0][1]]]
    for kind, v in seq[1:] + [seq[0]]:
        if kind == 'p':
            pts.append(v)
        else:
            pts.append(nodes[v])
            pieces.append((cur_node, v, pts))
            cur_node, pts = v, [nodes[v]]
    keep = [pc for pc in pieces if boundary(pc[2])]
    by_start = {}
    for k, pc in enumerate(keep):
        by_start.setdefault(pc[0], []).append(k)
    used, loops = set(), []
    for k0 in range(len(keep)):
        if k0 in used:
            continue
        loop, k = [], k0
        while k is not None and k not in used:
            used.add(k)
            loop += keep[k][2][:-1]
            nxt = [c for c in by_start.get(keep[k][1], ()) if c not in used]
            k = nxt[0] if nxt else None
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def offset_path(d, amount, join='miter', miter_limit=4.0, fill_rule='nonzero', tolerance=TOL):
    """AE **Offset Paths**: grow (amount > 0) or shrink (amount < 0) every closed contour by `amount` px.

    join         AE Line Join: 'miter' | 'round' | 'bevel'.  miter_limit: AE Miter Limit (SVG ratio miter length / width,
                 default 4; a sharper corner falls back to bevel).
    fill_rule    decides which side of each closed contour is outside ('nonzero' | 'evenodd'): a hole shrinks when the shape
                 grows, as the filled area does.
    tolerance    flattening tolerance px for curves (the result is a polyline).
    Contours are offset one by one (like AE: overlapping results overlap, the fill merges them); self-overlaps of a contour
    are removed (pieces of the raw offset closer than |amount| to the contour are dropped). An OPEN subpath becomes the closed
    outline around it at distance |amount| (ends: round cap for 'round', flat for 'miter' / 'bevel'); AE's behaviour on open
    paths is not documented, this follows Illustrator. A contour that vanishes (shrunk past its width) is dropped.
    Returns SVG path data ('' when nothing is left)."""
    if join not in JOINS:
        raise ValueError(f'join {join!r}: use {JOINS}')
    if fill_rule not in ('nonzero', 'evenodd'):
        raise ValueError("fill_rule: 'nonzero' or 'evenodd'")
    if miter_limit < 1:
        raise ValueError('miter_limit must be >= 1')
    a = float(amount)
    polys = polygons(d, tolerance)
    if a == 0:
        return _polys_d(polys)
    closed_polys = [P for P, c in polys if c and len(P) >= 3]
    arc_tol = min(0.005, tolerance)
    res = []
    for P, closed in polys:
        if closed and len(P) < 3:
            closed = False
        if closed:
            k = max(range(len(P)), key=lambda i: math.dist(P[i], P[(i + 1) % len(P)]))
            p0, p1 = P[k], P[(k + 1) % len(P)]
            L = math.dist(p0, p1)
            h = min(1e-3, 1e-3 * L)
            nx, ny = -(p1[1] - p0[1]) / L, (p1[0] - p0[0]) / L
            plus = ((p0[0] + p1[0]) / 2 + h * nx, (p0[1] + p1[1]) / 2 + h * ny)
            minus = ((p0[0] + p1[0]) / 2 - h * nx, (p0[1] + p1[1]) / 2 - h * ny)
            w = _winding(plus, closed_polys)
            inside = (w != 0) if fill_rule == 'nonzero' else (w % 2 == 1)
            r = -a if inside else a
            sgn = _winding(plus, [P]) or _winding(minus, [P])     # orientation of this contour: +1 / -1
        else:
            r = abs(a)
        Q = _offset_raw(P, closed, r, join, miter_limit, arc_tol)
        if len(Q) < 3:
            continue
        if not closed:                                  # the outline contains the source segment's midpoint
            sgn = _winding(((P[0][0] + P[1][0]) / 2, (P[0][1] + P[1][1]) / 2), [Q])
        if not sgn:
            continue
        for loop in _clean_offset(Q, 1 if sgn > 0 else -1):
            res.append((loop, True))
    return _polys_d(res)


# ================================================================== Round Corners

def round_corners(d, radius):
    """AE **Round Corners**: every corner between two straight segments becomes a circular arc of `radius` px (SVG ``A``).

    The arc's tangent points sit radius * tan(turn / 2) from the corner; when a segment is too short they are clamped (half
    the segment when its other end is rounded too, else the whole segment) and the radius shrinks to fit, as in AE. Curved
    segments and the corners next to them are kept as they are (AE leaves smooth vertices alone too). Open ends are not
    corners. Returns SVG path data."""
    R = float(radius)
    out = []
    for sp in _subpaths(_segs(d)):
        segs, closed = sp['segs'], sp['closed']
        n = len(segs)
        pts = [sp['start']] + [_end(s) for s in segs]          # vertex k = start of seg k (k < n), pts[n] = end
        V = n if closed else n + 1

        def seg_in(k):
            return segs[k - 1] if k > 0 else (segs[-1] if closed else None)

        def seg_out(k):
            return segs[k] if k < n else None

        def is_corner(k):
            a, b = seg_in(k), seg_out(k)
            return R > 0 and a is not None and b is not None and a[0] == 'L' and b[0] == 'L'

        rc = {}
        for k in range(V):
            if not is_corner(k):
                continue
            Vk = pts[k]
            Pp = pts[k - 1] if k > 0 else pts[n - 1]
            Pn = pts[k + 1]
            d0 = (Vk[0] - Pp[0], Vk[1] - Pp[1])
            d1 = (Pn[0] - Vk[0], Pn[1] - Vk[1])
            L0, L1 = math.hypot(*d0), math.hypot(*d1)
            if L0 < 1e-9 or L1 < 1e-9:
                continue
            u0, u1 = (d0[0] / L0, d0[1] / L0), (d1[0] / L1, d1[1] / L1)
            cr = u0[0] * u1[1] - u0[1] * u1[0]
            dot = max(-1.0, min(1.0, u0[0] * u1[0] + u0[1] * u1[1]))
            turn = math.acos(dot)
            if turn < 1e-6 or turn > math.pi - 1e-6:
                continue
            tn = math.tan(turn / 2.0)
            kp = (k - 1) % n if closed else k - 1
            kn = (k + 1) % n if closed else k + 1
            f0 = 0.5 if is_corner(kp) else 1.0
            f1 = 0.5 if is_corner(kn) else 1.0
            t = min(R * tn, L0 * f0, L1 * f1)
            r_eff = t / tn
            if t < 1e-9:
                continue
            rc[k] = ((Vk[0] - t * u0[0], Vk[1] - t * u0[1]), (Vk[0] + t * u1[0], Vk[1] + t * u1[1]), r_eff, 1 if cr > 0 else 0)
        cur = rc[0][1] if (closed and 0 in rc) else pts[0]
        parts = ['M' + _pt(cur)]
        for k, sg in enumerate(segs):
            e = k + 1
            ek = e % n if closed else e
            if sg[0] == 'L' and ek in rc and (closed or e < n):
                T0, T1, re, sw = rc[ek]
                if math.dist(T0, cur) > 1e-9:
                    parts.append('L' + _pt(T0))
                parts.append(f'A{_fmt(re)} {_fmt(re)} 0 0 {sw} {_pt(T1)}')
                cur = T1
            elif not (sg[0] == 'L' and math.dist(_end(sg), cur) <= 1e-9):
                parts.append(_seg_str(sg))
                cur = _end(sg)
        if closed:
            parts.append('Z')
        out.append(' '.join(parts))
    return ' '.join(out)


# ================================================================== Zig Zag / Wiggle: subdivided points

def _resample(F, m):
    """Polyline F -> m interior points at arc-length fractions k / (m + 1) with their unit tangents; plus the start and end
    tangents: (points, tangents, t_start, t_end)."""
    cum = [0.0]
    for a, b in zip(F, F[1:]):
        cum.append(cum[-1] + math.dist(a, b))
    tot = cum[-1]

    def tan_at(i):
        a, b = F[i], F[i + 1]
        L = math.dist(a, b) or 1.0
        return ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
    nz = [i for i in range(len(F) - 1) if math.dist(F[i], F[i + 1]) > 1e-12] or [0]
    pts, tans = [], []
    i = 0
    for k in range(1, m + 1):
        s = tot * k / (m + 1)
        while i < len(F) - 2 and cum[i + 1] < s:
            i += 1
        seg = cum[i + 1] - cum[i]
        t = (s - cum[i]) / seg if seg > 0 else 0.0
        pts.append((F[i][0] + t * (F[i + 1][0] - F[i][0]), F[i][1] + t * (F[i + 1][1] - F[i][1])))
        tans.append(tan_at(i))
    return pts, tans, tan_at(nz[0]), tan_at(nz[-1])


def _subdivide(d, m, tol=TOL):
    """Every subpath -> (points, normals, closed): the vertices plus `m` points per segment (equal arc length along the
    segment). Normal = (-ty, tx) of the local tangent; at a vertex the normalised sum of the two segment normals."""
    out = []
    for sp in _subpaths(_segs(d)):
        segs, closed = sp['segs'], sp['closed']
        p = sp['start']
        flat = []
        for sg in segs:
            flat.append(_flat_seg(p, sg, tol))
            p = _end(sg)
        P, N = [], []
        info = [_resample(F, m) for F in flat]

        def nrm(t):
            return (-t[1], t[0])

        def vnorm(ta, tb):
            a, b = nrm(ta) if ta else None, nrm(tb) if tb else None
            if a is None:
                return b
            if b is None:
                return a
            x, y = a[0] + b[0], a[1] + b[1]
            L = math.hypot(x, y)
            return (x / L, y / L) if L > 1e-9 else a
        ns = len(segs)
        for k in range(ns):
            t_in = info[k - 1][3] if k > 0 else (info[-1][3] if closed else None)
            P.append(flat[k][0])
            N.append(vnorm(t_in, info[k][2]))
            pts, tans, _, _ = info[k]
            P += pts
            N += [nrm(t) for t in tans]
        if not closed:
            P.append(flat[-1][-1])
            N.append(vnorm(info[-1][3], None))
        out.append((P, N, closed))
    return out


def _smooth_d(P, closed):
    """Catmull-Rom (tension 1/6 handles) through P as cubic segments."""
    n = len(P)
    if n < 2:
        return ''
    parts = ['M' + _pt(P[0])]
    last = n if closed else n - 1
    for i in range(last):
        p0 = P[i - 1] if (i > 0 or closed) else P[0]
        p1, p2 = P[i], P[(i + 1) % n]
        p3 = P[(i + 2) % n] if (i + 2 < n or closed) else P[-1]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6.0, p1[1] + (p2[1] - p0[1]) / 6.0)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6.0, p2[1] - (p3[1] - p1[1]) / 6.0)
        parts.append('C' + ' '.join(_pt(q) for q in (c1, c2, p2)))
    if closed:
        parts.append('Z')
    return ' '.join(parts)


def _emit(subs, smooth):
    if smooth:
        return ' '.join(_smooth_d(P, c) for P, c in subs if len(P) >= 2)
    return _polys_d([(P, c) for P, c in subs])


def zig_zag(d, size, ridges, smooth=False, tolerance=TOL):
    """AE **Zig Zag**: each segment gets `ridges` extra points (equal arc length); all points, the vertices included, are
    pushed alternately +size / -size px along the path normal (the first point of each subpath goes to the +n side, screen
    right of the path direction). smooth=False = AE Points 'Corner' (polyline), True = 'Smooth' (Catmull-Rom cubics through
    the points). AE Size is taken as the push of one point (peak to valley = 2 * size; a guess). Returns SVG path data."""
    m = int(ridges)
    if m < 0:
        raise ValueError('ridges must be >= 0')
    s = float(size)
    subs = []
    for P, N, closed in _subdivide(d, m, tolerance):
        subs.append(([(p[0] + (s if i % 2 == 0 else -s) * q[0], p[1] + (s if i % 2 == 0 else -s) * q[1])
                      for i, (p, q) in enumerate(zip(P, N))], closed))
    return _emit(subs, smooth)


class _Perlin:
    """2D gradient noise (Perlin's improved noise, 8 gradients), value in [-1, 1], deterministic per seed."""

    _G = ((1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1))

    def __init__(self, seed):
        p = list(range(256))
        random.Random(str(seed)).shuffle(p)
        self.p = p + p

    def __call__(self, x, y):
        xi, yi = math.floor(x), math.floor(y)
        xf, yf = x - xi, y - yi
        xi, yi = xi & 255, yi & 255
        p, G = self.p, self._G

        def g(h, dx, dy):
            gx, gy = G[h & 7]
            return gx * dx + gy * dy

        def fade(t):
            return t * t * t * (t * (t * 6 - 15) + 10)
        u, v = fade(xf), fade(yf)
        aa, ab, ba, bb = p[p[xi] + yi], p[p[xi] + yi + 1], p[p[xi + 1] + yi], p[p[xi + 1] + yi + 1]
        x1 = g(aa, xf, yf) + u * (g(ba, xf - 1, yf) - g(aa, xf, yf))
        x2 = g(ab, xf, yf - 1) + u * (g(bb, xf - 1, yf - 1) - g(ab, xf, yf - 1))
        return max(-1.0, min(1.0, x1 + v * (x2 - x1)))


def _scene_fps():
    import bpy
    r = bpy.context.scene.render
    return r.fps / r.fps_base


def wiggle_path(d, size, detail, frame, fps=None, wiggles_per_second=2.0, seed=0, smooth=False, correlation=0.5,
                temporal_phase=0.0, spatial_phase=0.0, tolerance=TOL):
    """AE **Wiggle Paths** at one frame: each segment gets `detail` extra points; every point moves by a 2D noise offset of at
    most `size` px (typical peaks about 0.7 * size).

    Noise: 2D gradient noise per axis (seeded by `seed`), sampled at (u, t): t = frame / fps * wiggles_per_second +
    temporal_phase / 360 (one noise cell per wiggle), u = 0.5 + i * (1 - correlation) + spatial_phase / 360 for point i along
    the path (AE Correlation 0..1 = percent / 100: 1 moves every point together, 0 makes neighbours independent).
    smooth = AE Points 'Smooth' (Catmull-Rom cubics) / False 'Corner'. fps None = the scene's fps. Same arguments -> same
    path. AE's own noise differs (the look matches: size, speed, correlation). Returns SVG path data."""
    m = int(detail)
    if m < 0:
        raise ValueError('detail must be >= 0')
    if not 0.0 <= float(correlation) <= 1.0:
        raise ValueError('correlation is 0..1 (AE percent / 100)')
    fps = float(fps) if fps else _scene_fps()
    t = float(frame) / fps * float(wiggles_per_second) + float(temporal_phase) / 360.0
    nx, ny = _Perlin(f'{seed}:x'), _Perlin(f'{seed}:y')
    step = 1.0 - float(correlation)
    s = float(size)
    subs, i = [], 0
    for P, _N, closed in _subdivide(d, m, tolerance):
        Q = []
        for p in P:
            u = 0.5 + i * step + float(spatial_phase) / 360.0
            Q.append((p[0] + s * nx(u, t), p[1] + s * ny(u, t + 17.31)))
            i += 1
        subs.append((Q, closed))
    return _emit(subs, smooth)


# ================================================================== animated: one baked path layer per frame

def path_frames(name, d_fn, frames, step=1, group=False, **path_kwargs):
    """Show an animated path operator: for every `step`-th frame of `frames` = (first, last) (inclusive) build
    ``shape.path_layer(f'{name}.f{frame:04d}', d_fn(frame), **path_kwargs)`` and show it only on its frames
    (`core.show`, hard cuts). `shape.path_layer` bakes its geometry, so this is the only way to animate the geometry itself
    (stroke width, trim, colours stay keyable on each layer). group=True wraps the layers in ``core.group(name, ...)`` (one
    handle to move / fade them; note a group is a precomp). Returns the list of layers, or the Group."""
    from . import core
    f0, f1 = int(frames[0]), int(frames[1])
    if f1 < f0:
        raise ValueError('frames: last < first')
    step = max(1, int(step))
    layers = []
    for f in range(f0, f1 + 1, step):
        L = shape.path_layer(f'{name}.f{f:04d}', d_fn(f), **path_kwargs)
        core.show(L, [(f, min(f + step - 1, f1))])
        L.obj['k2d_pathops_frame'] = f
        layers.append(L)
    if group:
        return core.group(name, layers, z=path_kwargs.get('z'))
    return layers


def wiggle_path_frames(name, d, frames, size, detail, wiggles_per_second=2.0, seed=0, smooth=False, correlation=0.5,
                       temporal_phase=0.0, spatial_phase=0.0, fps=None, step=1, group=False, **path_kwargs):
    """Animated AE Wiggle Paths: `path_frames` with ``wiggle_path(d, size(frame) ..., frame)``. `size` may be a number or a
    function of the frame (a keyed AE Size). Other path_layer arguments (fill, stroke, stroke_width, z, ...) pass through.
    Every layer records its call in ``k2d_pathops`` (JSON). Returns the layers (or the Group)."""
    fps = float(fps) if fps else _scene_fps()

    def d_fn(f):
        return wiggle_path(d, size(f) if callable(size) else size, detail, f, fps, wiggles_per_second, seed, smooth,
                           correlation, temporal_phase, spatial_phase)
    res = path_frames(name, d_fn, frames, step, group, **path_kwargs)
    rec = json.dumps({'fn': 'wiggle_path', 'detail': detail, 'wiggles_per_second': wiggles_per_second, 'seed': seed,
                      'smooth': bool(smooth), 'correlation': correlation, 'fps': fps, 'step': step,
                      'size': None if callable(size) else size})
    for o in (res.members if hasattr(res, 'members') else [L.obj for L in res]):
        o['k2d_pathops'] = rec
    return res
