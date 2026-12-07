"""Score a rendered movie against a contiguous reference PNG sequence at native size."""
import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def f1(a, b):
    na, nb = cv2.countNonZero(a), cv2.countNonZero(b)
    if not na or not nb:
        return float(na == nb)
    precision = cv2.countNonZero(b & cv2.dilate(a, KERNEL)) / nb
    recall = cv2.countNonZero(a & cv2.dilate(b, KERNEL)) / na
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.


def change(a, b):
    return np.uint8(cv2.absdiff(a, b).sum(axis=2, dtype=np.uint16) > 54)


def ssim(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    ma, mb = blur(a), blur(b)
    va, vb = blur(a*a) - ma*ma, blur(b*b) - mb*mb
    cov = blur(a*b) - ma*mb
    return (((2*ma*mb + 6.5025) * (2*cov + 58.5225)) /
            ((ma*ma + mb*mb + 6.5025) * (va + vb + 58.5225))).mean()


def score(reference, movie):
    files = sorted(reference.glob('F[0-9][0-9][0-9][0-9].png'))
    if not files:
        raise ValueError('Expected F0000.png and subsequent reference frames')
    digest = hashlib.sha256()
    cap = cv2.VideoCapture(str(movie))
    rows = []
    previous = None
    try:
        for i, path in enumerate(files):
            if path.name != f'F{i:04d}.png':
                raise ValueError(f'Missing reference frame {i}')
            raw = path.read_bytes()
            digest.update(hashlib.sha256(raw).digest())
            a = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            ok, b = cap.read()
            if not ok or a is None or a.shape != b.shape:
                raise ValueError(f'Input mismatch at frame {i}')
            ga, gb = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (a, b)]
            edges = [cv2.Canny(g, 55, 130, L2gradient=True) for g in (ga, gb)]
            motion = None if previous is None else f1(change(a, previous[0]), change(b, previous[1]))
            metrics = (ssim(ga, gb), f1(*edges), motion, cv2.absdiff(a, b).mean())
            rows.append([i, *('' if value is None else f'{value:.8f}' for value in metrics)])
            previous = (a, b)
        if cap.read()[0]:
            raise ValueError('Movie contains extra frames')
    finally:
        cap.release()
    return rows, digest.hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('reference', 'movie', 'csv'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.csv.resolve() == args.movie.resolve() or args.csv.suffix.lower() != '.csv':
        parser.error('Choose a separate .csv output file')
    cv2.setNumThreads(2)
    rows, digest = score(args.reference, args.movie)
    with args.csv.open('w', newline='', encoding='utf8') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(('frame0', 'ssim', 'edge_f1', 'motion_f1', 'rgb_mae'))
        writer.writerows(rows)
    with args.movie.open('rb') as stream:
        print('movie_sha256', hashlib.file_digest(stream, 'sha256').hexdigest())
    print('ordered_reference_hashes_sha256', digest)
