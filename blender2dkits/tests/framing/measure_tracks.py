"""Recompute the corner error on anonymized, consecutive, visible box tracks."""
import csv
import argparse
from itertools import groupby, pairwise
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from framing import simplify_box_keys


def corners(x, y, w, h):
    return ((x, y), (x+w, y), (x, y+h), (x+w, y+h))


def measure(samples, budget):
    keys = simplify_box_keys(samples, tolerance_px=budget)
    worst = 0.
    for a, b in pairwise(keys):
        for f, *actual in samples:
            if a[0] <= f <= b[0]:
                t = (f-a[0]) / (b[0]-a[0])
                interpolated = [p + t*(q-p) for p, q in zip(a[1:], b[1:])]
                worst = max(worst, *(math.dist(p, q) for p, q in
                                     zip(corners(*actual), corners(*interpolated))))
    if worst > budget + 1e-9:
        raise AssertionError(f'{worst:g} px exceeds {budget:g} px')
    return len(keys), worst


def plot_quote(tracks, dest):
    """Plot the three word trajectories after each complete outline first appears."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout='constrained')
    for actor, start, label, color in [
        ('58', 66, 'First line', '#2a629a'), ('59', 73, 'Second line', '#bc562a'),
        ('60', 76, 'Third line', '#317b60'),
    ]:
        samples = tracks[actor, '1']
        last_x = samples[-1][1]
        keys = simplify_box_keys(samples, tolerance_px=.35)
        ax.plot([f+start for f, *_ in samples], [s[1]-last_x for s in samples],
                label=label, color=color, lw=1.8)
        ax.scatter([f+start for f, *_ in keys], [s[1]-last_x for s in keys],
                   facecolor='white', edgecolor=color, s=20, zorder=3)
    ax.set(xlabel='Reference frame (30 fps)', ylabel='Distance to final x position (px)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.18)
    ax.legend(frameon=False)
    fig.savefig(dest, dpi=144)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot', type=Path, help='write the three-line path plot (requires matplotlib)')
    args = parser.parse_args()
    with Path(__file__).with_name('box_tracks.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    tracks = {key: [tuple(int(row[k]) for k in ('frame', 'x', 'y', 'width', 'height'))
                    for row in group] for key, group in groupby(rows, lambda r: (r['object'], r['run']))}
    print(f'{len(rows)} measured samples across {len(tracks)} visible intervals')
    for budget in (0, .35, 1, 2):
        results = [measure(group, budget) for group in tracks.values()]
        print(f'{budget:4.2f} px: {sum(n for n, _ in results)} keys, '
              f'maximum corner error {max(err for _, err in results):.6f} px')
    if args.plot:
        plot_quote(tracks, args.plot)
